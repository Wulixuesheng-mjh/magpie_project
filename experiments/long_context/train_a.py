"""Continue from the common checkpoint with the A weighted KL objective."""
import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from mixed_tokens import encode, head_tail

ROUTES = ("fast", "standard", "strong")
START_SHA = "4de6379976f4ef83f2e8b5e87aaf5e57d8be17108ea59d98b59a49e74b00f75f"
EFFECTIVE_BATCH=32
MICRO=4
LR=5e-6


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def batch(rows, tokenizer, limit):
    xs = tokenizer.pad({"input_ids": [head_tail(r[0], limit) for r in rows]}, return_tensors="pt").to("cuda")
    ys = torch.tensor([r[1] for r in rows],dtype=torch.float32,device="cuda")
    weights = torch.tensor([r[2] for r in rows],dtype=torch.float32,device="cuda")
    return xs,ys,weights


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--length",type=int,choices=[512,1024],required=True)
    p.add_argument("--seed",type=int,required=True)
    args=p.parse_args()
    if file_sha(args.base/"model.safetensors")!=START_SHA:
        raise ValueError("Unexpected shared starting checkpoint")
    meta=json.loads((args.data/"freeze.json").read_bytes())
    path=args.data/"train.jsonl"
    digest=file_sha(path)
    if digest!=meta["cohorts"]["train"]["sha256"]:
        raise ValueError("Shared training data changed")
    data=[json.loads(l) for l in path.read_bytes().splitlines()]
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    tokenizer=AutoTokenizer.from_pretrained(args.base,local_files_only=True,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(args.base,local_files_only=True,trust_remote_code=False).cuda()
    if tuple(model.config.id2label[i] for i in range(3))!=ROUTES:
        raise ValueError("Wrong head")
    model.gradient_checkpointing_enable()
    model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=LR,fused=True)
    samples=[]
    for start in range(0,len(data),96):
        records=data[start:start+96]
        ids=encode(tokenizer,[r["text"] for r in records])
        samples.extend((seq,[r["probabilities"][k] for k in ROUTES],
                        1.6 if r["route"]=="strong" else 1.0)
                       for seq,r in zip(ids,records,strict=True))
    ordered=samples
    start_time=time.monotonic()
    args.output.mkdir(exist_ok=False,parents=True)
    updates=math.ceil(len(ordered)/EFFECTIVE_BATCH)
    total=0.0
    print("train",args.length,len(ordered),"updates",updates,"input_digest",digest,flush=True)
    for step,start in enumerate(range(0,len(ordered),EFFECTIVE_BATCH),1):
        group=ordered[start:start+EFFECTIVE_BATCH]
        denom=sum(r[2] for r in group)
        lr=LR*min(1,step/8)*(.2+.8*.5*(1+math.cos(math.pi*step/updates)))
        for item in opt.param_groups:
            item["lr"]=lr
        opt.zero_grad(set_to_none=True)
        accum=torch.zeros((),device="cuda")
        for micro in range(0,len(group),MICRO):
            piece=group[micro:micro+MICRO]
            xs,ys,weights=batch(piece,tokenizer,args.length)
            with torch.amp.autocast("cuda",dtype=torch.bfloat16):
                logits=model(**xs).logits
            logits=logits.float()
            kl=(F.kl_div(logits.log_softmax(-1),ys.clamp_min(1e-8),reduction="none")
                  .sum(-1).mul(weights).sum()/denom)
            kl.backward()
            accum += kl.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        opt.step()
        loss_value=float(accum)
        if not math.isfinite(loss_value):
            raise RuntimeError("Non-finite objective")
        total+=loss_value
        if step % 10 == 0 or step==updates:
            print("step",step,"mean_loss",round(total/step,4),"seconds",round(time.monotonic()-start_time,1),flush=True)
    model.save_pretrained(args.output/"checkpoint")
    tokenizer.save_pretrained(args.output/"checkpoint")
    report={"max_tokens":args.length,"data_sha256":digest,"initial_checkpoint_sha256":START_SHA,"seed":args.seed,
            "updates":updates,"rows":len(samples),"truncated":sum(len(r[0])>args.length for r in samples),
            "micro_batch":MICRO,"effective_batch":EFFECTIVE_BATCH,"learning_rate":LR,
            "mean_train_loss":total/updates,"training_seconds":time.monotonic()-start_time,
            "peak_memory_gib":torch.cuda.max_memory_reserved()/2**30,
            "model_sha256":file_sha(args.output/"checkpoint/model.safetensors")}
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
