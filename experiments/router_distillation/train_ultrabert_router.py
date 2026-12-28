"""Full-encoder soft-label routing distillation on the frozen 100k split."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import random
import time

BASE_REVISION = "671a38c087233c0cc72c5bfceea6fffa2822f1db"
ROUTES = ("fast", "standard", "strong")
CLASSES = {route: i for i, route in enumerate(ROUTES)}
BATCH = 8
ACCUM_STEPS = 8
MAX_LENGTH = 256
EPOCHS = 3
SEED = 42

def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)

def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)

def read_split(data_dir, specification):
    inputs = data_dir / "inputs.jsonl"
    labels = data_dir / "teacher-labels.jsonl"
    for path, key in ((inputs, "inputs_sha256"), (labels, "labels_sha256")):
        if checksum(path) != specification[key]:
            raise ValueError(f"{path.name} differs from the source snapshot.")
    freeze = json.loads((data_dir / "freeze.json").read_text(encoding="utf-8"))
    sizes = Counter()
    seen = set()
    train, dev = [], []
    for row, label in zip(rows(inputs), rows(labels), strict=True):
        identifier = row["id"]
        if identifier in seen or identifier != label["id"]:
            raise ValueError(f"Duplicate or misaligned label: {identifier}")
        seen.add(identifier)
        if (label["fingerprint"] != sha256(row["text"].encode()).hexdigest()
            or label["question_sha256"] != freeze["question_sha256"]
            or label["model"] != freeze["teacher"]
            or label["revision"] != freeze["teacher_revision"]
            or label["package"] != freeze["teacher_package"]):
            raise ValueError(f"Teacher metadata mismatch: {identifier}")
        p = label["probabilities"]
        if set(p) != set(ROUTES) or not all(0 <= v <= 1 for v in p.values()):
            raise ValueError(f"Invalid class probabilities: {identifier}")
        total = sum(p.values())
        if not math.isclose(total, 1, abs_tol=0.01):
            raise ValueError(f"Invalid probability sum: {identifier}")
        if row["split"] not in ("train", "validation"):
            raise ValueError(f"Unexpected split: {row['split']}")
        zh = row["source"] != "open_code_en"
        part = train if row["split"] == "train" else dev
        part.append((row["text"], [p[route] / total for route in ROUTES], CLASSES[label["route"]], zh))
        sizes[row["split"], label["route"]] += 1
    if len(train) != 100000 or len(dev) != 1000:
        raise ValueError(f"Expected frozen split 100000/1000, got {len(train)}/{len(dev)}.")
    return train, dev, sizes, freeze

def tokenize(records, tokenizer):
    ids = []
    for start in range(0, len(records), 512):
        texts = [text for text, *_ in records[start:start + 512]]
        ids.extend(tokenizer(texts, max_length=MAX_LENGTH, truncation=True, padding=False,
                             return_attention_mask=False, return_token_type_ids=False)["input_ids"])
    return ids

def batches(ids, epoch):
    rng = random.Random(SEED + epoch)
    order = list(range(len(ids)))
    rng.shuffle(order)
    effective_batch = BATCH * ACCUM_STEPS
    groups = []
    for start in range(0, len(order), 1024):
        part = sorted(order[start:start+1024], key=lambda i: len(ids[i]))
        groups.extend(part[i:i+effective_batch] for i in range(0, len(part), effective_batch))
    rng.shuffle(groups)
    return groups

def metrics(matrix, kl):
    n = sum(map(sum, matrix))
    if not n:
        return None
    per_class = {}
    for i, route in enumerate(ROUTES):
        actual, predicted = sum(matrix[i]), sum(row[i] for row in matrix)
        correct = matrix[i][i]
        per_class[route] = {
            "actual": actual, "predicted": predicted, "correct": correct,
            "precision": correct / predicted if predicted else 0.0,
            "recall": correct / actual if actual else 0.0,
            "f1": 2 * correct / (actual + predicted) if actual + predicted else 0.0,
        }
    strong = per_class["strong"]
    return {
        "count": n,
        "teacher_agreement": sum(matrix[i][i] for i in range(len(ROUTES))) / n,
        "majority_baseline": max(map(sum, matrix)) / n,
        "macro_f1": sum(row["f1"] for row in per_class.values()) / len(ROUTES),
        "teacher_to_student_kl": kl / n,
        "strong_misses": strong["actual"] - strong["correct"],
        "strong_miss_rate": 1 - strong["recall"] if strong["actual"] else None,
        "classes": per_class,
        "confusion": {label: dict(zip(ROUTES, row)) for label, row in zip(ROUTES, matrix)},
    }

def dev_token_stats(records, tokenizer):
    lengths = {"chinese_source": [], "english_source": []}
    for start in range(0, len(records), 128):
        block = records[start:start+128]
        values = tokenizer([text for text, *_ in block], truncation=False, padding=False,
                           return_attention_mask=False, return_token_type_ids=False)["input_ids"]
        for record, ids in zip(block, values, strict=True):
            lengths["chinese_source" if record[-1] else "english_source"].append(len(ids))
    stats = {}
    for name, items in lengths.items():
        if items:
            items.sort()
            stats[name] = {"total": len(items), "median": items[(len(items)-1)//2],
                           "p95": items[math.ceil(.95 * len(items))-1],
                           "truncated_at_256": sum(v > MAX_LENGTH for v in items)}
    return stats

def train(base, data_dir, run):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, __version__

    run.mkdir(parents=True, exist_ok=True)
    if (run / "metrics.json").is_file():
        raise RuntimeError("A completed result already exists.")
    specification = json.loads((data_dir / "artifact.json").read_text(encoding="utf-8"))
    training, dev, counts, freeze = read_split(data_dir, specification)
    if Path(base).name != BASE_REVISION:
        raise RuntimeError("UltraBERT revision does not match the verified baseline.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or "4090" not in torch.cuda.get_device_name():
        raise RuntimeError("This run requires the verified BF16 RTX 4090.")
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=False, local_files_only=True)
    tl = dev_token_stats(dev, tokenizer)
    train_ids = tokenize(training, tokenizer)
    dev_ids = tokenize(dev, tokenizer)
    train_probs = torch.tensor([r[1] for r in training], dtype=torch.float32)
    dev_probs = torch.tensor([r[1] for r in dev], dtype=torch.float32)
    dev_groups = [(r[2], "chinese_source" if r[3] else "english_source") for r in dev]
    del training, dev
    print(json.dumps({"train": len(train_ids), "dev": len(dev_ids), "dev_tokens":tl}), flush=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        base, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        attn_implementation="sdpa", num_labels=len(ROUTES),
        id2label=dict(enumerate(ROUTES)), label2id=CLASSES,
    ).to("cuda")
    if model.config.model_type != "ultrabert":
        raise RuntimeError("Incorrect model architecture.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01, fused=True)

    resume_file = run / "resume.pt"
    signature = {"base_revision": BASE_REVISION, "inputs_sha256": specification["inputs_sha256"],
                 "labels_sha256": specification["labels_sha256"], "batch": BATCH, "effective_batch": BATCH*ACCUM_STEPS,
                 "max_length": MAX_LENGTH, "seed": SEED, "epochs": EPOCHS, "lr": 2e-5}
    current_epoch = 0
    history = []
    step = 0
    if resume_file.is_file():
        prior = torch.load(resume_file, map_location="cpu", weights_only=True)
        if prior["signature"] != signature:
            raise ValueError("The saved run has a different training configuration.")
        model.load_state_dict(prior["model"])
        optimizer.load_state_dict(prior["optimizer"])
        torch.set_rng_state(prior["torch_rng"])
        torch.cuda.set_rng_state_all(prior["cuda_rng"])
        current_epoch = prior["epoch"]
        history = prior["history"]
        step = prior["step"]
        del prior
        print(f"Resuming after epoch {current_epoch}, step {step}.", flush=True)

    def tensors(ids, probs, group):
        padded = tokenizer.pad(
            [{"input_ids": ids[i]} for i in group], padding=True,
            pad_to_multiple_of=8, return_tensors="pt"
        ).to("cuda")
        return padded, probs[group].to("cuda")

    def evaluate():
        model.eval()
        matrices = {name: [[0]*len(ROUTES) for _ in ROUTES] for name in ("all", "chinese_source", "english_source")}
        losses = Counter()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for index in range(0, len(dev_ids), BATCH):
                group = list(range(index, min(index+BATCH, len(dev_ids))))
                inputs, target = tensors(dev_ids, dev_probs, group)
                log_probs = F.log_softmax(model(**inputs).logits.float(), -1)
                predicted = log_probs.argmax(-1).tolist()
                each = F.kl_div(log_probs, target, reduction="none").sum(-1).tolist()
                for i, pred, kl in zip(group, predicted, each, strict=True):
                    truth, language = dev_groups[i]
                    for name in (language, "all"):
                        matrices[name][truth][pred] += 1
                        losses[name] += kl
        return {name: metrics(matrix, losses[name]) for name, matrix in matrices.items()}

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(current_epoch, EPOCHS):
        model.train()
        epoch_start = time.perf_counter()
        total_loss = 0.
        for group in batches(train_ids, epoch):
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.
            for i in range(0, len(group), BATCH):
                micro = group[i:i+BATCH]
                inputs, target = tensors(train_ids, train_probs, micro)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(**inputs).logits
                loss = F.kl_div(F.log_softmax(logits.float(), -1), target, reduction="batchmean")
                loss = loss * (len(micro)/len(group))
                loss.backward()
                loss_value += loss.detach().item()
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Training loss is nonfinite at optimizer step {step+1}.")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total_loss += loss_value * len(group)
            step += 1
            if step == 1 or step % 50 == 0:
                print(f"epoch={epoch+1}/{EPOCHS} optimizer_step={step} loss={loss_value:.5f}", flush=True)
        validation = evaluate()
        history.append({
            "epoch": epoch+1, "optimizer_steps": step, "train_mean_kl": total_loss / len(train_ids),
            "seconds": round(time.perf_counter()-epoch_start, 2), "validation": validation,
        })
        staged = resume_file.with_suffix(".pt.partial")
        torch.save({"signature":signature, "epoch":epoch+1, "step":step, "history":history,
                    "model":model.state_dict(), "optimizer":optimizer.state_dict(),
                    "torch_rng":torch.get_rng_state(), "cuda_rng":torch.cuda.get_rng_state_all()}, staged)
        staged.replace(resume_file)
        write_json(run/"epochs.json", history)
        print(f"finished epoch {epoch+1}, optimizer steps {step}, validation {json.dumps(validation['all'])}", flush=True)

    final = run / "checkpoint"
    pending = run / "checkpoint-save"
    pending.mkdir(exist_ok=True)
    model.save_pretrained(pending, safe_serialization=True)
    tokenizer.save_pretrained(pending)
    pending.replace(final)
    validation = history[-1]["validation"]
    summary = {**signature, "base_model":"dmis-lab/UltraBERT-380M",
        "teacher":freeze["teacher"], "teacher_revision":freeze["teacher_revision"],
        "teacher_package":freeze["teacher_package"], "objective":"KL(teacher || student), T=1",
        "num_parameters":sum(p.numel() for p in model.parameters()), "route_ids":CLASSES,
        "gpu":torch.cuda.get_device_name(), "torch":torch.__version__, "transformers":__version__,
        "training_rows":len(train_ids), "validation_rows":len(dev_ids), "optimizer_steps":step,
        "teacher_counts":{split:{route:counts[split,route] for route in ROUTES} for split in ("train", "validation")},
        "dev_tokenization":tl, "last_run_seconds":round(time.perf_counter()-started, 2),
        "gpu_peak_allocated_bytes":torch.cuda.max_memory_allocated(), "validation":validation,
        "history":history}
    write_json(run/"metrics.json",summary)
    print(json.dumps({"checkpoint":str(final), "metrics":str(run/"metrics.json")}),flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    train(args.base, args.data, args.out)

if __name__ == "__main__":
    main()
