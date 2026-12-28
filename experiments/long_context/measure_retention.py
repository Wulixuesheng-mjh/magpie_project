import argparse,json,sys,time,hashlib
from pathlib import Path
from tokenizers import Tokenizer
from intent_study.dynamic_truncation import HEAD_TAIL,TASK_PRIORITY,select
parser=argparse.ArgumentParser(description='Measure original-token evidence retention')
for name in ('tokenizer','input','output'):
 parser.add_argument('--'+name,type=Path,required=True)
args=parser.parse_args()
tok=Tokenizer.from_file(str(args.tokenizer))
rows=list(map(json.loads,args.input.read_bytes().splitlines()))
out=[]
for r in rows:
 enc=tok.encode(r["text"])
 assert len(enc.ids)==r["raw_tokens"] and len(enc.ids)>1024, r["id"]
 record=dict(id=r["id"],cohort=r["cohort"],route=r["route"],domain=r["domain"],raw_tokens=r["raw_tokens"],spans=r["evidence_spans"],strategies={})
 for policy in (HEAD_TAIL,TASK_PRIORITY):
  started=time.perf_counter()
  chosen=select(r["text"],enc.ids,enc.offsets,policy)
  elapsed=(time.perf_counter()-started)*1000
  positions=set(chosen.positions)
  assert len(chosen.ids)==1024 and chosen.ids==[enc.ids[i] for i in chosen.positions]
  assert chosen.positions==tuple(sorted(positions)) and chosen.positions[0]==0 and chosen.positions[-1]==len(enc.ids)-1
  scores=[]
  for span in record["spans"]:
   indices={i for i,(a,b) in enumerate(enc.offsets) if b>a and b>span["start"] and a<span["end"]}
   assert indices,(r["id"],span)
   retained=len(indices&positions)
   scores.append(dict(kind=span["kind"],n=len(indices),retained=retained,full=retained==len(indices)))
  bins=[0]*10
  for i in chosen.positions[1:-1]:
   bins[min(9,(i-1)*10//(len(enc.ids)-2))]+=1
  record["strategies"][policy]=dict(spans=scores,retained_positions=chosen.positions,bins=bins,selector_ms=elapsed)
 out.append(record)
with args.output.open("x",encoding="utf-8",newline="\n") as f:
 for r in out:print(json.dumps(r,ensure_ascii=False),file=f)
print("verified exact 1024 IDs for both policies on",len(out),"requests")
