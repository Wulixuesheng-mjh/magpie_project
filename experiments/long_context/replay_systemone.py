"""Compare two fixed-window selectors through the existing System One gateway."""
import argparse,json,sys,hashlib,math,random,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError,URLError
from urllib.request import Request,urlopen
from routing_metrics import metrics
parser=argparse.ArgumentParser(description="Replay the exact frozen requests through System One")
parser.add_argument("--run-dir",type=Path,required=True)
parser.add_argument("--arm",required=True)
parser.add_argument("--sha",required=True)
parser.add_argument("--strategy",choices=("head_tail","task_priority"),default="head_tail")
parser.add_argument("--gateway",default="http://127.0.0.1:18915")
parser.add_argument("--adapter",default="http://127.0.0.1:8100")
parser.add_argument("--model",default="magpie-mixed-window-pilot")
parser.add_argument("--question",type=Path,default=Path(__file__).resolve().parents[2]/"configs"/"route-question.json")
parser.add_argument("--output",type=Path)
args=parser.parse_args()
root=args.run_dir
arm,sha,strategy=args.arm,args.sha,args.strategy
QUESTION=json.loads(args.question.read_bytes())
freeze=json.loads((root/"freeze.json").read_bytes())
path=root/"holdout.jsonl"
assert hashlib.sha256(path.read_bytes()).hexdigest()==freeze["sha256"]
rows=list(map(json.loads,path.read_bytes().splitlines()))
hashes=root/"checkpoint-hashes.json"
expected=json.loads(hashes.read_bytes())[arm] if hashes.is_file() else freeze["weights_sha256"]
assert len(rows)==freeze["count"] and sha==expected
base=args.gateway.rstrip("/")
adapter=args.adapter.rstrip("/")
name=args.model
out=args.output or root/("eval-"+arm)
out.mkdir(exist_ok=False)
def get(url):
 with urlopen(url,timeout=5) as response:return json.load(response)
card=get(adapter+"/v1/models")["data"][0]
assert card["model_sha256"]==sha and card["limits"]["truncate_tokens"]==1024
assert card["limits"]["truncation_strategy"]==strategy
(out/"model.json").write_text(json.dumps(card))
def request(row):
 body=dict(model=name,state=row["text"],questions={"route":QUESTION},options={"deadline_ms":8000,"return_meta":True})
 msg=Request(base+"/v1/systemone",json.dumps(body,ensure_ascii=False).encode(),{"Content-Type":"application/json","Connection":"close"})
 start=time.perf_counter()
 result=dict(id=row["id"],ref=row["route"],cohort=row["cohort"],domain=row["domain"],raw_tokens=row["raw_tokens"],status="invalid")
 try:
  with urlopen(msg,timeout=10) as reply:data=json.load(reply)
  route=data["answers"]["route"]["choice"];meta=data["meta"];raw=meta["raw_input_tokens"]
  assert data["model"]==name and meta["model_sha256"]==sha and meta["truncation_strategy"]==strategy
  assert raw==row["raw_tokens"] and data["usage"]["input_tokens"]==min(1024,raw)
  assert meta["truncated"]==(raw>1024) and route in ("fast","standard","strong")
  result.update(status="ok",route=route,probabilities=data["answers"]["route"]["probabilities"],input_tokens=data["usage"]["input_tokens"],truncated=meta["truncated"])
 except HTTPError as error:
  result.update(status="timeout" if error.code in (408,504) else "http_error",http_status=error.code)
 except (TimeoutError,URLError) as error:
  result.update(status="timeout" if isinstance(getattr(error,"reason",error),TimeoutError) else "network_error")
 except Exception as error:
  result.update(status="invalid",error=type(error).__name__)
 result["latency_ms"]=(time.perf_counter()-start)*1000
 return result
def write(filename,values):
 with filename.open("w",encoding="utf-8",newline="\n") as file:
  for value in values:print(json.dumps(value,ensure_ascii=False),file=file)
def performance(rows,wall):
 valid=[r for r in rows if r["status"]=="ok"]
 good=sorted(r["latency_ms"] for r in valid)
 q=lambda fraction:good[math.ceil(fraction*len(good))-1] if good else None
 return dict(requests=len(rows),valid=len(valid),wall_seconds=wall,valid_rps=len(valid)/wall,p95_ms=q(.95),p99_ms=q(.99),timeout=sum(r["status"]=="timeout" for r in rows),statuses=dict(Counter(r["status"] for r in rows)))
warmup=[request(row) for row in sorted(rows,key=lambda r:r["raw_tokens"])[::max(1,len(rows)//12)][:12]]
write(out/"warmup.jsonl",warmup)
assert all(row["status"]=="ok" for row in warmup)
accuracy=[request(row) for row in rows]
write(out/"accuracy.jsonl",accuracy)
baseline={r["id"]:r.get("route") for r in accuracy}
summary={"arm":arm,"strategy":strategy,"accuracy":metrics(accuracy),"performance":{}}
print(arm,"accuracy",summary["accuracy"],flush=True)
for concurrency in (1,4,8,16,32):
 # Same warmup and workload order on each selector; each measured pass visits all IDs.
 warm=rows.copy();random.Random(20261223+concurrency).shuffle(warm)
 with ThreadPoolExecutor(max_workers=concurrency) as pool:
  warmup=list(pool.map(request,(warm*2)[:max(8,concurrency)]))
 write(out/f"warm-c{concurrency}.jsonl",warmup)
 trials=[]
 for trial in range(1,4):
  work=rows.copy();random.Random(20261223+trial).shuffle(work)
  start=time.perf_counter()
  with ThreadPoolExecutor(max_workers=concurrency) as pool:
   predictions=list(pool.map(request,work))
  wall=time.perf_counter()-start
  write(out/f"c{concurrency}-trial{trial}.jsonl",predictions)
  stats=performance(predictions,wall)
  stats["same_as_accuracy"]=sum(r["status"]=="ok" and r.get("route")==baseline[r["id"]] for r in predictions)
  trials.append(stats)
  print(arm,concurrency,trial,stats,flush=True)
 summary["performance"][str(concurrency)]=trials
 (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
(out/"health-after.json").write_text(json.dumps(get(adapter+"/health"),indent=2))
