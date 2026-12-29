"""Independently verify A/B replay evidence, retention and performance."""
import json
import hashlib
import math
import sys
import tarfile
from collections import Counter
from pathlib import Path
from statistics import mean, median

from tokenizers import Tokenizer

root=Path(sys.argv[1])
expected_hashes={"v1":sys.argv[2],"v2":sys.argv[3]}
tokenizer=Tokenizer.from_file(sys.argv[4])
labels=("fast","standard","strong")
policies=("head_tail","task_priority")
concurrencies=(1,4,8,16,32)

def quantile(values,q):
    values=sorted(values)
    return values[math.ceil(len(values)*q)-1] if values else None

def classify(rows):
    counts=Counter((r["ref"],r.get("route","invalid")) for r in rows)
    supports=Counter(r["ref"] for r in rows)
    return dict(total=len(rows),correct=sum(r.get("route")==r["ref"] for r in rows),
                correct_by_class={k:counts[k,k] for k in labels},supports=dict(supports),
                confusion={a:{b:counts[a,b] for b in labels+("invalid",)} for a in labels},
                strong_miss=supports["strong"]-counts["strong","strong"],
                fast_to_strong=counts["fast","strong"],strong_to_fast=counts["strong","fast"],
                false_escalation=counts["fast","strong"]+counts["standard","strong"],
                statuses=dict(Counter(r["status"] for r in rows)))

def coverage(retention,policy):
    results={}
    for kind in ("task","constraint","material","all"):
        spans=[span for row in retention for span in row["strategies"][policy]["spans"] if kind=="all" or span["kind"]==kind]
        results[kind]=dict(full=sum(x["full"] for x in spans),spans=len(spans),tokens_retained=sum(x["retained"] for x in spans),tokens=sum(x["n"] for x in spans))
    full_tasks=[row for row in retention if row["domain"] in ("translation","summary")]
    results["representative_bins"]={"requests":len(full_tasks),"mean_bins_with_16_tokens":mean(sum(n>=16 for n in row["strategies"][policy]["bins"]) for row in full_tasks)}
    return results

results={"versions":{}}
reference_hash=None
reference_encodings={}
for version in ("v1","v2"):
    archive=root/f"evidence-{version}.tar.gz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected_hashes[version]
    with tarfile.open(archive) as bundle:
        def raw(name):return bundle.extractfile(name).read()
        def obj(name):return json.loads(raw(name))
        def rows(name):return list(map(json.loads,raw(name).splitlines()))
        freeze=obj("freeze.json")
        assert raw("run.status").strip()==b"0"
        digest=hashlib.sha256(raw("holdout.jsonl")).hexdigest()
        assert digest==freeze["sha256"] and (reference_hash is None or digest==reference_hash)
        reference_hash=digest
        assert hashlib.sha256(raw("retention.jsonl")).hexdigest()==freeze["retention_sha256"]
        assert hashlib.sha256(raw("intent_study/dynamic_truncation.py")).hexdigest()==freeze["implementation_sha256"]
        refs={r["id"]:r for r in rows("holdout.jsonl")}
        assert len(refs)==freeze["count"]==69
        assert Counter(r["cohort"] for r in refs.values())=={"historical":47,"fresh":22}
        assert set(obj("fresh-reviewed-audit.json")["excluded"])==set(freeze["excluded"])
        retention=rows("retention.jsonl")
        assert len(retention)==69 and {r["id"] for r in retention}==set(refs)
        if not reference_encodings:
            reference_encodings={key:tokenizer.encode(row["text"]) for key,row in refs.items()}
        for row in retention:
            source=refs[row["id"]]
            encoding=reference_encodings[row["id"]]
            assert len(encoding.ids)==source["raw_tokens"]
            assert row["spans"]==source["evidence_spans"]
            for policy in policies:
                saved=row["strategies"][policy]
                positions=saved["retained_positions"]
                assert positions==sorted(set(positions)) and len(positions)==1024
                assert positions[0]==0 and positions[-1]==len(encoding.ids)-1
                chosen=set(positions)
                for span,score in zip(row["spans"],saved["spans"]):
                    assert source["text"][span["start"]:span["end"]]==span["text"]
                    indices={i for i,(left,right) in enumerate(encoding.offsets) if right>left and right>span["start"] and left<span["end"]}
                    count=len(chosen&indices)
                    assert (score["n"],score["retained"],score["full"])==(len(indices),count,count==len(indices))
        if version=="v2":
            assert b"Verified identical original IDs/offsets and runtime-selected IDs for 69 requests" in raw("runtime-smoke.log")
        v={"freeze":freeze,"policies":{}}
        predictions={}
        for policy in policies:
            card=obj(policy+"/model.json")
            assert card["model_sha256"]==freeze["weights_sha256"]
            assert card["limits"]["truncate_tokens"]==1024 and card["limits"]["truncation_strategy"]==policy
            accuracy=rows(policy+"/accuracy.jsonl")
            assert len(accuracy)==69 and {r["id"] for r in accuracy}==set(refs)
            def check_request(r):
                ref=refs[r["id"]]
                assert r["ref"]==ref["route"] and r["raw_tokens"]==ref["raw_tokens"]
                if r["status"]=="ok":
                    assert r["input_tokens"]==1024 and r["truncated"] is True
                    assert set(r["probabilities"])==set(labels)
            for r in accuracy:check_request(r)
            predictions[policy]={r["id"]:r for r in accuracy}
            base=predictions[policy]
            published=obj(policy+"/summary.json")
            correct=classify(accuracy)
            assert correct["correct"]==published["accuracy"]["accuracy"]["n"]
            item=dict(accuracy=correct,cohorts={k:classify([r for r in accuracy if r["cohort"]==k]) for k in ("historical","fresh")},
                      evidence=coverage(retention,policy),performance={})
            for c in concurrencies:
                trials=[]
                all_rows=[]
                for i,declared in enumerate(published["performance"][str(c)],1):
                    rr=rows(f"{policy}/c{c}-trial{i}.jsonl")
                    assert len(rr)==69 and {r["id"] for r in rr}==set(refs)
                    for r in rr:check_request(r)
                    valid=[r for r in rr if r["status"]=="ok"]
                    values=[r["latency_ms"] for r in valid]
                    assert declared["valid"]==len(valid)
                    assert declared["p95_ms"]==quantile(values,.95)
                    assert declared["p99_ms"]==quantile(values,.99)
                    assert abs(declared["valid_rps"]-len(valid)/declared["wall_seconds"])<1e-8
                    assert declared["timeout"]==sum(r["status"]=="timeout" for r in rr)
                    assert declared["same_as_accuracy"]==sum(r.get("route")==base[r["id"]].get("route") and r["status"]=="ok" for r in rr)
                    trials.append(declared);all_rows.extend(rr)
                assert len(trials)==3
                item["performance"][str(c)]=dict(trials=trials,median_rps=median(t["valid_rps"] for t in trials),median_p95_ms=median(t["p95_ms"] for t in trials),median_p99_ms=median(t["p99_ms"] for t in trials),timeouts=sum(t["timeout"] for t in trials),requests=len(all_rows),valid=sum(r["status"]=="ok" for r in all_rows),statuses=dict(Counter(r["status"] for r in all_rows)),flips=sum(t["valid"]-t["same_as_accuracy"] for t in trials))
            v["policies"][policy]=item
        a,b=predictions["head_tail"],predictions["task_priority"]
        gains,losses,changes=[],[],[]
        for ident,ref in refs.items():
            old,new=a[ident].get("route"),b[ident].get("route")
            if old==new:continue
            change=dict(id=ident,cohort=ref["cohort"],domain=ref["domain"],ref=ref["route"],head_tail=old,task_priority=new)
            changes.append(change)
            if old!=ref["route"] and new==ref["route"]:gains.append(change)
            if old==ref["route"] and new!=ref["route"]:losses.append(change)
        v["paired"]={"gains":gains,"losses":losses,"changes":changes}
        v["acceptance"]={}
        for c in concurrencies:
            old=v["policies"]["head_tail"]["performance"][str(c)]
            new=v["policies"]["task_priority"]["performance"][str(c)]
            rps=new["median_rps"]/old["median_rps"]
            p95=new["median_p95_ms"]/old["median_p95_ms"]
            v["acceptance"][str(c)]=dict(rps_ratio=rps,p95_ratio=p95,passes=rps>=.95 and p95<=1.05)
        results["versions"][version]=v
        print(version,"accuracy",[(k,x["accuracy"]["correct"],x["accuracy"]["correct_by_class"],x["cohorts"]["fresh"]["correct"]) for k,x in v["policies"].items()])
        for k,item in v["policies"].items():
            print(k,"retention",item["evidence"])
            for c,stats in item["performance"].items():
                print(c,round(stats["median_rps"],2),round(stats["median_p95_ms"],1),round(stats["median_p99_ms"],1),stats["timeouts"],stats["flips"])
        print("paired",len(gains),len(losses),changes)
        print("acceptance",v["acceptance"])
(root/"summary.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("VERIFIED both iterations, all accuracy and 30 per-iteration load trials")
