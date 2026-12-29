"""Build two equal-budget continuations of A2 with aligned labels and retained lengths."""
import argparse
import collections
import hashlib
import json
import random
from pathlib import Path
from tokenizers import Tokenizer

parser=argparse.ArgumentParser(description=__doc__)
for name in ('run-dir','a2-train','prior-boundary-train','checkpoint'):
    parser.add_argument('--'+name,type=Path,required=True)
args=parser.parse_args()
root=args.run_dir
routes=('fast','standard','strong')
freeze=json.loads((root/'freeze.json').read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p): return list(map(json.loads,p.read_bytes().splitlines()))
def write(p,records):
    with p.open('x',encoding='utf8',newline='\n') as f:
        for r in records: print(json.dumps(r,ensure_ascii=False),file=f)
for filename,key in [('holdout.jsonl','sha256'),('paired-supplement.jsonl','paired_sha256'),('real-supplement.jsonl','real_sha256'),('backgrounds.jsonl','background_sha256'),('source-audit-input.jsonl','source_audit_sha256'),('pool-audit.json','pool_audit_sha256')]:
    assert sha(root/filename)==freeze[key],filename
assert not json.loads((root/'source-audit-input-audit.json').read_bytes())['excluded']
tok=Tokenizer.from_file(str(args.checkpoint/'tokenizer.json'))
common_path=args.a2_train
boundary_path=args.prior_boundary_train
assert sha(common_path)=='9fba987a9b4500056dca0411969e77a61a6bcf833816edf63f45328da21af47f'
common=rows(common_path)
assert len(common)==1792
supplement=rows(root/'paired-supplement.jsonl')+rows(root/'real-supplement.jsonl')
assert len(supplement)==156
def length(row):return len(tok.encode(row['text']).ids)
def identity(r):return hashlib.sha256(r['text'].encode()).hexdigest()
old_candidates={}
for r in common+rows(boundary_path):
    if not isinstance(r.get('probabilities'),dict) or set(r['probabilities'])!=set(routes):continue
    old_candidates.setdefault(identity(r),r)
long_by_label={k:[] for k in routes}
for entry in old_candidates.values():
    n=length(entry)
    if n>=1024:long_by_label[entry['route']].append((n,entry))
for label,candidates in long_by_label.items():
    assert candidates,label
    print(label,'old long distinct',len(candidates),flush=True)
rng=random.Random(freeze['training_seed'])
extra=supplement*3
rng.shuffle(extra)
used=collections.Counter()
match=[]
for r in extra:
    length_new=length(r)
    assert length_new==r['raw_tokens'] and length_new>1024,(r['id'],length_new)
    n,old=min(long_by_label[r['route']],key=lambda x:(used[identity(x[1])],abs(x[0]-length_new),identity(x[1])))
    used[identity(old)]+=1
    match.append((r,old,n,length_new))
same=rng.sample(common,44)
positions=set(rng.sample(range(2304),512))
slots=list(zip(extra,[x[1] for x in match]))+[(r,r) for r in same]
rng.shuffle(slots)
common_iter=iter(common); pair_iter=iter(slots)
replay=[]; targeted=[]; plan=[]
for i in range(2304):
    if i in positions:
        b,a=next(pair_iter)
        plan.append(dict(position=i,reference=b['route'],targeted_id=b['id'],replay_id=a['id'],targeted_source=b.get('training_group'),targeted_digest=identity(b),replay_digest=identity(a)))
    else:
        b=a=next(common_iter)
    assert a['route']==b['route']
    replay.append(a);targeted.append(b)
assert len(replay)==len(targeted)==2304
counts={}
for arm,data in [('Replay',replay),('Supplement',targeted)]:
    d=root/arm
    d.mkdir()
    path=d/'train.jsonl'
    write(path,data)
    counts[arm]=collections.Counter(r['route'] for r in data)
    info=dict(sha256=sha(path),rows=len(data),steps=len(data)//32,counts=dict(counts[arm]),truncated=sum(length(r)>1024 for r in data))
    (d/'freeze.json').write_text(json.dumps({'cohorts':{'train':info}},indent=2)+'\n')
    print(arm,info,flush=True)
assert counts['Replay']==counts['Supplement']
write(root/'matched-slots.jsonl',plan)
summary=dict(seed=freeze['training_seed'],rows=2304,steps=72,common_original=1792,common_extra=44,new_distinct=156,new_exposures=468,old_match_count=len(used),old_long_candidates={k:len(v) for k,v in long_by_label.items()},old_base_sha256=sha(common_path),old_boundary_sha256=sha(boundary_path),means={'new_raw':sum(x[3] for x in match)/len(match),'matched_old_raw':sum(x[2] for x in match)/len(match)},matched_retained_length=1024)
(root/'training-plan.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary,flush=True)
