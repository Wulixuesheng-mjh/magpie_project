"""Verify frozen A2 deliverable experiment archive and recompute all metrics."""
import collections
import hashlib
import json
import math
import sys
import tarfile
from pathlib import Path
from statistics import median
from tokenizers import Tokenizer

root=Path(sys.argv[1])
archive=root/'evidence.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==sys.argv[2]
tok=Tokenizer.from_file(sys.argv[3])
labels=('fast','standard','strong')
arms=('A2','Replay','Supplement')
concurrencies=(1,4,8,16,32)
def digest(raw):return hashlib.sha256(raw).hexdigest()
def q(values,fraction):return sorted(values)[math.ceil(len(values)*fraction)-1] if values else None
def score(records):
    c=collections.Counter((r['ref'],r.get('route','invalid')) for r in records)
    n=collections.Counter(r['ref'] for r in records)
    f1=[2*c[k,k]/(n[k]+sum(c[x,k] for x in labels)) for k in labels if n[k]+sum(c[x,k] for x in labels)]
    return dict(total=len(records),correct=sum(c[k,k] for k in labels),macro_f1=sum(f1)/len(f1),supports=dict(n),
        correct_by_class={k:c[k,k] for k in labels},confusion={k:{j:c[k,j] for j in (*labels,'invalid')} for k in labels},
        strong_miss=n['strong']-c['strong','strong'],fast_to_strong=c['fast','strong'],strong_to_fast=c['strong','fast'],
        false_escalation=c['fast','strong']+c['standard','strong'],total_strong=sum(c[k,'strong'] for k in labels),
        statuses=dict(collections.Counter(r['status'] for r in records)))
def paired(before,after,refs):
    changes=[]
    for ident in refs:
        a,b=before[ident],after[ident]
        if a.get('route')!=b.get('route'):
            changes.append(dict(id=ident,domain=refs[ident]['domain'],ref=refs[ident]['route'],old=a.get('route'),new=b.get('route'),raw_tokens=refs[ident]['raw_tokens']))
    rescued=[r for r in changes if r['old']!=r['ref']==r['new']]
    regressed=[r for r in changes if r['old']==r['ref']!=r['new']]
    return dict(rescued=len(rescued),regressed=len(regressed),strong_rescued=sum(x['ref']=='strong' for x in rescued),strong_regressed=sum(x['ref']=='strong' for x in regressed),changes=changes)
def breakdown(records,refs,key):
    groups=collections.defaultdict(list)
    for r in records:groups[key(refs[r['id']])].append(r)
    return {k:score(v) for k,v in sorted(groups.items())}
with tarfile.open(archive) as t:
    def raw(name):return t.extractfile(name).read()
    def obj(name):return json.loads(raw(name))
    def rows(name):return list(map(json.loads,raw(name).splitlines()))
    assert raw('run.status').strip()==b'0'
    freeze=obj('freeze.json')
    for n,k in [('holdout.jsonl','sha256'),('paired-supplement.jsonl','paired_sha256'),('real-supplement.jsonl','real_sha256'),('backgrounds.jsonl','background_sha256'),('source-audit-input.jsonl','source_audit_sha256'),('pool-audit.json','pool_audit_sha256')]:
        assert digest(raw(n))==freeze[k],n
    assert not obj('source-audit-input-audit.json')['excluded']
    refs={r['id']:r for r in rows('holdout.jsonl')}
    assert len(refs)==60 and collections.Counter(r['route'] for r in refs.values())=={'fast':20,'standard':20,'strong':20}
    for row in refs.values():
        assert len(tok.encode(row['text']).ids)==row['raw_tokens']>1024
    backgrounds={r['group']:r for r in rows('backgrounds.jsonl')}
    pairs=rows('paired-supplement.jsonl')
    real=rows('real-supplement.jsonl')
    group_routes=collections.defaultdict(set)
    for r in pairs:
        b=backgrounds[r['group']]
        assert b['body'] in r['text'] and b['body_sha256']==r['body_sha256']==digest(b['body'].encode())
        assert r['text'][r['task_start']:r['task_end']]==r['task']
        e=tok.encode(r['text'])
        assert len(e.ids)==r['raw_tokens']>1024
        relevant={i for i,(a,b) in enumerate(e.offsets) if b>r['task_start'] and a<r['task_end'] and b>a}
        assert relevant and relevant<=(set(range(614))|set(range(len(e.ids)-410,len(e.ids))))
        group_routes[r['group']].add(r['route'])
    assert len(pairs)==144 and len(real)==12 and len(backgrounds)==48 and all(v==set(labels) for v in group_routes.values())
    assert len({r['conversation_id'] for r in refs.values()}|{r['conversation_id'] for r in real}|{r['conversation_id'] for r in backgrounds.values()})==120
    train={a:rows(f'{a}/train.jsonl') for a in arms[1:]}
    manifests={a:obj(f'{a}/freeze.json')['cohorts']['train'] for a in arms[1:]}
    assert all(len(train[a])==2304 and digest(raw(f'{a}/train.jsonl'))==manifests[a]['sha256'] for a in train)
    assert all(x['route']==y['route'] for x,y in zip(train['Replay'],train['Supplement'],strict=True))
    assert manifests['Replay']['truncated']==manifests['Supplement']['truncated']==595
    positions=rows('matched-slots.jsonl')
    assert len(positions)==512 and len({r['position'] for r in positions})==512
    new_ids={r['id'] for r in pairs+real}
    exposures=collections.Counter(r['id'] for r in train['Supplement'] if r['id'] in new_ids)
    assert set(exposures)==new_ids and set(exposures.values())=={3}
    assert not any(r['id'] in new_ids for r in train['Replay'])
    ids=set(refs)
    assert not any(r['id'] in ids for a in train for r in train[a])
    hashes=obj('checkpoint-hashes.json')
    assert hashes['A2']==freeze['weights_sha256']
    training={a:obj(f'runs/{a}/metrics.json') for a in train}
    for a,m in training.items():
        assert m['model_sha256']==hashes[a] and m['initial_checkpoint_sha256']==hashes['A2'] and m['data_sha256']==manifests[a]['sha256'] and m['updates']==72 and m['seed']==freeze['training_seed'] and m['max_tokens']==1024
    results={'freeze':freeze,'training_plan':obj('training-plan.json'),'training_manifests':manifests,'training_metrics':training,'checkpoint_hashes':hashes,'source_audit':{k:len(v) for k,v in [('corpora',obj('source-audit-input-audit.json')['corpora']),('excluded',obj('source-audit-input-audit.json')['excluded'])]},'arms':{}}
    predictions={}
    def validate(records):
        assert len(records)==60 and {r['id'] for r in records}==ids
        for r in records:
            reference=refs[r['id']]
            assert r['ref']==reference['route'] and r['raw_tokens']==reference['raw_tokens'] and r['latency_ms']>=0
            if r['status']=='ok':
                assert r['route'] in labels and r['truncated'] and r['input_tokens']==1024
    for a in arms:
        folder=f'eval-{a}'
        model=obj(f'{folder}/model.json')
        assert model['model_sha256']==hashes[a] and model['limits']['truncate_tokens']==1024 and model['limits']['truncation_strategy']=='head_tail'
        base=rows(f'{folder}/accuracy.jsonl');validate(base)
        predictions[a]={r['id']:r for r in base}
        stats=score(base)
        saved=obj(f'{folder}/summary.json')
        assert saved['accuracy']['accuracy']['n']==stats['correct'] and saved['accuracy']['strong_miss']['n']==stats['strong_miss']
        report=dict(accuracy=stats,language=breakdown(base,refs,lambda r:r['language']),domain=breakdown(base,refs,lambda r:r['domain']),length=breakdown(base,refs,lambda r:'1025-2048' if r['raw_tokens']<=2048 else '2049-4096' if r['raw_tokens']<=4096 else '>4096'),performance={})
        for c in concurrencies:
            rounds=[]
            for j in (1,2,3):
                rec=rows(f'{folder}/c{c}-trial{j}.jsonl');validate(rec)
                logs=saved['performance'][str(c)][j-1]
                valid=[r for r in rec if r['status']=='ok']
                assert len(valid)==logs['valid'] and logs['requests']==60
                rate=len(valid)/logs['wall_seconds']
                p95=q([r['latency_ms'] for r in valid],.95);p99=q([r['latency_ms'] for r in valid],.99)
                assert abs(rate-logs['valid_rps'])<1e-6 and abs(p95-logs['p95_ms'])<1e-6 and abs(p99-logs['p99_ms'])<1e-6
                same=sum(r['status']=='ok' and r.get('route')==predictions[a][r['id']].get('route') for r in rec)
                assert same==logs['same_as_accuracy']
                rounds.append(dict(rps=rate,p95_ms=p95,p99_ms=p99,valid=len(valid),timeouts=sum(r['status']=='timeout' for r in rec),same=same))
            report['performance'][str(c)]=dict(rps=median(x['rps'] for x in rounds),p95_ms=median(x['p95_ms'] for x in rounds),p99_ms=median(x['p99_ms'] for x in rounds),valid=sum(x['valid'] for x in rounds),timeouts=sum(x['timeouts'] for x in rounds),same=sum(x['same'] for x in rounds),requests=180,rounds=rounds)
        results['arms'][a]=report
    results['paired']={a+'-to-'+b:paired(predictions[a],predictions[b],refs) for a,b in [('A2','Replay'),('A2','Supplement'),('Replay','Supplement')]}
(root/'summary.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for arm,d in results['arms'].items():
    print(arm,d['accuracy'])
    for c,v in d['performance'].items():print(c,round(v['rps'],2),round(v['p95_ms'],1),round(v['p99_ms'],1),v['valid'],v['timeouts'],v['same'])
for k,v in results['paired'].items():print(k,{x:y for x,y in v.items() if x!='changes'})
print('VERIFIED',len(refs),'real requests,156 distinct supplement records,45 concurrent trials')
