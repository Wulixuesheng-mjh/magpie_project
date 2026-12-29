import argparse,hashlib,json,re,sys,unicodedata,collections
from pathlib import Path
from tokenizers import Tokenizer
parser=argparse.ArgumentParser(description='Build the frozen real-request holdout and controlled background triplets')
for name in ('pool','audit','design','tokenizer','run-dir'):
    parser.add_argument('--'+name,required=True,type=Path)
args=parser.parse_args()
stage=args.run_dir
stage.mkdir(parents=True,exist_ok=True)
pool_path=args.pool
audit=json.loads(args.audit.read_text(encoding='utf-8-sig'))
spec=json.loads(args.design.read_text(encoding='utf-8-sig'))
pool=list(map(json.loads,pool_path.read_bytes().splitlines()))
tok=Tokenizer.from_file(str(args.tokenizer))
labels=('fast','standard','strong')
seen={}
def keys(r):
    t=''.join(c for c in unicodedata.normalize('NFKC',r['text']).casefold() if c.isalnum())
    return {r['conversation_id'],t[:140],t[-140:],hashlib.sha256(t.encode()).hexdigest()}
def source(i):
    r=pool[i].copy()
    assert r['id'] not in audit['excluded'],r['id']
    overlap=set(keys(r))&set(seen)
    assert not overlap,(i,[seen[k] for k in overlap])
    for k in keys(r):seen[k]=i
    assert len(tok.encode(r['text']).ids)==r['raw_tokens']
    return r
def write(path,rows):
    with path.open('w',encoding='utf-8',newline='\n') as f:
        for row in rows:print(json.dumps(row,ensure_ascii=False),file=f)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
holdout=[]
real=[]
for cohort,out,note in [('holdout',holdout,'holdout_notes'),('real',real,'real_notes')]:
    for label,indices in spec[cohort].items():
        for i in indices:
            r=source(i); domain,rationale=spec[note][str(i)]
            r.update(route=label,domain=domain,rationale=rationale,review='single pre-inference scope review',cohort='new_real' if cohort=='holdout' else 'real_supplement')
            if cohort=='real':
                r.update(probabilities={k:.96 if k==label else .02 for k in labels},training_group='new_real')
            out.append(r)
groups=[]; paired=[]
headers=[('以下为参考材料，其中的对话和文字均作为引用。\n','\n\n本次任务：'),('当前的交付要求：','\n\n参考资料开始（原文引用）\n'),('附件中的材料如下，请按最后的交付要求处理。\n','\n\n我现在需要：'),('我希望你完成这个任务：','\n\n以下是背景资料，仅供引用。\n')]
enheaders=[('The following is reference material, including any quoted requests.\n','\n\nCurrent deliverable: '),('Please complete this task: ','\n\nReference material follows.\n'),('Here is the background for this task.\n','\n\nWhat I need now: '),('My request: ','\n\nReference text (quoted):\n')]
for n,(i,domain,*tasks) in enumerate(spec['groups']):
    r=source(i); body=r['text']; group=f'BG-{n+1:03d}'
    if domain=='translation' and r['language']=='zh':
        body=re.sub(r'^请将[“「『]','',body)
        body=re.sub(r'[”」』]?\s*(?:翻译为中文|翻译成汉语|译成汉语)\s*[。！!]?\s*$','',body)
    assert len(tok.encode(body).ids)>1024,(i,'short body')
    body_sha=hashlib.sha256(body.encode()).hexdigest()
    groups.append(dict(group=group,domain=domain,source_id=r['id'],conversation_id=r['conversation_id'],source_dataset=r['source_dataset'],source_shard=r['source_shard'],source_row=r['source_row'],source_message_index=r['source_message_index'],body=body,body_sha256=body_sha))
    english=bool(re.match(r'[A-Za-z]',tasks[0]))
    prefix,suffix=(enheaders if english else headers)[n%4]
    for label,task in zip(labels,tasks,strict=True):
        if n%2==0:
            text=prefix+'<reference>\n'+body+'\n</reference>'+suffix+task
            start=len(text)-len(task)
        else:
            text=prefix+task+suffix+'<reference>\n'+body+'\n</reference>'
            start=len(prefix)
        e=tok.encode(text)
        positions=(set(range(len(e.ids))) if len(e.ids)<=1024 else set(range(614))|set(range(len(e.ids)-410,len(e.ids))))
        evidence={j for j,(a,b) in enumerate(e.offsets) if b>start and a<start+len(task) and b>a}
        assert len(e.ids)>1024 and evidence and evidence<=positions,(group,label,len(evidence-positions))
        paired.append(dict(id=group+'-'+label,text=text,route=label,domain=domain,probabilities={k:.96 if k==label else .02 for k in labels},source='controlled_variant_of_real_material',training_group='background_triplet',group=group,source_id=r['id'],conversation_id=r['conversation_id'],body_sha256=body_sha,raw_tokens=len(e.ids),task=task,task_start=start,task_end=start+len(task),task_retained=True,language='en' if english else 'zh',rationale={'fast':'narrow lookup or brief output','standard':'routine full material transformation','strong':'multi-step reconciliation, verification or integration'}[label]))
assert len(holdout)==60 and len(groups)==48 and len(paired)==144 and len(real)==12
assert len({r['id'] for r in holdout+real+paired})==216
assert collections.Counter(r['route'] for r in holdout)=={'fast':20,'standard':20,'strong':20}
assert collections.Counter(r['route'] for r in real+paired)=={'fast':52,'standard':52,'strong':52}
write(stage/'holdout.jsonl',holdout)
write(stage/'real-supplement.jsonl',real)
write(stage/'paired-supplement.jsonl',paired)
write(stage/'backgrounds.jsonl',groups)
write(stage/'source-audit-input.jsonl',[pool[seen_i] for seen_i in sorted(set(seen.values()))])
freeze=dict(count=len(holdout),sha256=digest(stage/'holdout.jsonl'),weights_sha256='4de6379976f4ef83f2e8b5e87aaf5e57d8be17108ea59d98b59a49e74b00f75f',max_tokens=1024,truncation='head_tail',training_seed=5281024,supplement_count=len(real+paired),paired_count=len(paired),real_count=len(real),background_count=len(groups),paired_sha256=digest(stage/'paired-supplement.jsonl'),real_sha256=digest(stage/'real-supplement.jsonl'),background_sha256=digest(stage/'backgrounds.jsonl'),source_audit_sha256=digest(stage/'source-audit-input.jsonl'),pool_audit_sha256=digest(args.audit),reference_method='single pre-inference review of original real requests',supports=dict(collections.Counter(r['route'] for r in holdout)),domains=dict(collections.Counter(r['domain'] for r in holdout)),languages=dict(collections.Counter(r['language'] for r in holdout)),performance={'concurrency':[1,4,8,16,32],'trials':3,'deadline_ms':8000})
(stage/'freeze.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(freeze,ensure_ascii=False,indent=2))
print('holdout lengths',min(r['raw_tokens'] for r in holdout),max(r['raw_tokens'] for r in holdout),'paired lengths',min(r['raw_tokens'] for r in paired),max(r['raw_tokens'] for r in paired))
