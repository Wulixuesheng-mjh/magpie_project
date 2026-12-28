"""Audit source isolation by conversation ID and normalized text fingerprints."""
import argparse
import hashlib
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

def keys(text):
    normalized="".join(c for c in unicodedata.normalize("NFKC",text).casefold() if c.isalnum())
    if not normalized:return ()
    return ("hash:"+hashlib.sha256(normalized.encode()).hexdigest(), "edge:"+normalized[:140],"edge:"+normalized[-140:])

def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():yield json.loads(line)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates",type=Path,required=True)
    p.add_argument("--corpus",action="append",required=True,metavar="NAME=PATH")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--require-disjoint",action="store_true")
    a=p.parse_args()
    index=defaultdict(set);conv=defaultdict(set);excluded=defaultdict(list)
    for row in records(a.candidates):
        for key in keys(row["text"]):index[key].add(row["id"])
        cid=str(row.get("conversation_id") or "").split(":")[-1]
        if cid:conv[cid].add(row["id"])
    report={}
    for spec in a.corpus:
        name,path=spec.split("=",1)
        if not name or name in report:raise ValueError("Corpus names must be unique")
        count=0;matches=set()
        for row in records(Path(path)):
            text=row.get("text")
            if not isinstance(text,str):continue
            count+=1
            for key in keys(text):matches.update(index.get(key,()))
            cid=str(row.get("conversation_id") or "").split(":")[-1]
            if cid:matches.update(conv.get(cid,()))
        for ident in matches:excluded[ident].append(name)
        report[name]={"scanned":count,"matches":sorted(matches)}
    with a.out.open("x",encoding="utf8") as out:
        json.dump({"corpora":report,"excluded":dict(excluded)},out,ensure_ascii=False,indent=2)
    print("audited",len(report),"records",sum(r["scanned"] for r in report.values()),"excluded",len(excluded))
    if a.require_disjoint and excluded:raise SystemExit("Candidate overlap detected")

if __name__=="__main__":main()
