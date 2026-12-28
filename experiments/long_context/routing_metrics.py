"""Three-tier routing metrics shared by live and offline comparisons."""
from collections import Counter, defaultdict

LABELS = ("fast", "standard", "strong")


def ratio(a,b):
    return {"n":a,"d":b,"rate":a/b if b else None}


def metrics(records):
    cells=Counter((r["ref"],r.get("route")) for r in records)
    support=Counter(r["ref"] for r in records)
    tru=support["strong"]
    fp=sum(cells[k,"strong"] for k in LABELS[:2])
    f1=[]
    for label in LABELS:
        predicted=sum(cells[k,label] for k in LABELS)
        if support[label]+predicted:
            f1.append(2*cells[label,label]/(support[label]+predicted))
    return {"extreme_routes": {
                "fast_to_strong": ratio(cells["fast","strong"],support["fast"]),
                "strong_to_fast": ratio(cells["strong","fast"],support["strong"]),
            },
            "accuracy":ratio(sum(cells[k,k] for k in LABELS),len(records)),
            "macro_f1":sum(f1)/len(f1) if f1 else None,"count":len(records),
            "strong_miss":ratio(tru-cells["strong","strong"],tru),
            "strong_to_fast":cells["strong","fast"],"strong_to_standard":cells["strong","standard"],
            "false_escalation":ratio(fp,len(records)-tru),"total_escalation":ratio(fp+cells["strong","strong"],len(records)),
            "truncated":sum(r.get("truncated",False) for r in records),
            "statuses":dict(Counter(r["status"] for r in records))}


def length_bin(r):
    tokens=r.get("raw_tokens")
    if tokens is None:
        return "unknown"
    if tokens<=256: return "<=256"
    if tokens<=512: return "257-512"
    if tokens<=1024: return "513-1024"
    return ">1024"


def breakdown(rows, key):
    bins=defaultdict(list)
    for row in rows:
        bins[key(row)].append(row)
    return {k:metrics(v) for k,v in sorted(bins.items())}
