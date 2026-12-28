"""Read offline test fixtures. Do not execute any archived Python code."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import tarfile

from models import ROOT, GROUPS, validate

EVAL = ROOT / "归档" / "eval"
EVAL = Path(os.environ.get("MAGPIE_ARCHIVE_DIR", EVAL))
FILES = {"route": "batch_route_36.json", "intent": "batch_intent_18.json"}
SUPPLEMENT = ROOT / "outputs" / "ultrabert-strong-balance-20261214" / "strong-ordinal-evidence.tar.gz"
SUPPLEMENT = Path(os.environ.get("MAGPIE_SUPPLEMENT_ARCHIVE", SUPPLEMENT))


def load_tests(task):
    path = EVAL / FILES[task]
    if not path.is_file():
        from models import HERE
        return json.loads((HERE / "demo-samples.json").read_text(encoding="utf8"))[task]
    rows = json.loads(path.read_bytes())
    return [dict(id=f"{task}-{row['idx']:02}", number=row["idx"], text=row["text"],
                 bucket=row.get("bucket", row["expected"]), expected=row["expected"],
                 res={k: validate(row["res"][k], task) if row["res"][k]["ok"] else {"ok": False}
                      for k in GROUPS[task]}) for row in rows]


@lru_cache(maxsize=1)
def extra_samples():
    if not SUPPLEMENT.is_file():
        return []
    rows = []
    with tarfile.open(SUPPLEMENT, "r:gz") as tar:
        manifest = json.load(tar.extractfile("data/freeze.json"))
        for cohort, path in [("public", "data/public_reviewed.jsonl"), ("dual_review", "dual-reviewed.jsonl")]:
            raw = tar.extractfile(path).read()
            if hashlib.sha256(raw).hexdigest() != manifest["heldout_sha256"][cohort]:
                raise ValueError("Test set digest mismatch")
            for line in raw.splitlines():
                row = json.loads(line)
                rows.append(dict(id=row["id"], bucket=cohort, expected=row["route"], text=row["text"]))
    return rows
