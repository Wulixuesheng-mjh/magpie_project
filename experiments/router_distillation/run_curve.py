"""Freeze, label and stage the nested Chinese developer-routing learning curve."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import run_router_pilot as pilot

BASE = Path(os.environ.get("MAGPIE_CURVE_DIR", "outputs/router-learning-curve-v1")).resolve()
SIZES = (5000, 20000, 100000)
STACK_REV = "62f4c760bc06deff1a9a418e8dd8d539ac76da31"
MMBERT_REV = "c1f0235877cb42fce3ee84258a5206183955b671"
TEACHER_REV = "440be8e8509f157f2cb61950ea412bb3436a4ea6"
TEACHER_SHA = "a27bdba4013afc615978ac0a53fa35ee8256722e29e275df1a547c8178827316"
TEACHER_PACKAGE = "vllm-sr/d3-ultra-FP8"
DEVELOPER = re.compile(
    r"代码|编程|函数|调试|报错|脚本|单元测试|接口|数据库|前端|后端|重构|算法|编译|指针|线程|进程|"
    r"\b(?:python|java|javascript|typescript|rust|golang|sql|html|css|docker|pytest|git|programming)\b",
    re.I,
)
SECRET = re.compile(
    r"-----BEGIN .*PRIVATE KEY-----|(?:password|api_key|access_token|client_secret)\s*[:=]\s*['\"][^'\"]{8,}|"
    r"Bearer\s+[A-Za-z0-9_.-]{16,}|gh[pousr]_[A-Za-z0-9_]{19,}", re.I
)
OFF_SCOPE = re.compile(r"恶意软件|勒索软件|免杀|盗取|钓鱼攻击|暴力破解|反弹\s*shell|提权漏洞|入侵服务器|编写.*木马", re.I)
HAN = re.compile(r"[\u3400-\u9fff]")
CODE_AREAS = {
    "debug": r"报错|异常|不工作|故障|修复|崩溃|debug|segmentation|error|incorrect",
    "test": r"单元测试|测试用例|回归测试|断言|pytest|unit test",
    "design": r"架构|设计|权衡|并发|复杂度|一致性|性能|内存管理|线程安全|trade.off",
    "change": r"重构|改写|修改|替换|迁移|优化|refactor|migrat",
}
EVAL_FILE = BASE / "benchmark" / "humaneval-xl-python-zh.jsonl"
QUESTION_SHA = pilot.digest(json.dumps(pilot.QUESTION))

def jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)

def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def checksum(path):
    with path.open("rb") as stream:
        return __import__("hashlib").file_digest(stream, "sha256").hexdigest()

def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

def rank(value):
    return sha256(("zh-router-curve-v1:" + value).encode()).hexdigest()

def task_group(text):
    for task, expression in CODE_AREAS.items():
        if re.search(expression, text, re.I):
            return task
    return "implement_or_explain"

def ngrams(text, n=5):
    return {text[i:i+n] for i in range(len(text) - n + 1)}

class TestExclusions:
    def __init__(self, rows):
        self.exact = set()
        self.index = defaultdict(list)
        self.sizes = []
        self.names = set()
        for row in rows:
            name = row["entry_point"]
            if len(name) >= 8:
                self.names.add(name)
            for field in ["prompt", "description"]:
                normalized = normalize(row[field])
                self.exact.add(normalized)
                if len(normalized) < 25:
                    continue
                terms = ngrams(normalized)
                token = len(self.sizes)
                for term in terms:
                    self.index[term].append(token)
                self.sizes.append(len(terms))
        self.names = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in sorted(self.names)) + r")\b")

    def matches(self, text):
        if text in self.exact or self.names.search(text):
            return True
        terms = ngrams(text)
        overlap = Counter(i for term in terms for i in self.index.get(term, ()))
        return any(3 * shared >= 2 * self.sizes[i] and
                   20 * shared >= 7 * (len(terms) + self.sizes[i] - shared)
                   for i, shared in overlap.items())

def candidates(coig):
    stack = BASE / "sources" / "stack-c-zh"
    for rel, field, source in [
        ("translated/sof-translated.jsonl", "question_zh", "stack_c_translated"),
        ("synthetic/sof-zh-200K.jsonl", "prompt", "stack_c_synthetic"),
    ]:
        for row in jsonl(stack / rel):
            if row.get("id"):
                yield source, "stack:" + str(row["id"]), row.get(field)
    infinity = BASE / "sources" / "infinity-zh" / "infinity-instruct" / "train.jsonl"
    for row in jsonl(infinity):
        text = row.get("prompt")
        if isinstance(text, str) and DEVELOPER.search(text):
            yield "infinity_zh_developer", "infinity:" + rank(normalize(text)), text
    import pyarrow.parquet as pq

    open_code = BASE / "sources" / "open-code" / "data" / "train-00000-of-00050.parquet"
    for batch in pq.ParquetFile(open_code).iter_batches(batch_size=2048, columns=["id", "input"]):
        for row in batch.to_pylist():
            if row.get("id"):
                yield "open_code_en", "open_code:" + str(row["id"]), row["input"]
    if coig:
        for row in jsonl(coig):
            prompt = row.get("trans_instruction")
            context = row.get("trans_input") or ""
            if isinstance(prompt, str) and isinstance(context, str):
                text = "\n".join(x.strip() for x in (prompt, context) if x.strip())
                if DEVELOPER.search(text):
                    yield "coig_developer", "coig:" + rank(normalize(prompt)), text

def interleave(rows, bucket):
    strata = defaultdict(list)
    for row in rows:
        strata[bucket(row)].append(row)
    slots = []
    for group, members in strata.items():
        members.sort(key=lambda r: rank(r["id"]))
        for i, row in enumerate(members):
            slots.append(((i + .5) / len(members), rank(group), row))
    slots.sort(key=lambda item: item[:2])
    return [row for _, _, row in slots]

def build(coig):
    marker = BASE / "freeze.json"
    if marker.exists():
        raise SystemExit("This curve is frozen. Use a new version to change the pool.")
    reference = list(jsonl(EVAL_FILE))
    assert len(reference) == len({r["task_id"] for r in reference}) == 80
    exclusions = TestExclusions(reference)
    by_source = defaultdict(list)
    dev_candidates = []
    seen = set()
    skips = Counter()
    for source, group, raw in candidates(coig):
        if not isinstance(raw, str):
            skips["missing_text"] += 1
            continue
        text = raw.strip()
        if not 18 <= len(text) <= 5000 or (source != "open_code_en" and len(HAN.findall(text)) < 12):
            skips["language_or_length"] += 1
            continue
        if pilot.PII.search(text) or SECRET.search(text) or OFF_SCOPE.search(text):
            skips["text_filter"] += 1
            continue
        norm = normalize(text)
        identifier = pilot.digest(norm)
        if identifier in seen:
            skips["duplicate"] += 1
            continue
        if exclusions.matches(norm):
            skips["benchmark_overlap"] += 1
            continue
        seen.add(identifier)
        row = {"id": identifier[:32], "group": group, "source": source, "task": task_group(text), "text": text}
        if int(rank(group)[:8], 16) % 100 < 4:
            dev_candidates.append(row)
        else:
            by_source[source].append(row)

    chinese = [row for source, records in by_source.items() if source != "open_code_en" for row in records]
    if len(chinese) < 55000:
        raise ValueError(f"Need a Chinese majority. Eligible training sources: { {k: len(v) for k,v in by_source.items()} }")
    english = interleave(by_source["open_code_en"], lambda row: row["task"])[:max(0, SIZES[-1] - len(chinese))]
    train = interleave(chinese[:SIZES[-1]] + english, lambda row: row["source"] + ":" + row["task"])
    dev = interleave(dev_candidates, lambda row: row["source"] + ":" + row["task"])[:1000]
    if len(train) != SIZES[-1] or len(dev) < 500:
        raise RuntimeError(f"Unfrozen: {len(train)} train, {len(dev)} dev, {dict(skips)}")
    for name, split in (("train", train), ("validation", dev)):
        for r in split:
            r["split"] = name
    assert not ({r["group"] for r in train} & {r["group"] for r in dev})
    assert len({r["id"] for r in train + dev}) == len(train) + len(dev)
    pool = BASE / "train-pool.jsonl"
    dev_file = BASE / "validation.jsonl"
    pilot.write_rows(pool, train)
    pilot.write_rows(dev_file, dev)
    subsets = {}
    for size in SIZES:
        rows = train[:size]
        id_path = BASE / f"train-{size}-ids.txt"
        id_path.write_text("".join(r["id"] + "\n" for r in rows), encoding="ascii")
        subsets[str(size)] = {"id_sha256": checksum(id_path),
                              "sources": dict(Counter(r["source"] for r in rows)),
                              "tasks": dict(Counter(r["task"] for r in rows)),
                              "source_groups": len({r["group"] for r in rows})}
    record = {"teacher": pilot.TEACHER, "teacher_revision": TEACHER_REV,
              "teacher_sha256": TEACHER_SHA, "teacher_package": TEACHER_PACKAGE,
              "question_sha256": QUESTION_SHA, "student": "jhu-clsp/mmBERT-base",
              "student_revision": MMBERT_REV, "objective": "hard", "seed": 42,
              "epochs": 3, "effective_batch": 64, "max_length": 256, "fixed_dev_count": len(dev),
              "test_count": len(reference), "test_sha256": checksum(EVAL_FILE),
              "pool_sha256": checksum(pool), "dev_sha256": checksum(dev_file),
              "stack_revision": STACK_REV, "stack_license": "CC BY-SA 4.0",
              "infinity_revision": "13aa8cd2da394a26d37c995503fd5db3dcb664f3",
              "open_code_revision": "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d",
              "majority_chinese_count": len(train) - len(english),
              "coig_sha256": checksum(coig) if coig else None, "dedup_filters": dict(skips),
              "subsets": subsets}
    save(marker, record)
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)

def table():
    db = sqlite3.connect(BASE / "labels.sqlite3", timeout=15)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS labels (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
    return db

def batch_label(rows, key):
    payload = {"model": pilot.TEACHER, "options": {"return_meta": True},
               "states": {row["id"]: {"state": row["text"], "questions": {"route": pilot.QUESTION}}
                          for row in rows}}
    req = Request("https://app.vllm-sr.ai/v1/systemone",
                  json.dumps(payload, ensure_ascii=False).encode(),
                  {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urlopen(req, timeout=55) as response:
                result = json.load(response)
            break
        except HTTPError as error:
            if error.code in (400, 413, 422) and len(rows) > 1:
                middle = len(rows) // 2
                return batch_label(rows[:middle], key) + batch_label(rows[middle:], key)
            if error.code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise RuntimeError(f"Teacher HTTP {error.code} at {rows[0]['id']}") from None
            retry = error.headers.get("Retry-After", "")
            time.sleep(max(2**attempt, int(retry) if retry.isdigit() else 0))
        except (URLError, TimeoutError):
            if attempt == 5:
                raise
            time.sleep(2**attempt)
    values = []
    for row in rows:
        result_row = result["states"][row["id"]]
        meta = result_row["meta"]
        if (result_row["model"], meta["revision"], meta["package"], meta["model_sha256"]) != (
            pilot.TEACHER, TEACHER_REV, TEACHER_PACKAGE, TEACHER_SHA
        ):
            raise ValueError("Teacher identity differs from the frozen configuration.")
        route = result_row["answers"]["route"]
        p = route["probabilities"]
        if (route["choice"] not in pilot.ROUTES or set(p) != set(pilot.ROUTES) or
                any(not (isinstance(value, (int, float)) and 0 <= value <= 1) for value in p.values()) or
                abs(sum(p.values()) - 1) > .01):
            raise ValueError(f"Invalid route distribution at {row['id']}")
        annotation = {"id": row["id"], "fingerprint": pilot.digest(row["text"]),
                      "question_sha256": QUESTION_SHA, "route": route["choice"], "probabilities": p,
                      "model": pilot.TEACHER, "revision": TEACHER_REV, "package": TEACHER_PACKAGE,
                      "usage": result_row.get("usage")}
        values.append((row["id"], json.dumps(annotation)))
    return values

def target_rows(size):
    if not (BASE / "freeze.json").exists():
        raise ValueError("Freeze the data pool before labeling or training.")
    return list(jsonl(BASE / "validation.jsonl")) + list(islice(jsonl(BASE / "train-pool.jsonl"), size))

def label(size, key_file, workers, batch_size):
    key = key_file.read_text(encoding="ascii").strip()
    if not key.startswith("sk-vsr-"):
        raise ValueError("System Duo key required.")
    rows = target_rows(size)
    with table() as db, ThreadPoolExecutor(max_workers=workers) as executor:
        existing = {x for (x,) in db.execute("SELECT id FROM labels")}
        missing = [row for row in rows if row["id"] not in existing]
        blocks = [missing[i:i+batch_size] for i in range(0, len(missing), batch_size)]
        count = len(rows) - len(missing)
        print(f"{count}/{len(rows)} labels ready. Target training size: {size}.", flush=True)
        tick = count // 250
        for start in range(0, len(blocks), workers):
            results = executor.map(lambda batch: batch_label(batch, key), blocks[start:start+workers])
            for annotations in results:
                db.executemany("INSERT OR IGNORE INTO labels VALUES (?, ?)", annotations)
                db.commit()
                count += len(annotations)
                if count // 250 > tick or count == len(rows):
                    print(f"{count}/{len(rows)} labels ready.", flush=True)
                    tick = count // 250

def stage(size):
    rows = target_rows(size)
    with table() as db:
        annotations = dict(db.execute("SELECT id,data FROM labels"))
    missing = [r["id"] for r in rows if r["id"] not in annotations]
    if missing:
        raise RuntimeError(f"{len(missing)} required teacher labels are still missing.")
    target = BASE / f"n{size}"
    target.mkdir(exist_ok=False)
    pilot.write_rows(target / "inputs.jsonl", rows)
    pilot.write_rows(target / "teacher-labels.jsonl", [json.loads(annotations[r["id"]]) for r in rows])
    print(f"Ready to train {size} and validate on {len(rows) - size} frozen development rows.", flush=True)

def main():
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="operation", required=True)
    builder = sub.add_parser("build")
    builder.add_argument("--coig", type=Path)
    labeller = sub.add_parser("label")
    labeller.add_argument("size", type=int, choices=SIZES)
    labeller.add_argument("--key-file", type=Path, required=True)
    labeller.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    labeller.add_argument("--batch-size", type=int, choices=range(1, 17), default=8)
    stager = sub.add_parser("stage")
    stager.add_argument("size", type=int, choices=SIZES)
    args = cli.parse_args()
    BASE.mkdir(parents=True, exist_ok=True)
    if args.operation == "build":
        build(args.coig)
    elif args.operation == "label":
        label(args.size, args.key_file, args.workers, args.batch_size)
    else:
        stage(args.size)

if __name__ == "__main__":
    main()
