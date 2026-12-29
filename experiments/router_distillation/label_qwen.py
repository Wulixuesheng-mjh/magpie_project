"""Label the frozen triage split with the pinned local Qwen teacher."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sqlite3
from time import monotonic

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
PACKAGE = "local-bf16-conditional-next-token-abc-v1"
ROUTES = ("fast", "standard", "strong")
INPUT_SHA = "c529708ad0b0d8eaad39f93b494f73d0fffc0bee322c9f54237f25472ff74db6"
CORRECTION_SHA = "3f498a55c04472f2ea5cfa1671dc39f6f4a8e53d50435aebfe7767226eff82d3"
QUESTION_SHA = "20a56b1a871a2afe8e673197528e9590fba34d6f0cafae543b43036d96b20207"
OPTIONS = ("A", "B", "C")

def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def freeze(source, question_path):
    if digest(source / "inputs.jsonl") != INPUT_SHA or digest(source / "corrections.jsonl") != CORRECTION_SHA:
        raise ValueError("Training input or human correction snapshot changed")
    question = json.loads(question_path.read_bytes())
    if sha256(json.dumps(question).encode()).hexdigest() != QUESTION_SHA:
        raise ValueError("Routing question differs from the d3-ultra run")
    rows = read_rows(source / "inputs.jsonl")
    by_id = {row["id"]: row for row in rows}
    sizes = Counter(row["split"] for row in rows)
    if len(rows) != len(by_id) or sizes != {"train": 100000, "validation": 1000}:
        raise ValueError("Expected the fixed 100000/1000 split with unique IDs")
    corrections = {row["id"]: row for row in read_rows(source / "corrections.jsonl")}
    assert len(corrections) == 12
    for key, row in corrections.items():
        text = by_id[key]["text"]
        assert by_id[key]["split"] == "train" and row["corrected_route"] in ROUTES
        assert sha256(text.encode()).hexdigest() == row["fingerprint"]
    return rows, corrections, question



def rotate(identifier):
    index = sha256(identifier.encode()).digest()[0] % 3
    return ROUTES[index:] + ROUTES[:index]


def template(question, order):
    options = "\n".join(f"{key}. {name} — {question['criteria'][name]}"
                        for key, name in zip(OPTIONS, order, strict=True))
    return question["instructions"] + "\n" + options + "\n只回答 A、B 或 C。"


def select_groups(examples, token_budget):
    batch, longest = [], 0
    for case in sorted(examples, key=lambda c: len(c[2])):
        length = len(case[2])
        if batch and (max(longest, length) * (len(batch) + 1) > token_budget or len(batch) >= 48):
            yield batch
            batch, longest = [], 0
        batch.append(case)
        longest = max(longest, length)
    if batch:
        yield batch


def write_json(path, data):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def export(db, rows, corrections, source, out):
    import shutil

    temporary_labels = out / "teacher-labels.partial"
    counts = Counter()
    tokens = 0
    with temporary_labels.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            ident = row["id"]
            route, raw, usage = db.execute("SELECT route, p, tokens FROM labels WHERE id=?", (ident,)).fetchone()
            p = json.loads(raw)
            record = {"id": ident, "fingerprint": sha256(row["text"].encode()).hexdigest(),
                      "question_sha256": QUESTION_SHA, "model": MODEL, "revision": REVISION, "package": PACKAGE}
            if ident in corrections:
                edit = corrections[ident]
                corrected = edit["corrected_route"]
                record["correction"] = {"audit_id": edit["audit_id"], "previous_route": route,
                                        "original_teacher_probabilities": dict(p)}
                p[corrected], p[route] = p[route], p[corrected]
                route = corrected
            record.update(route=route, probabilities=p)
            print(json.dumps(record, ensure_ascii=False), file=handle)
            counts[row["split"], route] += 1
            tokens += usage
    temporary_labels.replace(out / "teacher-labels.jsonl")
    temp_inputs = out / "inputs.partial"
    shutil.copyfile(source / "inputs.jsonl", temp_inputs)
    if digest(temp_inputs) != INPUT_SHA:
        raise ValueError("Training snapshot changed during export")
    temp_inputs.replace(out / "inputs.jsonl")
    write_json(out / "freeze.json", {"teacher": MODEL, "teacher_revision": REVISION,
                                    "teacher_package": PACKAGE, "question_sha256": QUESTION_SHA})
    write_json(out / "artifact.json", {"inputs_sha256": INPUT_SHA,
                                      "labels_sha256": digest(out / "teacher-labels.jsonl"),
                                      "corrections_sha256": CORRECTION_SHA,
                                      "teacher_prompt_tokens": tokens,
                                      "counts": {split: {name: counts[split, name] for name in ROUTES}
                                                 for split in ("train", "validation")}})



def run_labels(args, rows, corrections, question):
    import torch
    from torch.nn.functional import linear
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "right"
    option_ids = [tokenizer.encode(text, add_special_tokens=False) for text in OPTIONS]
    if any(len(ids) != 1 for ids in option_ids) or len({ids[0] for ids in option_ids}) != 3:
        raise ValueError("Qwen answer options must be different single tokens")
    choice_ids = [ids[0] for ids in option_ids]
    model = AutoModelForCausalLM.from_pretrained(
         args.base, local_files_only=True, trust_remote_code=False, use_safetensors=True,
         dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    if model.config.model_type != "qwen3":
        raise ValueError("Expected Qwen3")
    weights = model.get_output_embeddings().weight[choice_ids].contiguous()
    db_path = args.out / ("smoke.sqlite3" if args.smoke else "qwen-labels.sqlite3")
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE IF NOT EXISTS labels (id TEXT PRIMARY KEY, route TEXT, p TEXT, tokens INTEGER)")
        done = {row[0] for row in db.execute("SELECT id FROM labels")}
        if not done <= {row["id"] for row in rows}:
            raise ValueError("Label database contains unknown IDs")
        pending = [row for row in rows if row["id"] not in done]
        if args.smoke:
            pending = pending[:48]
        complete, started = len(done), monotonic()
        for start in range(0, len(pending), 2048):
            chunk = pending[start:start + 2048]
            routes = [rotate(row["id"]) for row in chunk]
            prompts = [tokenizer.apply_chat_template(
                [{"role": "system", "content": template(question, order)},
                 {"role": "user", "content": json.dumps(row["text"], ensure_ascii=False)}],
                tokenize=False, add_generation_prompt=True)
                for row, order in zip(chunk, routes, strict=True)]
            encoded = tokenizer(prompts, add_special_tokens=False)["input_ids"]
            if max(map(len, encoded)) > 8192:
                raise ValueError("Unexpected prompt over 8192 tokens")
            examples = [(row, order, ids) for row, order, ids in zip(chunk, routes, encoded, strict=True)]
            for batch in select_groups(examples, args.token_budget):
                inputs = tokenizer.pad({"input_ids": [sample[2] for sample in batch]}, pad_to_multiple_of=8,
                                       return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    hidden = model.model(**inputs, use_cache=False).last_hidden_state
                    last = inputs["attention_mask"].sum(dim=-1) - 1
                    states = hidden[torch.arange(len(batch), device=last.device), last]
                    probabilities = linear(states, weights).float().softmax(dim=-1).cpu().tolist()
                records = []
                for (row, order, ids), values in zip(batch, probabilities, strict=True):
                    if not .999 <= sum(values) <= 1.001:
                        raise RuntimeError("Non-finite Qwen probabilities")
                    p = dict(zip(order, values, strict=True))
                    records.append((row["id"], max(p, key=p.__getitem__), json.dumps(p), len(ids)))
                db.executemany("INSERT INTO labels VALUES (?,?,?,?)", records)
                db.commit()
                complete += len(records)
            print(json.dumps({"labels": complete, "total": len(rows),
                              "elapsed_s": round(monotonic()-started, 2),
                              "peak_gpu_mib": round(torch.cuda.max_memory_allocated()/1024**2)}), flush=True)
        if args.smoke:
            print(json.dumps({"smoke_rows": complete, "prediction_counts": dict(
                db.execute("SELECT route,count(*) FROM labels GROUP BY route"))}), flush=True)
        elif complete == len(rows):
            export(db, rows, corrections, args.source, args.out)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "question", "out", "base"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--token-budget", type=int, default=6144)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    rows, corrections, question = freeze(args.source, args.question)
    if args.verify:
        print(json.dumps({"inputs": len(rows), "corrections": len(corrections), "teacher": MODEL, "revision": REVISION}))
        return
    if args.base.name != REVISION:
        raise ValueError("Expected a pinned Qwen base directory")
    run_labels(args, rows, corrections, question)


if __name__ == "__main__":
    main()
