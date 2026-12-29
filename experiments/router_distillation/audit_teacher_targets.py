"""Summarize label shifts between the two teachers on their exact shared split."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

ROUTES = ("fast", "standard", "strong")


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def lines(path):
    with path.open(encoding="utf-8") as file:
        yield from map(json.loads, file)


def original(label):
    correction = label.get("correction")
    if correction:
        return correction["previous_route"], correction["original_teacher_probabilities"]
    return label["route"], label["probabilities"]


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("old", "new", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    old, new = args.old, args.new
    manifests = [json.loads((part / "artifact.json").read_bytes()) for part in (old, new)]
    if manifests[0]["inputs_sha256"] != manifests[1]["inputs_sha256"]:
        raise ValueError("Training input snapshots differ")
    filenames = [part / "teacher-labels.jsonl" for part in (old, new)]
    if [digest(path) for path in filenames] != [m["labels_sha256"] for m in manifests]:
        raise ValueError("Teacher labels differ from the corresponding manifests")
    matrices = {split: {mode: Counter() for mode in ("raw", "training_targets")}
                for split in ("train", "validation")}
    probability_delta = Counter()
    inputs = old / "inputs.jsonl"
    if digest(inputs) != manifests[0]["inputs_sha256"]:
        raise ValueError("Input snapshot differs from its manifest")
    for case, d3, qwen in zip(lines(inputs), *(lines(path) for path in filenames), strict=True):
        if case["id"] != d3["id"] or case["id"] != qwen["id"] or d3["fingerprint"] != qwen["fingerprint"]:
            raise ValueError("Misaligned training sample")
        a, ap = original(d3)
        b, bp = original(qwen)
        matrix = matrices[case["split"]]
        matrix["raw"][a, b] += 1
        matrix["training_targets"][d3["route"], qwen["route"]] += 1
        probability_delta[case["split"]] += sum(abs(ap[r] - bp[r]) for r in ROUTES) / 2
    result = {}
    for part, matrices_by_mode in matrices.items():
        scored = {}
        for mode, m in matrices_by_mode.items():
            n = sum(m.values())
            scored[mode] = {
                "rows": n,
                "same_route": sum(m[r,r] for r in ROUTES),
                "d3_counts": {a: sum(m[a,b] for b in ROUTES) for a in ROUTES},
                "qwen_counts": {b: sum(m[a,b] for a in ROUTES) for b in ROUTES},
                "matrix_d3_rows_qwen_columns": {a: {b: m[a,b] for b in ROUTES} for a in ROUTES},
            }
        scored["mean_raw_total_variation"] = probability_delta[part] / scored["raw"]["rows"]
        result[part] = scored
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
