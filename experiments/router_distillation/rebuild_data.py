"""Reconstruct the exact locally approved training labels on the GPU host."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

target, baseline = map(Path, sys.argv[1:])


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


artifact = json.loads((target / "artifact.json").read_text(encoding="utf-8"))
assert file_sha(baseline / "inputs.jsonl") == artifact["inputs_sha256"]
assert file_sha(baseline / "teacher-labels.jsonl") == artifact["parent_labels_sha256"]
assert file_sha(target / "corrections.jsonl") == artifact["corrections_sha256"]
edits = {}
with (target / "corrections.jsonl").open(encoding="utf-8") as input_file:
    for line in input_file:
        correction = json.loads(line)
        assert correction["id"] not in edits
        edits[correction["id"]] = correction
assert len(edits) == 12

shutil.copyfile(baseline / "inputs.jsonl", target / "inputs.jsonl")
corrected = target / "teacher-labels.jsonl"
remaining = set(edits)
with (baseline / "teacher-labels.jsonl").open("rb") as src, corrected.open("xb") as dst:
    for line in src:
        label = json.loads(line)
        key = label["id"]
        if key in edits:
            assert key in remaining
            remaining.remove(key)
            change = edits[key]
            assert label["fingerprint"] == change["fingerprint"]
            assert label["route"] == change["previous_route"]
            assert label["probabilities"] == change["original_teacher_probabilities"]
            label["probabilities"] = change["corrected_training_probabilities"]
            label["route"] = change["corrected_route"]
            label["correction"] = {
                "audit_id": change["audit_id"], "previous_route": change["previous_route"],
                "original_teacher_probabilities": change["original_teacher_probabilities"],
                "method": "swap_previous_and_corrected_class_probabilities",
            }
            line = (json.dumps(label, ensure_ascii=False) + "\n").encode("utf-8")
        dst.write(line)
assert not remaining and file_sha(corrected) == artifact["labels_sha256"]
print("Reconstructed exact approved training input and label files", flush=True)
