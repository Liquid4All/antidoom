"""Require byte-identical sound conditions and ordered replay metadata across worker counts."""

import hashlib
import json
import sys
from pathlib import Path

left, right = map(Path, sys.argv[1:])
files = {p.relative_to(left) for p in left.rglob("*.wav")}
if files != {p.relative_to(right) for p in right.rglob("*.wav")}:
    raise ValueError("condition file membership differs")
for file in sorted(files):
    if hashlib.sha256((left / file).read_bytes()).digest() != hashlib.sha256((right / file).read_bytes()).digest():
        raise ValueError(f"condition bytes differ: {file}")
if (left / "wav/aug_traces.jsonl").read_bytes() != (right / "wav/aug_traces.jsonl").read_bytes():
    raise ValueError("augmentation traces differ")


def manifest(root):
    rows = [json.loads(line) for line in (root / "wav/manifest.jsonl").open()]
    for row in rows:
        row["wavs"] = [str(Path(path).relative_to(root)) for path in row["wavs"]]
    return rows


if manifest(left) != manifest(right):
    raise ValueError("ordered replay metadata differs")
report = {"wav_files": len(files), "wav_bytes_exact": True, "ordered_metadata_exact": True, "traces_exact": True}
for root in (left, right):
    (root / "parallel-qualification.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
