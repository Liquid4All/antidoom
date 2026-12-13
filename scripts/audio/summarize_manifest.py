"""Check complete rollout coverage and retain failures, budgets and actual loops as separate metrics."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

source, output = map(Path, sys.argv[1:3])
report = Path(sys.argv[3]) if len(sys.argv) > 3 else output / "summary.json"
expected = {(row["conv_id"], row["condition"]) for row in map(json.loads, source.open())}
rows = {}
for file in sorted(output.glob("generations-*.jsonl")):
    for row in map(json.loads, file.open()):
        rows[row["conv_id"], row["condition"]] = row
if set(rows) != expected:
    raise ValueError(f"rollout coverage {len(rows)}/{len(expected)}; unexpected{len(set(rows) - expected)}")
counts = Counter()
conditions = {}
for row in rows.values():
    condition = conditions.setdefault(row["condition"], Counter())
    for counter in (counts, condition):
        counter["rows"] += 1
        counter["failed"] += row.get("status") == "failed"
        counter["loop"] += bool(row.get("loop"))
        counter["pair"] += bool(row.get("pair"))
        if row.get("stopped"):
            counter[row["stopped"]] += 1
    if row.get("status") != "failed":
        speech = [p for turn in row["turns"] for p in turn["passes"] if p["kind"] == "speech"]
        # Speech text includes framing tokens, even when the model said nothing.
        texts = [re.sub(r"<\|[^|]*\|>", "", p["text"]).strip() for p in speech]
        for counter in (counts, condition):
            counter["no_speech"] += not speech
            counter["empty_spoken_text"] += bool(speech) and not any(texts)
            counter["speech_passes"] += len(speech)
            counter["empty_speech_passes"] += sum(not text for text in texts)
            counter["spoken_characters"] += sum(map(len, texts))
summary = {
    "counts": dict(counts),
    "conditions": {k: dict(v) for k, v in conditions.items()},
    "loop_rate_all_inputs": counts["loop"] / max(counts["rows"], 1),
    "coverage_exact": True,
    "budget_counts_are_not_loop_counts": True,
}
report.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary), flush=True)
if counts["failed"]:
    raise ValueError(f"{counts['failed']} failed conversations; do not interpret them as clean successes")
