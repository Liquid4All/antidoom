"""Select complete complementary-condition conversations by shape, request family and incoming event."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

SALT = "dc3-rest-budget-v1"
CONDITIONS = {"clean", "aug", "slow", "phone", "reverb"}


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def select(source: Path, output: Path, limit: int) -> dict:
    manifest = source / "wav/manifest.jsonl"
    metadata, conditions = {}, defaultdict(set)
    strata = defaultdict(list)
    input_rows = 0
    for row in rows(manifest):
        if row["split"] != "train":
            raise ValueError("refusing held-out input")
        cid, condition = row["conv_id"], row["condition"]
        if condition not in CONDITIONS or condition in conditions[cid] or not row["wavs"]:
            raise ValueError("invalid or duplicate training condition")
        # The voice planner preserves pool shape in source and request family in group.
        stratum = (row["source"], row["group"], bool(row.get("callee")))
        if any(not isinstance(value, str) or not value for value in stratum[:2]):
            raise ValueError("missing conversation shape or request family")
        if cid in metadata and metadata[cid] != stratum:
            raise ValueError("conversation metadata differs across conditions")
        metadata[cid] = stratum
        conditions[cid].add(condition)
        input_rows += 1
    if not metadata or any(len(value) != 3 for value in conditions.values()):
        raise ValueError("expected complete three-condition REST conversations")
    for cid, stratum in metadata.items():
        strata[stratum].append(cid)
    if not len(strata) <= limit <= len(metadata):
        raise ValueError(f"max-conversations must be between {len(strata)} and {len(metadata)}")
    # Keep each nonempty stratum, then assign remaining slots proportionally to capacity.
    remaining, capacity = limit - len(strata), len(metadata) - len(strata)
    quotas, remainders = {}, []
    for stratum, cids in strata.items():
        extra, remainder = divmod(remaining * (len(cids) - 1), capacity) if capacity else (0, 0)
        quotas[stratum] = 1 + extra
        remainders.append((remainder, digest(f"{SALT}/{stratum}"), stratum))
    for _, _, stratum in sorted(remainders, reverse=True)[: limit - sum(quotas.values())]:
        quotas[stratum] += 1
    selected = set()
    for stratum, cids in strata.items():
        selected.update(sorted(cids, key=lambda cid: (digest(f"{SALT}/{cid}"), cid))[: quotas[stratum]])
    if output.exists() and any(output.iterdir()):
        raise ValueError("refusing nonempty subset destination")
    (output / "wav").mkdir(parents=True, exist_ok=True)
    written, condition_counts = 0, Counter()
    with (output / "wav/manifest.jsonl.tmp").open("w") as stream:
        for row in rows(manifest):
            if row["conv_id"] in selected:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
                condition_counts[row["condition"]] += 1
    seen_text = set()
    with (output / "bench_text.jsonl.tmp").open("w") as stream:
        for row in rows(source / "bench_text.jsonl"):
            cid = row["conv_id"]
            if cid in selected:
                if row["split"] != "train":
                    raise ValueError("refusing held-out text context")
                if cid in seen_text:
                    raise ValueError("duplicate text context")
                seen_text.add(cid)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    if seen_text != selected or len(selected) != limit or written != 3 * limit:
        raise ValueError("subset context/condition coverage differs from selection")
    (output / "wav/manifest.jsonl.tmp").rename(output / "wav/manifest.jsonl")
    (output / "bench_text.jsonl.tmp").rename(output / "bench_text.jsonl")
    report = {
        "source": str(source),
        "salt": SALT,
        "input_conversations": len(metadata),
        "input_rows": input_rows,
        "conversations": limit,
        "rows": written,
        "split": "train",
        "conditions": dict(condition_counts),
        "selected_ids": sorted(selected),
        "original_wav_paths_preserved": True,
        "strata": [
            {
                "shape": key[0],
                "family": key[1],
                "incoming_event": key[2],
                "available": len(strata[key]),
                "selected": quotas[key],
            }
            for key in sorted(strata)
        ],
    }
    (output / "selection-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return {key: value for key, value in report.items() if key != "selected_ids"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-conversations", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(select(args.source, args.output, args.max_conversations)), flush=True)
