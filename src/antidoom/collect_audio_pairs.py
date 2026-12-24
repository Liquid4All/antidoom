"""Collect the pairs of finished mining runs into one training input.

    python -m antidoom.collect_audio_pairs --mined DIR [DIR ...] --output DIR

Each DIR is one antidoom.audio_mine output directory. Collection stops on anything a trainer should not see:
a missing shard, a conversation that failed or never ran, a pair no finished generation confirms, a held-out
run, or directories mined with different weights, config, protocol or sampling. Writes ftpo_pairs.jsonl and
collection.json (what the pairs were mined with, their digest and the count per directory), which
antidoom.audio_ftpo_train checks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from antidoom.audio_protocol import AudioProtocol, file_sha256, identity_digest

PAIRS_FILE = "ftpo_pairs.jsonl"
COLLECTION_FILE = "collection.json"
# The same in every directory of one collection; the rest of an identity names a shard and its input.
SHARED = ("split", "model", "model_weights_sha256", "config_sha256", "protocol", "temperature", "max_steps")
# What a pair repeats from its generation.
RECEIPT = ("conv_id", "condition", "split", "model", "protocol", "temperature", "fingerprint")


def _by_key(path: Path) -> dict[str, dict[str, Any]]:
    """The last row of each key: a conversation that ran again replaces its earlier rows."""
    if not path.exists():
        raise ValueError(f"missing {path}")
    try:
        return {row["key"]: row for row in map(json.loads, path.open())}
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} holds a line cut off by a crash; run its shard again") from exc


def collect_run(run: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """One mining directory's shared identity and its confirmed pairs by key."""
    identities = [json.loads(p.read_text()) for p in sorted(run.glob("identity-*.json"))]
    if not identities:
        raise ValueError(f"{run} has no identity-*.json; mine it again with this version")
    first = identities[0]
    if any({**i, "shard": 0, "conversations": 0} != {**first, "shard": 0, "conversations": 0} for i in identities):
        raise ValueError(f"{run}: its shards were mined with different inputs or settings")
    if [i["shard"] for i in identities] != list(range(first["num_shards"])):
        raise ValueError(f"{run}: {len(identities)} of {first['num_shards']} shards ran")
    if first["split"] != "train":
        raise ValueError(f"{run} is a {first['split']} run")
    confirmed: dict[str, dict[str, Any]] = {}
    for identity in identities:
        shard, fingerprint = identity["shard"], identity_digest(identity)
        generations = _by_key(run / f"generations-{shard:03d}.jsonl")
        pairs = _by_key(run / f"ftpo_pairs-{shard:03d}.jsonl")
        failed = [k for k, g in generations.items() if g.get("status") == "failed"]
        if failed or len(generations) != identity["conversations"]:
            raise ValueError(f"{run} shard {shard}: {len(generations)} of {identity['conversations']} conversations "
                             f"ran, {len(failed)} failed; run the shard again")
        if any(g["fingerprint"] != fingerprint for g in generations.values()):
            raise ValueError(f"{run} shard {shard}: a generation was not mined with the shard's settings")
        if set(pairs) != {k for k, g in generations.items() if g["pair"]}:
            raise ValueError(f"{run} shard {shard}: its pairs are not those its finished generations confirm")
        for key, pair in pairs.items():
            differs = [f for f in RECEIPT if pair.get(f) != generations[key].get(f)]
            if differs or not generations[key]["loop"] or not pair["multi_chosen_id"]:
                raise ValueError(f"{run} shard {shard}: pair {key} does not match its generation ({differs})")
        confirmed |= pairs
    return {k: first[k] for k in SHARED}, confirmed


def collect(runs: list[Path], output: Path) -> dict[str, Any]:
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"{output} is not empty")
    identity: dict[str, Any] | None = None
    collected: dict[str, dict[str, Any]] = {}
    counts: dict[str, int] = {}
    for run in runs:
        shared, pairs = collect_run(run)
        if identity is not None and shared != identity:
            differs = [k for k in SHARED if shared[k] != identity[k]]
            raise ValueError(f"{run} differs from {runs[0]} in {differs}")
        identity = shared
        if repeated := set(collected) & set(pairs):
            raise ValueError(f"{run} mined {len(repeated)} conversations another directory has, such as {min(repeated)}")
        collected |= pairs
        counts[str(run)] = len(pairs)
    if not collected:
        raise ValueError("no pairs to collect")
    output.mkdir(parents=True, exist_ok=True)
    path = output / PAIRS_FILE
    path.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in collected.values()))
    report = {"identity": identity, "runs": counts, "pairs": len(collected), "pairs_sha256": file_sha256(path)}
    (output / COLLECTION_FILE).write_text(json.dumps(report, indent=2) + "\n")
    return report


def load_collection(directory: Path) -> tuple[list[dict[str, Any]], dict[str, Any], AudioProtocol]:
    """A collection's pairs, the identity they were mined with, and its protocol."""
    receipt = directory / COLLECTION_FILE
    if not receipt.exists():
        raise ValueError(f"{directory} has no {COLLECTION_FILE}; collect the mined pairs with "
                         "antidoom.collect_audio_pairs")
    report = json.loads(receipt.read_text())
    path = directory / PAIRS_FILE
    if file_sha256(path) != report["pairs_sha256"]:
        raise ValueError(f"{path} changed after it was collected")
    rows = [json.loads(line) for line in path.open()]
    identity = report["identity"]
    if any(row.get("protocol") != identity["protocol"] for row in rows):
        raise ValueError(f"{path} holds a pair mined under another protocol")
    return rows, identity, AudioProtocol(**identity["protocol"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mined", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(collect(args.mined, args.output)), flush=True)


if __name__ == "__main__":
    main()
