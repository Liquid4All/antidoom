"""Collect completed training-only mining phases into one lineage-tracked FTPO input."""

import argparse
import hashlib
import json
from pathlib import Path


def read_rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def collect(inputs: list[Path], output: Path) -> dict:
    canonical = None
    collected = {}
    seen = set()
    excluded = []
    phases = []
    for source in inputs:
        summary = json.loads((source / "summary.json").read_text())
        if not summary["coverage_exact"] or summary["counts"]["failed"]:
            raise ValueError(f"mining phase is incomplete or failed: {source}")
        identities = [json.loads(p.read_text()) for p in sorted(source.glob("identity-*.json"))]
        if not identities:
            raise ValueError(f"missing mining identity: {source}")
        fingerprints = set()
        for identity in identities:
            fingerprints.add(
                hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False, indent=2).encode()).hexdigest()
            )
            value = identity
            invariant = {
                k: value[k]
                for k in ("model", "model_weights_sha256", "config_sha256", "protocol", "temperature", "max_steps")
            }
            if value["temperature"] != 0.1 or value["protocol"]["version"] < 3:
                raise ValueError("collector requires qualified v3 training mining at temperature0.1")
            if value["protocol"]["max_tool_rounds"] != 8:
                raise ValueError("native-budget collector requires the qualified eight-tool-round protocol")
            if canonical is None:
                canonical = invariant
            elif invariant != canonical:
                raise ValueError("mining phases differ in model, protocol or generation settings")
        generations = {}
        fields = ("split", "model", "protocol", "fingerprint", "temperature", "conv_id", "condition")
        for path in sorted(source.glob("generations-*.jsonl")):
            for row in read_rows(path):
                generations[row["key"]] = {k: row.get(k) for k in (*fields, "status", "loop", "pair")}
        if len(generations) != summary["counts"]["rows"]:
            raise ValueError("generation count differs from completed coverage receipt")
        for row in generations.values():
            if row.get("status") == "failed" or row.get("split") != "train":
                raise ValueError("refusing failed or non-training generation")
            if row["fingerprint"] not in fingerprints or row["protocol"] != canonical["protocol"]:
                raise ValueError("generation does not match mining identity")
            if any(row[k] != canonical[k] for k in ("model", "temperature")):
                raise ValueError("generation model or sampling differs from mining identity")
        pairs = {}
        for path in sorted(source.glob("ftpo_pairs-*.jsonl")):
            for row in read_rows(path):
                pairs[row["key"]] = row
        expected = {key for key, row in generations.items() if row["pair"]}
        if set(pairs) != expected:
            raise ValueError("pair records differ from committed generation receipts")
        before = len(collected)
        for key, row in pairs.items():
            generation = generations[key]
            for field in fields:
                if row[field] != generation[field]:
                    raise ValueError(f"pair differs from generation receipt: {field}")
            if not generation["loop"] or not row["multi_chosen_id"]:
                raise ValueError("pair lacks a detected loop or chosen alternative")
            if key in seen:
                raise ValueError("mining phases overlap; refusing duplicated preferences")
            seen.add(key)
            context = row.get("context_turns")
            if not isinstance(context, list) or not context:
                raise ValueError("preference lacks context for native tool-budget qualification")
            # Native stops immediately after result eight. The HF stress surrogate permits a
            # ninth decision, so that context and every later turn are outside the native path.
            if any(sum(p["kind"] == "tool" for p in turn["passes"]) >= 8 for turn in context):
                excluded.append({"key": key, "phase": str(source), "reason": "native_tool_budget"})
                continue
            collected[key] = row
        phases.append(
            {
                "path": str(source),
                "generations": len(generations),
                "pairs": len(pairs),
                "retained_pairs": len(collected) - before,
            }
        )
    if not collected:
        raise ValueError("no committed FTPO preferences")
    if output.exists() and any(output.iterdir()):
        raise ValueError("refusing a nonempty preference output directory")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "ftpo_pairs-000.jsonl").open("w") as stream:
        for row in collected.values():
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "identity": canonical,
        "phases": phases,
        "pairs": len(collected),
        "split": "train",
        "raw_pairs": len(seen),
        "native_tool_round_limit": 8,
        "excluded": excluded,
    }
    (output / "collection-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.input, args.output)), flush=True)
