"""Verify the qualified English engine's explicit exhausted-zero-audio quarantine receipt."""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

POLICY = "quarantine-unavailable-v1"


def verified_unavailable(root: Path, expected: set[str]) -> dict[str, list[dict]]:
    meta = json.loads((root / "_meta.json").read_text())
    selection = meta["selection"]
    if meta["engine"]["commit"] != "d79dec2a0e709c5463caa7ea63ae9c5c9dac80f9" or any(
        selection.get(key) != value
        for key, value in {
            "name": "retry-retain-v1",
            "technical_failure_policy": POLICY,
            "passes": 3,
            "retry_attempts": 1,
            "max_wer": 0.1,
        }.items()
    ):
        raise ValueError("technical quarantine requires the qualified native English TTS policy")
    if not meta["counts"]["unavailable"]:
        return {}
    receipt = json.loads((root / "unresolved-audio.json").read_text())
    ids = set(receipt["chunk_ids"])
    if (
        (
            receipt.get("action"),
            receipt.get("selection_policy"),
            receipt.get("technical_failure_policy"),
            receipt.get("pass"),
        )
        != (
            "publish_unavailable",
            "retry-retain-v1",
            POLICY,
            2,
        )
        or len(ids) != meta["counts"]["unavailable"]
        or not ids <= expected
    ):
        raise ValueError("invalid native quarantine membership")
    attempts = pq.read_table(root / "selection-attempts.parquet", filters=[("chunk_id", "in", sorted(ids))]).to_pylist()
    proof = {key: [] for key in ids}
    for row in attempts:
        proof[row["chunk_id"]].append(row)
    for key, rows in proof.items():
        if sorted(row["pass"] for row in rows) != [0, 1, 2]:
            raise ValueError("quarantine requires all three distinct native readings")
        for row in rows:
            seed = int.from_bytes(hashlib.sha256(f"{key}:{row['pass']}".encode()).digest()[:8], "little")
            if not (
                row["attempt_seed"] == str(seed)
                and row["technical_failure_policy"] == POLICY
                and row["selection_policy"] == "retry-retain-v1"
                and row["finished"] is True
                and row["n_gen"] > 0
                and row["samples"] == row["native_frames"] == row["eos_frame"] == 0
                and row["audio_available"] is False
                and row["asr_scored"] is False
                and all(row[field] is None for field in ("offset", "wer", "cer", "duration_s"))
            ):
                raise ValueError(
                    "missing audio or ASR cannot be quarantined without three proven zero-code completions"
                )
    return proof
