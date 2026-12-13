import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from antidoom.native_tts_quarantine import POLICY, verified_unavailable


def fixture(root):
    prepared, voiced = root / "prepared", root / "voiced"
    (prepared / "manifest").mkdir(parents=True)
    (voiced / "clips").mkdir(parents=True)
    pools = [{"conv_id": "keep", "user_turns": ["Hi."]}, {"conv_id": "quarantine", "user_turns": ["Hello.", "On."]}]
    (prepared / "pool.jsonl").write_text("".join(json.dumps(row) + "\n" for row in pools))
    manifest = []
    for pool in pools:
        for i, text in enumerate(pool["user_turns"]):
            manifest.append(
                {
                    "conversation_id": pool["conv_id"],
                    "turn_index": i,
                    "part_index": 0,
                    "text": text,
                    "target_text": text,
                    "chunk_id": hashlib.sha256(text.encode()).hexdigest(),
                }
            )
    bad = manifest[-1]["chunk_id"]
    pq.write_table(pa.Table.from_pylist(manifest), prepared / "manifest/m.parquet")
    wav = io.BytesIO()
    with wave.open(wav, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(44100)
        audio.writeframes(b"\x01\x00" * 512)
    pq.write_table(
        pa.Table.from_pylist(
            [{**row, "audio": None if row["chunk_id"] == bad else wav.getvalue()} for row in manifest]
        ),
        voiced / "clips/m.parquet",
    )
    selection = {
        "name": "retry-retain-v1",
        "technical_failure_policy": POLICY,
        "passes": 3,
        "retry_attempts": 1,
        "max_wer": 0.1,
    }
    (voiced / "_meta.json").write_text(
        json.dumps(
            {
                "engine": {"commit": "d79dec2a0e709c5463caa7ea63ae9c5c9dac80f9"},
                "selection": selection,
                "counts": {"unavailable": 1},
            }
        )
    )
    (voiced / "unresolved-audio.json").write_text(
        json.dumps(
            {
                "chunk_ids": [bad],
                "action": "publish_unavailable",
                "selection_policy": "retry-retain-v1",
                "technical_failure_policy": POLICY,
                "pass": 2,
            }
        )
    )
    attempts = [
        {
            "chunk_id": bad,
            "pass": p,
            "attempt_seed": str(int.from_bytes(hashlib.sha256(f"{bad}:{p}".encode()).digest()[:8], "little")),
            "technical_failure_policy": POLICY,
            "selection_policy": "retry-retain-v1",
            "finished": True,
            "n_gen": 10,
            "samples": 0,
            "native_frames": 0,
            "eos_frame": 0,
            "audio_available": False,
            "asr_scored": False,
            "offset": None,
            "wer": None,
            "cer": None,
            "duration_s": None,
        }
        for p in range(3)
    ]
    pq.write_table(pa.Table.from_pylist(attempts), voiced / "selection-attempts.parquet")
    return prepared, voiced, bad, attempts


class NativeQuarantineTests(unittest.TestCase):
    def test_explicit_policy_quarantines_whole_conversation_and_preserves_strict_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared, voiced, _, _ = fixture(root)
            output = root / "output"
            command = [
                sys.executable,
                "-m",
                "antidoom.assemble_pool_audio",
                "--prepared",
                str(prepared),
                "--voiced",
                str(voiced),
                "--language",
                "en",
                "--output",
                str(output),
            ]
            strict = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(strict.returncode, 0)
            self.assertFalse(output.exists())
            result = subprocess.run(command + ["--technical-failure-policy", POLICY], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            published = pq.read_table(output / "voiced.parquet").to_pylist()
            self.assertEqual([row["conversation_id"] for row in published], ["keep"])
            with wave.open(io.BytesIO(published[0]["audio_chat"][0]["content"][0]["audio"])) as audio:
                self.assertEqual(audio.getnframes(), 512)
            contexts = [json.loads(line) for line in (output / "bench_text.jsonl").read_text().splitlines()]
            self.assertEqual([row["conv_id"] for row in contexts], ["keep"])
            quarantine = json.loads((output / "quarantined-conversations.jsonl").read_text())
            self.assertEqual(quarantine["context"]["user_turns"], ["Hello.", "On."])
            audit = json.loads((output / "assembly-audit.json").read_text())
            self.assertEqual(
                (audit["planned_conversations"], audit["conversations"], audit["quarantined_conversations"]), (2, 1, 1)
            )
            self.assertEqual((audit["native_clip_records"], audit["quarantined_synthesis_chunks"]), (3, 2))

    def test_missing_asr_for_nonzero_audio_is_not_eligible_for_quarantine(self):
        with tempfile.TemporaryDirectory() as directory:
            _, voiced, bad, attempts = fixture(Path(directory))
            attempts[0].update(samples=4410, native_frames=1, audio_available=True)
            pq.write_table(pa.Table.from_pylist(attempts), voiced / "selection-attempts.parquet")
            with self.assertRaisesRegex(ValueError, "three proven zero-code"):
                verified_unavailable(voiced, {bad})
