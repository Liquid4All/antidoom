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


class VoicePoolTests(unittest.TestCase):
    def test_english_multiple_parts_reassemble_one_logical_user_turn(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared, voiced = root / "prepared", root / "voiced"
            (prepared / "manifest").mkdir(parents=True)
            (voiced / "clips").mkdir(parents=True)
            (prepared / "pool.jsonl").write_text(json.dumps({"conv_id": "c", "user_turns": ["First.  Second."]}) + "\n")
            manifest, clips = [], []
            for index, target in enumerate(["First.  ", "Second."]):
                row = {
                    "chunk_id": str(index),
                    "conversation_id": "c",
                    "turn_index": 0,
                    "part_index": index,
                    "text": target.strip(),
                    "target_text": target,
                }
                manifest.append(row)
                wav = io.BytesIO()
                with wave.open(wav, "wb") as audio:
                    audio.setnchannels(1)
                    audio.setsampwidth(2)
                    audio.setframerate(44100)
                    audio.writeframes(bytes([index + 1, 0]) * 4410)
                clips.append({**row, "audio": wav.getvalue()})
            pq.write_table(pa.Table.from_pylist(manifest), prepared / "manifest/m.parquet")
            pq.write_table(pa.Table.from_pylist(list(reversed(clips))), voiced / "clips/m.parquet")
            output = root / "assembled"
            result = subprocess.run(
                [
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
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            row = pq.read_table(output / "voiced.parquet").to_pylist()[0]
            self.assertEqual(len(row["audio_chat"]), 1)
            with wave.open(io.BytesIO(row["audio_chat"][0]["content"][0]["audio"])) as audio:
                self.assertEqual(audio.getnframes(), 8820)
                self.assertEqual(audio.readframes(8820), b"\x01\x00" * 4410 + b"\x02\x00" * 4410)

    def test_user_only_routing_and_exact_audio_reconciliation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pool, bank = root / "pool", root / "bank"
            (pool / "accepted").mkdir(parents=True)
            bank.mkdir()
            rows = [
                {
                    "conversation_id": f"case{i}",
                    "system": f"PRIVATE SYSTEM {i}",
                    "callee": ["PRIVATE EVENT"],
                    "user_turns": [f"Request {i}", f"Follow-up {i}"],
                    "family": "story",
                    "shape": "long_conversation",
                }
                for i in range(3)
            ]
            pq.write_table(pa.Table.from_pylist(rows), pool / "accepted/data.parquet")
            pq.write_table(
                pa.Table.from_pylist(
                    [{"voice_id": f"voice{i}", "pool": "user", "frames_per_weight": 1.0} for i in range(1270)]
                ),
                bank / "bank.parquet",
            )
            prepared = root / "prepared"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "antidoom.pool_voice_manifest",
                    "--pool",
                    str(pool),
                    "--bank",
                    str(bank),
                    "--language",
                    "ja",
                    "--split",
                    "selection",
                    "--output",
                    str(prepared),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            manifest = pq.read_table(prepared / "manifest.parquet").to_pylist()
            self.assertEqual(len(manifest), 6)
            for i in range(3):
                turns = [row for row in manifest if row["conversation_id"] == f"case{i}"]
                self.assertEqual(len({row["voice_id"] for row in turns}), 1)
                self.assertEqual([row["text"] for row in turns], rows[i]["user_turns"])
            self.assertTrue(all(row["role"] == "user" for row in manifest))
            wav = io.BytesIO()
            with wave.open(wav, "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(24000)
                handle.writeframes(bytes(9600))
            voiced = root / "voiced" / "part00"
            voiced.mkdir(parents=True)
            pq.write_table(
                pa.Table.from_pylist([{**row, "audio": wav.getvalue()} for row in reversed(manifest)]),
                voiced / "shard_0.parquet",
            )
            output = root / "assembled"
            command = [
                sys.executable,
                "-m",
                "antidoom.assemble_pool_audio",
                "--prepared",
                str(prepared),
                "--voiced",
                str(voiced.parent),
                "--language",
                "ja",
                "--output",
                str(output),
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            result = pq.read_table(output / "voiced.parquet").to_pylist()
            self.assertEqual(len(result), 3)
            self.assertEqual([turn["content"][0]["text"] for turn in result[0]["text_chat"]], rows[0]["user_turns"])
            contexts = [json.loads(line) for line in (output / "bench_text.jsonl").read_text().splitlines()]
            self.assertEqual(contexts[0]["system"], rows[0]["system"])
            self.assertEqual(contexts[0]["callee"], rows[0]["callee"])
            self.assertEqual(contexts[0]["split"], "selection")
            damaged = [{**row, "audio": wav.getvalue()} for row in manifest]
            damaged[0]["text"] = "CHANGED"
            pq.write_table(pa.Table.from_pylist(damaged), voiced / "shard_0.parquet")
            command[-1] = str(root / "rejected")
            failure = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(failure.returncode, 0)
            self.assertIn("source text changed", failure.stderr)
            self.assertFalse((root / "rejected").exists())


if __name__ == "__main__":
    unittest.main()
