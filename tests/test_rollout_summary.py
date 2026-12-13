import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class RolloutSummaryTest(unittest.TestCase):
    def run_summary(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text("".join(json.dumps({"conv_id": str(i), "condition": "clean"}) + "\n" for i in range(2)))
            output = root / "output"
            output.mkdir()
            (output / "generations-000.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            result = subprocess.run(
                [sys.executable, "scripts/audio/summarize_manifest.py", str(source), str(output)],
                capture_output=True,
                text=True,
            )
            summary = output / "summary.json"
            return result, json.loads(summary.read_text()) if summary.exists() else None

    def test_budget_and_failure_are_not_clean_completions(self):
        result, summary = self.run_summary(
            [
                {"conv_id": "0", "condition": "clean", "stopped": "speech_budget", "turns": []},
                {"conv_id": "1", "condition": "clean", "status": "failed"},
            ]
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(summary["counts"]["failed"], 1)
        self.assertEqual(summary["counts"]["speech_budget"], 1)
        self.assertEqual(summary["counts"]["loop"], 0)

    def test_missing_conversation_refuses_summary(self):
        result, summary = self.run_summary(
            [
                {"conv_id": "0", "condition": "clean", "turns": []},
            ]
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIsNone(summary)
        self.assertIn("rollout coverage 1/2", result.stderr)

    def test_framing_only_speech_counts_as_empty(self):
        result, summary = self.run_summary(
            [
                {
                    "conv_id": "0",
                    "condition": "clean",
                    "turns": [{"passes": [{"kind": "speech", "text": "<|text_end|><|im_end|>"}]}],
                },
                {
                    "conv_id": "1",
                    "condition": "clean",
                    "turns": [{"passes": [{"kind": "speech", "text": "はい。<|text_end|>"}]}],
                },
            ]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(summary["counts"]["empty_spoken_text"], 1)
        self.assertEqual(summary["conditions"]["clean"]["empty_speech_passes"], 1)
        self.assertEqual(summary["counts"]["spoken_characters"], 3)
