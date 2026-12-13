import json
import tempfile
import unittest
from pathlib import Path

from antidoom.audio_protocol import AudioProtocol, bind_run
from antidoom.collect_audio_pairs import collect


class CollectPairsTests(unittest.TestCase):
    def phase(self, path, condition, model="base", split="train"):
        path.mkdir()
        protocol = AudioProtocol().to_dict()
        identity = dict(
            model=model,
            model_weights_sha256="weights",
            input_sha256=condition,
            config_sha256="config",
            protocol=protocol,
            temperature=0.1,
            max_steps=4096,
        )
        fingerprint = bind_run(path / "identity-000.json", identity)
        row = dict(
            key=f"conv|{condition}",
            conv_id="conv",
            condition=condition,
            split=split,
            model=model,
            protocol=protocol,
            temperature=0.1,
            fingerprint=fingerprint,
            loop=True,
            pair=True,
            multi_chosen_id=[2],
            context_turns=[{"passes": [{"kind": "decision"}]}],
        )
        for name in ("generations-000.jsonl", "ftpo_pairs-000.jsonl"):
            (path / name).write_text(json.dumps(row) + "\n")
        (path / "summary.json").write_text(json.dumps(dict(coverage_exact=True, counts=dict(rows=1, failed=0))))

    def test_complementary_conditions_keep_both_preferences(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.phase(root / "first", "clean")
            self.phase(root / "rest", "reverb")
            (root / "collected").mkdir()
            report = collect([root / "first", root / "rest"], root / "collected")
            self.assertEqual(report["pairs"], 2)
            self.assertEqual(len((root / "collected/ftpo_pairs-000.jsonl").read_text().splitlines()), 2)

    def test_mixed_bases_heldout_and_overlapping_phases_are_refused(self):
        for change, expected in [
            ({"model": "other"}, "differ in model"),
            ({"split": "test"}, "non-training"),
            ({"condition": "clean"}, "overlap"),
        ]:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.phase(root / "first", "clean")
                self.phase(root / "rest", **{"condition": "reverb", **change})
                with self.assertRaisesRegex(ValueError, expected):
                    collect([root / "first", root / "rest"], root / "collected")

    def test_uncommitted_pair_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.phase(root / "first", "clean")
            self.phase(root / "rest", "reverb")
            path = root / "rest/generations-000.jsonl"
            row = json.loads(path.read_text())
            row["pair"] = False
            path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "committed generation"):
                collect([root / "first", root / "rest"], root / "collected")

    def test_native_boundary_is_per_turn_and_includes_previous_context_turns(self):
        for tool_counts, kept in [([7], 2), ([4, 4], 2), ([8], 1), ([8, 0], 1)]:
            with self.subTest(tool_counts=tool_counts), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.phase(root / "first", "clean")
                self.phase(root / "rest", "reverb")
                path = root / "rest/ftpo_pairs-000.jsonl"
                row = json.loads(path.read_text())
                row["context_turns"] = [{"passes": [{"kind": "tool"}] * n} for n in tool_counts]
                path.write_text(json.dumps(row) + "\n")
                report = collect([root / "first", root / "rest"], root / "collected")
                self.assertEqual(report["raw_pairs"], 2)
                self.assertEqual(report["pairs"], kept)
                self.assertEqual(len(report["excluded"]), 2 - kept)
                written = (root / "collected/ftpo_pairs-000.jsonl").read_text().splitlines()
                self.assertEqual(len(written), kept)
                if kept == 1:
                    self.assertEqual(report["excluded"][0]["key"], row["key"])
                    self.assertEqual(json.loads(written[0])["condition"], "clean")
