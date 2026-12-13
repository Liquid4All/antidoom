import json
import tempfile
import unittest
from pathlib import Path

from antidoom.select_rest_budget import select


class RestBudgetTests(unittest.TestCase):
    def fixture(self, source, *, split="train", n_conditions=3, reverse=False):
        (source / "wav").mkdir(parents=True)
        data, contexts = [], []
        for shape in ["base", "long_profile", "long_utterance", "long_conversation", "all_long"]:
            for family in ["song", "story"]:
                for event in [False, True]:
                    for sample in range(2):
                        cid = f"{shape}-{family}-{event}-{sample}"
                        contexts.append(dict(conv_id=cid, system=f"context {cid}", split=split))
                        for condition in ["clean", "phone", "slow"][:n_conditions]:
                            data.append(
                                dict(
                                    conv_id=cid,
                                    source=shape,
                                    group=family,
                                    callee=["incoming"] if event else [],
                                    condition=condition,
                                    split=split,
                                    wavs=[f"/parent/{cid}-{condition}.wav"],
                                )
                            )
        if reverse:
            data.reverse()
        (source / "wav/manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in data))
        (source / "bench_text.jsonl").write_text("".join(json.dumps(row) + "\n" for row in contexts))
        return data

    def test_bounded_subset_retains_complete_contexts_and_is_order_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = self.fixture(root / "forward")
            self.fixture(root / "reverse", reverse=True)
            first = select(root / "forward", root / "a", 24)
            select(root / "reverse", root / "b", 24)
            a = json.loads((root / "a/selection-audit.json").read_text())
            b = json.loads((root / "b/selection-audit.json").read_text())
            self.assertEqual(a["selected_ids"], b["selected_ids"])
            self.assertEqual(len(a["selected_ids"]), 24)
            self.assertEqual(first["rows"], 72)
            actual = [json.loads(line) for line in (root / "a/wav/manifest.jsonl").read_text().splitlines()]
            self.assertEqual(actual, [row for row in original if row["conv_id"] in a["selected_ids"]])
            self.assertTrue(all(row["selected"] for row in a["strata"]))
            self.assertEqual(len((root / "a/bench_text.jsonl").read_text().splitlines()), 24)

    def test_heldout_and_incomplete_complementary_inputs_are_refused(self):
        for options, message in [({"split": "selection"}, "held-out"), ({"n_conditions": 2}, "three-condition")]:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.fixture(root / "input", **options)
                with self.assertRaisesRegex(ValueError, message):
                    select(root / "input", root / "out", 24)
