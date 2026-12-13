import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


class SplitTests(unittest.TestCase):
    def test_shared_sources_and_profiles_never_cross_split_boundaries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for language in ("en", "ja"):
                source = root / language
                source.mkdir()
                rows = []
                for i in range(100):
                    system = f"You are Claire.\n# User\n## Basic\n{language} driver {i // 2}\n\n## Preferences\nWarm.\n\nBe Claire."
                    rows.append(
                        {
                            "conversation_id": str(i),
                            "assistant_name": "claire",
                            "conversations" if language == "en" else "conversations_translated": [
                                {"role": "system", "content": system},
                                {"role": "user", "content": f"Hello {i}"},
                            ],
                        }
                    )
                if language == "ja":
                    en_rows = pq.read_table(root / "en" / "data.parquet").to_pylist()
                    for row, english in zip(rows, en_rows, strict=True):
                        row["conversations"] = english["conversations"]
                    rows[0]["conversations"] = en_rows[2]["conversations"]
                pq.write_table(pa.Table.from_pylist(rows), source / "data.parquet")
            outputs = [
                root / (language + "-" + split) for language in ("en", "ja") for split in ("train", "selection", "test")
            ]
            for i, language in enumerate(("en", "ja")):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "antidoom.prepare_dc3_corpus",
                        "--source",
                        str(root / language),
                        "--anchor-source",
                        str(root / ("ja" if language == "en" else "en")),
                        "--language",
                        language,
                        "--outputs",
                        *map(str, outputs[i * 3 : i * 3 + 3]),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            assignments = {}
            families = {}
            for output in outputs:
                for row in pq.read_table(output / "data.parquet").to_pylist():
                    assignments[row["language"], row["conversation_id"]] = row["split"]
                    families.setdefault(row["source_family"], set()).add(row["split"])
            self.assertEqual(len(assignments), 200)
            self.assertTrue(all(len(values) == 1 for values in families.values()))
            self.assertEqual(set(assignments.values()), {"train", "selection", "test"})
            for i in range(100):
                self.assertEqual(assignments["en", str(i)], assignments["ja", str(i)])
                self.assertEqual(assignments["en", str(i)], assignments["en", str(i ^ 1)])
            self.assertTrue(json.loads((outputs[0] / "split-audit.json").read_text())["source_family_disjoint"])

    def test_compact_ids_and_nested_ancestry_link_distinct_smarthome_files(self):
        from antidoom.prepare_dc3_corpus import rows

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            roots = [root / "main", root / "topup"]
            for source in roots:
                source.mkdir()
            common = {"conversations": [{"role": "system", "content": "You are Claire."}]}
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            **common,
                            "id": "compact-1",
                            "source": json.dumps({"original": {"sampling_base_id": "original-family"}}),
                        }
                    ]
                ),
                roots[0] / "part.parquet",
            )
            pq.write_table(
                pa.Table.from_pylist(
                    [{**common, "conversation_id": "native-2", "sampling_base_id": "original-family"}]
                ),
                roots[1] / "part.parquet",
            )
            projected = list(rows(roots, "en"))
            self.assertEqual([row[0]["conversation_id"] for row in projected], ["compact-1", "native-2"])
            outputs = [root / split for split in ("train", "selection", "test")]
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "antidoom.prepare_dc3_corpus",
                    "--source",
                    *map(str, roots),
                    "--language",
                    "en",
                    "--outputs",
                    *map(str, outputs),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            stored = [row for out in outputs for row in pq.read_table(out / "data.parquet").to_pylist()]
            self.assertEqual(len(stored), 2)
            self.assertEqual(len({row["source_family"] for row in stored}), 1)
            self.assertEqual(len({row["split"] for row in stored}), 1)


if __name__ == "__main__":
    unittest.main()
