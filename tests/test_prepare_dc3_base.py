import json
import tempfile
import unittest
from pathlib import Path

from antidoom.prepare_dc3_base import CONTRACTS, prepare


class PrepareNativeTests(unittest.TestCase):
    def source(self, root, language):
        root.mkdir()
        _, n_audio, policy = CONTRACTS[language]
        (root / "config.json").write_text(json.dumps({"interleaved_n_text": 6, "interleaved_n_audio": n_audio}))
        (root / "interleave_policy.json").write_text(json.dumps({"interleave_policy": policy}))
        (root / "tokenizer_config.json").write_text(json.dumps({"chat_template": None, "added_tokens": [1, 2]}))
        (root / "chat_template.jinja").write_text("stale tool wrapper")
        (root / "model.safetensors").write_bytes(b"unmodified approved weights")
        (root / "audio").mkdir()
        (root / "audio/decoder.bin").write_bytes(b"unmodified frozen decoder")

    def test_each_language_preserves_weights_assets_and_native_template(self):
        for language in CONTRACTS:
            with self.subTest(language=language), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.source(root / "source", language)
                receipt = prepare(root / "source", root / "out", language)
                self.assertEqual((root / "out/model.safetensors").read_bytes(), b"unmodified approved weights")
                self.assertEqual((root / "out/audio/decoder.bin").read_bytes(), b"unmodified frozen decoder")
                self.assertEqual(receipt["prepared_template_sha256"], CONTRACTS[language][0])
                cfg = json.loads((root / "out/tokenizer_config.json").read_text())
                self.assertEqual(cfg["added_tokens"], [1, 2])
                self.assertEqual(cfg["chat_template"], (root / "out/chat_template.jinja").read_text())
                self.assertNotIn("tool_response_start", cfg["chat_template"])
                self.assertEqual(json.loads((root / "out/antidoom-preparation.json").read_text()), receipt)

    def test_wrong_language_policy_and_nonempty_destination_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.source(root / "source", "ja")
            with self.assertRaisesRegex(ValueError, "cadence"):
                prepare(root / "source", root / "out", "en")
            (root / "out").mkdir()
            (root / "out/keep").write_text("existing")
            with self.assertRaisesRegex(ValueError, "empty"):
                prepare(root / "source", root / "out", "ja")
            self.assertEqual((root / "out/keep").read_text(), "existing")


if __name__ == "__main__":
    unittest.main()
