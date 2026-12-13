import json
import tempfile
import unittest
from pathlib import Path

from antidoom.prepare_smarthome_base import prepare


class PreparedEnglishTests(unittest.TestCase):
    def test_template_repair_keeps_approved_weights_and_audio_assets_byte_identical(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            (source / "config.json").write_text(json.dumps({"interleaved_n_text": 6, "interleaved_n_audio": 12}))
            (source / "interleave_policy.json").write_text(
                json.dumps({"interleave_policy": "fixed-6-12@1+const-lead@1;k=2"})
            )
            (source / "model.safetensors").write_bytes(b"approved model weights")
            (source / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))
            (source / "audio_detokenizer").mkdir()
            (source / "audio_detokenizer" / "model.safetensors").write_bytes(b"frozen audio weights")
            (source / "chat_template.jinja").write_text(
                "{{ bos_token }}{% for row in messages %}<|im_start|>{{ row.role }}\n"
                "{% if row.role == 'tool' %}<|tool_response_start|>{{ row.content }}<|tool_response_end|>"
                "{% else %}{{ row.content }}{% endif %}<|im_end|>\n{% endfor %}"
                "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
            )
            output = root / "prepared"
            report = prepare(source, output)
            self.assertTrue(report["rendered_training_frame_equal"])
            self.assertEqual((output / "model.safetensors").read_bytes(), b"approved model weights")
            self.assertEqual((output / "audio_detokenizer" / "model.safetensors").read_bytes(), b"frozen audio weights")
            for name in ("config.json", "interleave_policy.json"):
                self.assertEqual((source / name).read_bytes(), (output / name).read_bytes())
            config = json.loads((output / "tokenizer_config.json").read_text())
            self.assertEqual(config["tokenizer_class"], "PreTrainedTokenizerFast")
            self.assertEqual(config["chat_template"], (output / "chat_template.jinja").read_text())
            self.assertNotIn("<|tool_response_start|>", config["chat_template"])
            self.assertIn("<|tool_response_start|>", (source / "chat_template.jinja").read_text())
            with self.assertRaisesRegex(ValueError, "empty"):
                prepare(source, output)


if __name__ == "__main__":
    unittest.main()
