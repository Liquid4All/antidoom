import tempfile
import unittest
from pathlib import Path

from antidoom.audio_protocol import AudioProtocol, bind_run


class ProtocolTests(unittest.TestCase):
    def test_resume_refuses_changed_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            receipt = Path(directory) / "identity.json"
            first = bind_run(receipt, {"weights": "a", "audio": "b"})
            self.assertEqual(first, bind_run(receipt, {"audio": "b", "weights": "a"}))
            with self.assertRaisesRegex(ValueError, "fresh output"):
                bind_run(receipt, {"weights": "new", "audio": "b"})

    def test_plain_tool_payload_keeps_results(self):
        payload = '[{"current_temperature":20,"target_temperature":22}]'
        self.assertEqual(AudioProtocol().tool_text(payload), payload)
        with self.assertRaises(ValueError):
            AudioProtocol(audio_top_k=0)


if __name__ == "__main__":
    unittest.main()
