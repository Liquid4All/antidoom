import io
import unittest
import wave

from antidoom.english_tts_parts import join_wavs, split_text


class EnglishPartsTest(unittest.TestCase):
    def test_unicode_and_whitespace_survive_engine_bounded_split(self):
        text = ("  Please explain cafés and 蓮 flowers.\n" * 60) + "Final question?  "
        parts = split_text(text)
        self.assertGreater(len(parts), 1)
        self.assertEqual("".join(parts), text)
        self.assertTrue(all(len(p.encode()) <= 488 and len(p) <= 320 for p in parts))

    def test_pcm_join_preserves_order_without_inserted_samples(self):
        def clip(frames):
            output = io.BytesIO()
            with wave.open(output, "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(44100)
                audio.writeframes(frames)
            return output.getvalue()

        first, second = b"\x01\x00" * 100, b"\x02\x00" * 200
        with wave.open(io.BytesIO(join_wavs([clip(first), clip(second)]))) as audio:
            self.assertEqual(audio.getnframes(), 300)
            self.assertEqual(audio.readframes(300), first + second)
