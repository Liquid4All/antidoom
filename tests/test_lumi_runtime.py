"""CPU checks of the Lumi turn decoder against liquid-omni-eval's InterleavedState semantics (no model needed)."""

import unittest

from antidoom.lumi_runtime import AUDIO_EOA, IM_END, MIXED_START, N_CODEBOOKS, TEXT_END, assistant_turn

TOOL = 900


class FakeDecoder:
    """Scripted text tokens and audio frames; records the modality of every decode position."""

    def __init__(self, texts, frames):
        self.texts, self.frames, self.calls = list(texts), list(frames), []

    def text_logits(self, latent):
        self.calls.append("T")
        return self.texts.pop(0)

    def audio_frame(self, latent):
        self.calls.append("A")
        return self.frames.pop(0)

    def embed_text(self, tid):
        return tid

    def embed_frame(self, frame):
        return frame

    def step(self, emb, cache):
        return None, None


def frame(code=1):
    return (code,) * N_CODEBOOKS


def run(dec, **kw):
    return assistant_turn(
        dec,
        None,
        None,
        sample_text=lambda logits: logits,  # the fake "logits" is the token
        top_logprobs=lambda logits: [("x", 0.0)],
        classify=lambda items: "speech" if items and items[0] == MIXED_START else "tool",
        max_steps=kw.pop("max_steps", 200),
        n_text=kw.pop("n_text", 2),
        n_audio=kw.pop("n_audio", 3),
        **kw,
    )


class AssistantTurnTest(unittest.TestCase):
    def test_tool_call_is_text_until_im_end(self):
        dec = FakeDecoder([TOOL, 5, 6, IM_END], [])
        turn = run(dec)
        self.assertEqual(turn.items, [TOOL, 5, 6])
        self.assertEqual(turn.kind, "tool")
        self.assertEqual(turn.speech_ids, [])
        self.assertFalse(turn.budget)

    def test_interleave_cadence_text_end_and_eoa(self):
        # mixed_start, then 2 text : 3 audio, text_end ends the text, audio runs to the end-of-audio frame,
        # after which the turn is text again and stops on <|im_end|>.
        texts = [MIXED_START, 10, 11, 12, TEXT_END, IM_END]
        frames = [frame(), frame(), frame(), frame(), frame(AUDIO_EOA)]
        dec = FakeDecoder(texts, frames)
        turn = run(dec)
        self.assertEqual(dec.calls, ["T", "T", "T", "A", "A", "A", "T", "T", "A", "A", "T"])
        self.assertEqual(turn.kind, "speech")
        self.assertEqual(turn.speech_ids, [10, 11, 12, TEXT_END])
        self.assertEqual(turn.speech_positions, [1, 2, 6, 7])
        self.assertEqual(turn.items[-1], frame(AUDIO_EOA))
        self.assertEqual(sorted(turn.logprobs), [0, 1, 2, 3])

    def test_im_end_inside_interleaved_text_does_not_stop(self):
        texts = [MIXED_START, IM_END, TEXT_END, IM_END]
        dec = FakeDecoder(texts, [frame(AUDIO_EOA)])
        turn = run(dec)
        self.assertEqual(turn.items, [MIXED_START, IM_END, TEXT_END, frame(AUDIO_EOA)])

    def test_eoa_before_text_end_returns_to_text_mode(self):
        texts = [MIXED_START, 10, 11, IM_END]
        dec = FakeDecoder(texts, [frame(AUDIO_EOA)])
        turn = run(dec)
        self.assertEqual(dec.calls, ["T", "T", "T", "A", "T"])
        self.assertEqual(turn.items, [MIXED_START, 10, 11, frame(AUDIO_EOA)])

    def test_loop_check_stops_turn(self):
        texts = [MIXED_START] + [20] * 8
        frames = [frame()] * 20
        dec = FakeDecoder(texts, frames)
        seen = []

        def check(ids):
            seen.append(len(ids))
            return {"hit": True} if len(ids) == 4 else None

        turn = run(dec, n_text=10, check_loop=check, check_every=2)
        self.assertEqual(seen, [2, 4])
        self.assertEqual(turn.loop, {"hit": True})
        self.assertEqual(turn.kind, "speech")
        self.assertEqual(len(turn.speech_ids), 4)

    def test_budget(self):
        dec = FakeDecoder([TOOL] + [5] * 10, [])
        turn = run(dec, max_steps=4)
        self.assertTrue(turn.budget)
        self.assertEqual(len(turn.items), 4)


if __name__ == "__main__":
    unittest.main()
