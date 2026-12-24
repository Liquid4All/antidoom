"""One conversation (data/audio_rollout_protocol.json, also in assistant-data-gen's tests/data) through the miner, the
trainer's context and the bench replay: a tool call, speech, an 11.6 ms clip and a turn that ends on its eighth
result. Stand-ins replace liquid-audio, the model's sampling and the server."""

import json
import sys
import types
from pathlib import Path

import pytest
import replay_srv
import soundfile as sf
import torch

from antidoom.audio_ftpo_train import ContextBuilder
from antidoom.audio_mine import AUDIO_EOS, Rollout, Segment
from antidoom.audio_protocol import TOOL_RESULT, AudioProtocol, add_user_audio
from antidoom.config import GenerationConfig, load_config

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads((ROOT / "tests/data/audio_rollout_protocol.json").read_text())
HOP = 160
FRAME = [7] * 8


class Tokenizer:
    """A token per character, and one per special token."""

    SPECIAL = ("<|im_end|>", "<|mixed_start|>", "<|tool_call_start|>", "<|tool_call_end|>", "<|text_end|>")

    def convert_tokens_to_ids(self, token):
        return self.SPECIAL.index(token)

    def encode(self, text, add_special_tokens=False):
        return [ord(c) + 10 for c in text]

    def decode(self, ids):
        return "".join(self.SPECIAL[i] if i < 10 else chr(i - 10) for i in ids)


class Chat:
    """liquid_audio.ChatState's calls, recorded as (role, content)."""

    def __init__(self, proc):
        self.proc, self.turns = proc, []
        self.text = torch.zeros((1, 0), dtype=torch.long)
        self.audio_out = torch.zeros((8, 0), dtype=torch.long)

    def new_turn(self, role):
        self.turns.append((role, []))

    def add_text(self, text):
        self.turns[-1][1].append(text)

    def add_audio(self, wave, rate):
        assert rate == 16_000
        self.turns[-1][1].append(("audio", wave.shape[1]))

    def append(self, text, audio_out, modality_flag):
        self.turns[-1][1].append((text.tolist(), audio_out.tolist(), modality_flag.tolist()))

    def end_turn(self):
        pass


@pytest.fixture(autouse=True)
def liquid_audio(monkeypatch):
    stub = types.SimpleNamespace(ChatState=Chat, LFMModality=types.SimpleNamespace(TEXT=1, AUDIO_OUT=3))
    monkeypatch.setitem(sys.modules, "liquid_audio", stub)


PROC = types.SimpleNamespace(text=Tokenizer(), audio=types.SimpleNamespace(hop_length=HOP))
MODEL = types.SimpleNamespace(codebooks=8)


class Scripted(Rollout):
    """The golden conversation's model: it calls and speaks as written, and keeps the context it was given."""

    def __init__(self, protocol):
        super().__init__(MODEL, PROC, GenerationConfig(), 4096, protocol)
        self.replies = []
        for turn in GOLDEN["turns"]:
            self.replies += [("tool", self.text(f"[{call}]")) for call in turn["calls"]]
            if turn["speech"] is not None:
                spoken = self.text(turn["speech"])
                self.replies += [("speech", Segment([("T", 1)])), Segment([*spoken.items, ("A", FRAME)])]

    def text(self, text):
        return Segment([("T", t) for t in self.tok.encode(text)])

    def decision(self, chat):
        self.chat = chat
        return self.replies.pop(0)

    def speech(self, chat):
        return self.replies.pop(0), {}, None


def _row(tmp_path):
    wavs = []
    for i, turn in enumerate(t for t in GOLDEN["turns"] if t["opens_on"] == "user"):
        wavs.append(str(tmp_path / f"t{i}.wav"))
        sf.write(wavs[-1], [0.1] * turn["samples_16k"], 16_000)
    events = [t["text"] for t in GOLDEN["turns"] if t["opens_on"] == "callee"]
    return {"conv_id": "c", "group": "g", "condition": "clean", "system": GOLDEN["system"], "callee": events,
            "wavs": wavs}


def _heard(tool=TOOL_RESULT):
    """What the model is given in each turn it does not write, by role."""
    turns = [("system", GOLDEN["system"])]
    for t in GOLDEN["turns"]:
        turns.append(("system", t["text"]) if t["opens_on"] == "callee" else ("user", ("audio", max(t["samples_16k"], 2 * HOP))))
        turns += [("tool", tool)] * len(t["calls"])
    return turns


def test_the_shared_protocol_is_the_default_and_the_config():
    protocol = AudioProtocol().to_dict()
    assert {k: protocol[k] for k in GOLDEN["protocol"]} == GOLDEN["protocol"]
    assert GOLDEN["tool_result"] == TOOL_RESULT
    config = load_config(ROOT / "configs/audio_amd.yaml")
    assert config.audio_protocol == AudioProtocol()
    assert config.generation.temperature == 0.1


@pytest.mark.parametrize("tool_format", ["plain", "wrapped"])
def test_mining_follows_the_protocol_and_training_rebuilds_its_context(tmp_path, tool_format):
    protocol = AudioProtocol(tool_format=tool_format)
    miner = Scripted(protocol)
    mined = {}

    def keep(turns):
        mined["turns"] = json.loads(json.dumps(turns))
        return turns

    row = _row(tmp_path)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("antidoom.audio_mine._strip", keep)
        result, pair = miner.run(row)
    assert (result["loop"], result["stopped"], pair) == (False, "tool_rounds", None)
    # Every scripted reply was asked for, and none after the eighth result.
    assert miner.replies == []
    given = [(role, content[0]) for role, content in miner.chat.turns if role != "assistant"]
    assert given == _heard(protocol.tool_text(TOOL_RESULT))
    assert miner.chat.turns[-1][0] == "tool"

    prefix = [20, {"a": FRAME}, 21]
    rebuilt = ContextBuilder(MODEL, PROC, protocol).build(
        {"system": row["system"], "context_turns": mined["turns"], "prefix": prefix})
    assert rebuilt.turns[:-1] == miner.chat.turns
    assert rebuilt.turns[-1] == ("assistant", [([[20, 21]], [[7]] * 8, [1, 3, 1])])


def _chunk(text=None, samples=0, finish=None):
    delta = {"content": text} if text else {}
    if samples:
        delta["audio"] = {"data": replay_srv.base64.b64encode(b"\0\0" * samples).decode()}
    return f"data: {json.dumps({'choices': [{'delta': delta, 'finish_reason': finish}]})}\n".encode()


class Response(list):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


def test_the_bench_replay_follows_the_protocol(tmp_path, monkeypatch):
    passes, sent = [], []
    for turn in GOLDEN["turns"]:
        passes += [f"[{call}]" for call in turn["calls"]]
        if turn["speech"] is not None:
            passes += ["<|mixed_start|>", (turn["speech"],)]

    def urlopen(request, timeout):
        sent.extend(json.loads(request.data)["messages"])
        reply = passes.pop(0)
        spoken = isinstance(reply, tuple)
        return Response([_chunk(reply[0] if spoken else reply, 24_000 if spoken else 0), _chunk(finish="stop"),
                         b"data: [DONE]\n"])

    monkeypatch.setattr(replay_srv.urllib.request, "urlopen", urlopen)
    result = replay_srv.run_conv(1, _row(tmp_path), GOLDEN["system"])
    assert (result["loop"], result["stopped"], passes) == (False, "tool_rounds", [])
    assert result["protocol"] == AudioProtocol().to_dict()
    given = [(m["role"], m["content"] if isinstance(m["content"], str) else "audio") for m in sent]
    # The eighth result is never sent: only a ninth decision would read it.
    assert given == [(role, c if isinstance(c, str) else "audio") for role, c in _heard()][:-1]


@pytest.mark.parametrize("tail", [[], [b"data: [DONE]\n"], [_chunk(finish="stop")]])
def test_a_stream_cut_short_is_an_error(monkeypatch, tail):
    monkeypatch.setattr(replay_srv.urllib.request, "urlopen", lambda *a, **k: Response([_chunk("hi"), *tail]))
    with pytest.raises(RuntimeError, match="closing chunk"):
        replay_srv.stream(1, {"modalities": ["text"], "max_tokens": 9})


def test_user_audio_is_resampled_then_padded():
    chat = Chat(PROC)
    chat.new_turn("user")
    for samples, rate in ((512, 44_100), (32_000, 16_000)):
        add_user_audio(chat, torch.ones(1, samples), rate)
    assert chat.turns[0][1] == [("audio", 320), ("audio", 32_000)]
    with pytest.raises(ValueError, match="nonempty"):
        add_user_audio(chat, torch.ones(1, 0), 16_000)


def test_the_protocol_refuses_what_it_does_not_run():
    for bad in ({"version": 3}, {"tool_format": "xml"}, {"max_tool_rounds": 0}, {"audio_top_k": 0}):
        with pytest.raises(ValueError):
            AudioProtocol(**bad)


class SpeakingModel:
    """Text ids and audio frames in a fixed order, through the calls `Rollout.speech` makes."""

    def __init__(self, text, frames):
        self.conf = types.SimpleNamespace(interleaved_n_text=2, interleaved_n_audio=3)
        self.codebooks, self.codebook_offsets = 8, torch.zeros(8, dtype=torch.long)
        self.text, self.frames = list(text), list(frames)

    def audio_embedding(self, codes):
        return torch.zeros(8, 4)


def test_after_the_audio_ends_the_reply_is_text_only():
    model = SpeakingModel([20, 21, 22, 23, 24, 25, 0], [FRAME, [AUDIO_EOS, *[1] * 7]])
    roll = Rollout(model, PROC, GenerationConfig(), 50, AudioProtocol())
    roll.n_logprobs = 1
    roll._prefill = lambda chat: (None, None)
    roll._step = lambda emb, cache: (None, None)
    roll._embed_text = lambda tid: None
    roll._text_logits = lambda hidden: torch.zeros(200)
    roll._sample_text = lambda logits: model.text.pop(0)
    roll._audio_frame = lambda hidden: torch.tensor(model.frames.pop(0))
    roll._loop = lambda seg: None
    roll.tok.convert_ids_to_tokens = lambda ids: [str(i) for i in ids]
    seg, _, found = roll.speech(None)
    assert found is None
    assert [k for k, _ in seg.items] == ["T", "T", "A", "A", "T", "T", "T", "T"]
    assert seg.items[3] == ("A", [AUDIO_EOS] * 8)


def test_audio_is_sampled_and_only_the_first_codebook_can_end_it():
    class Embedding:
        def get_logits(self, hidden):
            logits = torch.zeros(AUDIO_EOS + 1)
            logits[[AUDIO_EOS, 3, 4, 5]] = torch.tensor([9.0, 8.9, 8.8, 8.7])
            return logits

        def __call__(self, code):
            return torch.zeros(1, 4)

    model = types.SimpleNamespace(
        codebooks=8, depthformer_dim=4, depth_linear=lambda h: torch.zeros(32), depth_embeddings=[Embedding()] * 8,
        depthformer=types.SimpleNamespace(forward_cached=lambda x, cache: (x, cache)))
    torch.manual_seed(0)
    roll = Rollout(model, PROC, GenerationConfig(), 1, AudioProtocol())
    frames = torch.stack([roll._audio_frame(None) for _ in range(60)])
    assert len(set(frames[:, 0].tolist())) == 4 and AUDIO_EOS in frames[:, 0]
    assert AUDIO_EOS not in frames[:, 1:]
