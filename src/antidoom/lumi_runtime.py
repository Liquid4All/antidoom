"""Lumi runtime shared by Lumi loop mining (lumi_mine) and Lumi FTPO (lumi_ftpo_train).

Lumi 350M is LFM2.5-350M with a LumiEncoder audio input, a MaskGIT depthformer audio output and LiquidCodec codes
(12 codebooks, end-of-audio code 2016), interleaved 6 text : 9 audio. Its checkpoint is a native liquid-omni-train
``model.pt`` (plus ``config.yaml``). The model code is liquid-omni-eval's (``LumiModel`` with the ``lfm25_350m_jp``
variant, ``ChatBuilder``, ``LFM3Processor``), the same pin assistant-eval's ``lumi-jp-audio`` backend uses
(``scripts/lumi/env.sh``).

Frame
-----
The SFT data is audio-etl export-v2, and a spoken reply is ONE assistant turn: the model writes ``<|mixed_start|>``
and continues interleaved in the same pass. There is no separate decision pass as in the LFM2-audio runtime that
``audio_mine`` reproduces::

    <|startoftext|><|im_start|>system\\n{system}<|im_end|>\\n
    <|im_start|>user\\n  [16 kHz log-mel]  <|im_end|>\\n
    <|im_start|>assistant\\n<|mixed_start|>  [text 6 : audio 9 ... <|text_end|> ... end-of-audio frame]  <|im_end|>\\n
    <|im_start|>assistant\\n<|tool_call_start|>[fn(a=...)]<|tool_call_end|><|im_end|>\\n   (also <pass>)
    <|im_start|>tool\\n[{"status": "ok"}]<|im_end|>\\n

User audio goes through the training-identical PyAV resampler (audio-etl ``normalize_audio``) to 16 kHz PCM16
before ``ChatBuilder.add_audio``. Generated assistant items (text ids and 12-code frames) are replayed as items,
never re-tokenized, so a mined context and its FTPO replay are the same token sequence.

``assistant_turn`` decodes one assistant turn exactly as ``LumiModel.generate(suppress_audio_out=True,
yield_audio_eos=True)`` does, one step at a time, so the miner can read the text logits and stop on a loop.
"""

from __future__ import annotations

import hashlib
import io
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VARIANT = "lfm25_350m_jp"
IM_END, AUDIO_START, TEXT_END, MIXED_START = 7, 128, 130, 131
TOOL_CALL_START = "<|tool_call_start|>"
N_CODEBOOKS = 12
AUDIO_EOA = 2016
AUDIO_IN_SR = 16_000
BYTES_PER_SAMPLE = 2


# ---------------------------------------------------------------------------------------------- checkpoint
def resolve_checkpoint(path: str | Path) -> Path:
    """``model.pt`` of a native Lumi checkpoint: the file, a directory holding it, or a run's ``final/``."""
    p = Path(path)
    for candidate in (p, p / "model.pt", p / "final" / "model.pt"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no Lumi model.pt at {path}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(checkpoint: str | Path, device: str = "cuda", dtype: Any = None, variant: str = VARIANT):
    """(model, proc) for a native checkpoint, as assistant-eval's lumi-jp-audio backend builds them."""
    import torch
    from liquid_omni_eval.models.lumi.chat import LFM3Processor
    from liquid_omni_eval.models.lumi.model import LumiModel
    from liquid_omni_eval.models.lumi.variants import VARIANTS

    v = VARIANTS[variant]
    if (v.im_end, v.audio_start, v.text_end, v.mixed_start) != (IM_END, AUDIO_START, TEXT_END, MIXED_START):
        raise ValueError(f"variant {variant} has other control ids than LFM2.5")
    model = LumiModel(variant=v).load_checkpoint(str(resolve_checkpoint(checkpoint)))
    model = model.to(device=device, dtype=dtype or torch.bfloat16).eval()
    # LFM2's short convolutions run as depthwise conv1d at every decode step; on ROCm MIOpen spends ~17 ms of CPU per
    # call on them. PyTorch's native kernels take ~1 ms (assistant-eval lumi-jp-audio, native_conv).
    torch.backends.cudnn.enabled = False
    return model, LFM3Processor(v)


# ---------------------------------------------------------------------------------------------- user audio
def normalize_audio(audio_bytes: bytes, target_rate: int = AUDIO_IN_SR) -> bytes:
    """Encoded audio -> raw signed 16-bit mono PCM at ``target_rate`` (audio-etl ``toolbox/export/audio.py``)."""
    import av

    if not audio_bytes:
        return b""
    out = bytearray()
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=target_rate)
    buffer_size = max(32_768, min(len(audio_bytes), 1 << 20))
    with av.open(io.BytesIO(audio_bytes), mode="r", buffer_size=buffer_size) as container:
        if not container.streams.audio:
            raise ValueError("Input contains no audio stream")
        stream = container.streams.audio[0]
        frames = [r for f in container.decode(stream) for r in resampler.resample(f)]
        frames += resampler.resample(None)
        for frame in frames:
            out.extend(memoryview(frame.planes[0])[: frame.samples * BYTES_PER_SAMPLE])
    return bytes(out)


def pcm16_wav(pcm: bytes, rate: int = AUDIO_IN_SR) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(BYTES_PER_SAMPLE)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def user_audio(path: str | Path) -> tuple[bytes, dict[str, Any]]:
    """The recording as a 16 kHz PCM16 wav, and the trace FTPO replay must reproduce."""
    raw = Path(path).read_bytes()
    pcm = normalize_audio(raw)
    if not pcm:
        raise ValueError(f"empty user audio: {path}")
    trace = {
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "pcm_samples": len(pcm) // BYTES_PER_SAMPLE,
        "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
        "prepared_rate": AUDIO_IN_SR,
    }
    return pcm16_wav(pcm), trace


# ---------------------------------------------------------------------------------------------- frame
def item_to_json(item: int | tuple[int, ...]) -> Any:
    return item if isinstance(item, int) else {"a": list(item)}


def item_from_json(value: Any) -> int | tuple[int, ...]:
    return tuple(value["a"]) if isinstance(value, dict) else int(value)


class Frame:
    """Builds the export-v2 frame on a liquid-omni-eval ``ChatBuilder`` (which starts with ``<|startoftext|>``)."""

    def __init__(self, proc, chat_builder: Callable | None = None) -> None:
        if chat_builder is None:
            from liquid_omni_eval.models.lumi.chat import ChatBuilder as chat_builder
        self.chat = chat_builder(proc)

    def text_turn(self, role: str, text: str) -> None:
        self.chat.add_text(f"<|im_start|>{role}\n{text}<|im_end|>\n")

    def user_audio(self, wav: bytes) -> None:
        self.chat.add_text("<|im_start|>user\n")
        self.chat.add_audio(wav)
        self.chat.add_text("<|im_end|>\n")

    def open_assistant(self) -> None:
        self.chat.add_text("<|im_start|>assistant\n")

    def add_items(self, items: list) -> None:
        if not items:
            return
        import torch

        self.chat.add_output([torch.tensor(i, dtype=torch.int).reshape(-1) for i in items])

    def close(self) -> None:
        self.chat.add_text("<|im_end|>\n")

    def assistant(self, items: list) -> None:
        self.open_assistant()
        self.add_items(items)
        self.close()


def embed_chat(model, chat) -> Any:
    """The prefill input embeddings ``LumiModel.generate`` builds (encoder, MLP, codebook and text embeddings)."""
    import torch
    from liquid_omni_eval.models.lumi.chat import LumiModality

    text, audio_in, audio_in_lens = chat["text"], chat["audio_in"], chat["audio_in_lens"]
    audio_out, modality_flag = chat["audio_out"], chat["modality_flag"]
    text_feats = model.lfm.model.embed_tokens(text.squeeze(0))
    d = text_feats.shape[1]
    b, length = modality_flag.shape
    if b != 1:
        raise ValueError("batched contexts are not supported")
    if audio_in_lens.numel():
        audio_list = audio_in.mT.split(audio_in_lens.tolist())
        padded = torch.nn.utils.rnn.pad_sequence(audio_list, batch_first=True).mT
        feats, feat_lens = model.encoder(padded, audio_in_lens)
        valid = torch.arange(feats.shape[2], device=feat_lens.device) < feat_lens.unsqueeze(1)
        audio_in_feats = model.mlp(feats.mT[valid])
    else:
        audio_in_feats = text_feats.new_zeros((0, d))
    if audio_out.shape[1] > 0:
        audio_out_feats = model.codebook_embedding(audio_out + model.codebook_offset).sum(0)
    else:
        audio_out_feats = text_feats.new_zeros((0, d))
    lfm_in = text_feats.new_zeros((b, length, d))
    lfm_in[modality_flag == LumiModality.AUDIO_IN] = audio_in_feats
    lfm_in[modality_flag == LumiModality.AUDIO_OUT] = audio_out_feats
    lfm_in[modality_flag == LumiModality.TEXT] = text_feats
    return lfm_in


# ---------------------------------------------------------------------------------------------- decoding
class Decoder:
    """Step-wise view of ``LumiModel.generate``: prefill, text logits, MaskGIT frames, item embeddings."""

    def __init__(self, model, audio_temperature: float, audio_top_k: int) -> None:
        self.model, self.audio_temperature, self.audio_top_k = model, audio_temperature, audio_top_k

    def prefill(self, chat):
        out = self.model.lfm.model(inputs_embeds=embed_chat(self.model, chat), use_cache=True)
        return out.last_hidden_state[0, -1], out.past_key_values

    def step(self, emb, cache):
        out = self.model.lfm.model(inputs_embeds=emb, use_cache=True, past_key_values=cache)
        return out.last_hidden_state[0, -1], out.past_key_values

    def text_logits(self, latent):
        logits = self.model.lfm.lm_head(latent).float()
        # assistant-eval generates with suppress_audio_out: no audio-only assistant turn exists in the training data
        logits[AUDIO_START] = -float("inf")
        return logits

    def audio_frame(self, latent) -> tuple[int, ...]:
        code = self.model.sample_audio_frame(latent, temperature=self.audio_temperature, top_k=self.audio_top_k)
        if bool((code == AUDIO_EOA).any()):
            return (AUDIO_EOA,) * N_CODEBOOKS
        return tuple(int(c) for c in code.tolist())

    def embed_text(self, tid: int):
        import torch

        token = torch.tensor([tid], device=self.model.codebook_offset.device)
        return self.model.lfm.model.embed_tokens(token).unsqueeze(0)

    def embed_frame(self, frame: tuple[int, ...]):
        import torch

        code = torch.tensor(frame, device=self.model.codebook_offset.device)
        return self.model.codebook_embedding(code + self.model.codebook_offset.squeeze()).sum(0, keepdim=True)[None]


@dataclass
class Turn:
    """One generated assistant turn: items in model order, and what the miner reads from its spoken text."""

    items: list = field(default_factory=list)
    kind: str = "text"  # speech | tool | pass | text | end
    budget: bool = False  # max_steps reached before <|im_end|>
    speech_ids: list[int] = field(default_factory=list)  # text ids after <|mixed_start|>
    speech_positions: list[int] = field(default_factory=list)  # their index in items
    logprobs: dict[int, list[tuple[str, float]]] = field(default_factory=dict)  # by speech-text index
    loop: dict[str, Any] | None = None

    @property
    def frames(self) -> int:
        return sum(not isinstance(i, int) for i in self.items)


def assistant_turn(
    dec,
    latent,
    cache,
    *,
    sample_text: Callable[[Any], int],
    top_logprobs: Callable[[Any], list[tuple[str, float]]],
    classify: Callable[[list], str],
    max_steps: int,
    n_text: int,
    n_audio: int,
    check_loop: Callable[[list[int]], dict | None] | None = None,
    check_every: int = 32,
) -> Turn:
    """Decode one assistant turn from a prefilled context, mirroring ``LumiModel.generate``.

    TEXT mode stops on ``<|im_end|>``; ``<|mixed_start|>`` starts the interleaved pass (n_text text tokens, n_audio
    frames, ...). ``<|text_end|>`` makes the rest audio up to the end-of-audio frame, after which the turn is TEXT
    again and ends at ``<|im_end|>``. Inside the interleaved text, ``<|im_end|>`` does not stop generation, as in
    ``generate``. ``check_loop`` sees the spoken text ids every ``check_every`` tokens and stops the turn on a hit.
    """
    turn = Turn()
    mode = "text"
    remaining, text_done = n_text, False
    audio_mode = False  # interleaved and currently on audio
    for _ in range(max_steps):
        if mode == "text" or not audio_mode:
            logits = dec.text_logits(latent)
            tid = sample_text(logits)
            if mode == "text" and tid == IM_END:
                turn.kind = classify(turn.items)
                return turn
            if mode == "interleaved":
                turn.logprobs[len(turn.speech_ids)] = top_logprobs(logits)
                turn.speech_positions.append(len(turn.items))
                turn.speech_ids.append(tid)
            turn.items.append(tid)
            emb = dec.embed_text(tid)
            if mode == "text" and tid == MIXED_START:
                mode, remaining, text_done, audio_mode = "interleaved", n_text, False, False
                latent, cache = dec.step(emb, cache)
                continue
            if mode == "interleaved" and tid == TEXT_END:
                text_done, audio_mode = True, True
            if mode == "interleaved" and check_loop and len(turn.speech_ids) % check_every == 0:
                hit = check_loop(turn.speech_ids)
                if hit:
                    turn.loop = hit
                    turn.kind = "speech"
                    return turn
        else:
            frame = dec.audio_frame(latent)
            turn.items.append(frame)
            emb = dec.embed_frame(frame)
            if frame[0] == AUDIO_EOA:
                mode, audio_mode = "text", False
        if mode == "interleaved" and not text_done:
            # InterleavedState.step: count down the current run, then switch modality
            remaining -= 1
            if remaining <= 0:
                audio_mode = not audio_mode
                remaining = n_audio if audio_mode else n_text
        latent, cache = dec.step(emb, cache)
    turn.budget = True
    turn.kind = classify(turn.items)
    return turn
