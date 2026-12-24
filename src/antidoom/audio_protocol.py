"""The rollout protocol: how a conversation with an LFM2.5-Audio model is run, turn by turn.

Mining, training and the loop bench read the same `AudioProtocol`, and assistant-data-gen's loop eval names
its version, tool format and tool rounds, so a pair is trained on the context the model is later scored in.
Its version rises with any change to the rules:

- A turn opens on a system event or a spoken user line, and the model's own replies, audio included, stay in
  the context.
- A tool call is answered with `tool_text(TOOL_RESULT)`. A turn ends right after its `max_tool_rounds`-th
  result: no further decision is asked for, and the conversation ends there.
- User audio is resampled to 16 kHz, then a clip shorter than two mel hops is padded to that length.
- Audio frames are sampled at `audio_temperature` and `audio_top_k`. Only the first codebook can end the
  audio; the rest of the reply is then text.

This module imports only the standard library at load, so the bench can read it without torch.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = 4
TOOL_RESULT = '[{"status": "ok"}]'
SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class AudioProtocol:
    version: int = PROTOCOL_VERSION
    # "plain" sends a tool result as its JSON; "wrapped" puts it between the tool response markers. It must be
    # the format the checkpoint was trained on.
    tool_format: str = "plain"
    max_tool_rounds: int = 8
    # llama-liquid-audio-server's own.
    audio_temperature: float = 0.8
    audio_top_k: int = 4

    def __post_init__(self) -> None:
        if self.version != PROTOCOL_VERSION:
            raise ValueError(f"audio protocol version {self.version} is not {PROTOCOL_VERSION}, which this code runs")
        if self.tool_format not in ("plain", "wrapped"):
            raise ValueError(f"tool_format must be plain or wrapped, not {self.tool_format!r}")
        if self.max_tool_rounds < 1 or self.audio_temperature <= 0 or self.audio_top_k < 1:
            raise ValueError("max_tool_rounds, audio_temperature and audio_top_k must be positive")

    def tool_text(self, payload: str) -> str:
        if self.tool_format == "wrapped":
            return f"<|tool_response_start|>{payload}<|tool_response_end|>"
        return payload

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def add_user_audio(chat: Any, wave: Any, sample_rate: int) -> None:
    """Add a mono clip `[1, samples]` to `chat` as the native frontend prepares it."""
    import torch
    import torchaudio

    if wave.ndim != 2 or wave.shape[0] != 1 or wave.shape[1] == 0:
        raise ValueError("expected nonempty mono user audio")
    wave = torchaudio.functional.resample(wave, sample_rate, SAMPLE_RATE)
    missing = 2 * int(chat.proc.audio.hop_length) - wave.shape[1]
    if missing > 0:
        wave = torch.nn.functional.pad(wave, (0, missing))
    chat.add_audio(wave, SAMPLE_RATE)


def use_independent_audio_lengths(model: Any) -> None:
    """Keep the audio encoder from talking to other ranks.

    The Conformer all-reduces its input length on every prefill once a process group exists. Training ranks
    prefill different numbers of contexts, so one would wait in the encoder while another reduces gradients.
    The setting changes how much positional-encoding memory is reserved, not the embeddings.
    """
    if not hasattr(model.conformer, "sync_max_audio_length"):
        raise ValueError("the audio encoder has no sync_max_audio_length; check this liquid-audio version")
    model.conformer.sync_max_audio_length = False


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def weights_sha256(checkpoint: Path) -> str:
    """One digest over a checkpoint's safetensors files."""
    files = sorted(checkpoint.glob("*.safetensors"))
    if not files:
        raise ValueError(f"no safetensors files in {checkpoint}")
    digests = {f.name: file_sha256(f) for f in files}
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def bind_run(path: Path, identity: dict[str, Any]) -> str:
    """Write a run's identity to `path`, or refuse to resume a run whose identity was another. Returns its digest."""
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError(f"{path} was written by a run with other inputs or settings; use a new output directory")
    else:
        path.write_text(json.dumps(identity, sort_keys=True, ensure_ascii=False, indent=2) + "\n")
    return identity_digest(identity)


def identity_digest(identity: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
