"""Versioned rollout settings shared by mining and preference replay."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class AudioProtocol:
    tool_format: str = "plain"
    max_tool_rounds: int = 8
    audio_temperature: float = 0.8
    audio_top_k: int = 4
    seed: int = 3407
    version: int = 3

    def __post_init__(self):
        if self.tool_format not in {"plain", "wrapped"}:
            raise ValueError("tool_format must be plain or wrapped")
        if self.max_tool_rounds < 1 or self.audio_temperature <= 0 or self.audio_top_k < 1:
            raise ValueError("invalid audio rollout settings")

    def tool_text(self, payload: str) -> str:
        if self.tool_format == "wrapped":
            return f"<|tool_response_start|>{payload}<|tool_response_end|>"
        return payload

    def to_dict(self):
        return asdict(self)

    def add_user_audio(self, chat, wave, sample_rate):
        if self.version < 3:
            chat.add_audio(wave, sample_rate)
            return None
        from antidoom.audio_input import add_user_audio

        return add_user_audio(chat, wave, sample_rate)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configure_independent_audio_preprocessing(model) -> None:
    """Keep frozen encoder cache allocation local to each independently replayed context.

    Conformer's default length synchronization adds a collective to every prefill. FTPO
    ranks can skip examples or have an uneven final batch, so those calls cannot share
    the gradient process group. This changes cache allocation, not encoder weights.
    """
    if not hasattr(model.conformer, "sync_max_audio_length"):
        raise ValueError("model lacks the qualified Conformer length synchronization setting")
    model.conformer.sync_max_audio_length = False


def bind_run(path: Path, identity: dict) -> str:
    """Refuse resume after any declared input or protocol change."""
    encoded = json.dumps(identity, sort_keys=True, ensure_ascii=False, indent=2)
    if path.exists() and json.loads(path.read_text()) != identity:
        raise ValueError(f"run identity differs: {path}; use a fresh output directory")
    if not path.exists():
        path.write_text(encoded + "\n")
    return hashlib.sha256(encoded.encode()).hexdigest()


def checkpoint_tool_format(model: Path) -> str:
    """Read the tool framing the checkpoint's native template applies."""
    template = (model / "chat_template.jinja").read_text()
    start = "<|tool_response_start|>" in template
    end = "<|tool_response_end|>" in template
    if start != end:
        raise ValueError("checkpoint template has an incomplete tool-result wrapper")
    return "wrapped" if start else "plain"
