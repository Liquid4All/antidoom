"""Lossless plain-text chunking and PCM joining used by the qualified DC3 English adapter."""

import io
import re
import wave


def split_text(text: str) -> list[str]:
    """DC3 guarded_chunks with an empty guard: 488 UTF-8 bytes and 320 characters."""
    chunks, rest = [], text
    while rest:
        end, size = 0, 0
        for char in rest:
            if size + len(char.encode()) > 488 or end >= 320:
                break
            size += len(char.encode())
            end += 1
        if end < len(rest):
            boundaries = [m.end() for m in re.finditer(r"[.!?;,:]\s+", rest[:end])]
            spaces = [m.end() for m in re.finditer(r"\s+", rest[:end])]
            choices = boundaries or spaces
            if choices and choices[-1] >= max(1, end // 3):
                end = choices[-1]
        if end == 0:
            raise ValueError("cannot fit a target character")
        chunks.append(rest[:end])
        rest = rest[end:]
    return chunks


def join_wavs(clips: list[bytes]) -> bytes:
    """Concatenate mono PCM16 44.1kHz frames directly, adding no silence or normalization."""
    if not clips:
        raise ValueError("no USER clips to join")
    frames = []
    for clip in clips:
        with wave.open(io.BytesIO(clip)) as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 44100):
                raise ValueError("English TTS clip must be mono PCM16 44.1kHz")
            frames.append(audio.readframes(audio.getnframes()))
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(44100)
        audio.writeframes(b"".join(frames))
    return output.getvalue()
