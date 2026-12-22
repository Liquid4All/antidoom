from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RepeatHit:
    start: int
    end: int
    period: int
    repeats: int
    snippet: str

    @property
    def repeat_start(self) -> int:
        return self.start + self.period


def _minimal_period(segment: str) -> int:
    n = len(segment)
    border = [0] * n
    k = 0
    for i in range(1, n):
        while k and segment[i] != segment[k]:
            k = border[k - 1]
        if segment[i] == segment[k]:
            k += 1
        border[i] = k
    return n - border[-1]


def _periodic_run(text: str, anchor: int, period: int) -> tuple[int, int]:
    start = anchor
    while start > 0 and text[start - 1] == text[start - 1 + period]:
        start -= 1
    end = anchor + period
    while end < len(text) and text[end - period] == text[end]:
        end += 1
    return start, end


def _verify_repetition_at(
    text: str,
    start_pos: int,
    period: int,
    min_repeats: int,
    min_total_repeated: int,
    min_period: int = 1,
) -> tuple[bool, RepeatHit | None]:
    if period < 1 or start_pos < 0 or start_pos + period > len(text):
        return False, None

    start, end = _periodic_run(text, start_pos, period)
    unit = _minimal_period(text[start:end])
    if unit < period:
        if unit < min_period:
            return False, None
        start, end = _periodic_run(text, start, unit)
        unit = _minimal_period(text[start:end])

    reps = (end - start) // unit
    total = reps * unit
    if reps >= min_repeats and total >= min_total_repeated:
        pattern = text[start : start + unit]
        snippet = pattern if len(pattern) <= 100 else pattern[:100] + "..."
        return True, RepeatHit(start, end, unit, reps, snippet)
    return False, None


def find_inner_repetition(
    text: str,
    *,
    min_repeats: int = 4,
    max_period: int = 1024,
    min_period: int = 1,
    min_total_repeated: int = 60,
    sample_len: int = 16,
    sample_interval: int = 128,
) -> tuple[bool, RepeatHit | None]:
    if not text or len(text) < min_total_repeated:
        return False, None

    n = len(text)
    for sample_pos in range(0, n - sample_len, sample_interval):
        fingerprint = text[sample_pos : sample_pos + sample_len]

        other_pos = text.find(fingerprint, sample_pos + 1)
        if other_pos != -1:
            candidate_period = other_pos - sample_pos
            if min_period <= candidate_period <= max_period:
                found, hit = _verify_repetition_at(
                    text,
                    sample_pos,
                    candidate_period,
                    min_repeats=min_repeats,
                    min_total_repeated=min_total_repeated,
                    min_period=min_period,
                )
                if found:
                    return True, hit

        other_pos = text.rfind(fingerprint, 0, sample_pos)
        if other_pos != -1:
            candidate_period = sample_pos - other_pos
            if min_period <= candidate_period <= max_period:
                found, hit = _verify_repetition_at(
                    text,
                    other_pos,
                    candidate_period,
                    min_repeats=min_repeats,
                    min_total_repeated=min_total_repeated,
                    min_period=min_period,
                )
                if found:
                    return True, hit

    return False, None
