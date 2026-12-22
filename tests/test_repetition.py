"""Regression tests for antidoom.repetition.find_inner_repetition."""
from __future__ import annotations

import pytest

from antidoom.repetition import find_inner_repetition

DEFAULT_DETECTOR = dict(
    min_repeats=4,
    max_period=1024,
    min_period=1,
    min_total_repeated=60,
    sample_len=16,
    sample_interval=128,
)

FILLER = (
    "At each turn the assistant reconsiders whether its last intermediate value was "
    "really derived from the preceding constraint, and if not it backs up carefully "
    "toward the most recent trustworthy checkpoint before continuing onward. "
)
BLOCK = "So we check the previous line's arithmetic once more. "


def _text(prefix_len: int, copies: int) -> str:
    return FILLER[:prefix_len] + BLOCK * copies + "Answer: 42"


@pytest.mark.parametrize("prefix_len", [0, 5, 30, 47, 96])
def test_detects_min_repeats_exact_copies_at_any_offset(prefix_len: int) -> None:
    detected, hit = find_inner_repetition(_text(prefix_len, 4), **DEFAULT_DETECTOR)
    assert detected, f"4 exact copies were not detected at offset {prefix_len}"
    assert hit is not None
    assert hit.period == len(BLOCK)
    assert hit.repeats >= 4


@pytest.mark.parametrize("prefix_len", [0, 5, 30, 47, 96])
def test_hit_spans_every_copy(prefix_len: int) -> None:
    _detected, hit = find_inner_repetition(_text(prefix_len, 4), **DEFAULT_DETECTOR)
    assert hit is not None
    assert hit.start <= prefix_len < hit.start + hit.period
    assert hit.end - hit.start >= 4 * len(BLOCK)


@pytest.mark.parametrize("prefix_len", [0, 5, 30, 47, 96])
def test_does_not_detect_fewer_than_min_repeats(prefix_len: int) -> None:
    detected, _hit = find_inner_repetition(_text(prefix_len, 3), **DEFAULT_DETECTOR)
    assert not detected, f"3 copies were detected at offset {prefix_len}"


def test_reports_minimal_period() -> None:
    detected, hit = find_inner_repetition("Wait. " * 12, **DEFAULT_DETECTOR)
    assert detected
    assert hit is not None
    assert hit.period == len("Wait. ")


def test_detects_four_copies_at_every_offset() -> None:
    for prefix_len in range(128):
        detected, hit = find_inner_repetition(_text(prefix_len, 4), **DEFAULT_DETECTOR)
        assert detected, f"4 exact copies were not detected at offset {prefix_len}"
        assert hit is not None
        assert hit.period == len(BLOCK)
        assert hit.repeats == 4


def test_short_period_loop_reports_exact_copies_at_every_offset() -> None:
    for prefix_len in range(128):
        text = FILLER[:prefix_len] + "Wait. " * 24 + " Done."
        detected, hit = find_inner_repetition(text, **DEFAULT_DETECTOR)
        assert detected, f"24 copies of a 6-char unit were not detected at offset {prefix_len}"
        assert hit is not None
        assert hit.period == len("Wait. ")
        assert hit.repeats == 24
