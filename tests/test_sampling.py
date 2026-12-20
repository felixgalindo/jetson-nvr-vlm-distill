from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pytest

from vlm_distill.sampling import Event, light, main, sample, stratum


def _ts(hour: int, minute: int = 0, day: int = 10) -> float:
    return datetime(2026, 12, day, hour, minute).timestamp()


def _ev(i: int, label: str = "person", camera: str = "front", ts: float | None = None) -> Event:
    # Default: one event per day at midday, so every default event is "day"
    # and none are near-duplicates of each other.
    return Event(f"e{i}", camera, label, _ts(12, day=1) + i * 86_400 if ts is None else ts)


@pytest.mark.parametrize(
    ("hour", "expected"),
    [
        (0, "night"),
        (6, "night"),
        (7, "day"),
        (12, "day"),
        (17, "day"),
        (18, "night"),
        (23, "night"),
    ],
)
def test_light_boundaries(hour: int, expected: str) -> None:
    assert light(_ts(hour)) == expected


@pytest.mark.parametrize(("start", "end"), [(7, 18), (18, 18), (25, 7), (18, -1)])
def test_light_rejects_bad_bounds(start: int, end: int) -> None:
    with pytest.raises(ValueError, match="night_end"):
        light(_ts(12), night_start=start, night_end=end)


def test_stratum_key() -> None:
    assert stratum(_ev(0, "dog", "yard", _ts(22))) == ("dog", "night", "yard")


def test_balances_across_strata() -> None:
    busy = [_ev(i, "car", "street") for i in range(100)]
    rare = [_ev(1000 + i, "cat", "yard") for i in range(5)]
    picked = sample(busy + rare, 10)
    counts = Counter(e.label for e in picked)
    assert counts == {"car": 5, "cat": 5}


def test_exhausted_strata_let_others_fill() -> None:
    events = [_ev(i, "car") for i in range(20)] + [_ev(100, "cat")]
    picked = sample(events, 8)
    assert len(picked) == 8
    assert Counter(e.label for e in picked) == {"car": 7, "cat": 1}


def test_skips_near_duplicates_on_same_camera() -> None:
    base = _ts(12)
    burst = [_ev(i, ts=base + i * 10) for i in range(10)]  # one visit, 10 s apart
    picked = sample(burst, 10, min_gap_s=120)
    assert len(picked) == 1


def test_same_time_on_other_camera_is_not_duplicate() -> None:
    base = _ts(12)
    events = [_ev(0, camera="a", ts=base), _ev(1, camera="b", ts=base)]
    assert len(sample(events, 10)) == 2


def test_deterministic_for_seed_and_varies_across_seeds() -> None:
    events = [_ev(i, label) for i in range(50) for label in ("person", "car")]
    assert sample(events, 20, seed=1) == sample(events, 20, seed=1)
    assert sample(events, 20, seed=1) != sample(events, 20, seed=2)


def test_total_zero_and_empty_input() -> None:
    assert sample([_ev(0)], 0) == []
    assert sample([], 10) == []


def test_negative_total_raises() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        sample([], -1)


def test_from_frigate_ignores_extra_fields() -> None:
    raw = {"id": "abc", "camera": "c", "label": "dog", "start_time": 1.5, "top_score": 0.9}
    assert Event.from_frigate(raw) == Event("abc", "c", "dog", 1.5)


def test_cli_prints_ids_and_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw = [
        {"id": f"e{i}", "camera": "front", "label": "person", "start_time": _ts(12) + i * 1000}
        for i in range(5)
    ]
    path = tmp_path / "events.json"
    path.write_text(json.dumps(raw))
    assert main([str(path), "-n", "3", "--summary"]) == 0
    out, err = capsys.readouterr()
    assert len(out.split()) == 3
    assert "person/day/front" in err
    assert "total of 5 events" in err
