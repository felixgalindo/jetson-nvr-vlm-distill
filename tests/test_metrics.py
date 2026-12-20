from __future__ import annotations

import json

import pytest

from vlm_distill.metrics import score
from vlm_distill.schema import Caption

TRUTH = {
    "a": Caption("person", 1, "delivering_package", "porch", False, "Courier at the door."),
    "b": Caption("car", 1, "parking", "driveway", False, "A car parks."),
    "c": Caption("dog", 2, "walking_past", "sidewalk", False, "Two dogs walk by."),
    "d": Caption("person", 1, "standing", "yard", True, "Someone stands in the yard at night."),
}


def _raw(cap: Caption, **changes: object) -> str:
    data = cap.to_dict()
    data.update(changes)
    return json.dumps(data)


def test_perfect_predictions_score_one() -> None:
    report = score(TRUTH, {k: _raw(v) for k, v in TRUTH.items()})
    assert report.n == 4
    assert report.parse_rate == 1.0
    assert report.all_fields == 1.0
    assert all(v == 1.0 for v in report.per_field.values())
    assert report.mean_field == 1.0


def test_field_errors_are_counted_per_field() -> None:
    preds = {k: _raw(v) for k, v in TRUTH.items()}
    preds["a"] = _raw(TRUTH["a"], action="standing")
    preds["c"] = _raw(TRUTH["c"], count=1, location="street")
    report = score(TRUTH, preds)
    assert report.per_field["action"] == 0.75
    assert report.per_field["count"] == 0.75
    assert report.per_field["location"] == 0.75
    assert report.per_field["object"] == 1.0
    assert report.all_fields == 0.5


def test_summary_is_not_exact_match_scored() -> None:
    preds = {k: _raw(v, summary="Different wording.") for k, v in TRUTH.items()}
    assert score(TRUTH, preds).all_fields == 1.0


def test_unparseable_prediction_is_wrong_on_every_field() -> None:
    preds = {k: _raw(v) for k, v in TRUTH.items()}
    preds["b"] = "I cannot describe this image."
    preds["d"] = _raw(TRUTH["d"], object="ghost")  # invalid vocabulary
    report = score(TRUTH, preds)
    assert report.parse_rate == 0.5
    assert report.all_fields == 0.5
    assert all(v == 0.5 for v in report.per_field.values())


def test_extra_predictions_are_ignored() -> None:
    preds = {k: _raw(v) for k, v in TRUTH.items()}
    preds["unlabeled"] = "{}"
    assert score(TRUTH, preds).n == 4


def test_missing_prediction_raises() -> None:
    preds = {k: _raw(v) for k, v in TRUTH.items() if k != "c"}
    with pytest.raises(KeyError, match="'c'"):
        score(TRUTH, preds)


def test_empty_labels_raise() -> None:
    with pytest.raises(ValueError, match="empty"):
        score({}, {})
