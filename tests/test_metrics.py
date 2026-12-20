from __future__ import annotations

import json

import pytest

from vlm_distill.metrics import score
from vlm_distill.schema import Caption


def _cap(**kw: object) -> Caption:
    base: dict[str, object] = {
        "object": "person",
        "count": 1,
        "action": "standing",
        "location": "yard",
        "resident": False,
        "carrier": "none",
        "person_present": True,
        "pet_rule_broken": False,
        "unusual": False,
        "summary": "Someone is there.",
    }
    base.update(kw)
    return Caption.from_dict(base)


TRUTH = {
    "a": _cap(action="delivering_package", location="porch", carrier="amazon"),
    "b": _cap(object="car", action="parking", location="driveway", resident=True),
    "c": _cap(object="dog", count=2, action="walking_past", location="sidewalk"),
    "d": _cap(unusual=True),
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


def test_household_fields_are_scored() -> None:
    preds = {k: _raw(v) for k, v in TRUTH.items()}
    preds["b"] = _raw(TRUTH["b"], resident=False)  # missed the resident's car
    preds["a"] = _raw(TRUTH["a"], carrier="ups")  # wrong carrier
    report = score(TRUTH, preds)
    assert report.per_field["resident"] == 0.75
    assert report.per_field["carrier"] == 0.75
    assert report.all_fields == 0.5
