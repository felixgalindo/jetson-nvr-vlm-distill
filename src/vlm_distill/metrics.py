"""Field-level accuracy of predicted captions against human labels.

An unparseable or invalid prediction counts as wrong on every field, so a model
cannot score well by refusing hard images. The parse rate is reported
separately so format failures stay visible.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from vlm_distill.schema import SCORED_FIELDS, Caption, CaptionError, parse_caption


@dataclass(frozen=True, slots=True)
class FieldReport:
    """Accuracy summary for one model on one labeled set."""

    n: int
    parse_rate: float
    per_field: dict[str, float]
    all_fields: float  # fraction of items with every scored field correct

    @property
    def mean_field(self) -> float:
        return sum(self.per_field.values()) / len(self.per_field)


def score(
    labels: Mapping[str, Caption],
    raw_predictions: Mapping[str, str],
) -> FieldReport:
    """Score raw model outputs, keyed by item id, against labels.

    Every labeled item must have a prediction; a missing one is a pipeline bug,
    not a model error, so it raises instead of silently scoring zero.
    """
    if not labels:
        raise ValueError("labels is empty")
    missing = sorted(set(labels) - set(raw_predictions))
    if missing:
        raise KeyError(f"no prediction for {len(missing)} item(s), e.g. {missing[0]!r}")

    correct = dict.fromkeys(SCORED_FIELDS, 0)
    parsed = 0
    all_correct = 0
    for item_id, truth in labels.items():
        try:
            pred = parse_caption(raw_predictions[item_id])
        except CaptionError:
            continue
        parsed += 1
        hits = [getattr(pred, f) == getattr(truth, f) for f in SCORED_FIELDS]
        for field, hit in zip(SCORED_FIELDS, hits, strict=True):
            correct[field] += hit
        all_correct += all(hits)

    n = len(labels)
    return FieldReport(
        n=n,
        parse_rate=parsed / n,
        per_field={f: correct[f] / n for f in SCORED_FIELDS},
        all_fields=all_correct / n,
    )
