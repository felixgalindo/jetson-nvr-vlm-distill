"""Structured caption schema shared by teacher, checker, student and evaluation.

Every model is prompted to answer with one JSON object in this shape. Closed
vocabularies make accuracy measurable per field instead of by fuzzy text
similarity; ``other`` keeps the sets closed without forcing a wrong label.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

OBJECTS: frozenset[str] = frozenset({"person", "car", "dog", "cat", "other"})
ACTIONS: frozenset[str] = frozenset(
    {
        "approaching",
        "leaving",
        "delivering_package",
        "picking_up_package",
        "walking_past",
        "standing",
        "parking",
        "driving_past",
        "other",
    }
)
LOCATIONS: frozenset[str] = frozenset(
    {"driveway", "porch", "yard", "street", "sidewalk", "garage", "other"}
)

# Fields scored for accuracy, in report order. ``summary`` is free text and is
# judged separately (human pairwise preference), not by exact match.
SCORED_FIELDS: tuple[str, ...] = ("object", "count", "action", "location", "unusual")

MAX_COUNT = 20
MAX_SUMMARY_CHARS = 200

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class CaptionError(ValueError):
    """Raised when model output cannot be turned into a valid :class:`Caption`."""


@dataclass(frozen=True, slots=True)
class Caption:
    """One structured description of a camera event."""

    object: str
    count: int
    action: str
    location: str
    unusual: bool
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Caption:
        """Validate and normalize a decoded JSON object."""
        missing = [f for f in (*SCORED_FIELDS, "summary") if f not in data]
        if missing:
            raise CaptionError(f"missing fields: {', '.join(missing)}")

        obj = _enum(data["object"], OBJECTS, "object")
        action = _enum(data["action"], ACTIONS, "action")
        location = _enum(data["location"], LOCATIONS, "location")
        count = _count(data["count"])
        unusual = _bool(data["unusual"])
        summary = _summary(data["summary"])
        return cls(obj, count, action, location, unusual, summary)


def parse_caption(text: str) -> Caption:
    """Extract and validate the caption JSON from raw model output.

    Models often wrap JSON in Markdown fences or add a sentence before or after
    it. This takes the fenced block if there is one, otherwise the outermost
    ``{...}`` span, and validates it.
    """
    candidate = _extract_json_text(text)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise CaptionError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise CaptionError("caption must be a JSON object")
    return Caption.from_dict(data)


def _extract_json_text(text: str) -> str:
    fenced = _FENCE_RE.search(text)
    if fenced:
        return fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise CaptionError("no JSON object found in model output")
    return text[start : end + 1]


def _norm_token(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise CaptionError(f"{field} must be a string")
    return re.sub(r"[\s\-]+", "_", value.strip().lower())


def _enum(value: Any, allowed: frozenset[str], field: str) -> str:
    token = _norm_token(value, field)
    if token not in allowed:
        raise CaptionError(f"{field} {value!r} not in {sorted(allowed)}")
    return token


def _count(value: Any) -> int:
    # bool is a subclass of int; reject it explicitly.
    if isinstance(value, bool):
        raise CaptionError("count must be an integer")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if not isinstance(value, int):
        raise CaptionError("count must be an integer")
    if not 0 <= value <= MAX_COUNT:
        raise CaptionError(f"count must be in [0, {MAX_COUNT}]")
    return value


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise CaptionError("unusual must be a boolean")


def _summary(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CaptionError("summary must be a non-empty string")
    summary = " ".join(value.split())
    if len(summary) > MAX_SUMMARY_CHARS:
        raise CaptionError(f"summary longer than {MAX_SUMMARY_CHARS} characters")
    return summary
