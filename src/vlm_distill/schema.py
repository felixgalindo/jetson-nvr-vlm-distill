"""Structured caption schema shared by teacher, checker, student and evaluation.

Every model is prompted to answer with one JSON object in this shape. Closed
vocabularies make accuracy measurable per field instead of by fuzzy text
similarity; ``other`` keeps the sets closed without forcing a wrong label.

Two fields carry household-specific meaning that a general model cannot know
from pixels alone:

- ``resident``: the subject is a household member or a household vehicle.
- ``carrier``: the subject is a delivery driver or vehicle, and whose.
- ``pet_rule_broken``: a household pet is doing something the household's own
  rules say it shouldn't.

Which people, vehicles and pets count as residents, and what the pet rules
are, is defined in a local, untracked prompt file, never in this repo.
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
        "delivering_mail",
        "picking_up_package",
        "waiting_at_door",
        "walking_past",
        "standing",
        "parking",
        "parked",
        "driving_past",
        "other",
    }
)
LOCATIONS: frozenset[str] = frozenset(
    {
        "driveway",
        "porch",
        "patio",
        "yard",
        "side_yard",
        "street",
        "sidewalk",
        "garage",
        "other",
    }
)
CARRIERS: frozenset[str] = frozenset({"amazon", "ups", "fedex", "usps", "other", "none"})

# Fields scored for accuracy, in report order. ``summary`` is free text and is
# judged separately (human pairwise preference), not by exact match.
SCORED_FIELDS: tuple[str, ...] = (
    "object",
    "count",
    "action",
    "location",
    "resident",
    "carrier",
    "person_present",
    "pet_rule_broken",
    "unusual",
)
FIELDS: tuple[str, ...] = (*SCORED_FIELDS, "summary")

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
    resident: bool
    carrier: str
    person_present: bool
    pet_rule_broken: bool
    unusual: bool
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Caption:
        """Validate and normalize a decoded JSON object."""
        missing = [f for f in FIELDS if f not in data]
        if missing:
            raise CaptionError(f"missing fields: {', '.join(missing)}")

        caption = cls(
            object=_enum(data["object"], OBJECTS, "object"),
            count=_count(data["count"]),
            action=_enum(data["action"], ACTIONS, "action"),
            location=_enum(data["location"], LOCATIONS, "location"),
            resident=_bool(data["resident"], "resident"),
            carrier=_enum(data["carrier"], CARRIERS, "carrier"),
            person_present=_bool(data["person_present"], "person_present"),
            pet_rule_broken=_bool(data["pet_rule_broken"], "pet_rule_broken"),
            unusual=_bool(data["unusual"], "unusual"),
            summary=_summary(data["summary"]),
        )
        if caption.resident and caption.carrier != "none":
            raise CaptionError("a resident cannot also be a carrier")
        if caption.object == "person" and caption.count > 0 and not caption.person_present:
            raise CaptionError("person_present must be true when the subject is a person")
        if caption.pet_rule_broken and caption.object not in {"dog", "cat"}:
            raise CaptionError("pet_rule_broken requires a dog or cat subject")
        return caption


def json_schema() -> dict[str, Any]:
    """JSON Schema for constrained decoding (e.g. Ollama's ``format`` field)."""

    def enum(values: frozenset[str]) -> dict[str, Any]:
        return {"type": "string", "enum": sorted(values)}

    return {
        "type": "object",
        "properties": {
            "object": enum(OBJECTS),
            "count": {"type": "integer", "minimum": 0, "maximum": MAX_COUNT},
            "action": enum(ACTIONS),
            "location": enum(LOCATIONS),
            "resident": {"type": "boolean"},
            "carrier": enum(CARRIERS),
            "person_present": {"type": "boolean"},
            "pet_rule_broken": {"type": "boolean"},
            "unusual": {"type": "boolean"},
            "summary": {"type": "string", "maxLength": MAX_SUMMARY_CHARS},
        },
        "required": list(FIELDS),
        "additionalProperties": False,
    }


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


def _bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise CaptionError(f"{field} must be a boolean")


def _summary(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CaptionError("summary must be a non-empty string")
    summary = " ".join(value.split())
    if len(summary) > MAX_SUMMARY_CHARS:
        raise CaptionError(f"summary longer than {MAX_SUMMARY_CHARS} characters")
    return summary
