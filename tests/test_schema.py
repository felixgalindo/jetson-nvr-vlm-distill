from __future__ import annotations

import json
from typing import Any

import pytest

from vlm_distill.schema import (
    CARRIERS,
    FIELDS,
    MAX_COUNT,
    Caption,
    CaptionError,
    json_schema,
    parse_caption,
)


def _valid(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "object": "person",
        "count": 1,
        "action": "delivering_package",
        "location": "porch",
        "resident": False,
        "carrier": "amazon",
        "person_present": True,
        "pet_rule_broken": False,
        "unusual": False,
        "summary": "A courier leaves a box at the front door.",
    }
    data.update(overrides)
    return data


def test_parses_bare_json() -> None:
    cap = parse_caption(json.dumps(_valid()))
    assert cap == Caption(
        "person",
        1,
        "delivering_package",
        "porch",
        False,
        "amazon",
        True,
        False,
        False,
        "A courier leaves a box at the front door.",
    )


@pytest.mark.parametrize(
    "wrapper",
    [
        "```json\n{}\n```",
        "```\n{}\n```",
        "Here is the description:\n{}\nLet me know if you need more.",
        "  {}  ",
    ],
)
def test_extracts_json_from_common_model_wrappers(wrapper: str) -> None:
    assert parse_caption(wrapper.format(json.dumps(_valid()))).object == "person"


@pytest.mark.parametrize(
    ("field", "raw", "expected"),
    [
        ("object", "  Person ", "person"),
        ("action", "Delivering Package", "delivering_package"),
        ("action", "walking-past", "walking_past"),
        ("location", "SIDEWALK", "sidewalk"),
        ("count", 2.0, 2),
        ("count", " 3 ", 3),
        ("unusual", "TRUE", True),
        ("summary", "  A   dog\n crosses the yard. ", "A dog crosses the yard."),
    ],
)
def test_normalizes_fields(field: str, raw: Any, expected: Any) -> None:
    cap = Caption.from_dict(_valid(**{field: raw}))
    assert getattr(cap, field) == expected


@pytest.mark.parametrize(
    "overrides",
    [
        {"object": "bicycle"},
        {"action": "dancing"},
        {"location": "roof"},
        {"object": 3},
        {"count": -1},
        {"count": MAX_COUNT + 1},
        {"count": 1.5},
        {"count": True},
        {"count": "two"},
        {"unusual": "maybe"},
        {"unusual": 1},
        {"resident": "yes"},
        {"carrier": "dhl_express"},
        {"resident": True},  # carrier is "amazon" in the base case
        {"person_present": False},  # subject is a person
        {"pet_rule_broken": True},  # subject is not a pet
        {"person_present": "sometimes"},
        {"summary": "   "},
        {"summary": 7},
        {"summary": "x" * 201},
    ],
)
def test_rejects_invalid_values(overrides: dict[str, Any]) -> None:
    with pytest.raises(CaptionError):
        Caption.from_dict(_valid(**overrides))


def test_reports_all_missing_fields() -> None:
    data = _valid()
    del data["count"], data["carrier"], data["summary"]
    with pytest.raises(CaptionError, match="count, carrier, summary"):
        Caption.from_dict(data)


@pytest.mark.parametrize(
    "text",
    ["", "no json here", "{not json}", "[1, 2, 3]", "```json\n[]\n```"],
)
def test_rejects_unparseable_output(text: str) -> None:
    with pytest.raises(CaptionError):
        parse_caption(text)


def test_round_trips_through_dict() -> None:
    cap = Caption.from_dict(_valid())
    assert Caption.from_dict(cap.to_dict()) == cap


def test_resident_with_no_carrier_is_valid() -> None:
    cap = Caption.from_dict(_valid(resident=True, carrier="none", action="parking"))
    assert cap.resident
    assert cap.carrier == "none"


def test_json_schema_matches_caption_fields() -> None:
    schema = json_schema()
    assert schema["required"] == list(FIELDS)
    assert set(schema["properties"]) == set(FIELDS)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["carrier"]["enum"] == sorted(CARRIERS)


def test_pet_rule_and_alone_dog_are_valid() -> None:
    cap = Caption.from_dict(
        _valid(
            object="dog",
            count=2,
            action="other",
            location="yard",
            carrier="none",
            resident=True,
            person_present=False,
            pet_rule_broken=True,
        )
    )
    assert cap.pet_rule_broken
    assert not cap.person_present
