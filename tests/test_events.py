from __future__ import annotations

from typing import Any

import pytest

from vlm_distill.events import Category, categorize
from vlm_distill.schema import Caption


def _cap(**kw: Any) -> Caption:
    base: dict[str, Any] = {
        "object": "car",
        "count": 1,
        "action": "parked",
        "location": "driveway",
        "resident": False,
        "carrier": "none",
        "person_present": False,
        "pet_rule_broken": False,
        "unusual": False,
        "summary": "x",
    }
    base.update(kw)
    return Caption.from_dict(base)


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"resident": True, "action": "parking"}, Category.RESIDENT_ARRIVING),
        ({"resident": True, "action": "approaching"}, Category.RESIDENT_ARRIVING),
        ({"resident": True, "action": "leaving"}, Category.RESIDENT_LEAVING),
        ({"resident": True, "action": "parked"}, Category.OTHER),
        ({}, Category.VISITOR_VEHICLE),
        ({"action": "parking"}, Category.VISITOR_VEHICLE),
        ({"location": "street"}, Category.OTHER),  # parked on the street: not a visitor
        ({"action": "driving_past", "location": "street"}, Category.PASSERBY),
        ({"carrier": "amazon", "action": "parked"}, Category.PACKAGE_DELIVERY),
        ({"carrier": "ups", "action": "driving_past"}, Category.PASSERBY),
        (
            {"object": "person", "person_present": True, "action": "delivering_package"},
            Category.PACKAGE_DELIVERY,
        ),
        (
            {
                "object": "person",
                "person_present": True,
                "carrier": "usps",
                "action": "delivering_mail",
            },
            Category.MAIL_DELIVERY,
        ),
        (
            {"object": "dog", "resident": True, "action": "waiting_at_door", "location": "patio"},
            Category.PET_WANTS_IN,
        ),
        ({"object": "dog", "resident": True, "action": "other"}, Category.PETS_OUT_ALONE),
        (
            {"object": "dog", "resident": True, "action": "other", "person_present": True},
            Category.PETS_WITH_PERSON,
        ),
        (
            {"object": "dog", "resident": True, "action": "other", "pet_rule_broken": True},
            Category.PET_MISBEHAVING,
        ),
        (
            {"object": "person", "person_present": True, "action": "standing", "unusual": True},
            Category.UNUSUAL,
        ),
        (
            {
                "object": "person",
                "person_present": True,
                "action": "walking_past",
                "location": "sidewalk",
            },
            Category.PASSERBY,
        ),
        (
            {
                "object": "person",
                "person_present": True,
                "action": "walking_past",
                "location": "side_yard",
            },
            Category.VISITOR,
        ),
        (
            {"object": "person", "person_present": True, "action": "standing", "location": "patio"},
            Category.VISITOR,
        ),
        (
            {
                "object": "person",
                "person_present": True,
                "resident": True,
                "action": "standing",
                "location": "patio",
            },
            Category.OTHER,
        ),
    ],
)
def test_categorize(fields: dict[str, Any], expected: Category) -> None:
    assert categorize(_cap(**fields)) == expected


def test_unusual_outranks_everything() -> None:
    cap = _cap(object="dog", action="other", pet_rule_broken=True, unusual=True)
    assert categorize(cap) == Category.UNUSUAL
