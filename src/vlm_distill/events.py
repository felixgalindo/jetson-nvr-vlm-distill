"""Map a structured caption to the notification category a homeowner sees.

The model predicts low-level facts (object, action, resident, carrier, ...).
Notification categories are derived from them with explicit rules, so the
categories can change without relabeling or retraining.
"""

from __future__ import annotations

from enum import StrEnum

from vlm_distill.schema import Caption

_VEHICLE_ARRIVING = frozenset({"approaching", "parking"})
_VEHICLE_STOPPED = frozenset({"parking", "parked"})
_PETS = frozenset({"dog", "cat"})
_ON_PROPERTY = frozenset({"driveway", "porch", "patio", "yard", "side_yard", "garage"})


class Category(StrEnum):
    UNUSUAL = "unusual"
    PET_MISBEHAVING = "pet_misbehaving"
    PACKAGE_DELIVERY = "package_delivery"
    MAIL_DELIVERY = "mail_delivery"
    RESIDENT_ARRIVING = "resident_arriving"
    RESIDENT_LEAVING = "resident_leaving"
    VISITOR_VEHICLE = "visitor_vehicle"
    PET_WANTS_IN = "pet_wants_in"
    PETS_OUT_ALONE = "pets_out_alone"
    PETS_WITH_PERSON = "pets_with_person"
    VISITOR = "visitor"
    PASSERBY = "passerby"
    OTHER = "other"


def categorize(c: Caption) -> Category:
    """First matching rule wins; rules are ordered by how much a homeowner cares."""
    if c.unusual:
        return Category.UNUSUAL
    if c.pet_rule_broken:
        return Category.PET_MISBEHAVING
    if c.action == "delivering_mail":
        return Category.MAIL_DELIVERY
    if c.action == "delivering_package" or (
        c.carrier != "none" and c.action not in {"driving_past", "walking_past"}
    ):
        return Category.PACKAGE_DELIVERY
    if c.resident and c.object == "car":
        if c.action in _VEHICLE_ARRIVING:
            return Category.RESIDENT_ARRIVING
        if c.action == "leaving":
            return Category.RESIDENT_LEAVING
    if (
        c.object == "car"
        and not c.resident
        and c.carrier == "none"
        and c.location == "driveway"
        and c.action in _VEHICLE_STOPPED
    ):
        return Category.VISITOR_VEHICLE
    if c.object in _PETS:
        if c.action == "waiting_at_door":
            return Category.PET_WANTS_IN
        return Category.PETS_WITH_PERSON if c.person_present else Category.PETS_OUT_ALONE
    if c.object == "person" and not c.resident and c.location in _ON_PROPERTY:
        # Someone on the property is a visitor even if just walking through.
        return Category.VISITOR
    if c.action in {"walking_past", "driving_past"}:
        return Category.PASSERBY
    return Category.OTHER
