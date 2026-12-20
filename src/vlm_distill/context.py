"""Per-event context passed to models alongside the image.

A single snapshot can't tell arriving from leaving. Frigate records the
object's normalized path through the frame, so the context includes a short
plain-language motion description derived from it. The same context is
available at deployment time, so teacher and student see identical inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Displacement (fraction of frame diagonal-ish, in normalized units) below which
# the object is described as stationary.
STATIONARY_THRESHOLD = 0.05


@dataclass(frozen=True, slots=True)
class EventContext:
    camera: str
    detector_label: str
    duration_s: float | None
    motion: str

    def as_prompt(self) -> str:
        duration = "unknown" if self.duration_s is None else f"{self.duration_s:.0f} s"
        return (
            f"Camera: {self.camera}\n"
            f"Detector label: {self.detector_label}\n"
            f"Event duration: {duration}\n"
            f"Motion: {self.motion}"
        )


def describe_motion(path: list[tuple[float, float]]) -> str:
    """Describe movement from a sequence of normalized (x, y) positions.

    Image y grows downward, so moving down the frame usually means moving
    toward the camera.
    """
    if len(path) < 2:
        return "unknown (too few tracked positions)"
    (x0, y0), (x1, y1) = path[0], path[-1]
    dx, dy = x1 - x0, y1 - y0
    if max(abs(dx), abs(dy)) < STATIONARY_THRESHOLD:
        return f"stationary near the {_region(x0, y0)} of the frame"
    parts = []
    if abs(dy) >= STATIONARY_THRESHOLD:
        parts.append("toward the camera" if dy > 0 else "away from the camera")
    if abs(dx) >= STATIONARY_THRESHOLD:
        parts.append("to the right" if dx > 0 else "to the left")
    return (
        f"moved from the {_region(x0, y0)} to the {_region(x1, y1)} of the frame "
        f"({', '.join(parts)})"
    )


def _region(x: float, y: float) -> str:
    vertical = "top" if y < 1 / 3 else "bottom" if y > 2 / 3 else "middle"
    horizontal = "left" if x < 1 / 3 else "right" if x > 2 / 3 else "center"
    if vertical == "middle" and horizontal == "center":
        return "center"
    if vertical == "middle":
        return f"middle {horizontal}"
    return f"{vertical} {horizontal}" if horizontal != "center" else vertical


def from_frigate(event: dict[str, Any]) -> EventContext:
    """Build context from one Frigate ``/api/events`` record."""
    data = event.get("data") or {}
    path = [(float(p[0][0]), float(p[0][1])) for p in data.get("path_data") or []]
    end = event.get("end_time")
    duration = None if end is None else max(0.0, float(end) - float(event["start_time"]))
    return EventContext(
        camera=str(event["camera"]),
        detector_label=str(event["label"]),
        duration_s=duration,
        motion=describe_motion(path),
    )
