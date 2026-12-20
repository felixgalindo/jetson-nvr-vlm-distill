"""Per-event context passed to models alongside the image.

A single snapshot can't tell arriving from leaving. Frigate records the
object's normalized path through the frame, so the context includes a short
plain-language motion description derived from it. The same context is
available at deployment time, so teacher and student see identical inputs.

Motion is reported in image terms only (down/up the frame, left/right, which
edge the track ends at). Whether "down the frame" means toward the camera
depends on how each camera is mounted, so that judgment is left to the model,
which can see the scene.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Displacement (fraction of frame diagonal-ish, in normalized units) below which
# the object is described as stationary.
STATIONARY_THRESHOLD = 0.05
# A track ending this close to a border is reported as reaching that edge, which
# usually means the object walked or drove out of view.
EDGE_MARGIN = 0.02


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

    Image y grows downward. Directions are in image terms; depth (toward or
    away from the camera) is not inferred because it depends on mounting.
    """
    if len(path) < 2:
        return "unknown (too few tracked positions)"
    (x0, y0), (x1, y1) = path[0], path[-1]
    dx, dy = x1 - x0, y1 - y0
    if max(abs(dx), abs(dy)) < STATIONARY_THRESHOLD:
        return f"stationary near the {_region(x0, y0)} of the frame"
    parts = []
    if abs(dy) >= STATIONARY_THRESHOLD:
        parts.append("down" if dy > 0 else "up")
    if abs(dx) >= STATIONARY_THRESHOLD:
        parts.append("to the right" if dx > 0 else "to the left")
    text = (
        f"moved from the {_region(x0, y0)} to the {_region(x1, y1)} of the frame "
        f"(moving {', '.join(parts)})"
    )
    edge = _edge(x1, y1)
    return f"{text}; the track ends at the {edge} edge" if edge else text


def _edge(x: float, y: float) -> str | None:
    if y >= 1 - EDGE_MARGIN:
        return "bottom"
    if y <= EDGE_MARGIN:
        return "top"
    if x <= EDGE_MARGIN:
        return "left"
    if x >= 1 - EDGE_MARGIN:
        return "right"
    return None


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
