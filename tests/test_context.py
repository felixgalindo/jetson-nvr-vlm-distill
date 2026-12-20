from __future__ import annotations

import pytest

from vlm_distill.context import EventContext, describe_motion, from_frigate


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ([], "unknown (too few tracked positions)"),
        ([(0.5, 0.5)], "unknown (too few tracked positions)"),
        ([(0.5, 0.5), (0.52, 0.51)], "stationary near the center of the frame"),
        (
            [(0.5, 0.1), (0.5, 0.5), (0.5, 0.9)],
            "moved from the top to the bottom of the frame (toward the camera)",
        ),
        (
            [(0.9, 0.9), (0.1, 0.1)],
            "moved from the bottom right to the top left of the frame "
            "(away from the camera, to the left)",
        ),
        (
            [(0.1, 0.5), (0.9, 0.5)],
            "moved from the middle left to the middle right of the frame (to the right)",
        ),
    ],
)
def test_describe_motion(path: list[tuple[float, float]], expected: str) -> None:
    assert describe_motion(path) == expected


def _frigate(**overrides: object) -> dict[str, object]:
    event: dict[str, object] = {
        "id": "e1",
        "camera": "front_cam",
        "label": "car",
        "start_time": 100.0,
        "end_time": 112.4,
        "data": {"path_data": [[[0.6, 0.1], 100.1], [[0.6, 0.8], 105.0]]},
    }
    event.update(overrides)
    return event


def test_from_frigate_builds_context() -> None:
    ctx = from_frigate(_frigate())
    assert ctx.camera == "front_cam"
    assert ctx.detector_label == "car"
    assert ctx.duration_s == pytest.approx(12.4)
    assert ctx.motion == "moved from the top to the bottom of the frame (toward the camera)"


def test_from_frigate_handles_open_events_and_missing_data() -> None:
    ctx = from_frigate(_frigate(end_time=None, data=None))
    assert ctx.duration_s is None
    assert ctx.motion.startswith("unknown")


def test_as_prompt_formats_all_fields() -> None:
    text = EventContext("front_cam", "car", 12.4, "stationary").as_prompt()
    assert text == (
        "Camera: front_cam\nDetector label: car\nEvent duration: 12 s\nMotion: stationary"
    )
    assert "unknown" in EventContext("c", "car", None, "m").as_prompt()
