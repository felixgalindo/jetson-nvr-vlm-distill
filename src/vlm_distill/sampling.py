"""Stratified, de-duplicated sampling of NVR events for labeling.

Exporting the newest N events over-represents whatever is busiest (cars on one
camera) and is full of near-duplicates from the same visit. This picks evenly
across (label, light, camera) strata round-robin, skipping events that start
within ``min_gap_s`` of an already-picked event on the same camera.

Input is Frigate's ``/api/events`` JSON: only ``id``, ``camera``, ``label`` and
``start_time`` are used.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class Event:
    id: str
    camera: str
    label: str
    start_time: float

    @classmethod
    def from_frigate(cls, data: dict[str, Any]) -> Event:
        return cls(
            id=str(data["id"]),
            camera=str(data["camera"]),
            label=str(data["label"]),
            start_time=float(data["start_time"]),
        )


def light(start_time: float, night_start: int = 18, night_end: int = 7) -> str:
    """Approximate lighting from local wall-clock hour (``night`` or ``day``)."""
    if not (0 <= night_end < night_start <= 24):
        raise ValueError("expected 0 <= night_end < night_start <= 24")
    hour = datetime.fromtimestamp(start_time).hour
    return "night" if hour >= night_start or hour < night_end else "day"


def stratum(event: Event, night_start: int = 18, night_end: int = 7) -> tuple[str, str, str]:
    return (event.label, light(event.start_time, night_start, night_end), event.camera)


def sample(
    events: Iterable[Event],
    total: int,
    *,
    min_gap_s: float = 120.0,
    seed: int = 0,
    night_start: int = 18,
    night_end: int = 7,
) -> list[Event]:
    """Pick up to ``total`` events, balanced across strata, without near-duplicates.

    Deterministic for a given ``seed``. Strata that run out simply stop
    contributing; the others keep filling until ``total`` or exhaustion.
    """
    if total < 0:
        raise ValueError("total must be non-negative")
    rng = random.Random(seed)

    buckets: dict[tuple[str, str, str], list[Event]] = defaultdict(list)
    for ev in events:
        buckets[stratum(ev, night_start, night_end)].append(ev)
    keys = sorted(buckets)
    for key in keys:
        rng.shuffle(buckets[key])

    picked: list[Event] = []
    picked_times: dict[str, list[float]] = defaultdict(list)
    while len(picked) < total and any(buckets[k] for k in keys):
        for key in keys:
            if len(picked) >= total:
                break
            bucket = buckets[key]
            while bucket:
                ev = bucket.pop()
                if all(abs(ev.start_time - t) >= min_gap_s for t in picked_times[ev.camera]):
                    picked.append(ev)
                    picked_times[ev.camera].append(ev.start_time)
                    break
    return picked


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vlm-distill-sample",
        description="Stratified sample of Frigate events; prints one event id per line.",
    )
    parser.add_argument("events_json", type=Path, help="Frigate /api/events output")
    parser.add_argument("-n", "--total", type=int, default=400)
    parser.add_argument("--min-gap", type=float, default=120.0, help="seconds, same camera")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--night-start", type=int, default=18)
    parser.add_argument("--night-end", type=int, default=7)
    parser.add_argument("--summary", action="store_true", help="print strata counts to stderr")
    args = parser.parse_args(argv)

    raw = json.loads(args.events_json.read_text())
    events = [Event.from_frigate(e) for e in raw]
    chosen = sample(
        events,
        args.total,
        min_gap_s=args.min_gap,
        seed=args.seed,
        night_start=args.night_start,
        night_end=args.night_end,
    )
    for ev in chosen:
        print(ev.id)
    if args.summary:
        counts: dict[tuple[str, str, str], int] = defaultdict(int)
        for ev in chosen:
            counts[stratum(ev, args.night_start, args.night_end)] += 1
        for key in sorted(counts):
            print(f"{counts[key]:4d}  {'/'.join(key)}", file=sys.stderr)
        print(f"{len(chosen):4d}  total of {len(events)} events", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
