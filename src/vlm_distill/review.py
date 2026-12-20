"""Build a local HTML page for reviewing and correcting labels.

The page shows each frame beside its caption, event context and notification
category. Every field is editable; edits persist in the browser's localStorage
and "Export" downloads them as JSONL, read back by :func:`load_review_export`.
The page is self-contained: frames are referenced by relative path and nothing
is fetched from the network, so footage and captions never leave the machine.

With ``--compare`` a second labels file (e.g. the checker model's) is loaded
alongside and the fields where the two models disagree are highlighted, which
is the disagreement-review step of the labeling pipeline.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

from vlm_distill.events import categorize
from vlm_distill.schema import (
    ACTIONS,
    CARRIERS,
    LOCATIONS,
    MAX_COUNT,
    MAX_SUMMARY_CHARS,
    OBJECTS,
    SCORED_FIELDS,
    Caption,
    CaptionError,
)


@dataclass(frozen=True, slots=True)
class Reviewed:
    """One human-reviewed caption from a review-page export."""

    id: str
    caption: Caption
    verified: bool
    note: str


def load_labels(path: Path) -> dict[str, dict[str, Any]]:
    """Read a labeler JSONL file into ``{id: record}``; a later line for an id wins."""
    records: dict[str, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            records[str(record["id"])] = record
    return records


def disagreements(a: dict[str, Any] | None, b: dict[str, Any] | None) -> list[str]:
    """Scored fields where two captions differ; an invalid caption differs everywhere."""
    if a is None and b is None:
        return []
    if a is None or b is None:
        return list(SCORED_FIELDS)
    return [f for f in SCORED_FIELDS if a[f] != b[f]]


def build_items(
    primary: dict[str, dict[str, Any]],
    frames_dir: Path,
    out_dir: Path,
    compare: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Join label records with frame paths, categories and (optionally) a second model."""
    items: list[dict[str, Any]] = []
    for event_id, record in primary.items():
        caption = record.get("caption")
        item: dict[str, Any] = {
            "id": event_id,
            "img": _relative_url(frames_dir / f"{event_id}.jpg", out_dir),
            "model": record.get("model", ""),
            "context": record.get("context", ""),
            "caption": caption,
            "error": record.get("error"),
            # Raw output only matters when it failed to parse; keep the page small.
            "raw": "" if caption else record.get("raw", ""),
            "category": str(categorize(Caption.from_dict(caption))) if caption else None,
        }
        if compare is not None:
            other = compare.get(event_id)
            item["other_model"] = other.get("model", "") if other else None
            item["other"] = other.get("caption") if other else None
            item["diff"] = disagreements(caption, item["other"]) if other else []
        items.append(item)
    return items


def render_html(items: list[dict[str, Any]], *, title: str, storage_key: str) -> str:
    """Render the review page; all data is embedded as inert JSON."""
    vocab = {
        "object": sorted(OBJECTS),
        "action": sorted(ACTIONS),
        "location": sorted(LOCATIONS),
        "carrier": sorted(CARRIERS),
        "fields": list(SCORED_FIELDS),
        "max_count": MAX_COUNT,
        "max_summary": MAX_SUMMARY_CHARS,
    }
    return (
        _template()
        .replace("__TITLE__", html.escape(title))
        .replace("__KEY__", html.escape(storage_key, quote=True))
        .replace("__VOCAB__", _script_json(vocab))
        .replace("__ITEMS__", _script_json(items))
    )


def load_review_export(path: Path, *, verified_only: bool = True) -> list[Reviewed]:
    """Read and validate a review-page export; skips unverified rows by default."""
    reviewed: list[Reviewed] = []
    for n, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        verified = bool(record.get("verified", False))
        if verified_only and not verified:
            continue
        try:
            caption = Caption.from_dict(record["caption"])
        except CaptionError as exc:
            raise CaptionError(f"line {n} ({record.get('id')}): {exc}") from exc
        reviewed.append(
            Reviewed(str(record["id"]), caption, verified, str(record.get("note") or ""))
        )
    return reviewed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vlm-distill-review", description=__doc__)
    parser.add_argument("labels", type=Path, help="labeler JSONL to review")
    parser.add_argument("--compare", type=Path, default=None, help="second labeler JSONL")
    parser.add_argument("--frames", type=Path, default=Path("data/frames"))
    parser.add_argument("--out", type=Path, default=None, help="default: data/review-<labels>.html")
    args = parser.parse_args(argv)

    out: Path = args.out or Path("data") / f"review-{args.labels.stem}.html"
    compare = load_labels(args.compare) if args.compare else None
    items = build_items(load_labels(args.labels), args.frames, out.parent, compare)
    title = args.labels.stem + (f" vs {args.compare.stem}" if args.compare else "")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(items, title=title, storage_key=title))
    missing = sum(not (args.frames / f"{i['id']}.jpg").exists() for i in items)
    print(f"{len(items)} items ({missing} without a frame) -> {out}", file=sys.stderr)
    return 0


def _template() -> str:
    return files("vlm_distill").joinpath("review_page.html").read_text(encoding="utf-8")


def _relative_url(path: Path, start: Path) -> str:
    return urllib.parse.quote(Path(os.path.relpath(path, start)).as_posix())


def _script_json(value: Any) -> str:
    # Inside <script type="application/json"> only "</script" can end the block;
    # escaping every <, > and & also rules out comment and entity tricks.
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
