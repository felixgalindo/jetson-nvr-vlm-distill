from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from vlm_distill.review import (
    build_items,
    disagreements,
    load_labels,
    load_review_export,
    main,
    render_html,
)
from vlm_distill.schema import SCORED_FIELDS, CaptionError


def _caption(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "object": "car",
        "count": 1,
        "action": "parking",
        "location": "driveway",
        "resident": False,
        "carrier": "none",
        "person_present": False,
        "pet_rule_broken": False,
        "unusual": False,
        "summary": "A red pickup parks.",
    }
    base.update(kw)
    return base


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _embedded(page: str, element_id: str) -> Any:
    match = re.search(
        rf'<script type="application/json" id="{element_id}">(.*?)</script>', page, re.S
    )
    assert match
    return json.loads(match.group(1))


def test_load_labels_skips_blank_lines_and_last_line_wins(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    path.write_text(
        json.dumps({"id": "a", "model": "m1"})
        + "\n\n"
        + json.dumps({"id": "a", "model": "m2"})
        + "\n"
    )
    assert load_labels(path) == {"a": {"id": "a", "model": "m2"}}


def test_disagreements() -> None:
    a = _caption()
    assert disagreements(a, dict(a)) == []
    assert disagreements(a, _caption(action="parked", resident=True)) == ["action", "resident"]
    assert disagreements(a, None) == list(SCORED_FIELDS)
    assert disagreements(None, None) == []


def test_build_items_valid_and_invalid(tmp_path: Path) -> None:
    primary: dict[str, dict[str, Any]] = {
        "a": {
            "id": "a",
            "model": "teacher",
            "context": "Camera: front_cam",
            "raw": "{}",
            "caption": _caption(),
        },
        "b": {
            "id": "b",
            "model": "teacher",
            "context": "",
            "raw": "not json",
            "error": "invalid JSON",
        },
    }
    items = build_items(primary, tmp_path / "data" / "frames", tmp_path / "data")
    a, b = items
    assert a["img"] == "frames/a.jpg"
    assert a["category"] == "visitor_vehicle"
    assert a["raw"] == ""  # parsed fine: raw output not embedded
    assert "diff" not in a
    assert b["caption"] is None
    assert b["category"] is None
    assert b["error"] == "invalid JSON"
    assert b["raw"] == "not json"


def test_build_items_relative_path_is_url_quoted(tmp_path: Path) -> None:
    items = build_items(
        {"x y": {"id": "x y", "caption": _caption()}}, tmp_path / "f", tmp_path / "out"
    )
    assert items[0]["img"] == "../f/x%20y.jpg"


def test_build_items_compare(tmp_path: Path) -> None:
    primary: dict[str, dict[str, Any]] = {
        "a": {"id": "a", "caption": _caption()},
        "b": {"id": "b", "caption": _caption()},
        "c": {"id": "c", "error": "bad"},
    }
    compare = {
        "a": {"id": "a", "model": "checker", "caption": _caption(location="street")},
        "c": {"id": "c", "model": "checker", "caption": _caption()},
    }
    a, b, c = build_items(primary, tmp_path, tmp_path, compare)
    assert a["diff"] == ["location"]
    assert a["other_model"] == "checker"
    assert b["other"] is None
    assert b["other_model"] is None
    assert b["diff"] == []
    assert c["diff"] == list(SCORED_FIELDS)


def test_render_html_embeds_data_inertly() -> None:
    hostile = "</script><img src=x onerror=alert(1)> & <!--"
    items = [
        {"id": "a", "img": "frames/a.jpg", "caption": _caption(summary=hostile), "context": hostile}
    ]
    page = render_html(items, title="t<b>", storage_key='k"x')
    assert "</script><img" not in page
    assert "<!--" not in page.split("<script", 1)[1]
    assert "<title>Review: t&lt;b&gt;</title>" in page
    assert 'data-key="k&quot;x"' in page
    assert _embedded(page, "items")[0]["caption"]["summary"] == hostile
    vocab = _embedded(page, "vocab")
    assert vocab["fields"] == list(SCORED_FIELDS)
    assert "delivering_mail" in vocab["action"]


def test_render_html_loads_nothing_remote() -> None:
    page = render_html([], title="t", storage_key="k")
    assert "http://" not in page
    assert "https://" not in page
    assert "default-src 'none'" in page


def test_load_review_export(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "e.jsonl",
        [
            {"id": "a", "caption": _caption(), "verified": True, "note": "checked"},
            {"id": "b", "caption": _caption(), "verified": False},
            {"id": "c", "caption": _caption(), "verified": True, "note": None},
        ],
    )
    path.write_text(path.read_text() + "\n")
    rows = load_review_export(path)
    assert [r.id for r in rows] == ["a", "c"]
    assert rows[0].note == "checked"
    assert rows[1].note == ""
    assert rows[0].caption.summary == "A red pickup parks."
    assert len(load_review_export(path, verified_only=False)) == 3


def test_load_review_export_reports_line_of_invalid_caption(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "e.jsonl",
        [
            {"id": "a", "caption": _caption(), "verified": True},
            {"id": "b", "caption": _caption(resident=True, carrier="ups"), "verified": True},
        ],
    )
    with pytest.raises(CaptionError, match=r"line 2 \(b\)"):
        load_review_export(path)


def test_main_writes_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "frames").mkdir(parents=True)
    (tmp_path / "data" / "frames" / "a.jpg").write_bytes(b"\xff\xd8")
    labels = _write_jsonl(
        tmp_path / "trial.jsonl", [{"id": "a", "caption": _caption()}, {"id": "b", "error": "x"}]
    )
    checker = _write_jsonl(tmp_path / "check.jsonl", [{"id": "a", "caption": _caption(count=2)}])

    assert main([str(labels)]) == 0
    page = (tmp_path / "data" / "review-trial.html").read_text()
    assert [i["id"] for i in _embedded(page, "items")] == ["a", "b"]
    assert "2 items (1 without a frame)" in capsys.readouterr().err

    out = tmp_path / "elsewhere" / "r.html"
    assert main([str(labels), "--compare", str(checker), "--out", str(out)]) == 0
    page = out.read_text()
    assert "trial vs check" in page
    assert _embedded(page, "items")[0]["diff"] == ["count"]
    assert _embedded(page, "items")[0]["img"] == "../data/frames/a.jpg"
