from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from vlm_distill.context import EventContext
from vlm_distill.label import (
    API_KEY_ENV,
    ModelConfigError,
    OllamaClient,
    OpenAIClient,
    done_ids,
    label_events,
    main,
    render_prompt,
)

GOOD = json.dumps(
    {
        "object": "car",
        "count": 1,
        "action": "parking",
        "location": "driveway",
        "resident": True,
        "carrier": "none",
        "person_present": False,
        "pet_rule_broken": False,
        "unusual": False,
        "summary": "The red pickup pulls into the driveway.",
    }
)


class FakeClient:
    def __init__(self, replies: dict[str, str]) -> None:
        self.replies = replies
        self.calls: list[tuple[str, str, bytes]] = []

    def chat(self, model: str, prompt: str, image: bytes) -> str:
        self.calls.append((model, prompt, image))
        return self.replies[image.decode()]


def _event(event_id: str) -> dict[str, Any]:
    return {
        "id": event_id,
        "camera": "front_cam",
        "label": "car",
        "start_time": 0.0,
        "end_time": 10.0,
        "data": {"path_data": [[[0.5, 0.1], 0.0], [[0.5, 0.9], 9.0]]},
    }


@pytest.fixture
def frames(tmp_path: Path) -> Path:
    d = tmp_path / "frames"
    d.mkdir()
    for event_id in ("good", "bad"):
        (d / f"{event_id}.jpg").write_bytes(event_id.encode())  # fake image bytes
    return d


def test_render_prompt_fills_slots() -> None:
    ctx = EventContext("front_cam", "car", 10.0, "stationary")
    out = render_prompt("A {context} B {household} C", ctx, "  one cat \n")
    assert "Camera: front_cam" in out
    assert "B one cat C" in out
    assert "(no household information provided)" in render_prompt("{household}", ctx, " ")


def test_labels_valid_and_invalid_and_resumes(frames: Path, tmp_path: Path) -> None:
    out = tmp_path / "labels" / "teacher.jsonl"
    client = FakeClient({"good": GOOD, "bad": "sorry, I can't"})
    events = [_event("good"), _event("bad"), _event("no-frame")]
    kwargs: dict[str, Any] = {
        "client": client,
        "model": "teacher",
        "template": "{context}\n{household}",
        "household": "red pickup",
    }

    assert label_events(events, frames, out, **kwargs) == (2, 1)
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in records] == ["good", "bad"]
    assert records[0]["caption"]["resident"] is True
    assert "moving down" in records[0]["context"]
    assert "error" in records[1]
    assert "red pickup" in client.calls[0][1]

    # Second run: everything already labeled, so no new model calls.
    assert label_events(events, frames, out, **kwargs) == (0, 0)
    assert len(client.calls) == 2
    assert done_ids(out) == {"good", "bad"}


def test_limit_stops_early(frames: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.jsonl"
    client = FakeClient({"good": GOOD, "bad": GOOD})
    n = label_events(
        [_event("good"), _event("bad")],
        frames,
        out,
        client=client,
        model="m",
        template="",
        household="",
        limit=1,
    )
    assert n == (1, 0)


def test_done_ids_missing_file(tmp_path: Path) -> None:
    assert done_ids(tmp_path / "nope.jsonl") == set()


def test_ollama_client_request_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_urlopen(req: Any, timeout: float) -> io.BytesIO:
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data)
        captured["timeout"] = timeout
        return io.BytesIO(json.dumps({"message": {"content": GOOD}}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    reply = OllamaClient(url="http://x:1", timeout_s=5).chat("m", "hi", b"img")
    assert reply == GOOD
    body = captured["body"]
    assert captured["url"] == "http://x:1/api/chat"
    assert body["stream"] is False
    assert body["options"]["temperature"] == 0
    assert body["format"]["required"][0] == "object"
    assert body["messages"][0]["images"] == ["aW1n"]  # base64 of b"img"
    assert body["think"] is False


def test_cli_end_to_end(frames: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events = tmp_path / "events.json"
    events.write_text(json.dumps([_event("good"), _event("unsampled")]))
    ids = tmp_path / "ids.txt"
    ids.write_text("good\n\nmissing-from-events\n")
    template = tmp_path / "t.md"
    template.write_text("{context}{household}")
    household = tmp_path / "h.local.md"
    household.write_text("one cat")
    out = tmp_path / "out.jsonl"

    monkeypatch.setattr(OllamaClient, "chat", lambda self, model, prompt, image: GOOD)
    argv = [
        "--model", "teacher", "--events", str(events), "--ids", str(ids),
        "--frames", str(frames), "--template", str(template),
        "--household", str(household), "--out", str(out),
    ]  # fmt: skip
    assert main(argv) == 0
    assert done_ids(out) == {"good"}


def test_ollama_client_caps_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_urlopen(req: Any, timeout: float) -> io.BytesIO:
        captured["body"] = json.loads(req.data)
        return io.BytesIO(json.dumps({"message": {"content": GOOD}}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    OllamaClient(max_tokens=256).chat("m", "hi", b"img")
    assert captured["body"]["options"]["num_predict"] == 256


def test_reasoning_only_reply_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = {"message": {"content": "", "thinking": "Let me look at the car..."}}
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout: io.BytesIO(json.dumps(reply).encode()),
    )
    with pytest.raises(ModelConfigError, match="instruct build"):
        OllamaClient().chat("qwen3-vl:32b", "hi", b"img")


def _capture_openai(
    monkeypatch: pytest.MonkeyPatch, message: dict[str, Any] | None = None
) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def fake_urlopen(req: Any, timeout: float) -> io.BytesIO:
        captured["url"] = req.full_url
        captured["headers"] = dict(req.header_items())
        captured["body"] = json.loads(req.data)
        reply = {"choices": [{"message": message or {"content": GOOD}}]}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return captured


def test_openai_client_request_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_openai(monkeypatch)
    assert OpenAIClient(url="http://nx:8000").chat("student", "hi", b"img") == GOOD
    body = captured["body"]
    assert captured["url"] == "http://nx:8000/v1/chat/completions"
    assert "Authorization" not in captured["headers"]
    assert body["model"] == "student"
    assert body["temperature"] == 0
    assert body["max_tokens"] == 512
    fmt = body["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["schema"]["required"][0] == "object"
    image, text = body["messages"][0]["content"]
    assert image == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,aW1n"}}
    assert text == {"type": "text", "text": "hi"}


@pytest.mark.parametrize("url", ["http://nx:8000/", "http://nx:8000/v1", "http://nx:8000/v1/"])
def test_openai_client_normalizes_base_url(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    captured = _capture_openai(monkeypatch)
    OpenAIClient(url=url).chat("m", "hi", b"img")
    assert captured["url"] == "http://nx:8000/v1/chat/completions"


def test_openai_client_sends_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_openai(monkeypatch)
    OpenAIClient(api_key="k").chat("m", "hi", b"img")
    assert captured["headers"]["Authorization"] == "Bearer k"


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_openai_reasoning_only_reply_stops_the_run(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    _capture_openai(monkeypatch, {"content": None, field: "Let me look..."})
    with pytest.raises(ModelConfigError, match="instruct build"):
        OpenAIClient().chat("m", "hi", b"img")


def test_openai_empty_reply_without_reasoning_is_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    _capture_openai(monkeypatch, {"content": ""})
    assert OpenAIClient().chat("m", "hi", b"img") == ""


def _cli_args(frames: Path, tmp_path: Path) -> list[str]:
    events = tmp_path / "events.json"
    events.write_text(json.dumps([_event("good")]))
    ids = tmp_path / "ids.txt"
    ids.write_text("good\n")
    template = tmp_path / "t.md"
    template.write_text("{context}")
    return [
        "--model", "student", "--events", str(events), "--ids", str(ids),
        "--frames", str(frames), "--template", str(template),
        "--out", str(tmp_path / "out.jsonl"),
    ]  # fmt: skip


def test_cli_openai_backend(frames: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[OpenAIClient] = []

    def fake_chat(self: OpenAIClient, model: str, prompt: str, image: bytes) -> str:
        seen.append(self)
        return GOOD

    monkeypatch.setattr(OpenAIClient, "chat", fake_chat)
    monkeypatch.setenv(API_KEY_ENV, "secret")
    argv = [*_cli_args(frames, tmp_path), "--api", "openai", "--url", "http://nx:8000"]
    assert main(argv) == 0
    assert seen[0].url == "http://nx:8000"
    assert seen[0].api_key == "secret"


def test_cli_openai_defaults(frames: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[OpenAIClient] = []

    def fake_chat(self: OpenAIClient, model: str, prompt: str, image: bytes) -> str:
        seen.append(self)
        return GOOD

    monkeypatch.setattr(OpenAIClient, "chat", fake_chat)
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    assert main([*_cli_args(frames, tmp_path), "--api", "openai"]) == 0
    assert seen[0].url == "http://127.0.0.1:8000"
    assert seen[0].api_key is None


def test_cli_rejects_think_with_openai(frames: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main([*_cli_args(frames, tmp_path), "--api", "openai", "--think"])
