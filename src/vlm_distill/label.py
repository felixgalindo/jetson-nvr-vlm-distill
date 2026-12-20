"""Label event frames with a VLM behind a local model server.

Two client backends share one interface:

- ``ollama``: Ollama's native ``/api/chat`` (the workstation teacher/checker).
- ``openai``: any OpenAI-compatible ``/v1/chat/completions`` server, such as
  vLLM (the Jetson deployment target), llama.cpp's ``llama-server`` or SGLang.

Both request schema-constrained JSON at temperature 0. Each output line in the
JSONL file records the event id, model, raw response and either the validated
caption or the validation error. Runs are resumable: ids already present in the
output file are skipped.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.request
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from vlm_distill.context import EventContext, from_frigate
from vlm_distill.schema import CaptionError, json_schema, parse_caption

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_OPENAI_URL = "http://127.0.0.1:8000"
API_KEY_ENV = "VLM_API_KEY"


class ModelConfigError(RuntimeError):
    """The model setup is wrong for every image; stop the run instead of skipping."""


class ChatClient(Protocol):
    def chat(self, model: str, prompt: str, image: bytes) -> str: ...


@dataclass(frozen=True, slots=True)
class OllamaClient:
    """Minimal Ollama ``/api/chat`` client with schema-constrained output."""

    url: str = DEFAULT_URL
    timeout_s: float = 600.0
    num_ctx: int = 4096
    think: bool = False
    # A caption is ~150 tokens. The cap turns a runaway generation into a fast,
    # recorded failure instead of a multi-minute hang.
    max_tokens: int = 512

    def chat(self, model: str, prompt: str, image: bytes) -> str:
        body = {
            "model": model,
            "stream": False,
            "think": self.think,
            "format": json_schema(),
            "options": {
                "temperature": 0,
                "num_ctx": self.num_ctx,
                "num_predict": self.max_tokens,
            },
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [base64.b64encode(image).decode("ascii")],
                }
            ],
        }
        payload = _post_json(f"{self.url}/api/chat", body, {}, self.timeout_s)
        message = payload["message"]
        content = str(message.get("content") or "")
        if not content.strip() and message.get("thinking"):
            # Systematic, not per-image: "thinking" builds can ignore think=false.
            raise ModelConfigError(
                f"{model} spent its whole token budget reasoning and returned no answer; "
                "use an instruct build (e.g. qwen3-vl:32b-instruct) or raise max_tokens"
            )
        return content


@dataclass(frozen=True, slots=True)
class OpenAIClient:
    """Client for OpenAI-compatible ``/v1/chat/completions`` servers.

    Uses ``response_format`` with the caption JSON Schema, which vLLM,
    llama.cpp's server and SGLang enforce with constrained decoding.
    """

    url: str = DEFAULT_OPENAI_URL
    timeout_s: float = 600.0
    max_tokens: int = 512
    api_key: str | None = None

    def chat(self, model: str, prompt: str, image: bytes) -> str:
        data_url = "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
        body = {
            "model": model,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "caption", "schema": json_schema(), "strict": True},
            },
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        base = self.url.rstrip("/").removesuffix("/v1")
        payload = _post_json(f"{base}/v1/chat/completions", body, headers, self.timeout_s)
        message = payload["choices"][0]["message"]
        content = str(message.get("content") or "")
        if not content.strip() and (message.get("reasoning_content") or message.get("reasoning")):
            raise ModelConfigError(
                f"{model} returned reasoning but no answer; serve an instruct build or "
                "disable thinking in the server's chat template"
            )
        return content


def _post_json(
    url: str, body: dict[str, Any], headers: dict[str, str], timeout_s: float
) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **headers},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload: dict[str, Any] = json.load(resp)
    return payload


def render_prompt(template: str, context: EventContext, household: str) -> str:
    """Fill the prompt template's ``{context}`` and ``{household}`` slots."""
    return template.replace("{context}", context.as_prompt()).replace(
        "{household}", household.strip() or "(no household information provided)"
    )


def done_ids(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    ids = set()
    for line in out_path.read_text().splitlines():
        if line.strip():
            ids.add(str(json.loads(line)["id"]))
    return ids


def label_events(
    events: Iterable[dict[str, Any]],
    frames_dir: Path,
    out_path: Path,
    *,
    client: ChatClient,
    model: str,
    template: str,
    household: str,
    limit: int | None = None,
) -> tuple[int, int]:
    """Label each event whose frame exists; returns (labeled, invalid)."""
    skip = done_ids(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labeled = invalid = 0
    with out_path.open("a") as out:
        for event in events:
            if limit is not None and labeled >= limit:
                break
            event_id = str(event["id"])
            frame = frames_dir / f"{event_id}.jpg"
            if event_id in skip or not frame.exists():
                continue
            context = from_frigate(event)
            prompt = render_prompt(template, context, household)
            started = time.monotonic()
            raw = client.chat(model, prompt, frame.read_bytes())
            record: dict[str, Any] = {
                "id": event_id,
                "model": model,
                "seconds": round(time.monotonic() - started, 2),
                "context": context.as_prompt(),
                "raw": raw,
            }
            try:
                record["caption"] = parse_caption(raw).to_dict()
            except CaptionError as exc:
                record["error"] = str(exc)
                invalid += 1
            out.write(json.dumps(record) + "\n")
            out.flush()
            labeled += 1
    return labeled, invalid


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vlm-distill-label", description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--events", type=Path, default=Path("data/events.json"))
    parser.add_argument("--ids", type=Path, default=Path("data/sample_ids.txt"))
    parser.add_argument("--frames", type=Path, default=Path("data/frames"))
    parser.add_argument("--template", type=Path, default=Path("prompts/teacher.md"))
    parser.add_argument(
        "--household",
        type=Path,
        default=None,
        help="local, untracked household description (omit for a student-style prompt)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--api",
        choices=("ollama", "openai"),
        default="ollama",
        help="server API: Ollama native, or OpenAI-compatible (vLLM, llama.cpp, SGLang)",
    )
    parser.add_argument(
        "--url",
        default=None,
        help=f"server base URL (default {DEFAULT_URL} for ollama, {DEFAULT_OPENAI_URL} for openai)",
    )
    parser.add_argument(
        "--think", action="store_true", help="enable model reasoning mode (ollama only)"
    )
    args = parser.parse_args(argv)
    if args.think and args.api != "ollama":
        parser.error("--think is only supported with --api ollama")
    client: ChatClient
    if args.api == "openai":
        client = OpenAIClient(
            url=args.url or DEFAULT_OPENAI_URL, api_key=os.environ.get(API_KEY_ENV) or None
        )
    else:
        client = OllamaClient(url=args.url or DEFAULT_URL, think=args.think)

    by_id = {str(e["id"]): e for e in json.loads(args.events.read_text())}
    wanted = [i.strip() for i in args.ids.read_text().splitlines() if i.strip()]
    events = [by_id[i] for i in wanted if i in by_id]
    household = args.household.read_text() if args.household else ""

    labeled, invalid = label_events(
        events,
        args.frames,
        args.out,
        client=client,
        model=args.model,
        template=args.template.read_text(),
        household=household,
        limit=args.limit,
    )
    print(f"labeled {labeled} ({invalid} invalid) -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
