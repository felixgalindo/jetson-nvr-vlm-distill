"""Guard against committing footage-derived or site-specific data.

Run on the files git would publish (``git ls-files`` plus staged files). Used by
pre-commit and CI; exits non-zero with one line per finding.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

BLOCKED_SUFFIXES: frozenset[str] = frozenset(
    {
        ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic",
        ".mp4", ".mkv", ".avi", ".mov",
        ".jsonl",
        ".gguf", ".safetensors", ".bin", ".pt", ".onnx", ".engine",
    }
)  # fmt: skip
BLOCKED_DIRS: frozenset[str] = frozenset({"data", "frames", "labels", "captions", "site"})
ALLOWED_PREFIXES: tuple[str, ...] = ("docs/img/",)  # public-dataset figures only

_PRIVATE_IPV4 = re.compile(
    r"\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})\b"
)
_RTSP = re.compile(r"rtsps?://", re.IGNORECASE)
_TEXT_SCAN_LIMIT = 2_000_000  # bytes; larger files are blocked by suffix anyway


@dataclass(frozen=True, slots=True)
class Finding:
    path: str
    reason: str

    def __str__(self) -> str:
        return f"{self.path}: {self.reason}"


def check_path(path: str) -> list[Finding]:
    """Findings that depend only on the file's path."""
    posix = PurePosixPath(path)
    if path.startswith(ALLOWED_PREFIXES):
        return []
    findings: list[Finding] = []
    if posix.suffix.lower() in BLOCKED_SUFFIXES:
        findings.append(Finding(path, f"blocked file type {posix.suffix.lower()}"))
    blocked = BLOCKED_DIRS.intersection(posix.parts[:-1])
    if blocked:
        findings.append(Finding(path, f"inside private directory {sorted(blocked)[0]}/"))
    if ".local." in posix.name:
        findings.append(Finding(path, "local-only file (*.local.*)"))
    return findings


def check_text(path: str, text: str) -> list[Finding]:
    """Findings from file contents: private network details."""
    findings: list[Finding] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if "privacy: allow" in line:
            continue
        if _PRIVATE_IPV4.search(line):
            findings.append(Finding(f"{path}:{lineno}", "private IPv4 address"))
        if _RTSP.search(line):
            findings.append(Finding(f"{path}:{lineno}", "RTSP URL"))
    return findings


def scan(paths: Iterable[str], root: Path) -> list[Finding]:
    findings: list[Finding] = []
    for path in paths:
        findings.extend(check_path(path))
        file = root / path
        if not file.is_file() or file.stat().st_size > _TEXT_SCAN_LIMIT:
            continue
        try:
            text = file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        findings.extend(check_text(path, text))
    return findings


def tracked_files(root: Path) -> list[str]:
    """Files that are tracked or staged (what a push would publish)."""
    out = subprocess.run(
        ["git", "ls-files", "--cached", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout
    return [p for p in out.decode().split("\0") if p]


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path.cwd()
    paths = args or tracked_files(root)
    findings = scan(paths, root)
    for finding in findings:
        print(finding, file=sys.stderr)
    if findings:
        print(f"privacy check failed: {len(findings)} finding(s)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
