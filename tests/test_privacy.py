from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from vlm_distill.privacy import check_path, check_text, main, scan


@pytest.mark.parametrize(
    "path",
    [
        "frame_0001.jpg",
        "notes/snapshot.PNG",
        "clip.mp4",
        "train.jsonl",
        "student-q4.gguf",
        "adapter_model.safetensors",
        "data/README.md",
        "src/labels/x.py",
        "site/cameras.yml",
        "prompts/household.local.md",
    ],
)
def test_blocks_private_paths(path: str) -> None:
    assert check_path(path)


@pytest.mark.parametrize(
    "path",
    ["README.md", "src/vlm_distill/schema.py", "docs/img/coco-example.jpg", "results/summary.md"],
)
def test_allows_public_paths(path: str) -> None:
    assert check_path(path) == []


# Fixture lines are assembled at runtime so this file passes its own guard.
_SITE_LINES = [
    "host: " + ".".join(["10", "0", "4", "2"]),
    "base_url: http://" + ".".join(["192", "168", "1", "50"]) + ":11434",
    "nas at " + ".".join(["172", "20", "0", "9"]),
    "path: " + "rtsp" + "://user:pw@cam/stream",
]


@pytest.mark.parametrize("line", _SITE_LINES)
def test_flags_site_details(line: str) -> None:
    assert check_text("cfg.yml", line)


@pytest.mark.parametrize(
    "line",
    [
        "version 10.2.3",  # three octets, not an address
        "172.32.0.1 is public",
        "8.8.8.8",
        _SITE_LINES[0] + "  # privacy: allow",
    ],
)
def test_ignores_non_private_text(line: str) -> None:
    assert check_text("doc.md", line) == []


def test_reports_line_numbers() -> None:
    findings = check_text("cfg.yml", "ok\n" + _SITE_LINES[0] + "\n")
    assert [str(f) for f in findings] == ["cfg.yml:2: private IPv4 address"]


def test_scan_reads_files_and_skips_binary(tmp_path: Path) -> None:
    (tmp_path / "ok.md").write_text("all public\n")
    (tmp_path / "bad.yml").write_text(_SITE_LINES[1] + "\n")
    (tmp_path / "blob.dat").write_bytes(b"\xff\xfe\x00\x01")
    findings = scan(["ok.md", "bad.yml", "blob.dat", "gone.txt"], tmp_path)
    assert [f.path for f in findings] == ["bad.yml:1"]


def test_main_with_explicit_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "clean.md").write_text("fine\n")
    assert main(["clean.md"]) == 0
    assert main(["frame.jpg"]) == 1
    assert "privacy check failed: 1 finding(s)" in capsys.readouterr().err


def test_main_scans_git_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "ok.md").write_text("fine\n")
    subprocess.run(["git", "add", "ok.md"], cwd=tmp_path, check=True)
    monkeypatch.chdir(tmp_path)
    assert main([]) == 0
    (tmp_path / "leak.png").write_bytes(b"\x89PNG")
    subprocess.run(["git", "add", "-f", "leak.png"], cwd=tmp_path, check=True)
    assert main([]) == 1
