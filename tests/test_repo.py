"""Submission hygiene: required layout and the SUBMISSION.md word limit."""
from __future__ import annotations

from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _need(name: str) -> Path:
    p = ROOT / name
    if not p.exists():  # docs are not copied into the container image
        pytest.skip(f"{name} not present in this checkout")
    return p


def test_required_layout():
    for name in ("src", "tests", "config/policy.toml", "requirements.lock"):
        assert (ROOT / name).exists(), name
    _need("Dockerfile")


def test_submission_word_limit():
    words = re.findall(r"\S+", _need("SUBMISSION.md").read_text(encoding="utf-8"))
    assert len(words) <= 800, len(words)


def test_readme_has_one_command_run():
    assert "make run" in _need("README.md").read_text(encoding="utf-8")


def test_lockfile_is_fully_hash_pinned():
    lines = (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines()
    pkgs = [l for l in lines if re.match(r"^[a-z0-9]", l)]
    assert pkgs and all("==" in l for l in pkgs)
    assert sum("--hash=sha256:" in l for l in lines) >= len(pkgs)
