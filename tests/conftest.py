from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voiceguard.engine import AuditEngine  # noqa: E402
from voiceguard.models import parse_call  # noqa: E402
from voiceguard.policy import load_policy  # noqa: E402

OPENING = "Hello, this is Riya, an AI assistant from FinServe. This call is being recorded for quality."


def make_call(turns: list[tuple[str, str]], **kw: Any) -> dict[str, Any]:
    """Build a raw call record. Turns are (speaker, text); 'a'/'c' shorthands ok."""
    sp = {"a": "agent", "c": "customer"}
    rec = {
        "call_id": kw.pop("call_id", "call-1"),
        "customer_id": kw.pop("customer_id", "cust-1"),
        "campaign": kw.pop("campaign", "collections"),
        "direction": kw.pop("direction", "outbound"),
        "start_ts": kw.pop("start_ts", "2026-12-01T11:00:00+05:30"),
        "customer_utc_offset": kw.pop("customer_utc_offset", "+05:30"),
        "turns": [{"speaker": sp.get(s, s), "text": t, "t": float(i)} for i, (s, t) in enumerate(turns)],
    }
    rec.update(kw)
    return rec


def compliant(*middle: tuple[str, str]) -> list[tuple[str, str]]:
    """A fully compliant collections skeleton with optional middle turns."""
    return [
        ("a", OPENING),
        ("a", "Am I speaking with Mr. Sharma?"),
        ("c", "Yes, speaking."),
        *middle,
        ("a", "Thank you for your time. Have a good day."),
    ]


@pytest.fixture(scope="session")
def pack():
    return load_policy()


@pytest.fixture(scope="session")
def engine(pack):
    return AuditEngine(pack)


@pytest.fixture
def audit(engine):
    def _audit(turns, **kw):
        return engine.audit(parse_call(make_call(turns, **kw)))

    return _audit
