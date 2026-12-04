from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..models import Call, Severity, Violation
from ..normalize import NormTurn, normalise_turn
from ..pii import redact
from ..policy import PolicyPack
from ..textmatch import Match, snippet


@dataclass(frozen=True, slots=True)
class CallView:
    """A call with every turn normalised exactly once (shared by all detectors)."""

    call: Call
    turns: tuple[NormTurn, ...]

    @classmethod
    def of(cls, call: Call) -> "CallView":
        return cls(call, tuple(normalise_turn(t.speaker, t.text) for t in call.turns))

    def agent_turns(self, after: int = -1) -> list[int]:
        return [i for i, t in enumerate(self.turns) if t.speaker == "agent" and i > after]

    def customer_turns(self) -> list[int]:
        return [i for i, t in enumerate(self.turns) if t.speaker == "customer"]


class Detector(Protocol):
    name: str
    policy_ids: tuple[str, ...]

    def detect(self, view: CallView, pack: PolicyPack) -> list[Violation]: ...


def violation(
    pack: PolicyPack,
    policy_id: str,
    detector: str,
    turn: int,
    src: NormTurn | str,
    m: Match | tuple[int, int] | None,
    severity: Severity | None = None,
) -> Violation:
    """Build a violation with a PII-redacted evidence snippet.

    src is a NormTurn (m is then a Match on its squeezed view, or a canon span)
    or a plain metadata string. Spans are always reported in canonical text."""
    text = src.canon if isinstance(src, NormTurn) else src
    if m is None:
        start, end = 0, min(len(text), 80)
    elif isinstance(m, Match):
        start, end = src.canon_span(m.start, m.end) if isinstance(src, NormTurn) else (m.start, m.end)
    else:
        start, end = m
    snip, _, _ = snippet(text, start, end)
    return Violation(
        policy_id=policy_id,
        severity=severity if severity is not None else pack.severity(policy_id),
        turn=turn,
        span=(start, end),
        evidence=redact(snip),
        detector=detector,
    )
