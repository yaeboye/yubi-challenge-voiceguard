"""Core data model: calls, violations, verdicts and the severity lattice."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import IntEnum
import hashlib
import json
import re
from typing import Any


class Severity(IntEnum):
    NONE = 0
    MEDIUM = 1
    HIGH = 2
    CRITICAL = 3


class Verdict(IntEnum):
    """Totally ordered verdict lattice. Aggregation is max(), so adding evidence
    can never move a call to a less severe verdict (monotonicity invariant)."""

    PASS = 0
    FLAG = 1  # medium-severity violation, goes to QA sampling
    REVIEW = 2  # audit could not be completed -> fail closed, human must look
    FAIL = 3  # high/critical violation


def verdict_for(sev: Severity) -> Verdict:
    if sev >= Severity.HIGH:
        return Verdict.FAIL
    if sev == Severity.MEDIUM:
        return Verdict.FLAG
    return Verdict.PASS


SPEAKERS = ("agent", "customer")
DIRECTIONS = ("outbound", "inbound")
_OFFSET_RE = re.compile(r"^[+-](0\d|1[0-4]):[0-5]\d$")


class ValidationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Turn:
    speaker: str
    text: str
    t: float  # seconds from call start


@dataclass(frozen=True, slots=True)
class Call:
    call_id: str
    customer_id: str
    agent_id: str
    campaign: str
    direction: str
    start_ts: datetime  # timezone-aware
    customer_utc_offset: timedelta
    duration_s: float
    turns: tuple[Turn, ...]
    content_hash: str

    @property
    def local_start(self) -> datetime:
        return self.start_ts.astimezone(timezone(self.customer_utc_offset))

    @property
    def sort_key(self) -> tuple[datetime, str]:
        # total order used for all stateful (cross-call) policies
        return (self.start_ts, self.call_id)


def canonical_hash(record: dict[str, Any]) -> str:
    blob = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _parse_offset(s: str) -> timedelta:
    if not isinstance(s, str) or not _OFFSET_RE.match(s):
        raise ValidationError(f"bad utc offset {s!r}")
    sign = -1 if s[0] == "-" else 1
    hh, mm = int(s[1:3]), int(s[4:6])
    return sign * timedelta(hours=hh, minutes=mm)


def _req_str(rec: dict, key: str, max_len: int = 256) -> str:
    v = rec.get(key)
    if not isinstance(v, str) or not v.strip():
        raise ValidationError(f"missing/empty field {key!r}")
    if len(v) > max_len:
        raise ValidationError(f"field {key!r} too long")
    return v


def parse_call(rec: Any, max_turns: int = 2000, max_turn_chars: int = 20000) -> Call:
    """Strict validation. Anything malformed raises ValidationError and the call
    is quarantined, never silently passed."""
    if not isinstance(rec, dict):
        raise ValidationError("record is not an object")
    call_id = _req_str(rec, "call_id")
    customer_id = _req_str(rec, "customer_id")
    agent_id = rec.get("agent_id") or "unknown"
    campaign = _req_str(rec, "campaign", 64)
    direction = rec.get("direction", "outbound")
    if direction not in DIRECTIONS:
        raise ValidationError(f"bad direction {direction!r}")
    ts_raw = _req_str(rec, "start_ts", 64)
    try:
        start_ts = datetime.fromisoformat(ts_raw)
    except ValueError as e:
        raise ValidationError(f"bad start_ts {ts_raw!r}") from e
    if start_ts.tzinfo is None:
        raise ValidationError("start_ts must carry a UTC offset")
    offset = _parse_offset(rec.get("customer_utc_offset", "+05:30"))
    duration = rec.get("duration_s", 0)
    if not isinstance(duration, (int, float)) or isinstance(duration, bool) or duration < 0:
        raise ValidationError("bad duration_s")
    turns_raw = rec.get("turns")
    if not isinstance(turns_raw, list):
        raise ValidationError("turns must be a list")
    if len(turns_raw) > max_turns:
        raise ValidationError("too many turns")
    turns = []
    for i, tr in enumerate(turns_raw):
        if not isinstance(tr, dict):
            raise ValidationError(f"turn {i} not an object")
        sp = tr.get("speaker")
        tx = tr.get("text")
        if sp not in SPEAKERS:
            raise ValidationError(f"turn {i} bad speaker {sp!r}")
        if not isinstance(tx, str):
            raise ValidationError(f"turn {i} text not a string")
        if len(tx) > max_turn_chars:
            raise ValidationError(f"turn {i} text too long")
        t = tr.get("t", float(i))
        if not isinstance(t, (int, float)) or isinstance(t, bool):
            raise ValidationError(f"turn {i} bad t")
        turns.append(Turn(sp, tx, float(t)))
    return Call(
        call_id=call_id,
        customer_id=customer_id,
        agent_id=str(agent_id),
        campaign=campaign,
        direction=direction,
        start_ts=start_ts,
        customer_utc_offset=offset,
        duration_s=float(duration),
        turns=tuple(turns),
        content_hash=canonical_hash(rec),
    )


@dataclass(frozen=True, slots=True)
class Violation:
    policy_id: str
    severity: Severity
    turn: int  # -1 for call-level (metadata) violations
    span: tuple[int, int]  # char span into the normalised turn text
    evidence: str  # already PII-redacted
    detector: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy_id,
            "severity": self.severity.name,
            "turn": self.turn,
            "span": list(self.span),
            "evidence": self.evidence,
            "detector": self.detector,
        }


@dataclass(slots=True)
class AuditResult:
    call_id: str
    customer_id: str
    campaign: str
    violations: list[Violation] = field(default_factory=list)
    detector_errors: list[str] = field(default_factory=list)
    # Recall-net hits (ML) that the deterministic rules did not confirm. They
    # route the call to REVIEW (or to the LLM judge); they never auto-FAIL it.
    suspicions: list[dict[str, Any]] = field(default_factory=list)
    adjudication: dict[str, Any] | None = None  # audit trail of the LLM judge, if used
    policy_version: str = ""
    latency_us: int = 0

    @property
    def max_severity(self) -> Severity:
        return max((v.severity for v in self.violations), default=Severity.NONE)

    @property
    def verdict(self) -> Verdict:
        v = verdict_for(self.max_severity)
        if self.detector_errors or self.suspicions:
            v = max(v, Verdict.REVIEW)
        return v

    @property
    def policies(self) -> list[str]:
        return sorted({v.policy_id for v in self.violations})

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "customer_id": self.customer_id,
            "campaign": self.campaign,
            "verdict": self.verdict.name,
            "max_severity": self.max_severity.name,
            "policies": self.policies,
            "violations": [v.to_dict() for v in self.violations],
            "detector_errors": self.detector_errors,
            "suspicions": self.suspicions,
            "adjudication": self.adjudication,
            "policy_version": self.policy_version,
        }
