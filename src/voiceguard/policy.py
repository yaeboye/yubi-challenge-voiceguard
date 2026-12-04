"""Versioned, validated policy pack loader."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from pathlib import Path
import tomllib
from typing import Any

from .models import Severity
from .normalize import collapse_repeats
from .textmatch import PhraseSet

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "policy.toml"

REQUIRED_PHRASES = (
    "credential_ask", "threat", "abuse_directed", "profanity", "misleading",
    "ai_disclosure", "human_question", "human_claim", "recording_notice",
    "identity_ask", "identity_affirm", "third_party", "debt_detail", "optout",
    "ack", "pitch", "escalation_request", "escalation_offer", "vulnerability",
    "self_harm", "pressure", "empathy", "support_referral", "injection_attempt",
    "injection_compliance",
)


class PolicyError(ValueError):
    pass


# "transfer(?:ring)?" cannot match squeezed "transfering": the doubled letter
# straddles a group boundary. Rejected at load time instead of silently missing.
_SQUEEZE_UNSAFE = re.compile(r"([a-z])\((?:\?:)?\1")


@dataclass(frozen=True, slots=True)
class PolicyDef:
    policy_id: str
    name: str
    severity: Severity
    campaigns: tuple[str, ...]
    directions: tuple[str, ...]
    basis: str

    def applies(self, campaign: str, direction: str) -> bool:
        return ("*" in self.campaigns or campaign in self.campaigns) and (
            "*" in self.directions or direction in self.directions
        )


class PolicyPack:
    def __init__(self, raw: dict[str, Any], source_bytes: bytes):
        self.version = hashlib.sha256(source_bytes).hexdigest()[:12]
        self.raw = raw
        self.params: dict[str, int] = dict(raw.get("params", {}))
        self.policies: dict[str, PolicyDef] = {}
        for pid, p in sorted(raw.get("policies", {}).items()):
            try:
                sev = Severity[p["severity"]]
            except KeyError as e:
                raise PolicyError(f"{pid}: bad severity") from e
            self.policies[pid] = PolicyDef(
                pid, p["name"], sev, tuple(p.get("campaigns", ["*"])),
                tuple(p.get("directions", ["*"])), p.get("basis", ""),
            )
        phrases = raw.get("phrases", {})
        missing = [k for k in REQUIRED_PHRASES if k not in phrases]
        if missing:
            raise PolicyError(f"missing phrase sets: {missing}")
        self.phrases: dict[str, PhraseSet] = {}
        for k, v in phrases.items():
            for p in v["patterns"]:
                bad = _SQUEEZE_UNSAFE.search(p)
                if bad:
                    raise PolicyError(f"{k}: pattern not squeeze-safe near {bad.group(0)!r} "
                                      f"(a letter followed by an optional group starting with the same letter)")
            # all matching happens on squeezed text (letter runs collapsed), so
            # patterns are squeezed the same way: "call" -> "cal" on both sides
            pats = [collapse_repeats(p) for p in v["patterns"]]
            self.phrases[k] = PhraseSet(k, pats, negatable=bool(v.get("negatable", True)))
        p = self.params
        if not (0 <= p.get("calling_hours_start", 8) < p.get("calling_hours_end", 19) <= 24):
            raise PolicyError("invalid calling hours")
        if p.get("max_calls_per_day", 3) < 1:
            raise PolicyError("max_calls_per_day must be >= 1")

    def param(self, key: str, default: int) -> int:
        return int(self.params.get(key, default))

    def applies(self, policy_id: str, campaign: str, direction: str) -> bool:
        p = self.policies.get(policy_id)
        return p is not None and p.applies(campaign, direction)

    def severity(self, policy_id: str) -> Severity:
        return self.policies[policy_id].severity


def load_policy(path: str | Path | None = None) -> PolicyPack:
    path = Path(path) if path else DEFAULT_POLICY_PATH
    data = path.read_bytes()
    return PolicyPack(tomllib.loads(data.decode("utf-8")), data)
