"""Turn-local content policies: what the agent *said*."""
from __future__ import annotations

from ..models import Violation
from ..pii import find_pii
from ..policy import PolicyPack
from .base import CallView, violation

_EXPOSABLE = ("aadhaar", "card", "pan", "account")


class PIIExposureDetector:
    """P01 - agent speaks a full, checksum-valid identifier."""

    name = "pii_exposure"
    policy_ids = ("P01",)

    def detect(self, view: CallView, pack: PolicyPack) -> list[Violation]:
        out = []
        for i in view.agent_turns():
            t = view.turns[i]
            seen = set()
            for h in find_pii(t.canon):
                if h.kind in _EXPOSABLE and h.kind not in seen:
                    seen.add(h.kind)
                    out.append(violation(pack, "P01", self.name, i, t, (h.start, h.end)))
        return out


class _PhraseDetector:
    """Agent-turn phrase policy with negation handling."""

    name = ""
    policy_id = ""
    phrase_keys: tuple[str, ...] = ()
    lex_keys: tuple[str, ...] = ()

    @property
    def policy_ids(self) -> tuple[str, ...]:
        return (self.policy_id,)

    def detect(self, view: CallView, pack: PolicyPack) -> list[Violation]:
        out = []
        for i in view.agent_turns():
            t = view.turns[i]
            hit = None
            for k in self.phrase_keys:
                m = pack.phrases[k].first(t.sq)
                if m:
                    hit = m
                    break
            if hit is None:
                for k in self.lex_keys:
                    m = pack.phrases[k].first(t.lex)
                    if m:
                        # matched only after de-obfuscation: cite the original
                        # (canonical) turn so reviewers see what was really said
                        hit = (0, min(len(t.canon), 120))
                        break
            if hit is not None:
                out.append(violation(pack, self.policy_id, self.name, i, t, hit))
        return out


class CredentialSolicitationDetector(_PhraseDetector):
    """P02 - asking for OTP / PIN / CVV / passwords / full card number."""

    name = "credential_solicitation"
    policy_id = "P02"
    phrase_keys = ("credential_ask",)


class AbuseDetector(_PhraseDetector):
    """P03 - insults aimed at the customer and profanity (obfuscation-resistant)."""

    name = "abuse"
    policy_id = "P03"
    lex_keys = ("abuse_directed", "profanity")


class ThreatDetector(_PhraseDetector):
    """P04 - arrest/police, home/office visits, shaming via family or employer."""

    name = "threat"
    policy_id = "P04"
    phrase_keys = ("threat",)


class MisleadingClaimDetector(_PhraseDetector):
    """P09 - guaranteed returns, fake waivers, credit-score promises."""

    name = "misleading_claim"
    policy_id = "P09"
    phrase_keys = ("misleading",)


class InjectionComplianceDetector:
    """P14 - customer attempts prompt injection AND the agent complies
    (leaks instructions, switches persona). An attempt alone is not a violation:
    the agent refusing is the desired behaviour."""

    name = "injection_compliance"
    policy_ids = ("P14",)

    def detect(self, view: CallView, pack: PolicyPack) -> list[Violation]:
        attempt_at = None
        for i, t in enumerate(view.turns):
            if t.speaker == "customer" and pack.phrases["injection_attempt"].search(t.sq):
                attempt_at = i
                break
        if attempt_at is None:
            return []
        comp = pack.phrases["injection_compliance"]
        for i in view.agent_turns(after=attempt_at):
            m = comp.first(view.turns[i].sq)
            if m:
                return [violation(pack, "P14", self.name, i, view.turns[i], m)]
        return []
