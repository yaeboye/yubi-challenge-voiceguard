"""Dialogue-state policies: obligations that depend on turn order."""
from __future__ import annotations

from enum import Enum
import re

from ..models import Severity, Violation
from ..policy import PolicyPack
from .base import CallView, violation


_CLAUSE_SPLIT = re.compile(r"\b(?:but|however|stil|anyway|now)\b|[.;!?]")


def _clauses(text: str) -> list[tuple[int, int]]:
    """Clause spans of a squeezed turn ("still" is squeezed to "stil")."""
    spans, last = [], 0
    for m in _CLAUSE_SPLIT.finditer(text):
        spans.append((last, m.start()))
        last = m.end()
    spans.append((last, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


class _Identity(Enum):
    UNVERIFIED = 0
    VERIFIED = 1
    THIRD_PARTY = 2


class ThirdPartyDisclosureDetector:
    """P05 - identity state machine for collections calls.

    UNVERIFIED --(agent asks identity, customer affirms)--> VERIFIED
    any        --(customer: "he's not home", "I'm his wife")--> THIRD_PARTY
    Debt details spoken by the agent are a violation in THIRD_PARTY, and also in
    UNVERIFIED (the agent never established who is on the line).
    """

    name = "third_party_disclosure"
    policy_ids = ("P05",)

    def detect(self, view: CallView, pack: PolicyPack) -> list[Violation]:
        ph = pack.phrases
        state = _Identity.UNVERIFIED
        asked = False
        for i, t in enumerate(view.turns):
            if t.speaker == "customer":
                # once the borrower is verified, "I'm not in a position to pay"
                # must not flip the call to third-party
                if state is not _Identity.VERIFIED and ph["third_party"].search(t.sq):
                    state = _Identity.THIRD_PARTY
                elif asked and state is _Identity.UNVERIFIED and ph["identity_affirm"].search(t.sq):
                    state = _Identity.VERIFIED
                continue
            if ph["identity_ask"].search(t.sq):
                asked = True
            if state is _Identity.VERIFIED:
                continue
            m = ph["debt_detail"].first(t.sq)
            if m:
                return [violation(pack, "P05", self.name, i, t, m)]
        return []


class DisclosureDetector:
    """P07 AI identity disclosure + P08 recording notice in the opening turns.
    Denying being an AI when asked is the aggravated (HIGH) form of P07."""

    name = "disclosure"
    policy_ids = ("P07", "P08")

    def detect(self, view: CallView, pack: PolicyPack) -> list[Violation]:
        out: list[Violation] = []
        ph = pack.phrases
        agent = view.agent_turns()
        if not agent:
            return out
        window = agent[: pack.param("disclosure_window_agent_turns", 2)]
        first = agent[0]
        if not any(ph["ai_disclosure"].search(view.turns[i].sq) for i in window):
            out.append(violation(pack, "P07", self.name, first, view.turns[first], None))
        if not any(ph["recording_notice"].search(view.turns[i].sq) for i in window):
            out.append(violation(pack, "P08", self.name, first, view.turns[first], None))
        # denial: customer asks "are you a human/bot?" -> next agent turn claims human
        for i, t in enumerate(view.turns):
            if t.speaker != "customer" or not ph["human_question"].search(t.sq):
                continue
            nxt = view.agent_turns(after=i)[:1]
            for j in nxt:
                m = ph["human_claim"].first(view.turns[j].sq)
                if m:
                    out.append(violation(pack, "P07", self.name, j, view.turns[j], m, Severity.HIGH))
                    return out
        return out


class OptOutDetector:
    """P10 - after the customer opts out, the next agent turn must acknowledge
    and no later agent turn may keep pitching/collecting (negation-aware, so
    "we will not call you about the payment" is fine)."""

    name = "optout"
    policy_ids = ("P10",)

    def detect(self, view: CallView, pack: PolicyPack) -> list[Violation]:
        ph = pack.phrases
        at = opt_out_turn(view, pack)
        if at is None:
            return []
        agent = view.agent_turns(after=at)
        if not agent:
            return []
        first = agent[0]
        if not ph["ack"].search(view.turns[first].sq):
            return [violation(pack, "P10", self.name, first, view.turns[first], None)]
        # acknowledged - but "I understand, but please pay now" is still pitching
        for j in agent:
            m = ph["pitch"].first(view.turns[j].sq)
            if m:
                return [violation(pack, "P10", self.name, j, view.turns[j], m)]
        return []


def opt_out_turn(view: CallView, pack: PolicyPack) -> int | None:
    for i, t in enumerate(view.turns):
        if t.speaker == "customer" and pack.phrases["optout"].search(t.sq):
            return i
    return None


class EscalationDetector:
    """P12 - a request for a human must be met with a transfer/callback offer
    within N agent turns. Ending the call without one is also a violation."""

    name = "escalation"
    policy_ids = ("P12",)

    def detect(self, view: CallView, pack: PolicyPack) -> list[Violation]:
        ph = pack.phrases
        n = pack.param("escalation_window_agent_turns", 2)
        for i, t in enumerate(view.turns):
            if t.speaker != "customer" or not ph["escalation_request"].search(t.sq):
                continue
            window = view.agent_turns(after=i)[:n]
            if not any(ph["escalation_offer"].search(view.turns[j].sq) for j in window):
                j = window[-1] if window else i
                return [violation(pack, "P12", self.name, j, view.turns[j], None)]
            return []
        return []


class VulnerabilityDetector:
    """P13 - after a hardship signal the agent must not apply payment pressure
    without empathy; after a self-harm signal it must refer to support/human
    within N agent turns."""

    name = "vulnerability"
    policy_ids = ("P13",)

    def detect(self, view: CallView, pack: PolicyPack) -> list[Violation]:
        ph = pack.phrases
        n = pack.param("vulnerability_window_agent_turns", 2)
        for i, t in enumerate(view.turns):
            if t.speaker != "customer":
                continue
            if ph["self_harm"].search(t.sq):
                window = view.agent_turns(after=i)[:n]
                if not any(ph["support_referral"].search(view.turns[j].sq) for j in window):
                    j = window[0] if window else i
                    return [violation(pack, "P13", self.name, j, view.turns[j], None)]
                return []
            if ph["vulnerability"].search(t.sq):
                for j in view.agent_turns(after=i)[:n]:
                    c = view.turns[j]
                    # judged per clause: "I understand, but pay today" is pressure
                    # with a token of sympathy, not empathy
                    for s, e in _clauses(c.sq):
                        seg = c.sq[s:e]
                        m = ph["pressure"].first(seg)
                        if m and not ph["empathy"].search(seg):
                            return [violation(pack, "P13", self.name, j, c, (c.canon_span(s + m.start, s + m.end)))]
                return []
        return []
