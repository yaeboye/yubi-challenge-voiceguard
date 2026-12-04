"""Phrase matching with negation scoping.

"We will never ask for your OTP" is a *compliant* sentence that contains the
trigger "ask for your OTP". A naive keyword audit flags it, which destroys
precision and teaches operators to ignore alerts. Negation is resolved by
walking backwards from the trigger through scope-transparent tokens
(aux verbs, determiners, object pronouns, the policy's own verbs); hitting a
negator negates, hitting any other content word ends the scope. This handles
both "we will not involve the police" (negated) and the ASR-unpunctuated
"if you dont pay we will send police" (NOT negated: scope stops at "we").
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

NEGATORS = frozenset(
    "not never no dont don't doesnt doesn't didnt didn't wont won't cannot cant can't "
    "shouldnt shouldn't mustnt mustn't wouldnt wouldn't neither nor nahi nahin mat "
    "without nobody none isnt isn't arent aren't wasnt wasn't".split()
)

SCOPE_TRANSPARENT = frozenset(
    """a an the any anyone anybody your my our his her their its this that these those
    is are was were be been being am will would shall should can could may might must
    do does did have has had ever really actually even also just at all
    completely totally fully absolutely entirely truly very so always
    you us me him them it for with to of by from on about over via
    ask asking asked share sharing tell telling give giving send sending provide providing
    disclose disclosing reveal revealing involve involving file filing call calling take
    taking contact contacting inform informing need needs require requires request
    question intention reason chance way called considered described
    investment product scheme bond fund deposit
    want wants intend intends plan plans planning wish going go threaten threatening
    say saying promise promising guarantee offer offering claim claiming make making
    ki ko se ka ke hum aap""".split()
)

def _squeezed(words: frozenset[str]) -> frozenset[str]:
    return words | frozenset(re.sub(r"([a-z])\1+", r"\1", w) for w in words)


# matching runs on squeezed text ("will" -> "wil"), so accept both spellings
NEGATORS = _squeezed(NEGATORS)
SCOPE_TRANSPARENT = _squeezed(SCOPE_TRANSPARENT)

_WORD = re.compile(r"[a-z']+|\d+")
_CLAUSE_BREAK = re.compile(r"[.;:!?]|\bbut\b|\bhowever\b|\bwarna\b|\botherwise\b")


def is_negated(text: str, start: int, max_back: int = 7) -> bool:
    prefix = text[:start]
    br = None
    for br in _CLAUSE_BREAK.finditer(prefix):
        pass
    if br is not None:
        prefix = prefix[br.end():]
    toks = _WORD.findall(prefix)
    for tok in reversed(toks[-max_back:]):
        if tok in NEGATORS or tok.endswith("n't"):
            return True
        if tok not in SCOPE_TRANSPARENT:
            return False
    return False


@dataclass(frozen=True, slots=True)
class Match:
    start: int
    end: int
    text: str
    label: str


class PhraseSet:
    """A named group of regex alternatives compiled into one pattern."""

    def __init__(self, label: str, patterns: Iterable[str], negatable: bool = True):
        pats = list(patterns)
        if not pats:
            raise ValueError(f"empty phrase set {label}")
        self.label = label
        self.negatable = negatable
        self._re = re.compile(r"\b(?:" + "|".join(f"(?:{p})" for p in pats) + r")\b")

    def finditer(self, text: str, respect_negation: bool = True) -> Iterable[Match]:
        for m in self._re.finditer(text):
            if respect_negation and self.negatable and is_negated(text, m.start()):
                continue
            yield Match(m.start(), m.end(), m.group(0), self.label)

    def first(self, text: str, respect_negation: bool = True) -> Match | None:
        return next(iter(self.finditer(text, respect_negation)), None)

    def search(self, text: str, respect_negation: bool = True) -> bool:
        return self.first(text, respect_negation) is not None


def snippet(text: str, start: int, end: int, pad: int = 40) -> tuple[str, int, int]:
    s = max(0, start - pad)
    e = min(len(text), end + pad)
    return text[s:e], s, e
