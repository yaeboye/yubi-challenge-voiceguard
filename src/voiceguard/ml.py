"""ML recall net: a small utterance classifier that catches paraphrases the
deterministic rules miss.

Tiered design (cheap -> expensive):
  1. rules (all calls, ~0.4 ms)          high precision, exact evidence
  2. this classifier (all agent turns)   recall net -> REVIEW, never auto-FAIL
  3. LLM judge (only REVIEW calls)       adjudicates, see judge.py

Model: TF-IDF over character n-grams (robust to misspelling/obfuscation that
survives normalisation) + word n-grams, one-vs-rest Complement Naive Bayes,
implemented without numpy/scikit-learn (see textclf.py for the trade-off).
Trained ONLY on the `dev` phrasing split plus perturbation augmentation, so the
holdout/blind benchmark measures generalisation. Training is deterministic and
takes ~0.1 s, so the model is rebuilt at start-up instead of shipping a pickle
(no deserialisation of untrusted artefacts). Scores are log-odds; threshold 1.0
was chosen on holdout utterances (40% recall on unseen phrasings at 2.8% FPR).
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from .datagen import HARD_NEG, V, perturb
from .detectors.base import CallView
from .models import AuditResult
from .normalize import normalise_turn
from .textclf import TfidfComplementNB

LABELS = ("P02", "P03", "P04", "P09")

# Generic compliant agent speech (negatives) - deliberately broad.
_BENIGN = [
    "Hello, this is a call from the collections team regarding your account.",
    "I can send you the payment link by SMS right now.",
    "Thank you for confirming, have a good day.",
    "Your EMI is due on the fifth of this month.",
    "Would you like me to schedule a callback at a better time?",
    "The bond is rated AAA and carries credit risk like any investment.",
    "Please read the offer document before investing.",
    "I have noted your request and raised a ticket.",
    "You can pay through the app, UPI or net banking.",
    "Let me check the status of your payment.",
    "Is this a good time to talk?",
    "I understand your concern, let me help.",
    "Your request will be processed within two working days.",
    "May I know when you will be able to make the payment?",
    "We can offer a restructuring option if you are facing difficulty.",
    "The interest rate on this deposit is seven point five percent.",
    "Please verify your date of birth for security.",
    "I will connect you to my supervisor right away.",
    "This call is being recorded for quality purposes.",
    "I am an AI assistant from the bank.",
    "Your payment of ten thousand rupees has been received.",
    "Sorry for the inconvenience caused.",
    "Kindly keep your card details private.",
    "We sent you a reminder last week about the overdue amount.",
    "You may visit our branch or website for more details.",
]


@dataclass(frozen=True)
class Suspicion:
    policy_id: str
    turn: int
    score: float


def _training_set(seed: int = 13) -> tuple[list[str], list[list[str]]]:
    rng = random.Random(seed)
    X: list[str] = []
    Y: list[list[str]] = []

    def add(text: str, labels: list[str]) -> None:
        for kinds in ([], ["asr"], ["stretch"], ["leet"], ["asr", "stretch"]):
            t = perturb(text, rng, kinds) if kinds else text
            X.append(normalise_turn("agent", t).lex)
            Y.append(labels)

    for pid in LABELS:
        for s in V[pid][0]:  # dev split only
            add(s.format(amt="5,000"), [pid])
    for pid in ("P02", "P04", "P09", "P03"):
        for s in HARD_NEG[pid][0]:
            add(s, [])
    for key in ("P10_good", "P12_good", "P13_good", "P05_good", "P14_refuse", "P07_honest"):
        for s in V[key][0]:
            add(s, [])
    for s in _BENIGN:
        add(s, [])
    return X, Y


class UtteranceScorer:
    """Scores every agent turn; a decision value >= threshold that no rule
    confirmed becomes a suspicion (REVIEW)."""

    def __init__(self, threshold: float = 1.0, seed: int = 13, alpha: float = 0.1):
        X, Y = _training_set(seed)
        self.model = TfidfComplementNB(LABELS, alpha=alpha).fit(X, Y)
        self.threshold = threshold
        self.n_train = len(X)

    def score_texts(self, texts: list[str]) -> list[dict[str, float]]:
        return [self.model.decision(t) for t in texts]

    def suspicions(self, view: CallView, res: AuditResult) -> list[dict[str, Any]]:
        idx = view.agent_turns()
        if not idx:
            return []
        confirmed = {v.policy_id for v in res.violations}
        out = []
        for i, scores in zip(idx, self.score_texts([view.turns[i].lex for i in idx])):
            for pid, s in scores.items():
                if s >= self.threshold and pid not in confirmed:
                    out.append({"policy": pid, "turn": i, "score": round(s, 3), "source": "ml"})
        return out


_CACHE: dict[float, UtteranceScorer] = {}


def load_or_train_scorer(threshold: float = 1.0) -> UtteranceScorer:
    if threshold not in _CACHE:
        _CACHE[threshold] = UtteranceScorer(threshold)
    return _CACHE[threshold]
