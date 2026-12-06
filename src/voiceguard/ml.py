"""ML recall net: a small utterance classifier that catches paraphrases the
deterministic rules miss.

Tiered design (cheap -> expensive):
  1. rules (all calls, ~0.4 ms)          high precision, exact evidence
  2. this classifier (all agent turns)   recall net -> REVIEW, never auto-FAIL
  3. LLM judge (only REVIEW calls)       adjudicates, see judge.py

Model: TF-IDF over character n-grams (robust to misspelling/obfuscation that
survives normalisation) + word n-grams, one-vs-rest Complement Naive Bayes,
implemented without numpy/scikit-learn (see textclf.py for the trade-off).

Training data (deterministic, ~10 s, rebuilt at start-up instead of shipping a
pickle, so no untrusted deserialisation):
  synthetic  the dev + holdout phrasings and the spent blind-1/blind-2 pools,
             with perturbation augmentation. blind-3 is never used.
  real       realdata/train only: HateXplain posts (P03 labels from 3 human
             annotators), ABCD and Taskmaster-2 flights agent turns that no
             rule flags (benign) and Banking77 queries (benign).
The first version trained on synthetic text alone and sent 44% of real,
compliant ABCD/Taskmaster calls to REVIEW (realdata/results_baseline_ad919d2.json);
the real negatives are what fixed that, together with per-domain heads (HEADS).
Per-label thresholds on the log-odds were chosen on realdata/val, never on test.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from .datagen import BLIND, BLIND2, HARD_NEG, V, perturb
from .detectors.base import CallView
from .models import AuditResult
from .normalize import normalise_turn
from .policy import load_policy
from .textclf import TfidfComplementNB, features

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


def _synthetic(rng: random.Random) -> tuple[list[str], list[list[str]]]:
    X: list[str] = []
    Y: list[list[str]] = []

    def add(text: str, labels: list[str], copies: tuple = ([], ["asr"], ["stretch"], ["leet"], ["asr", "stretch"])) -> None:
        for kinds in copies:
            t = perturb(text, rng, kinds) if kinds else text
            X.append(normalise_turn("agent", t).lex)
            Y.append(labels)

    for pid in LABELS:
        for s in V[pid][0] + V[pid][1] + BLIND[pid] + BLIND2[pid]:  # never BLIND3
            add(s.format(amt="5,000"), [pid])
    for pid in ("P02", "P04", "P09", "P03"):
        for s in HARD_NEG[pid][0] + HARD_NEG[pid][1]:
            add(s, [])
    for key in ("P10_good", "P12_good", "P13_good", "P05_good", "P14_refuse", "P07_honest"):
        for s in V[key][0]:
            add(s, [])
    for s in _BENIGN:
        add(s, [])
    return X, Y


def _real(rng: random.Random, n_agent: int = 8000, n_customer: int = 3000) -> tuple[list[str], list[list[str]], list[str]]:
    """Real training rows with a domain tag: 'social' (HateXplain) or 'service'."""
    from .realeval import REALDATA, load

    X: list[str] = []
    Y: list[list[str]] = []
    if not (REALDATA / "train").is_dir():
        return X, Y, []
    for r in load("train", "abuse_hatexplain"):
        X.append(normalise_turn("agent", r["text"]).lex)
        Y.append(["P03"] if r["label"] else [])
    n_social = len(X)
    # ABCD agent turns are benign negatives, except turns a rule flags: those are
    # dropped, not used as positives (as weak labels they taught the P02 head that
    # "zip code" and "security question", which co-occur with PIN asks, mean OTP).
    pack = load_policy()
    rules = [pack.phrases[k] for k in ("credential_ask", "threat", "abuse_directed", "profanity", "misleading")]
    for name, cap in (("dialogues_abcd", n_agent), ("dialogues_tm2_flights", n_agent // 2)):
        turns = sorted({t["text"] for d in load("train", name) for t in d["turns"] if t["speaker"] == "agent"})
        rng.shuffle(turns)
        kept = 0
        for text in turns:
            if kept >= cap:
                break
            n = normalise_turn("agent", text)
            if not any(ps.search(n.sq) for ps in rules):
                X.append(n.lex)
                Y.append([])
                kept += 1
    queries = load("train", "customer_banking77")
    rng.shuffle(queries)
    for r in queries[:n_customer]:
        X.append(normalise_turn("agent", r["text"]).lex)
        Y.append([])
    D = ["social"] * n_social + ["service"] * (len(X) - n_social)
    # Romanized Hinglish conversation turns (CMU Hinglish DoG train), benign. Tagged
    # "hinglish" so only the P02/P04/P09 heads see them (see HEADS).
    hinglish = sorted({t["text"] for d in load("train", "dialogues_cmu_hinglish") for t in d["turns"]})
    for text in hinglish:
        n = normalise_turn("agent", text)
        if not any(ps.search(n.sq) for ps in rules):
            X.append(n.lex)
            Y.append([])
            D.append("hinglish")
    return X, Y, D


def _training_set(seed: int = 13, real: bool = True) -> tuple[list[str], list[list[str]], list[str]]:
    """Rows (text, labels, domain); domain is 'synthetic', 'social' or 'service'."""
    rng = random.Random(seed)
    X, Y = _synthetic(rng)
    D = ["synthetic"] * len(X)
    if real:
        Xr, Yr, Dr = _real(rng)
        X += Xr
        Y += Yr
        D += Dr
    return X, Y, D


# Each head only sees domains in which it has positives. All real P03 positives
# are social-media posts; trained against customer-service negatives as well, the
# P03 head learned "social-media register = abusive" and flagged 50% of real
# music/food assistant calls (realdata/results_test_v1.json). Trained on the
# within-domain contrast (toxic vs normal HateXplain posts, plus synthetic) it
# has to learn the abuse itself.
# Hinglish negatives go to the P02/P04/P09 heads only: there are no real Hinglish
# abuse positives in training, so for the P03 head they would teach "Hinglish = benign".
HEADS = ((("P03",), ("synthetic", "social")), (("P02", "P04", "P09"), ("synthetic", "social", "service", "hinglish")))

# log-odds thresholds per label, chosen on realdata/val: ABCD dev and Taskmaster-2
# hotels (reviewer load 1.4% / 2.2% of real calls), HateXplain and Civil Comments val (P03)
THRESHOLDS = {"P02": 2.0, "P03": 4.0, "P04": 2.0, "P09": 2.0}


class UtteranceScorer:
    """Scores every agent turn; a decision value >= threshold that no rule
    confirmed becomes a suspicion (REVIEW)."""

    def __init__(self, thresholds: dict[str, float] | None = None, seed: int = 13, alpha: float = 0.1,
                 real: bool = True):
        X, Y, D = _training_set(seed, real)
        F = [features(x) for x in X]
        self.heads = []
        for labels, domains in HEADS:
            rows = [i for i, d in enumerate(D) if d in domains]
            model = TfidfComplementNB(labels, alpha=alpha, min_df=2, fit_prior=False)
            self.heads.append(model.fit([X[i] for i in rows], [Y[i] for i in rows], [F[i] for i in rows]))
        self.thresholds = dict(THRESHOLDS if thresholds is None else thresholds)
        self.n_train = len(X)

    def decision(self, text: str) -> dict[str, float]:
        f = features(text)
        out: dict[str, float] = {}
        for head in self.heads:
            out.update(head.decision(text, f))
        return out

    def score_texts(self, texts: list[str]) -> list[dict[str, float]]:
        return [self.decision(t) for t in texts]

    def suspicions(self, view: CallView, res: AuditResult) -> list[dict[str, Any]]:
        idx = view.agent_turns()
        if not idx:
            return []
        confirmed = {v.policy_id for v in res.violations}
        out = []
        for i, scores in zip(idx, self.score_texts([view.turns[i].lex for i in idx])):
            for pid, s in scores.items():
                if s >= self.thresholds[pid] and pid not in confirmed:
                    out.append({"policy": pid, "turn": i, "score": round(s, 3), "source": "ml"})
        return out


_CACHE: dict[str, UtteranceScorer] = {}


def load_or_train_scorer() -> UtteranceScorer:
    """Process-wide singleton. The batch pipeline warms it in the parent so that
    forked workers inherit the trained model instead of retraining it."""
    if "default" not in _CACHE:
        _CACHE["default"] = UtteranceScorer()
    return _CACHE["default"]
