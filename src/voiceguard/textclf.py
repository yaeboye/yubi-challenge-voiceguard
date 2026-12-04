"""Dependency-free sparse text classifier (TF-IDF + one-vs-rest Complement NB).

Why not scikit-learn: the training set is a few hundred utterances, and the
scientific Python stack (numpy+scipy+sklearn, ~70 MB of wheels) dominated the
container build time against a hard 3-minute build-and-run budget. Complement
Naive Bayes (Rennie et al., 2003) is a strong baseline for short-text
classification with skewed classes, trains in one pass and is bit-for-bit
deterministic, which the audit trail needs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
from typing import Iterable, Sequence

_WORD = re.compile(r"[a-z0-9']+")


def features(text: str, char_n: tuple[int, int] = (2, 5), word_n: tuple[int, int] = (1, 2)) -> Counter[str]:
    """Character n-grams inside word boundaries (robust to residual obfuscation)
    plus word uni/bi-grams, like sklearn's char_wb + word analyzers."""
    f: Counter[str] = Counter()
    words = _WORD.findall(text)
    for w in words:
        padded = f" {w} "
        for n in range(char_n[0], char_n[1] + 1):
            f.update(["c:" + padded[i: i + n] for i in range(len(padded) - n + 1)])
    for n in range(word_n[0], word_n[1] + 1):
        f.update(["w:" + " ".join(words[i: i + n]) for i in range(len(words) - n + 1)])
    return f


class TfidfComplementNB:
    def __init__(self, labels: Sequence[str], alpha: float = 0.3, min_df: int = 1, fit_prior: bool = True):
        self.labels = tuple(labels)
        self.alpha = alpha
        # min_df prunes one-off n-grams (most of a large char-n-gram vocabulary);
        # fit_prior=False scores every label as if balanced, so a label with few
        # positives is not silenced by a large real negative set.
        self.min_df = min_df
        self.fit_prior = fit_prior
        self.idf: dict[str, float] = {}
        # per label: weight vector of the "positive vs rest" log-ratio
        self.w: dict[str, dict[str, float]] = {}
        self.b: dict[str, float] = {}

    def _tfidf(self, f: Counter[str]) -> dict[str, float]:
        # sublinear tf * idf, L2-normalised separately per block (char / word)
        # so the many char n-grams cannot drown out the few word n-grams
        idf = self.idf
        chars: dict[str, float] = {}
        words: dict[str, float] = {}
        for t, c in f.items():
            i = idf.get(t)
            if i is not None:
                (chars if t[0] == "c" else words)[t] = (1.0 + math.log(c)) * i
        out: dict[str, float] = {}
        for block in (chars, words):
            norm = math.sqrt(sum(x * x for x in block.values())) or 1.0
            for t, x in block.items():
                out[t] = x / norm
        return out

    def fit(self, texts: Sequence[str], y: Sequence[Iterable[str]],
            feats: Sequence[Counter[str]] | None = None) -> "TfidfComplementNB":
        # feats: precomputed features(texts), when several models share a corpus
        feats = list(feats) if feats is not None else [features(t) for t in texts]
        n = len(feats)
        df: Counter[str] = Counter()
        for f in feats:
            df.update(f.keys())
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1.0 for t, d in df.items() if d >= self.min_df}
        X = [self._tfidf(f) for f in feats]
        Y = [set(ls) for ls in y]
        vocab = sorted(self.idf)
        V = len(vocab)
        for lab in self.labels:
            pos: dict[str, float] = defaultdict(float)
            neg: dict[str, float] = defaultdict(float)
            npos = 0
            for x, ys in zip(X, Y):
                tgt = pos if lab in ys else neg
                npos += lab in ys
                for t, v in x.items():
                    tgt[t] += v
            sp, sn = sum(pos.values()), sum(neg.values())
            w = {}
            for t in vocab:
                lp = math.log((pos.get(t, 0.0) + self.alpha) / (sp + self.alpha * V))
                ln = math.log((neg.get(t, 0.0) + self.alpha) / (sn + self.alpha * V))
                w[t] = lp - ln
            self.w[lab] = w
            prior = (npos + 1) / (n + 2)
            self.b[lab] = math.log(prior / (1 - prior)) if self.fit_prior else 0.0
        return self

    def decision(self, text: str, feats: Counter[str] | None = None) -> dict[str, float]:
        x = self._tfidf(feats if feats is not None else features(text))
        return {lab: self.b[lab] + sum(v * self.w[lab].get(t, 0.0) for t, v in x.items()) for lab in self.labels}

    def predict_proba(self, text: str, temperature: float = 1.0) -> dict[str, float]:
        return {k: 1.0 / (1.0 + math.exp(-d / temperature)) for k, d in self.decision(text).items()}


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class TfidfLogReg(TfidfComplementNB):
    """One-vs-rest L2 logistic regression on the same sparse TF-IDF features,
    trained with AdaGrad over a fixed, seeded sample order (deterministic)."""

    def __init__(self, labels: Sequence[str], l2: float = 1e-4, epochs: int = 25, lr: float = 0.5, seed: int = 13):
        super().__init__(labels)
        self.l2, self.epochs, self.lr, self.seed = l2, epochs, lr, seed

    def fit(self, texts: Sequence[str], y: Sequence[Iterable[str]]) -> "TfidfLogReg":
        import random

        feats = [features(t) for t in texts]
        n = len(feats)
        df: Counter[str] = Counter()
        for f in feats:
            df.update(f.keys())
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1.0 for t, d in df.items() if d >= self.min_df}
        X = [self._tfidf(f) for f in feats]
        Y = [set(ls) for ls in y]
        order = list(range(n))
        for lab in self.labels:
            npos = sum(lab in ys for ys in Y)
            # class_weight="balanced"
            wpos = n / (2.0 * max(1, npos))
            wneg = n / (2.0 * max(1, n - npos))
            w: dict[str, float] = defaultdict(float)
            g2: dict[str, float] = defaultdict(lambda: 1e-8)
            b, gb = 0.0, 1e-8
            rng = random.Random(self.seed)
            for _ in range(self.epochs):
                rng.shuffle(order)
                for i in order:
                    x, t = X[i], 1.0 if lab in Y[i] else 0.0
                    p = _sigmoid(b + sum(v * w[k] for k, v in x.items()))
                    err = (p - t) * (wpos if t else wneg)
                    for k, v in x.items():
                        g = err * v + self.l2 * w[k]
                        g2[k] += g * g
                        w[k] -= self.lr * g / math.sqrt(g2[k])
                    gb += err * err
                    b -= self.lr * err / math.sqrt(gb)
            self.w[lab] = dict(w)
            self.b[lab] = b
        return self
