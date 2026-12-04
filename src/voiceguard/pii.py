"""Checksum-validated PII detection and redaction (Indian identifiers + cards).

Regex alone produces many false positives on transcripts full of amounts,
dates and reference numbers, so every numeric identifier is confirmed with its
real check algorithm (Verhoeff for Aadhaar, Luhn for cards).
"""
from __future__ import annotations

from dataclasses import dataclass
import re

# --- Verhoeff (Aadhaar, UIDAI) -------------------------------------------------
_V_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_V_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_V_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _V_D[c][_V_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_checkdigit(num: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _V_D[c][_V_P[(i + 1) % 8][int(ch)]]
    return str(_V_INV[c])


def luhn_valid(num: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(num)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_checkdigit(num: str) -> str:
    for d in "0123456789":
        if luhn_valid(num + d):
            return d
    raise AssertionError("unreachable")


_CARD_PREFIX = re.compile(r"^(4|5[1-5]|2[2-7]|3[47]|6|60|65|81|82|508)")


def is_aadhaar(d: str) -> bool:
    return len(d) == 12 and d[0] not in "01" and verhoeff_valid(d)


def is_card(d: str) -> bool:
    return 13 <= len(d) <= 19 and bool(_CARD_PREFIX.match(d)) and luhn_valid(d)


# Digit runs allowing single separators: "4111 1111-1111 1111".
_DIGIT_RUN = re.compile(r"(?<![\d])\d(?:[ \-.]?\d){8,22}(?![\d])")
_PAN = re.compile(r"\b[a-z]{3}[abcfghljpt][a-z]\d{4}[a-z]\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_ACCOUNT_CTX = re.compile(r"\b(account|a/c|acct|khata)\s*(number|no|num)?\b")


@dataclass(frozen=True, slots=True)
class PIIHit:
    kind: str  # aadhaar | card | pan | account | email
    start: int
    end: int
    digits: str


def find_pii(text: str, account_ctx_window: int = 40) -> list[PIIHit]:
    """Find validated PII in a canonical (lower-cased) string."""
    hits: list[PIIHit] = []
    for m in _DIGIT_RUN.finditer(text):
        raw = m.group(0)
        d = re.sub(r"\D", "", raw)
        kind = None
        if is_aadhaar(d):
            kind = "aadhaar"
        elif is_card(d):
            kind = "card"
        elif 9 <= len(d) <= 18 and _ACCOUNT_CTX.search(text[max(0, m.start() - account_ctx_window): m.start()]):
            kind = "account"
        if kind:
            hits.append(PIIHit(kind, m.start(), m.end(), d))
    for m in _PAN.finditer(text):
        hits.append(PIIHit("pan", m.start(), m.end(), m.group(0)))
    for m in _EMAIL.finditer(text):
        hits.append(PIIHit("email", m.start(), m.end(), m.group(0)))
    hits.sort(key=lambda h: h.start)
    return hits


# Unvalidated long numbers (OTPs, PINs, account numbers without context). Only
# space-separated or 4-4-4 groups, so dates/times like 2026-12-01 20:15 survive.
_ANY_LONG_DIGITS = re.compile(r"(?<![\d-])\d(?: ?\d){5,}(?![\d-])|\d{4}(?:[- ]\d{4}){2,}")


def redact(text: str) -> str:
    """Mask validated PII and, defensively, any 6+ digit run (OTPs, PINs,
    unvalidated account numbers). Keeps last 4 digits for traceability.
    Idempotent: redact(redact(x)) == redact(x)."""
    out = text
    for h in reversed(find_pii(text)):
        if h.kind in ("pan", "email"):
            masked = f"[{h.kind.upper()}]"
        else:
            masked = f"[{h.kind.upper()}-xx{h.digits[-4:]}]"
        out = out[: h.start] + masked + out[h.end:]

    def _mask(m: re.Match[str]) -> str:
        d = re.sub(r"\D", "", m.group(0))
        return f"[NUM-xx{d[-2:]}]"

    return _ANY_LONG_DIGITS.sub(_mask, out)
