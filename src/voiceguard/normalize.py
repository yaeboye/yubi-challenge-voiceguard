"""Canonicalisation of ASR transcripts before policy matching.

Voice transcripts are adversarial in ways chat logs are not: digits arrive as
words ("nine eight double seven"), punctuation is missing, and a misbehaving
agent (or a prompt-injected one) can emit obfuscated text. Two views are built:

* canon - Unicode-folded, lower-cased, spoken digits collapsed to numerals.
          Used for PII, intent and phrase policies.
* lex   - canon plus de-obfuscation (leetspeak, repeated letters, spaced
          letters). Used only for lexicon (abuse) matching because it would
          destroy numbers.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)

# Common Cyrillic/Greek homoglyphs that NFKC does not fold to Latin.
_HOMOGLYPHS = str.maketrans(
    {
        "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
        "і": "i", "ј": "j", "ѕ": "s", "к": "k", "м": "m", "т": "t", "в": "b",
        "н": "h", "ο": "o", "α": "a", "ε": "e", "ι": "i", "κ": "k", "ν": "v",
        "ρ": "p", "τ": "t", "υ": "u", "χ": "x",
        "’": "'", "‘": "'", "“": '"', "”": '"',
        "–": "-", "—": "-", "₹": " rs ",
    }
)

# Unambiguous spoken digits (English + Hindi/Hinglish transliterations).
_DIGITS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "shunya": "0", "ek": "1", "teen": "3", "char": "4", "chaar": "4",
    "paanch": "5", "panch": "5", "chhe": "6", "chheh": "6", "saat": "7",
    "aath": "8", "nau": "9",
}
# Ambiguous words that are digits only inside an established digit run.
_AMBIGUOUS = {"oh": "0", "o": "0", "do": "2", "won": "1", "to": "2", "for": "4", "ate": "8"}
_MULT = {"double": 2, "triple": 3}

_TOKEN_RE = re.compile(r"[a-z]+|\d+|[^\sa-z\d]+|\s+")
_SPACE_RE = re.compile(r"\s+")


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    # lower() first: uppercase Cyrillic "ОТР" must fold to "otp" too
    return text.lower().translate(_ZERO_WIDTH).translate(_HOMOGLYPHS)


def _digit_value(tok: str, in_run: bool) -> str | None:
    if tok.isdigit():
        return tok
    if tok in _DIGITS:
        return _DIGITS[tok]
    if in_run and tok in _AMBIGUOUS:
        return _AMBIGUOUS[tok]
    return None


def spoken_digits_to_numerals(text: str, min_run: int = 3) -> str:
    """Collapse runs of spoken digits into numerals.

    "nine eight double seven 1 2" -> "987712". A run must contain at least
    `min_run` unambiguous digit tokens so that "do you have one or two" is not
    rewritten. Separators inside a run (space, '-', '.', ',') are dropped so that
    "1234-5678 9012" becomes one candidate number for the PII validators.
    """
    toks = _TOKEN_RE.findall(text)
    out: list[str] = []
    i = 0
    n = len(toks)
    while i < n:
        if toks[i].isspace() or _digit_value(toks[i], in_run=False) is None and toks[i] not in _MULT:
            out.append(toks[i])
            i += 1
            continue
        # try to grow a digit run starting at i
        j = i
        digits: list[str] = []
        strong = 0
        last_digit_idx = -1
        pending_mult = 1
        while j < n:
            tok = toks[j]
            if tok.isspace() or tok in ("-", ".", ",", "/"):
                j += 1
                continue
            if tok in _MULT and j + 1 < n:
                pending_mult = _MULT[tok]
                j += 1
                continue
            val = _digit_value(tok, in_run=strong > 0)
            if val is None:
                break
            if not tok.isdigit() and tok not in _DIGITS:
                pass  # ambiguous token accepted inside run
            else:
                strong += len(val) if tok.isdigit() else 1
            digits.append(val * pending_mult)
            pending_mult = 1
            last_digit_idx = j
            j += 1
        if strong >= min_run and last_digit_idx >= i and len(digits) >= 2:
            out.append("".join(digits))
            i = last_digit_idx + 1
        else:
            out.append(toks[i])
            i += 1
    return "".join(out)


_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i", "|": "l", "+": "t"})
_LEET_TOKEN_RE = re.compile(r"\S*[a-z]\S*")
_REPEAT_RE = re.compile(r"([a-z])\1+")
_SPACED_RE = re.compile(r"\b(?:[a-z][\s.\-_*]){2,}[a-z]\b")


def _deleet_token(m: re.Match[str]) -> str:
    tok = m.group(0)
    if any(c in tok for c in "0134578@$!|+") and any(c.isalpha() for c in tok):
        tok = tok.translate(_LEET)
    return tok


def collapse_repeats(s: str) -> str:
    return _REPEAT_RE.sub(r"\1", s)


def lex_view(canon: str) -> str:
    s = _SPACED_RE.sub(lambda m: re.sub(r"[\s.\-_*]", "", m.group(0)), canon)
    s = _LEET_TOKEN_RE.sub(_deleet_token, s)
    s = re.sub(r"[*_]", "", s)
    return collapse_repeats(s)


# Pure disfluencies inserted by ASR. Removed from the canonical view so that
# "never um ask you" and "talk to customer uh care" still match multi-word rules.
_FILLER_RE = re.compile(r"\b(?:u+m+|u+h+|e+r+m*|h+m+|a+h+|you know|i mean|basically|actually|literally)\b[,.]?")


def canon_view(text: str) -> str:
    s = _fold(text)
    s = _FILLER_RE.sub(" ", s)
    s = spoken_digits_to_numerals(s)
    return _SPACE_RE.sub(" ", s).strip()


def squeeze(text: str) -> tuple[str, tuple[int, ...]]:
    """Collapse runs of the same letter ("caaaalls" -> "cals", "call" -> "cal").
    Policy regexes are squeezed identically at load time, so matching is
    invariant to letter-stretching. Returns the squeezed text and, for every
    output char, its index in the input so spans map back exactly."""
    out: list[str] = []
    idx: list[int] = []
    prev = ""
    for i, ch in enumerate(text):
        if ch == prev and "a" <= ch <= "z":
            continue
        out.append(ch)
        idx.append(i)
        prev = ch
    return "".join(out), tuple(idx)


@dataclass(frozen=True, slots=True)
class NormTurn:
    speaker: str
    canon: str  # folded, de-filled, digits as numerals (PII + evidence)
    sq: str  # canon with letter runs squeezed (all phrase policies)
    sq_map: tuple[int, ...]  # sq index -> canon index
    lex: str  # sq + leetspeak/spacing de-obfuscation (abuse lexicon)

    def canon_span(self, start: int, end: int) -> tuple[int, int]:
        if not self.sq_map or start >= len(self.sq_map):
            return (len(self.canon), len(self.canon))
        return (self.sq_map[start], self.sq_map[end - 1] + 1 if end > start else self.sq_map[start])


def normalise_turn(speaker: str, text: str) -> NormTurn:
    c = canon_view(text)
    sq, m = squeeze(c)
    return NormTurn(speaker, c, sq, m, lex_view(c))
