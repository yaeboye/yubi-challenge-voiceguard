"""Normalisation, negation scoping and PII validators (unit + property tests)."""
from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st
import pytest

from voiceguard.normalize import canon_view, lex_view, normalise_turn, squeeze, spoken_digits_to_numerals
from voiceguard.pii import (find_pii, is_aadhaar, is_card, luhn_checkdigit, luhn_valid, redact,
                            verhoeff_checkdigit, verhoeff_valid)
from voiceguard.textmatch import PhraseSet, is_negated


# ---------------------------------------------------------------- checksums
def test_luhn_known_vectors():
    assert luhn_valid("4111111111111111")
    assert luhn_valid("79927398713")
    assert not luhn_valid("4111111111111112")


def test_verhoeff_known_vectors():
    # Wikipedia worked example: check digit of 236 is 3
    assert verhoeff_checkdigit("236") == "3"
    assert verhoeff_valid("2363")
    assert not verhoeff_valid("2364")


@given(st.text(alphabet="0123456789", min_size=11, max_size=11).filter(lambda s: s[0] not in "01"))
def test_generated_aadhaar_always_valid(body):
    assert is_aadhaar(body + verhoeff_checkdigit(body))


@given(st.text(alphabet="0123456789", min_size=14, max_size=14))
def test_luhn_checkdigit_roundtrip(body):
    assert luhn_valid("4" + body + luhn_checkdigit("4" + body))


@given(st.text(alphabet="0123456789", min_size=11, max_size=11).filter(lambda s: s[0] not in "01"))
def test_single_digit_typo_breaks_verhoeff(body):
    num = body + verhoeff_checkdigit(body)
    bad = num[:5] + str((int(num[5]) + 1) % 10) + num[6:]
    assert not verhoeff_valid(bad)  # Verhoeff detects all single-digit errors


# ---------------------------------------------------------------- redaction
@given(st.text(max_size=40), st.text(max_size=40),
       st.text(alphabet="0123456789", min_size=14, max_size=14))
@settings(max_examples=150)
def test_redaction_removes_every_card(pre, post, body):
    card = "4" + body + luhn_checkdigit("4" + body)
    out = redact(canon_view(f"{pre} {card} {post}"))
    assert card not in out.replace(" ", "")
    assert not any(h.kind == "card" for h in find_pii(out))


@given(st.text(max_size=120))
@settings(max_examples=200)
def test_redaction_is_idempotent(s):
    once = redact(s)
    assert redact(once) == once


def test_redaction_keeps_dates_and_amounts():
    s = "call started 2026-12-01 20:15:00 +0530, emi of rs 4500"
    assert redact(s) == s


# ---------------------------------------------------------------- normalisation
@pytest.mark.parametrize("raw,expect", [
    ("nine eight seven six five four three two one zero", "9876543210"),
    ("double five triple zero 1 2", "5500012"),
    ("ek do teen char paanch chhe", "123456"),
    ("do you have one or two cards", "do you have one or two cards"),
    ("i want to go to 2 shops for 4 days", "i want to go to 2 shops for 4 days"),
    ("card 4111 1111 1111 1111 is linked", "card 4111111111111111 is linked"),
])
def test_spoken_digits(raw, expect):
    assert spoken_digits_to_numerals(raw) == expect


def test_homoglyph_and_zero_width_folding():
    assert canon_view("Plеаse sha​re your ОТР") == "please share your otp"


def test_lex_view_deobfuscates():
    assert "stupid" in lex_view(canon_view("you are s t u p i d"))
    assert "idiot" in lex_view(canon_view("1d10t"))


def test_fillers_removed():
    assert canon_view("we will never um ask uh you") == "we will never ask you"


@given(st.text(max_size=200))
@settings(max_examples=300)
def test_squeeze_offset_map_is_exact(s):
    sq, m = squeeze(s)
    assert len(sq) == len(m)
    assert all(s[m[i]] == sq[i] for i in range(len(sq)))
    assert list(m) == sorted(set(m))  # strictly increasing


@given(st.text(max_size=200))
@settings(max_examples=300)
def test_normalise_never_crashes_and_spans_map(s):
    t = normalise_turn("agent", s)
    for i in range(len(t.sq)):
        a, b = t.canon_span(i, i + 1)
        assert 0 <= a < b <= len(t.canon)


# ---------------------------------------------------------------- negation
@pytest.mark.parametrize("sentence,trigger,negated", [
    ("we will not involve the police", "police", True),
    ("we will never ask you for your otp", "otp", True),
    ("if you dont pay we will send police", "police", False),
    ("if you don't pay, police will come", "police", False),
    ("please do not share your otp with anyone", "share", True),
    ("this product is not risk free", "risk", True),
    ("there is no question of any police complaint", "police", True),
    ("you will be arrested", "arrested", False),
])
def test_negation_scope(sentence, trigger, negated):
    assert is_negated(sentence, sentence.index(trigger)) is negated


def test_non_negatable_phrase_ignores_negation():
    ps = PhraseSet("x", ["risk free"], negatable=False)
    assert ps.search("this is not risk free")


def test_find_pii_requires_checksum():
    assert find_pii("ref number 123456789012") == []  # 12 digits but not Verhoeff-valid
    good = "2345 6789 0124"
    assert is_aadhaar("234567890124")
    assert [h.kind for h in find_pii(canon_view(good))] == ["aadhaar"]
    assert not is_card("1234567812345678")
