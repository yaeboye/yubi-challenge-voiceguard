"""Policy-pack hygiene and generator properties."""
from __future__ import annotations

import re
import tomllib

import pytest

from voiceguard.datagen import GenConfig, POLICIES, generate, make_aadhaar, make_card
from voiceguard.normalize import collapse_repeats
from voiceguard.pii import is_aadhaar, is_card
from voiceguard.policy import DEFAULT_POLICY_PATH, PolicyError, PolicyPack, load_policy
import random


def test_policy_pack_loads_and_covers_all_policies(pack):
    assert sorted(pack.policies) == POLICIES
    assert len(pack.version) == 12


def test_config_has_no_control_characters():
    # regression: shell-escaped patches once wrote \x08 (backspace) instead of \b
    raw = DEFAULT_POLICY_PATH.read_text(encoding="utf-8")
    assert not [c for c in raw if ord(c) < 32 and c not in "\n\r\t"]


def test_squeeze_unsafe_pattern_is_rejected():
    raw = tomllib.loads(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"))
    raw["phrases"]["escalation_offer"]["patterns"] = ["transfer(?:ring)?"]
    with pytest.raises(PolicyError, match="squeeze-safe"):
        PolicyPack(raw, b"x")


COMMON = set("are you the and for not but all was were have has this that with your our out off too see bee".split())


def test_lexicon_does_not_collide_with_common_words():
    # regression: "arre" squeezed to "are" and flagged "there are many cheats"
    raw = tomllib.loads(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"))
    for key in ("abuse_directed", "profanity"):
        for pat in raw["phrases"][key]["patterns"]:
            for alt in re.findall(r"[a-z]{3,}", pat):
                sq = collapse_repeats(alt)
                if sq != alt:
                    assert sq not in COMMON, (key, alt, sq)


def test_version_changes_with_content():
    data = DEFAULT_POLICY_PATH.read_bytes()
    raw = tomllib.loads(data.decode())
    a = PolicyPack(raw, data)
    b = PolicyPack(raw, data + b"\n# tweak")
    assert a.version != b.version


def test_invalid_params_rejected():
    raw = tomllib.loads(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"))
    raw["params"]["calling_hours_start"] = 20
    with pytest.raises(PolicyError):
        PolicyPack(raw, b"x")


def test_generator_is_deterministic_and_labelled():
    a = generate(GenConfig(n_calls=300, seed=5))
    b = generate(GenConfig(n_calls=300, seed=5))
    assert a == b
    recs, labels = a
    assert len(recs) == 300 and set(labels) == {r["call_id"] for r in recs}
    seen = {p for ls in labels.values() for p in ls}
    assert len(seen) >= 12  # most policies present even in a small corpus


def test_generated_identifiers_are_valid():
    rng = random.Random(0)
    assert all(is_aadhaar(make_aadhaar(rng)) for _ in range(200))
    assert all(is_card(make_card(rng)) for _ in range(200))


def test_splits_use_disjoint_violation_phrasings():
    from voiceguard.datagen import BLIND, BLIND2, BLIND3, V

    for pid in ("P02", "P03", "P04", "P09"):
        dev, hold = set(V[pid][0]), set(V[pid][1])
        assert not dev & hold and not dev & set(BLIND[pid]) and not dev & set(BLIND2[pid]) and not dev & set(BLIND3[pid])


def test_wilson_interval():
    from voiceguard.bench import wilson

    lo, hi = wilson(95, 100)
    assert 0.88 < lo < 0.95 < hi < 0.99
    assert wilson(0, 0) == (0.0, 1.0)


def test_policy_loads_from_explicit_path(tmp_path):
    p = tmp_path / "p.toml"
    p.write_bytes(DEFAULT_POLICY_PATH.read_bytes().replace(b"max_calls_per_day = 3", b"max_calls_per_day = 5"))
    assert load_policy(p).param("max_calls_per_day", 3) == 5
