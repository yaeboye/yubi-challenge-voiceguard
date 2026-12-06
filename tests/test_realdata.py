"""Real-data splits: integrity, and the guarantee that tuning never reads test/."""
from __future__ import annotations

import hashlib
import json

import pytest

from voiceguard import realeval
from voiceguard.realeval import REALDATA, binary_metrics, dialogue_calls, load, utterance_calls
from voiceguard.models import parse_call

pytestmark = pytest.mark.skipif(not (REALDATA / "MANIFEST.json").exists(), reason="realdata/ not present")


def test_committed_files_match_manifest():
    manifest = json.loads((REALDATA / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["files"], "manifest lists no files"
    for rel, sha in manifest["files"].items():
        assert hashlib.sha256((REALDATA / rel).read_bytes()).hexdigest() == sha, rel


def test_splits_are_disjoint():
    for name in ("abuse_hatexplain", "dialogues_abcd", "customer_banking77", "injection_deepset"):
        ids = {}
        for split in ("train", "val", "test"):
            if (REALDATA / split / f"{name}.jsonl.gz").exists():
                ids[split] = {r["id"] for r in load(split, name)}
        for a in ids:
            for b in ids:
                if a < b:
                    assert not ids[a] & ids[b], f"{name}: {a}/{b} overlap"
    tm2 = [{r["id"] for r in load(s, n)} for s, n in (("train", "dialogues_tm2_flights"), ("val", "dialogues_tm2_hotels"),
                                                      ("test", "dialogues_taskmaster2"), ("test2", "dialogues_tm2_fresh"))]
    assert sum(map(len, tm2)) == len(set().union(*tm2)), "Taskmaster-2 splits overlap"


def test_ml_training_never_reads_test_split(monkeypatch):
    from voiceguard import ml

    seen = []
    real_load = realeval.load

    def spy(split, name, root=REALDATA):
        seen.append(split)
        return real_load(split, name, root)

    monkeypatch.setattr(realeval, "load", spy)
    X, _, domains = ml._training_set()
    assert seen and set(seen) == {"train"}
    assert len(X) > 10_000 and {"synthetic", "social", "service", "hinglish"} <= set(domains)


def test_real_texts_become_valid_calls():
    rows = load("test", "dialogues_abcd")[:50]
    for c in dialogue_calls(rows):
        call = parse_call(c)
        assert call.turns[0].speaker == "agent" and len(call.turns) >= 2
    for c in utterance_calls(load("test", "abuse_hatexplain")[:50]):
        assert parse_call(c).turns[1].speaker == "agent"


def test_binary_metrics():
    m = binary_metrics([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["false_positive_rate"] == 0.5
