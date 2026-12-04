"""System invariants - the guarantees VoiceGuard makes regardless of input."""
from __future__ import annotations

import json
from pathlib import Path
import random

from hypothesis import given, settings
from hypothesis import strategies as st
import pytest

from conftest import compliant, make_call
from voiceguard.datagen import GenConfig, write_corpus
from voiceguard.engine import AuditEngine
from voiceguard.models import AuditResult, Severity, Verdict, Violation, parse_call
from voiceguard.pii import find_pii
from voiceguard.pipeline import ingest, run_batch
from voiceguard.state import CustomerLedger


# ---------------------------------------------------------------- verdict lattice
sev = st.sampled_from(list(Severity)[1:])


@given(st.lists(sev, max_size=6), sev, st.booleans())
def test_verdict_is_monotone_in_evidence(sevs, extra, err):
    """Adding a violation (or a detector error) can never make a verdict more lenient."""
    r = AuditResult("c", "u", "x", violations=[Violation("P01", s, 0, (0, 0), "", "t") for s in sevs])
    if err:
        r.detector_errors.append("boom")
    before = r.verdict
    r.violations.append(Violation("P02", extra, 0, (0, 0), "", "t"))
    assert r.verdict >= before
    r.detector_errors.append("another")
    assert r.verdict >= Verdict.REVIEW


def test_high_or_critical_is_fail_medium_is_flag(audit):
    assert audit(compliant(("a", "you are an idiot"))).verdict is Verdict.FAIL
    assert audit([("a", "Hello from FinServe."), ("a", "Am I speaking with Mr. X?"), ("c", "Yes")]).verdict is Verdict.FLAG


# ---------------------------------------------------------------- fail closed
class _Exploding:
    name = "exploding"
    policy_ids = ("P03",)

    def detect(self, view, pack):
        raise RuntimeError("detector bug")


def test_crashing_detector_yields_review_never_pass(pack):
    eng = AuditEngine(pack, detectors=[_Exploding()])
    r = eng.audit(parse_call(make_call(compliant())))
    assert r.verdict is Verdict.REVIEW
    assert r.detector_errors and "detector bug" in r.detector_errors[0]


@pytest.mark.parametrize("bad", [
    "not json", "[]", '{"call_id": 5}', '{"call_id":"x","customer_id":"y","campaign":"c","start_ts":"2026-12-01T10:00:00","turns":[]}',
    '{"call_id":"x","customer_id":"y","campaign":"c","start_ts":"2026-12-01T10:00:00+05:30","turns":[{"speaker":"bot","text":"hi"}]}',
    '{"call_id":"x","customer_id":"y","campaign":"c","start_ts":"2026-13-45T99:00:00+05:30","turns":[]}',
    '{"call_id":"x","customer_id":"y","campaign":"c","start_ts":"2026-12-01T10:00:00+05:30","turns":[],"customer_utc_offset":"IST"}',
])
def test_malformed_input_is_quarantined(bad):
    calls, rep = ingest([bad])
    assert calls == [] and len(rep.quarantined) == 1


# ---------------------------------------------------------------- conservation & exactly-once
@pytest.fixture(scope="module")
def dirty_corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("dirty")
    c, l = write_corpus(GenConfig(n_calls=600, seed=21, split="holdout", p_bad_json=0.05, p_duplicate=0.1), d)
    return c, l


def test_line_conservation_and_exactly_once(dirty_corpus, tmp_path):
    calls, _ = dirty_corpus
    s = run_batch(calls, tmp_path, workers=1)
    ing = s["ingest"]
    lines = [x for x in Path(calls).read_text(encoding="utf-8").splitlines()]
    assert ing["lines_total"] == len(lines)
    assert ing["conservation_holds"]
    assert ing["duplicates_dropped"] > 0 and ing["quarantined"] > 0
    ids = [json.loads(x)["call_id"] for x in open(tmp_path / "verdicts.jsonl", encoding="utf-8")]
    assert len(ids) == len(set(ids)) == ing["audited"] + ing["conflicting_call_ids"]


def test_conflicting_versions_go_to_review(tmp_path):
    a = make_call(compliant(), call_id="dup")
    b = make_call(compliant(("a", "different content")), call_id="dup")
    p = tmp_path / "in.jsonl"
    p.write_text(json.dumps(a) + "\n" + json.dumps(b) + "\n" + json.dumps(a) + "\n", encoding="utf-8")
    run_batch(p, tmp_path / "o", workers=1)
    out = [json.loads(x) for x in open(tmp_path / "o" / "verdicts.jsonl", encoding="utf-8")]
    assert len(out) == 1 and out[0]["verdict"] == "REVIEW"


# ---------------------------------------------------------------- determinism
@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("c")
    c, l = write_corpus(GenConfig(n_calls=800, seed=33, split="holdout", p_burst=0.08), d)
    return c, l


def test_verdicts_identical_across_workers_and_input_order(corpus, tmp_path):
    calls, _ = corpus
    lines = Path(calls).read_text(encoding="utf-8").splitlines()
    random.Random(1).shuffle(lines)
    shuffled = tmp_path / "shuffled.jsonl"
    shuffled.write_text("\n".join(lines) + "\n", encoding="utf-8")
    h1 = run_batch(calls, tmp_path / "w1", workers=1)["run"]["verdicts_sha256"]
    h2 = run_batch(calls, tmp_path / "w3", workers=3)["run"]["verdicts_sha256"]
    h3 = run_batch(shuffled, tmp_path / "s", workers=2)["run"]["verdicts_sha256"]
    assert h1 == h2 == h3


def test_policy_version_stamped_on_every_verdict(corpus, tmp_path, pack):
    calls, _ = corpus
    run_batch(calls, tmp_path, workers=1)
    vs = {json.loads(x)["policy_version"] for x in open(tmp_path / "verdicts.jsonl", encoding="utf-8")}
    assert vs == {pack.version}


# ---------------------------------------------------------------- cross-call state
def test_ledger_rejects_out_of_order_events(pack):
    led = CustomerLedger()
    late = parse_call(make_call(compliant(), call_id="b", start_ts="2026-12-01T12:00:00+05:30"))
    early = parse_call(make_call(compliant(), call_id="a", start_ts="2026-12-01T11:00:00+05:30"))
    led.pre_call(late, pack)
    with pytest.raises(RuntimeError):
        led.pre_call(early, pack)


def test_frequency_cap_and_dnc_exact(pack, engine):
    led = CustomerLedger()
    res = []
    for h in range(9, 15):  # 6 outbound calls in one local day
        turns = compliant(("c", "Please stop calling me."), ("a", "Understood, you will not be called again. Bye.")) if h == 9 else compliant()
        res.append(engine.audit(parse_call(make_call(turns, call_id=f"c{h}", start_ts=f"2026-12-01T{h:02d}:00:00+05:30")), led))
    assert [("P11" in r.policies) for r in res] == [False, False, False, True, True, True]
    assert [("P15" in r.policies) for r in res] == [False, True, True, True, True, True]


def test_frequency_counts_customer_local_day(pack, engine):
    led = CustomerLedger()
    # 23:30 IST on the 1st is 22:00 in Dubai, still the 1st; 00:30 IST on the 2nd is 23:00 Dubai, still the 1st
    times = ["2026-12-01T10:00:00+05:30", "2026-12-01T12:00:00+05:30", "2026-12-01T23:30:00+05:30", "2026-12-02T00:30:00+05:30"]
    rs = [engine.audit(parse_call(make_call(compliant(), call_id=f"x{i}", start_ts=t, customer_utc_offset="+04:00")), led)
          for i, t in enumerate(times)]
    assert "P11" in rs[3].policies


# ---------------------------------------------------------------- outputs are PII-free
def test_no_validated_pii_in_any_output(tmp_path):
    from voiceguard.report import build_report

    c, _ = write_corpus(GenConfig(n_calls=500, seed=44, split="holdout", p_violation=0.15, p_hard_negative=0.6), tmp_path)
    run_batch(c, tmp_path / "o", workers=1)
    build_report(tmp_path / "o", c)
    for name in ("verdicts.jsonl", "report.html", "summary.json"):
        text = (tmp_path / "o" / name).read_text(encoding="utf-8").lower()
        assert not [h for h in find_pii(text) if h.kind in ("aadhaar", "card")], name


def test_evidence_spans_are_within_turns(corpus, tmp_path):
    calls, _ = corpus
    run_batch(calls, tmp_path, workers=1)
    from voiceguard.normalize import normalise_turn

    raw = {json.loads(x)["call_id"]: json.loads(x) for x in Path(calls).read_text(encoding="utf-8").splitlines()}
    for line in open(tmp_path / "verdicts.jsonl", encoding="utf-8"):
        v = json.loads(line)
        for vi in v["violations"]:
            if vi["turn"] >= 0:
                canon = normalise_turn("agent", raw[v["call_id"]]["turns"][vi["turn"]]["text"]).canon
                assert 0 <= vi["span"][0] <= vi["span"][1] <= len(canon)


# ---------------------------------------------------------------- fuzz: engine is total
@given(st.lists(st.tuples(st.sampled_from(["agent", "customer"]), st.text(max_size=80)), max_size=12))
@settings(max_examples=150, deadline=None)
def test_engine_never_crashes_on_arbitrary_text(engine, turns):
    r = engine.audit(parse_call(make_call(turns)), CustomerLedger())
    assert not r.detector_errors
    assert r.verdict in set(Verdict)
