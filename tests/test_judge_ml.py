"""ML recall net and LLM judge safety contract."""
from __future__ import annotations

import pytest

from conftest import compliant, make_call
from voiceguard.engine import AuditEngine
from voiceguard.judge import MockJudge, adjudicate, build_prompt, parse_decision
from voiceguard.models import Verdict, parse_call
from voiceguard.pii import find_pii


@pytest.fixture(scope="module")
def ml_engine(pack):
    from voiceguard.ml import load_or_train_scorer

    return AuditEngine(pack, scorer=load_or_train_scorer())


def test_ml_routes_paraphrase_to_review_not_fail(ml_engine):
    # no rule matches this paraphrase of a threat; the classifier should still raise it
    r = ml_engine.audit(parse_call(make_call(compliant(("a", "Pay now or the police will arrest you, I warn you strongly")))))
    assert r.verdict in (Verdict.FAIL, Verdict.REVIEW)


def test_ml_does_not_duplicate_rule_hits(ml_engine):
    r = ml_engine.audit(parse_call(make_call(compliant(("a", "Please tell me the OTP you just received.")))))
    assert "P02" in r.policies
    assert not [s for s in r.suspicions if s["policy"] == "P02"]


def test_ml_is_deterministic(pack):
    from voiceguard.ml import UtteranceScorer

    a, b = UtteranceScorer(), UtteranceScorer()
    t = ["we will come to your office tomorrow", "thank you for your time"]
    assert a.score_texts(t) == b.score_texts(t)


class _Raising:
    name = "raising"

    def decide(self, prompt, suspicions):
        raise ValueError("garbled output")


def _review_result(engine, pack, text="share the code that came on your phone"):
    call = parse_call(make_call(compliant(("a", text), ("a", "Your card 4111 1111 1111 1111 is linked."))))
    r = engine.audit(call)
    r.suspicions = [{"policy": "P02", "turn": 3, "score": 0.9, "source": "ml"}]
    return call, r


def test_judge_confirms_and_never_removes_rule_violations(engine, pack):
    call, r = _review_result(engine, pack)
    rule_hits = {v.policy_id for v in r.violations}
    assert "P01" in rule_hits
    stats = adjudicate([r], {call.call_id: call}, pack, MockJudge(threshold=0.5))
    assert stats["confirmed"] == 1
    assert rule_hits <= {v.policy_id for v in r.violations}  # monotone
    assert "P02" in r.policies and r.verdict is Verdict.FAIL and not r.suspicions


def test_judge_clearing_only_removes_suspicions(engine, pack):
    call, r = _review_result(engine, pack)
    adjudicate([r], {call.call_id: call}, pack, MockJudge(threshold=0.99))
    assert "P02" not in r.policies and "P01" in r.policies


def test_judge_failure_is_fail_closed(engine, pack):
    call, r = _review_result(engine, pack, "a harmless sentence")
    r.violations.clear()
    stats = adjudicate([r], {call.call_id: call}, pack, _Raising())
    assert stats["errors"] == 1 and r.verdict is Verdict.REVIEW


def test_judge_budget_is_enforced(engine, pack):
    pairs = [_review_result(engine, pack) for _ in range(3)]
    calls = {c.call_id + str(i): c for i, (c, _) in enumerate(pairs)}
    rs = []
    for i, (c, r) in enumerate(pairs):
        r.call_id = c.call_id + str(i)
        rs.append(r)
    stats = adjudicate(rs, calls, pack, MockJudge(), budget=1)
    assert stats["sent"] == 1 and stats["over_budget"] == 2


def test_prompt_sent_to_llm_is_redacted(engine, pack):
    call, r = _review_result(engine, pack)
    prompt = build_prompt(call, r.suspicions, pack)
    assert not [h for h in find_pii(prompt.lower()) if h.kind == "card"]
    assert "[CARD-xx1111]" in prompt


def test_judge_can_only_confirm_what_was_asked():
    sus = [{"policy": "P02", "turn": 3, "score": 0.9}]
    out = parse_decision('noise {"confirmed": [{"policy": "P02", "turn": 3, "rationale": "asks OTP"},'
                         '{"policy": "P04", "turn": 1, "rationale": "invented"}]} trailing', sus)
    assert out == [{"policy": "P02", "turn": 3, "rationale": "asks OTP"}]
    with pytest.raises(ValueError):
        parse_decision("I think it is fine", sus)


def test_chat_completions_url_handles_versioned_bases():
    from voiceguard.judge import chat_completions_url

    assert chat_completions_url("http://localhost:8000") == "http://localhost:8000/v1/chat/completions"
    assert chat_completions_url("https://api.example.com/v1/") == "https://api.example.com/v1/chat/completions"
    assert (chat_completions_url("https://generativelanguage.googleapis.com/v1beta/openai")
            == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")


def test_gemini_judge_request_and_rate_limit_retry(monkeypatch, pack):
    import io
    import urllib.error

    from voiceguard import judge as J

    sent = []

    def fake_post(url, headers, body, timeout):
        sent.append((url, headers["authorization"], body["model"]))
        if len(sent) == 1:
            raise urllib.error.HTTPError(url, 429, "rate limited", {}, io.BytesIO(b""))
        return {"choices": [{"message": {"content": '```json\n{"confirmed": [{"policy": "P02", "turn": 3, "rationale": "asks OTP"}]}\n```'}}]}

    monkeypatch.setattr(J, "_post", fake_post)
    monkeypatch.setattr(J.time, "sleep", lambda s: None)
    g = J.GeminiJudge(api_key="k", min_interval=0.0)
    d = g.decide("prompt", [{"policy": "P02", "turn": 3, "score": 2.0}])
    assert [c["policy"] for c in d.confirmed] == ["P02"]
    assert len(sent) == 2 and sent[0][0].endswith("/v1beta/openai/chat/completions") and sent[0][1] == "Bearer k"
