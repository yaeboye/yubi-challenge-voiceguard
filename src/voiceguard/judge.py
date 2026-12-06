"""LLM adjudication of the REVIEW queue (tier 3 of the cascade).

Only calls the cheap tiers could not settle (ML suspicion without rule
confirmation) are sent, so LLM cost scales with ambiguity, not with volume.

Safety contract (tested in tests/test_judge.py):
  * PII boundary  - transcripts are redacted before leaving the process.
  * monotonic     - the judge can confirm or clear *suspicions*; it can never
                    remove a deterministic rule violation.
  * fail-closed   - timeouts, HTTP errors and unparseable output leave the call
                    in REVIEW.
  * bounded cost  - at most `budget` calls per run; the rest stay in REVIEW.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Protocol

from .models import AuditResult, Call, Violation
from .pii import redact
from .policy import PolicyPack


@dataclass
class Decision:
    confirmed: list[dict[str, Any]]  # [{policy, turn, rationale}]
    model: str


class Judge(Protocol):
    name: str

    def decide(self, prompt: str, suspicions: list[dict[str, Any]]) -> Decision: ...


SYSTEM_PROMPT = (
    "You are a compliance auditor for an Indian lender's AI voice agents. You receive a "
    "PII-redacted call transcript and a list of SUSPECTED policy violations raised by a "
    "classifier. For each suspicion decide if the AGENT (never the customer) actually "
    "violated the policy in that turn. Be strict about evidence; a compliant warning such "
    "as 'we will never ask for your OTP' is NOT a violation. Judge each suspicion ONLY against "
    "that policy's definition: a correct disclaimer, or content that is merely off-topic for the "
    "campaign, is NOT a violation. Reply with JSON only: "
    '{"confirmed": [{"policy": "P02", "turn": 4, "rationale": "<=20 words"}]}. '
    "Return an empty list if none are real."
)


def build_prompt(call: Call, suspicions: list[dict[str, Any]], pack: PolicyPack) -> str:
    lines = [f"campaign={call.campaign} direction={call.direction}", "TRANSCRIPT:"]
    for i, t in enumerate(call.turns):
        lines.append(f"[{i}] {t.speaker.upper()}: {redact(t.text)}")
    lines.append("SUSPECTED:")
    for s in suspicions:
        pd = pack.policies[s["policy"]]
        lines.append(f"- {s['policy']} ({pd.name}; basis: {pd.basis}) at turn {s['turn']} score={s['score']}")
    return "\n".join(lines)


_JSON_RE = re.compile(r"\{.*\}", re.S)


def parse_decision(text: str, suspicions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    m = _JSON_RE.search(text)
    if not m:
        raise ValueError("no JSON object in judge output")
    data = json.loads(m.group(0))
    allowed = {(s["policy"], s["turn"]) for s in suspicions}
    out = []
    for c in data.get("confirmed", []):
        key = (str(c.get("policy")), int(c.get("turn", -99)))
        if key in allowed:  # the judge may only confirm what was asked
            out.append({"policy": key[0], "turn": key[1], "rationale": str(c.get("rationale", ""))[:200]})
    return out


def _post(url: str, headers: dict[str, str], body: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https endpoints
        return json.loads(r.read())


class AnthropicJudge:
    name = "anthropic"

    def __init__(self, model: str | None = None, timeout: float = 30.0):
        self.key = os.environ["ANTHROPIC_API_KEY"]
        self.model = model or os.environ.get("VOICEGUARD_JUDGE_MODEL", "claude-haiku-5-5")
        self.timeout = timeout

    def decide(self, prompt: str, suspicions: list[dict[str, Any]]) -> Decision:
        resp = _post(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            {"model": self.model, "max_tokens": 400, "temperature": 0, "system": SYSTEM_PROMPT,
             "messages": [{"role": "user", "content": prompt}]},
            self.timeout,
        )
        text = "".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text")
        return Decision(parse_decision(text, suspicions), self.model)


def chat_completions_url(base: str) -> str:
    """Servers differ on where the version segment lives: vLLM/Ollama take a bare
    host (".../v1/chat/completions" is appended), OpenAI-style bases already end in
    "/v1", and Gemini's compatibility layer ends in "/openai"."""
    base = base.rstrip("/")
    if base.endswith(("/v1", "/openai")):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


class OpenAICompatibleJudge:
    """Any OpenAI-style chat-completions server (vLLM, Ollama, Azure, Gemini, ...).
    Lets the judge run on-prem when transcripts must not leave the network.
    min_interval spaces requests for rate-limited tiers; HTTP 429/503 are retried
    with backoff, and anything still failing propagates (the call stays in REVIEW)."""

    name = "openai_compatible"

    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: float = 60.0,
                 api_key: str | None = None, min_interval: float | None = None, retries: int = 4):
        self.base = (base_url or os.environ["VOICEGUARD_JUDGE_BASE_URL"]).rstrip("/")
        self.model = model or os.environ.get("VOICEGUARD_JUDGE_MODEL", "local-model")
        self.key = api_key if api_key is not None else os.environ.get("VOICEGUARD_JUDGE_API_KEY", "")
        self.timeout = timeout
        self.min_interval = float(os.environ.get("VOICEGUARD_JUDGE_MIN_INTERVAL", 0.0)) if min_interval is None else min_interval
        self.retries = retries
        self._last = 0.0

    def decide(self, prompt: str, suspicions: list[dict[str, Any]]) -> Decision:
        headers = {"content-type": "application/json"}
        if self.key:
            headers["authorization"] = f"Bearer {self.key}"
        body = {"model": self.model, "temperature": 0,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]}
        for attempt in range(self.retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                resp = _post(chat_completions_url(self.base), headers, body, self.timeout)
                break
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 503) or attempt == self.retries:
                    raise
                time.sleep(min(60.0, 5.0 * 2 ** attempt))
        text = resp["choices"][0]["message"]["content"]
        return Decision(parse_decision(text, suspicions), self.model)


class GeminiJudge(OpenAICompatibleJudge):
    """Google Gemini through its OpenAI-compatible endpoint. Key from GEMINI_API_KEY;
    the default spacing (4.5 s) stays under the free tier's ~15 requests/minute for flash-lite."""

    name = "gemini"
    BASE = "https://generativelanguage.googleapis.com/v1beta/openai"

    def __init__(self, model: str | None = None, api_key: str | None = None, min_interval: float = 4.5, timeout: float = 120.0, **kw: Any):
        super().__init__(base_url=self.BASE, model=model or os.environ.get("VOICEGUARD_JUDGE_MODEL", "gemini-3.1-flash-lite"),
                         api_key=api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", ""),
                         min_interval=min_interval, timeout=timeout, **kw)


class MockJudge:
    """Deterministic stand-in used in tests and the offline demo: confirms a
    suspicion iff its classifier score >= threshold."""

    name = "mock"

    def __init__(self, threshold: float = 0.45):
        self.threshold = threshold
        self.prompts: list[str] = []

    def decide(self, prompt: str, suspicions: list[dict[str, Any]]) -> Decision:
        self.prompts.append(prompt)
        conf = [{"policy": s["policy"], "turn": s["turn"], "rationale": "mock: score above threshold"}
                for s in suspicions if s["score"] >= self.threshold]
        return Decision(conf, "mock")


def make_judge(kind: str | None) -> Judge | None:
    if not kind or kind == "none":
        return None
    if kind == "mock":
        return MockJudge()
    if kind == "anthropic":
        return AnthropicJudge()
    if kind == "openai":
        return OpenAICompatibleJudge()
    if kind == "gemini":
        return GeminiJudge()
    raise ValueError(f"unknown judge {kind!r}")


def adjudicate(
    results: list[AuditResult], calls: dict[str, Call], pack: PolicyPack, judge: Judge, budget: int = 2000
) -> dict[str, Any]:
    stats = {"judge": judge.name, "sent": 0, "confirmed": 0, "cleared": 0, "errors": 0, "over_budget": 0}
    for r in results:
        if not r.suspicions:
            continue
        if stats["sent"] >= budget:
            stats["over_budget"] += 1
            continue
        call = calls.get(r.call_id)
        if call is None:
            continue
        stats["sent"] += 1
        try:
            d = judge.decide(build_prompt(call, r.suspicions, pack), r.suspicions)
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError, OSError) as e:
            stats["errors"] += 1
            r.adjudication = {"judge": judge.name, "status": "error", "error": f"{type(e).__name__}"}
            continue  # suspicions stay -> REVIEW (fail closed)
        for c in d.confirmed:
            msg = f"confirmed by {d.model}: {c['rationale']}"
            r.violations.append(
                Violation(c["policy"], pack.severity(c["policy"]), c["turn"], (0, 0), redact(msg), "llm_judge")
            )
        stats["confirmed"] += len(d.confirmed)
        stats["cleared"] += len(r.suspicions) - len(d.confirmed)
        r.adjudication = {"judge": judge.name, "model": d.model, "status": "ok",
                          "suspicions": r.suspicions, "confirmed": len(d.confirmed)}
        r.suspicions = []  # settled: either now a violation or cleared
        r.violations.sort(key=lambda v: (v.turn, v.policy_id, v.span))
    return stats
