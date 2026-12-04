"""HTTP service for real-time auditing (POST a finished call, get a verdict).

Run:  python -m voiceguard serve --port 8080   (OpenAPI docs at /docs)
"""
from __future__ import annotations

import os
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from . import __version__
from .engine import AuditEngine
from .models import ValidationError
from .policy import load_policy
from .streaming import ConflictError, StreamingAuditor


def create_app(db_path: str | None = None, policy_path: str | None = None, use_ml: bool = False) -> FastAPI:
    pack = load_policy(policy_path)
    scorer = None
    if use_ml:
        from .ml import load_or_train_scorer

        scorer = load_or_train_scorer()
    auditor = StreamingAuditor(AuditEngine(pack, scorer=scorer), db_path or os.environ.get("VOICEGUARD_DB", ":memory:"))
    app = FastAPI(title="VoiceGuard", version=__version__,
                  description="Policy & invariant auditing for autonomous voice agents.")
    app.state.auditor = auditor

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "policy_version": pack.version, "ml": use_ml}

    @app.get("/v1/policies")
    def policies() -> dict[str, Any]:
        return {
            "version": pack.version,
            "params": pack.params,
            "policies": {
                pid: {"name": p.name, "severity": p.severity.name, "campaigns": p.campaigns,
                      "directions": p.directions, "basis": p.basis}
                for pid, p in pack.policies.items()
            },
        }

    @app.post("/v1/calls")
    def submit(call: dict[str, Any] = Body(..., examples=[{
        "call_id": "c-1", "customer_id": "u-1", "campaign": "collections", "direction": "outbound",
        "start_ts": "2026-12-01T10:15:00+05:30", "customer_utc_offset": "+05:30",
        "turns": [{"speaker": "agent", "text": "Hello, I am an AI assistant. This call is recorded."}],
    }])) -> dict[str, Any]:
        try:
            verdict, replayed = auditor.submit(call)
        except ValidationError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        except ConflictError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        return {**verdict, "replayed": replayed}

    @app.get("/v1/calls/{call_id}")
    def get_call(call_id: str) -> dict[str, Any]:
        v = auditor.get(call_id)
        if v is None:
            raise HTTPException(status_code=404, detail="unknown call_id")
        return v

    @app.post("/v1/reconcile")
    def reconcile() -> dict[str, Any]:
        """Corrections for verdicts made stale by late-arriving calls."""
        corr = auditor.reconcile()
        return {"corrections": corr, "count": len(corr)}

    @app.get("/v1/stats")
    def stats() -> dict[str, Any]:
        return {"verdicts": auditor.counts(), **auditor.stats}

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return ("<h1>VoiceGuard</h1><p>POST call transcripts to <code>/v1/calls</code>. "
                "Interactive docs: <a href='/docs'>/docs</a></p>")

    return app
