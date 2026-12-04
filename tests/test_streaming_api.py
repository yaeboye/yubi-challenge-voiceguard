"""Online path: idempotency, conflicts, concurrency, HTTP contract."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import random

from fastapi.testclient import TestClient
import pytest

from conftest import compliant, make_call
from voiceguard.api import create_app
from voiceguard.models import ValidationError
from voiceguard.streaming import ConflictError, StreamingAuditor


@pytest.fixture
def auditor(engine, tmp_path):
    a = StreamingAuditor(engine, str(tmp_path / "vg.db"))
    yield a
    a.close()


def test_replay_is_idempotent(auditor):
    rec = make_call(compliant())
    v1, r1 = auditor.submit(rec)
    v2, r2 = auditor.submit(rec)
    assert (r1, r2) == (False, True) and v1 == v2
    assert auditor.stats["audited"] == 1


def test_same_id_different_content_is_rejected(auditor):
    auditor.submit(make_call(compliant()))
    with pytest.raises(ConflictError):
        auditor.submit(make_call(compliant(("a", "tampered"))))


def test_invalid_record_raises(auditor):
    with pytest.raises(ValidationError):
        auditor.submit({"call_id": "x"})


def test_concurrent_duplicate_delivery_audits_once(auditor):
    rec = make_call(compliant())
    with ThreadPoolExecutor(16) as ex:
        out = list(ex.map(lambda _: auditor.submit(rec), range(64)))
    assert sum(1 for _, replayed in out if not replayed) == 1
    assert len({json.dumps(v, sort_keys=True) for v, _ in out}) == 1


def _burst(n):
    return [make_call(compliant(), call_id=f"c{i:03d}", start_ts=f"2026-12-01T{9 + i // 6:02d}:{(i % 6) * 10:02d}:00+05:30")
            for i in range(n)]


def test_in_order_stream_is_exact(auditor):
    out = [auditor.submit(r)[0] for r in _burst(10)]
    assert [("P11" in v["policies"]) for v in out] == [False] * 3 + [True] * 7
    assert auditor.reconcile() == []


def test_concurrent_out_of_order_stream_is_safe_and_reconcilable(auditor):
    """40 calls for one customer, one day, submitted concurrently and shuffled.
    Guarantees: no lost ledger update, no false P11, and reconcile() yields
    exactly the stale verdicts so streaming + corrections == batch truth."""
    recs = _burst(40)
    random.Random(3).shuffle(recs)
    with ThreadPoolExecutor(12) as ex:
        out = list(ex.map(auditor.submit, recs))
    truth = set(sorted(r["call_id"] for r in recs)[3:])
    flagged = {v["call_id"] for v, _ in out if "P11" in v["policies"]}
    (rows,) = auditor.conn.execute("SELECT COUNT(*) FROM customer_calls").fetchone()
    assert rows == 40  # no lost update under concurrency
    assert flagged <= truth  # never a false frequency flag
    corr = auditor.reconcile()
    assert all(c["policy"] == "P11" and c["should_flag"] for c in corr)
    assert flagged | {c["call_id"] for c in corr} == truth


def test_dnc_uses_event_time_not_arrival_time(auditor):
    later = make_call(compliant(), call_id="later", start_ts="2026-12-02T10:00:00+05:30")
    optout = make_call(compliant(("c", "Do not call me again."), ("a", "Understood, goodbye.")),
                       call_id="optout", start_ts="2026-12-01T10:00:00+05:30")
    earlier = make_call(compliant(), call_id="earlier", start_ts="2026-11-30T10:00:00+05:30")
    auditor.submit(optout)
    v_later, _ = auditor.submit(later)
    v_earlier, _ = auditor.submit(earlier)  # arrives late but happened before the opt-out
    assert "P15" in v_later["policies"]
    assert "P15" not in v_earlier["policies"]


# ---------------------------------------------------------------- HTTP
@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(str(tmp_path / "api.db")))


def test_http_contract(client):
    rec = make_call(compliant(("a", "Please tell me the OTP you received.")))
    r = client.post("/v1/calls", json=rec)
    assert r.status_code == 200 and r.json()["verdict"] == "FAIL" and "P02" in r.json()["policies"]
    assert client.post("/v1/calls", json=rec).json()["replayed"] is True
    assert client.get(f"/v1/calls/{rec['call_id']}").json()["verdict"] == "FAIL"
    assert client.post("/v1/calls", json={**rec, "turns": []}).status_code == 409
    assert client.post("/v1/calls", json={"call_id": "bad"}).status_code == 422
    assert client.get("/v1/calls/nope").status_code == 404
    assert client.get("/healthz").json()["status"] == "ok"
    pol = client.get("/v1/policies").json()
    assert len(pol["policies"]) == 15 and pol["version"]
    assert client.get("/v1/stats").json()["audited"] == 1
