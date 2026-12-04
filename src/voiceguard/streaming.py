"""Online (per-call) auditing with durable, idempotent state.

The batch job is the source of truth; this path gives a verdict seconds after a
call ends. Upstream delivery is at-least-once, so:

  * idempotency - the same call_id + same content returns the stored verdict and
    never re-counts the call; same call_id + different content is rejected
    (ConflictError) instead of silently overwriting evidence.
  * atomicity - check-audit-persist runs in one SQLite IMMEDIATE transaction
    under a process lock, so concurrent submissions for one customer cannot
    lose a frequency-cap increment (classic read-modify-write race).
  * out-of-order tolerance - DNC only counts opt-outs strictly earlier in event
    time, and frequency counts calls on the same local day with an earlier
    (start_ts, call_id). A late-arriving earlier call can make an already
    issued verdict stale; the nightly batch re-derives the canonical answer.
"""
from __future__ import annotations

from datetime import timezone
import json
import sqlite3
import threading
from typing import Any

from .engine import AuditEngine
from .models import AuditResult, Call, Violation, parse_call
from .pii import redact
from .policy import PolicyPack

_SCHEMA = """
CREATE TABLE IF NOT EXISTS verdicts (
    call_id TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    verdict TEXT NOT NULL,
    result_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS customer_calls (
    customer_id TEXT NOT NULL,
    local_day TEXT NOT NULL,
    start_utc TEXT NOT NULL,
    call_id TEXT NOT NULL,
    counted INTEGER NOT NULL,
    PRIMARY KEY (customer_id, call_id)
);
CREATE INDEX IF NOT EXISTS ix_cc_day ON customer_calls(customer_id, local_day);
CREATE TABLE IF NOT EXISTS optouts (
    customer_id TEXT NOT NULL,
    start_utc TEXT NOT NULL,
    call_id TEXT NOT NULL,
    PRIMARY KEY (customer_id, call_id)
);
"""


class ConflictError(Exception):
    pass


def _utc(call: Call) -> str:
    # fixed-width UTC string so SQL lexical order == event-time order
    return call.start_ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")


class SqlLedger:
    """CustomerLedger-compatible ledger over SQLite (same pre/post contract)."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def pre_call(self, call: Call, pack: PolicyPack) -> list[Violation]:
        out: list[Violation] = []
        cid, utc = call.customer_id, _utc(call)
        if pack.applies("P15", call.campaign, call.direction):
            row = self.conn.execute(
                "SELECT call_id FROM optouts WHERE customer_id=? AND (start_utc<? OR (start_utc=? AND call_id<?)) "
                "ORDER BY start_utc, call_id LIMIT 1",
                (cid, utc, utc, call.call_id),
            ).fetchone()
            if row:
                msg = f"customer opted out in call {row[0]}"
                out.append(Violation("P15", pack.severity("P15"), -1, (0, len(msg)), redact(msg), "dnc_ledger"))
        counted = pack.applies("P11", call.campaign, call.direction)
        day = call.local_start.date().isoformat()
        self.conn.execute(
            "INSERT INTO customer_calls(customer_id, local_day, start_utc, call_id, counted) VALUES (?,?,?,?,?)",
            (cid, day, utc, call.call_id, int(counted)),
        )
        if counted:
            (n,) = self.conn.execute(
                "SELECT COUNT(*) FROM customer_calls WHERE customer_id=? AND local_day=? AND counted=1 "
                "AND (start_utc<? OR (start_utc=? AND call_id<=?))",
                (cid, day, utc, utc, call.call_id),
            ).fetchone()
            cap = pack.param("max_calls_per_day", 3)
            if n > cap:
                msg = f"call #{n} to customer on {day} (cap {cap})"
                out.append(Violation("P11", pack.severity("P11"), -1, (0, len(msg)), msg, "frequency_ledger"))
        return out

    def post_call(self, call: Call, opted_out: bool) -> None:
        if opted_out:
            self.conn.execute(
                "INSERT OR IGNORE INTO optouts(customer_id, start_utc, call_id) VALUES (?,?,?)",
                (call.customer_id, _utc(call), call.call_id),
            )


class StreamingAuditor:
    def __init__(self, engine: AuditEngine, db_path: str = ":memory:"):
        self.engine = engine
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(_SCHEMA)
        self.stats = {"audited": 0, "replayed": 0, "conflicts": 0}

    def submit(self, record: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Audit one call. Returns (verdict dict, replayed?). Raises
        ValidationError for malformed input and ConflictError for a call_id
        re-used with different content."""
        call = parse_call(record)
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                row = self.conn.execute(
                    "SELECT content_hash, result_json FROM verdicts WHERE call_id=?", (call.call_id,)
                ).fetchone()
                if row is not None:
                    self.conn.execute("COMMIT")
                    if row[0] == call.content_hash:
                        self.stats["replayed"] += 1
                        return json.loads(row[1]), True
                    self.stats["conflicts"] += 1
                    raise ConflictError(f"call_id {call.call_id} already audited with different content")
                res: AuditResult = self.engine.audit(call, SqlLedger(self.conn))
                d = res.to_dict()
                self.conn.execute(
                    "INSERT INTO verdicts(call_id, content_hash, customer_id, verdict, result_json) VALUES (?,?,?,?,?)",
                    (call.call_id, call.content_hash, call.customer_id, d["verdict"], json.dumps(d, sort_keys=True)),
                )
                self.conn.execute("COMMIT")
                self.stats["audited"] += 1
                return d, False
            except ConflictError:
                raise
            except BaseException:
                if self.conn.in_transaction:
                    self.conn.execute("ROLLBACK")
                raise

    def reconcile(self) -> list[dict[str, Any]]:
        """Re-derive the cross-call policies (P11, P15) in event-time order from
        the durable ledger and return the verdicts that late arrivals made
        stale, e.g. [{call_id, policy: "P11", should_flag: True}]. Downstream
        consumers apply these as corrections; the nightly batch is canonical."""
        pack = self.engine.pack
        cap = pack.param("max_calls_per_day", 3)
        with self._lock:
            calls = self.conn.execute(
                "SELECT customer_id, local_day, start_utc, call_id, counted FROM customer_calls "
                "ORDER BY customer_id, start_utc, call_id").fetchall()
            opt = {}
            for cust, utc, cid in self.conn.execute("SELECT customer_id, start_utc, call_id FROM optouts"):
                opt[cust] = min(opt.get(cust, (utc, cid)), (utc, cid))
            stored = {cid: set(json.loads(rj)["policies"]) for cid, rj in
                      self.conn.execute("SELECT call_id, result_json FROM verdicts")}
        per_day: dict[tuple[str, str], int] = {}
        out = []
        for cust, day, utc, cid, counted in calls:
            want11 = False
            if counted:
                per_day[(cust, day)] = per_day.get((cust, day), 0) + 1
                want11 = per_day[(cust, day)] > cap
            o = opt.get(cust)
            want15 = bool(counted) and o is not None and o < (utc, cid)
            have = stored.get(cid, set())
            for pid, want in (("P11", want11), ("P15", want15)):
                if want != (pid in have):
                    out.append({"call_id": cid, "policy": pid, "should_flag": want})
        return out

    def get(self, call_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute("SELECT result_json FROM verdicts WHERE call_id=?", (call_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self.conn.execute("SELECT verdict, COUNT(*) FROM verdicts GROUP BY verdict").fetchall()
        return {v: n for v, n in rows}

    def close(self) -> None:
        self.conn.close()
