"""Batch audit pipeline (the nightly 100k-call job).

ingest -> validate -> dedupe -> partition(customer_id) -> parallel audit -> merge

Guarantees (each is asserted in tests/test_invariants.py):
  * conservation: every input line ends up in exactly one of
    {audited, duplicate, quarantined, blank}
  * exactly-once: one verdict per distinct call_id, never two
  * determinism: verdict file bytes are identical for any input order and any
    worker count (customer partitions + (start_ts, call_id) total order)
  * fail-closed: malformed input is quarantined, conflicting duplicates and
    crashing detectors produce REVIEW, never PASS
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable

from .engine import AuditEngine
from .models import AuditResult, Call, ValidationError, Verdict, parse_call
from .policy import PolicyPack, load_policy
from .state import CustomerLedger


def stable_partition(customer_id: str, n: int) -> int:
    h = hashlib.blake2b(customer_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big") % n


@dataclass
class IngestReport:
    lines_total: int = 0
    blank: int = 0
    quarantined: list[dict[str, Any]] = field(default_factory=list)
    duplicates_dropped: int = 0
    conflicts: dict[str, int] = field(default_factory=dict)  # call_id -> #versions


def ingest(lines: Iterable[str]) -> tuple[list[Call], IngestReport]:
    rep = IngestReport()
    versions: dict[str, dict[str, Call]] = defaultdict(dict)
    copies: Counter[tuple[str, str]] = Counter()
    for lineno, line in enumerate(lines, 1):
        rep.lines_total += 1
        if not line.strip():
            rep.blank += 1
            continue
        rec: Any = None
        try:
            rec = json.loads(line)
            call = parse_call(rec)
        except (json.JSONDecodeError, ValidationError, RecursionError) as e:
            cid = rec.get("call_id") if isinstance(rec, dict) else None
            rep.quarantined.append({"line": lineno, "call_id": cid if isinstance(cid, str) else None,
                                    "error": f"{type(e).__name__}: {e}"[:300]})
            continue
        versions[call.call_id][call.content_hash] = call
        copies[(call.call_id, call.content_hash)] += 1
    calls: list[Call] = []
    for cid, vs in versions.items():
        if len(vs) > 1:
            rep.conflicts[cid] = len(vs)
        else:
            calls.append(next(iter(vs.values())))
    rep.duplicates_dropped = sum(c - 1 for c in copies.values())
    return calls, rep


# --- worker side ---------------------------------------------------------------
_ENGINE: AuditEngine | None = None


def _init_worker(policy_path: str | None, use_ml: bool) -> None:
    global _ENGINE
    pack = load_policy(policy_path)
    scorer = None
    if use_ml:
        from .ml import load_or_train_scorer

        scorer = load_or_train_scorer()
    _ENGINE = AuditEngine(pack, scorer=scorer)


def _audit_partition(calls: list[Call]) -> list[AuditResult]:
    assert _ENGINE is not None
    ledger = CustomerLedger()
    return [_ENGINE.audit(c, ledger) for c in sorted(calls, key=lambda c: c.sort_key)]


def audit_calls(
    calls: list[Call],
    workers: int = 1,
    policy_path: str | None = None,
    use_ml: bool = False,
    partitions_per_worker: int = 4,
) -> list[AuditResult]:
    workers = max(1, workers)
    nparts = workers * partitions_per_worker if workers > 1 else 1
    parts: list[list[Call]] = [[] for _ in range(nparts)]
    for c in calls:
        parts[stable_partition(c.customer_id, nparts)].append(c)
    results: list[AuditResult] = []
    if workers == 1:
        _init_worker(policy_path, use_ml)
        for p in parts:
            results.extend(_audit_partition(p))
    else:
        if use_ml:  # train once here; forked workers inherit it (see ml.load_or_train_scorer)
            from .ml import load_or_train_scorer

            load_or_train_scorer()
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(policy_path, use_ml)) as ex:
            for r in ex.map(_audit_partition, parts):
                results.extend(r)
    results.sort(key=lambda r: r.call_id)
    return results


def conflict_results(rep: IngestReport, pack: PolicyPack) -> list[AuditResult]:
    out = []
    for cid, n in sorted(rep.conflicts.items()):
        r = AuditResult(cid, "?", "?", policy_version=pack.version)
        r.detector_errors.append(f"ingest: {n} conflicting versions of call_id; quarantined for review")
        out.append(r)
    return out


def percentiles(xs: list[int], ps: Iterable[float] = (50, 90, 95, 99, 99.9)) -> dict[str, float]:
    if not xs:
        return {}
    s = sorted(xs)
    out = {}
    for p in ps:
        k = min(len(s) - 1, max(0, int(round(p / 100 * (len(s) - 1)))))
        out[f"p{p:g}"] = float(s[k])
    out["max"] = float(s[-1])
    out["mean"] = sum(s) / len(s)
    return out


def run_batch(
    input_path: str | Path,
    out_dir: str | Path,
    workers: int | None = None,
    policy_path: str | None = None,
    use_ml: bool = False,
    judge=None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, min(8, os.cpu_count() or 1))
    pack = load_policy(policy_path)

    t0 = time.perf_counter()
    with open(input_path, encoding="utf-8") as f:
        calls, rep = ingest(f)
    t_ingest = time.perf_counter() - t0

    t1 = time.perf_counter()
    results = audit_calls(calls, workers, policy_path, use_ml)
    t_audit = time.perf_counter() - t1

    judge_stats = None
    if judge is not None:
        from .judge import adjudicate

        by_id = {c.call_id: c for c in calls}
        judge_stats = adjudicate(results, by_id, pack, judge)

    results.extend(conflict_results(rep, pack))
    results.sort(key=lambda r: r.call_id)

    h = hashlib.sha256()
    with open(out_dir / "verdicts.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in results:
            line = json.dumps(r.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
            h.update(line.encode("utf-8"))
            f.write(line)
    with open(out_dir / "quarantine.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for q in rep.quarantined:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    summary = summarise(results, rep, pack)
    summary["run"] = {
        "input": str(input_path),
        "workers": workers,
        "ml_recall_net": use_ml,
        "llm_judge": judge_stats,
        "ingest_seconds": round(t_ingest, 3),
        "audit_seconds": round(t_audit, 3),
        "throughput_calls_per_s": round(len(calls) / t_audit, 1) if t_audit > 0 else None,
        "verdicts_sha256": h.hexdigest(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def summarise(results: list[AuditResult], rep: IngestReport, pack: PolicyPack) -> dict[str, Any]:
    verdicts = Counter(r.verdict.name for r in results)
    by_policy = Counter(p for r in results for p in r.policies)
    by_campaign: dict[str, Counter[str]] = defaultdict(Counter)
    for r in results:
        by_campaign[r.campaign][r.verdict.name] += 1
    audited = len(results) - len(rep.conflicts)
    accounted = audited + rep.duplicates_dropped + len(rep.quarantined) + rep.blank + sum(rep.conflicts.values())
    lat = [r.latency_us for r in results if r.latency_us]
    return {
        "policy_version": pack.version,
        "ingest": {
            "lines_total": rep.lines_total,
            "audited": audited,
            "duplicates_dropped": rep.duplicates_dropped,
            "conflicting_call_ids": len(rep.conflicts),
            "quarantined": len(rep.quarantined),
            "blank": rep.blank,
            "conservation_holds": accounted == rep.lines_total,
        },
        "verdicts": {v.name: verdicts.get(v.name, 0) for v in Verdict},
        "violations_by_policy": {
            pid: {"name": pd.name, "severity": pd.severity.name, "calls": by_policy.get(pid, 0)}
            for pid, pd in pack.policies.items()
        },
        "by_campaign": {k: dict(v) for k, v in sorted(by_campaign.items())},
        "latency_us_per_call": percentiles(lat),
    }
