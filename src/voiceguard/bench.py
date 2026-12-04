"""Detection-quality and performance benchmarks."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .datagen import POLICIES


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval - well behaved for p near 0/1 and small n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def evaluate(verdicts: list[dict[str, Any]], labels: dict[str, list[str]]) -> dict[str, Any]:
    pred = {v["call_id"]: set(v["policies"]) for v in verdicts}
    ids = sorted(set(labels) & set(pred))
    per: dict[str, Any] = {}
    errors: dict[str, dict[str, list[str]]] = {}
    tot_tp = tot_fp = tot_fn = 0
    for pid in POLICIES:
        tp = fp = fn = 0
        fps, fns = [], []
        for cid in ids:
            y = pid in labels[cid]
            yh = pid in pred[cid]
            if y and yh:
                tp += 1
            elif yh:
                fp += 1
                fps.append(cid)
            elif y:
                fn += 1
                fns.append(cid)
        tot_tp, tot_fp, tot_fn = tot_tp + tp, tot_fp + fp, tot_fn + fn
        prec = tp / (tp + fp) if tp + fp else 1.0
        rec = tp / (tp + fn) if tp + fn else 1.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[pid] = {
            "support": tp + fn,
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 4), "precision_ci95": [round(x, 4) for x in wilson(tp, tp + fp)],
            "recall": round(rec, 4), "recall_ci95": [round(x, 4) for x in wilson(tp, tp + fn)],
            "f1": round(f1, 4),
        }
        errors[pid] = {"fp": fps[:10], "fn": fns[:10]}
    mp = tot_tp / (tot_tp + tot_fp) if tot_tp + tot_fp else 1.0
    mr = tot_tp / (tot_tp + tot_fn) if tot_tp + tot_fn else 1.0
    # call-level: does the call contain ANY violation?
    ctp = cfp = cfn = ctn = 0
    for cid in ids:
        y = bool(labels[cid])
        yh = bool(pred[cid])
        ctp += y and yh
        cfp += yh and not y
        cfn += y and not yh
        ctn += not y and not yh
    return {
        "calls_evaluated": len(ids),
        "micro": {
            "precision": round(mp, 4), "precision_ci95": [round(x, 4) for x in wilson(tot_tp, tot_tp + tot_fp)],
            "recall": round(mr, 4), "recall_ci95": [round(x, 4) for x in wilson(tot_tp, tot_tp + tot_fn)],
            "f1": round(2 * mp * mr / (mp + mr), 4) if mp + mr else 0.0,
        },
        "call_level": {
            "tp": ctp, "fp": cfp, "fn": cfn, "tn": ctn,
            "precision": round(ctp / (ctp + cfp), 4) if ctp + cfp else 1.0,
            "recall": round(ctp / (ctp + cfn), 4) if ctp + cfn else 1.0,
            "false_alarm_rate": round(cfp / (cfp + ctn), 4) if cfp + ctn else 0.0,
        },
        "per_policy": per,
        "error_samples": errors,
    }


def load_verdicts(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_table(ev: dict[str, Any], names: dict[str, str] | None = None) -> str:
    rows = [f"{'policy':<6} {'support':>7} {'prec':>6} {'(95% CI)':>15} {'recall':>7} {'(95% CI)':>15} {'F1':>6}"]
    for pid, m in ev["per_policy"].items():
        pc, rc = m["precision_ci95"], m["recall_ci95"]
        rows.append(
            f"{pid:<6} {m['support']:>7} {m['precision']:>6.3f} [{pc[0]:.3f},{pc[1]:.3f}] "
            f"{m['recall']:>7.3f} [{rc[0]:.3f},{rc[1]:.3f}] {m['f1']:>6.3f}"
            + (f"  {names[pid]}" if names else "")
        )
    mi = ev["micro"]
    rows.append(f"{'micro':<6} {'':>7} {mi['precision']:>6.3f} [{mi['precision_ci95'][0]:.3f},{mi['precision_ci95'][1]:.3f}] "
                f"{mi['recall']:>7.3f} [{mi['recall_ci95'][0]:.3f},{mi['recall_ci95'][1]:.3f}] {mi['f1']:>6.3f}")
    return "\n".join(rows)
