"""Live LLM-judge evaluation (tier 3) on the REVIEW queue the default ML net produces.

Two kinds of REVIEW calls, each with a known right answer per suspicion:
  real       every REVIEW call from the real dialogue test sets (ABCD, Taskmaster-2,
             HiACC, CMU Hinglish). These conversations are compliant, so every ML
             suspicion is false: the judge should clear it.
  synthetic  a seeded sample of REVIEW calls from the blind-3 corpus, where the
             generator's labels say whether each suspected policy really occurs.

Prompts are PII-redacted (judge.build_prompt). LLM output is not bit-for-bit
reproducible even at temperature 0; the result file records the model and date.

    GEMINI_API_KEY=... PYTHONPATH=src python experiments/llm_judge/run.py [--synthetic 80]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import tempfile
import time
from pathlib import Path

from voiceguard import ml
from voiceguard.datagen import GenConfig, write_corpus
from voiceguard.engine import AuditEngine
from voiceguard.judge import GeminiJudge, adjudicate
from voiceguard.models import parse_call
from voiceguard.policy import load_policy
from voiceguard.realeval import REALDATA, dialogue_calls, load
from voiceguard.state import CustomerLedger

REAL_SETS = (("test", "dialogues_abcd"), ("test", "dialogues_taskmaster2"), ("test2", "dialogues_tm2_fresh"),
             ("test2", "dialogues_hiacc_adult"), ("test2", "dialogues_cmu_hinglish"), ("test3", "dialogues_hiacc_child"))


def audit(raw_calls, engine):
    calls = sorted((parse_call(c) for c in raw_calls), key=lambda c: c.sort_key)
    ledger = CustomerLedger()
    return [(c, engine.audit(c, ledger)) for c in calls]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=int, default=80)
    ap.add_argument("--model", default=None)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    pack = load_policy()
    engine = AuditEngine(pack, scorer=ml.load_or_train_scorer())

    items = []  # (source, call, result, truth: set of (policy, turn) that are real)
    for split, name in REAL_SETS:
        if (REALDATA / split / f"{name}.jsonl.gz").exists():
            for c, r in audit(dialogue_calls(load(split, name)), engine):
                if r.suspicions:
                    items.append((name, c, r, set()))
    with tempfile.TemporaryDirectory() as d:
        calls_path, labels_path = write_corpus(GenConfig(n_calls=5000, seed=202, split="blind3"), Path(d))
        raw = [json.loads(x) for x in open(calls_path, encoding="utf-8") if x.strip()]
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
    synth = [(c, r) for c, r in audit(raw, engine) if r.suspicions]
    random.Random(a.seed).shuffle(synth)
    for c, r in sorted(synth[: a.synthetic], key=lambda x: x[0].call_id):
        items.append(("synthetic_blind3", c, r, {(s["policy"], s["turn"]) for s in r.suspicions if s["policy"] in labels[c.call_id]}))
    print(f"{len(items)} REVIEW calls, {sum(len(r.suspicions) for _, _, r, _ in items)} suspicions", flush=True)

    judge = GeminiJudge(model=a.model)
    asked = {id(r): list(r.suspicions) for _, _, r, _ in items}
    t0 = time.time()
    stats = adjudicate([r for _, _, r, _ in items], {c.call_id: c for _, c, _, _ in items}, pack, judge, budget=len(items))
    secs = time.time() - t0

    per: dict[str, dict[str, int]] = {}
    for src, c, r, truth in items:
        m = per.setdefault(src, {"calls": 0, "tp": 0, "fn": 0, "fp": 0, "tn": 0, "errors": 0, "calls_cleared": 0})
        m["calls"] += 1
        if (r.adjudication or {}).get("status") != "ok":
            m["errors"] += 1
            continue
        confirmed = {(v.policy_id, v.turn) for v in r.violations if v.detector == "llm_judge"}
        for s in asked[id(r)]:
            key = (s["policy"], s["turn"])
            real, conf = key in truth, key in confirmed
            m["tp" if real and conf else "fn" if real else "fp" if conf else "tn"] += 1
        if not confirmed and not r.violations:
            m["calls_cleared"] += 1
    tot = {k: sum(m[k] for m in per.values()) for k in ("calls", "tp", "fn", "fp", "tn", "errors", "calls_cleared")}
    for name, m in list(per.items()) + [("TOTAL", tot)]:
        neg, pos = m["fp"] + m["tn"], m["tp"] + m["fn"]
        print(f"{name:<24} calls={m['calls']:>3} errors={m['errors']} | false suspicions cleared {m['tn']}/{neg}"
              + (f" | real violations kept {m['tp']}/{pos}" if pos else ""))
    out = {"model": judge.model, "date": dt.date.today().isoformat(), "seconds": round(secs, 1), "adjudicate_stats": stats,
           "per_source": per, "total": tot,
           "note": "real dialogue suspicions are all false by construction; synthetic truth from generator labels"}
    (REALDATA / "results_llm_judge.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
