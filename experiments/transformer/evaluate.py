"""Score the locked real-data test sets (test/, test2/) and the synthetic blind-3
cascade with (a) the default Complement-NB recall net and (b) the fine-tuned
transformer, through the same rules engine. Writes realdata/results_transformer.json.

    PYTHONPATH=src python experiments/transformer/evaluate.py --model C:/models/muril-voiceguard [--hinglish FILE]
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from voiceguard import ml
from voiceguard.datagen import GenConfig, write_corpus
from voiceguard.detectors.base import CallView
from voiceguard.engine import AuditEngine
from voiceguard.ml_transformer import TransformerScorer
from voiceguard.models import parse_call
from voiceguard.policy import load_policy
from voiceguard.realeval import (ABUSE_TEST, DIALOGUE_TEST, REALDATA, dialogue_calls, load, load_hinglish,
                                 score_abuse, score_dialogues, utterance_calls)
from voiceguard.state import CustomerLedger


def audit_all(raw_calls, engine, scorer=None):
    calls = sorted((parse_call(c) for c in raw_calls), key=lambda c: c.sort_key)
    if scorer is not None and hasattr(scorer, "prime"):
        scorer.prime([v.turns[i].lex for v in map(CallView.of, calls) for i in v.agent_turns()])
    ledger = CustomerLedger()
    return {c.call_id: engine.audit(c, ledger).to_dict() for c in calls}


def blind3_cascade(engine_rules, engine_ml):
    with tempfile.TemporaryDirectory() as d:
        calls_path, labels_path = write_corpus(GenConfig(n_calls=5000, seed=202, split="blind3"), Path(d))
        raw = [json.loads(x) for x in open(calls_path, encoding="utf-8") if x.strip()]
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
    vr = audit_all(raw, engine_rules)
    vm = audit_all(raw, engine_ml, engine_ml.scorer)
    bad = [c for c, l in labels.items() if l]
    clean = [c for c, l in labels.items() if not l]
    return {"silent_miss_calls_rules_only": sum(1 for c in bad if vr[c]["verdict"] == "PASS"),
            "silent_miss_calls_with_ml": sum(1 for c in bad if vm[c]["verdict"] == "PASS"),
            "review_rate_on_clean": round(sum(1 for c in clean if vm[c]["verdict"] == "REVIEW") / len(clean), 4),
            "violating_calls": len(bad), "clean_calls": len(clean)}


def evaluate(name, scorer, hinglish):
    pack = load_policy()
    eng = AuditEngine(pack, scorer=scorer)
    res = {"abuse": {}, "dialogues": {}}
    t0 = time.time()
    for split in ("test", "test2", "test3"):
        for n in ABUSE_TEST + DIALOGUE_TEST:
            if not (REALDATA / split / f"{n}.jsonl.gz").exists():
                continue
            rows = load(split, n)
            if n in ABUSE_TEST:
                res["abuse"][n] = score_abuse(rows, audit_all(utterance_calls(rows), eng, scorer))
            else:
                d = score_dialogues(rows, audit_all(dialogue_calls(rows), eng, scorer))
                d.pop("samples")
                res["dialogues"][n] = d
    if hinglish:
        rows = load_hinglish(Path(hinglish), Path(tempfile.gettempdir()))
        res["abuse"]["abuse_hinglish_bohra"] = score_abuse(rows, audit_all(utterance_calls(rows), eng, scorer))
    res["synthetic_blind3_cascade"] = blind3_cascade(AuditEngine(pack), eng)
    res["seconds"] = round(time.time() - t0, 1)
    print(f"--- {name} ({res['seconds']} s)")
    for n, r in res["abuse"].items():
        m = r["cascade"]
        print(f"  {n:<24} cascade P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
    for n, d in res["dialogues"].items():
        print(f"  {n:<24} FLAG/FAIL={d['flag_or_fail_rate']:.4f} REVIEW={d['review_rate']:.4f}")
    print(f"  blind3 cascade {res['synthetic_blind3_cascade']}")
    return res


class HybridScorer:
    """Post-hoc (designed after seeing test results): transformer for P03, where real
    labelled data exists; Complement NB for P02/P04/P09, whose only positives are ~105
    synthetic sentences each."""

    def __init__(self, transformer, nb):
        self.t, self.nb = transformer, nb

    def prime(self, texts):
        self.t.prime(texts)

    def suspicions(self, view, res):
        return ([s for s in self.t.suspicions(view, res) if s["policy"] == "P03"]
                + [s for s in self.nb.suspicions(view, res) if s["policy"] != "P03"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--hinglish", default=None, help="local copy of the pinned Bohra et al. file (optional)")
    ap.add_argument("--post-hoc-hybrid", action="store_true", help="also score the hybrid (NOT blind: designed after test)")
    a = ap.parse_args()
    meta = json.loads((Path(a.model) / "voiceguard.json").read_text(encoding="utf-8"))
    out = {"protocol": "test/ and test2/ scored once with this model; thresholds from realdata/val (see train.py)",
           "transformer_meta": meta,
           "complement_nb": evaluate("complement-nb (default, CPU)", ml.load_or_train_scorer(), a.hinglish),
           "transformer": evaluate(f"{meta['base']} (GPU)", TransformerScorer(a.model), a.hinglish)}
    if a.post_hoc_hybrid:
        out["hybrid_post_hoc_not_blind"] = evaluate("hybrid: transformer P03 + NB P02/P04/P09 (post-hoc)",
                                                    HybridScorer(TransformerScorer(a.model), ml.load_or_train_scorer()), a.hinglish)
    (REALDATA / "results_transformer.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
