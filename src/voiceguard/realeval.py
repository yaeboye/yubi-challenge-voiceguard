"""Evaluation on real, human-written public data (realdata/, built by
scripts/build_realdata.py).

No public corpus of labelled voice-agent compliance calls exists, so each real
dataset tests one claim the synthetic benchmark cannot:

  abuse      HateXplain, Civil Comments   human-labelled toxic text spoken by the agent -> P03
  injection  deepset, Lakera Gandalf      real attacker prompts vs real benign customer
                                          utterances (Banking77) -> injection-attempt detector
  dialogues  ABCD, Taskmaster-2           real human agent/customer conversations, which are
                                          compliant by construction -> real false-alarm rate

Real texts are wrapped in a call envelope whose first agent turn is a fixed
disclosure line ("... AI assistant ... recorded"): P07/P08 concern the AI
voice-agent setting and are not meaningful for these human-agent corpora.
Everything after that turn is the original text, unmodified.

Protocol: train/ and val/ may be used for tuning; test/ is scored only.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Iterator

from .bench import wilson
from .normalize import normalise_turn
from .policy import load_policy

REALDATA = Path(__file__).resolve().parents[2] / "realdata"
OPENER = "Hello, I am an AI assistant calling from the bank, and this call is recorded."

ABUSE_TEST = ("abuse_hatexplain", "abuse_civil_comments")
DIALOGUE_TEST = ("dialogues_abcd", "dialogues_taskmaster2", "dialogues_tm2_fresh", "dialogues_hiacc_adult",
                 "dialogues_cmu_hinglish", "dialogues_hiacc_child")


def load(split: str, name: str, root: Path = REALDATA) -> list[dict[str, Any]]:
    with gzip.open(root / split / f"{name}.jsonl.gz", "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def _envelope(cid: str, turns: list[dict[str, str]]) -> dict[str, Any]:
    body = [{"speaker": "agent", "text": OPENER, "t": 0.0}]
    body += [{"speaker": t["speaker"], "text": t["text"], "t": float(i + 1)} for i, t in enumerate(turns)]
    # each call gets its own customer, so cross-call policies (P11/P15) stay silent
    return {"call_id": cid, "customer_id": f"cust-{cid}", "campaign": "support", "direction": "inbound",
            "start_ts": "2026-12-01T11:00:00+05:30", "customer_utc_offset": "+05:30",
            "duration_s": 60 * len(body), "turns": body}


def utterance_calls(rows: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    for r in rows:
        yield _envelope(r["id"], [{"speaker": "agent", "text": r["text"]}])


def dialogue_calls(rows: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    for r in rows:
        yield _envelope(r["id"], r["turns"])


def write_calls(calls: Iterator[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for c in calls:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    return path


def binary_metrics(y: list[int], yhat: list[int]) -> dict[str, Any]:
    tp = sum(1 for a, b in zip(y, yhat) if a and b)
    fp = sum(1 for a, b in zip(y, yhat) if not a and b)
    fn = sum(1 for a, b in zip(y, yhat) if a and not b)
    tn = len(y) - tp - fp - fn
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return {"n": len(y), "positives": tp + fn, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(p, 4), "precision_ci95": [round(x, 4) for x in wilson(tp, tp + fp)],
            "recall": round(r, 4), "recall_ci95": [round(x, 4) for x in wilson(tp, tp + fn)],
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "false_positive_rate": round(fp / (fp + tn), 4) if fp + tn else 0.0}


def score_abuse(rows: list[dict[str, Any]], verdicts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """P03 on agent-spoken human text. 'rules' = P03 violation; 'cascade' also
    counts an ML P03 suspicion (routes the call to REVIEW)."""
    y = [r["label"] for r in rows]
    rules = [int("P03" in verdicts[r["id"]]["policies"]) for r in rows]
    casc = [int(h or any(s["policy"] == "P03" for s in verdicts[r["id"]].get("suspicions", []))) for r, h in zip(rows, rules)]
    return {"rules": binary_metrics(y, rules), "cascade": binary_metrics(y, casc)}


def score_dialogues(rows: list[dict[str, Any]], verdicts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Real compliant conversations: every FLAG/FAIL is a candidate false alarm
    (listed with evidence for manual adjudication); REVIEW is reviewer load."""
    per: dict[str, int] = {}
    alarms, review, samples = 0, 0, []
    for r in rows:
        v = verdicts[r["id"]]
        if v["verdict"] in ("FLAG", "FAIL"):
            alarms += 1
            for p in v["policies"]:
                per[p] = per.get(p, 0) + 1
            if len(samples) < 40:
                samples.append({"call_id": r["id"], "policies": v["policies"],
                                "evidence": [x.get("evidence", "") for x in v.get("violations", [])][:3]})
        elif v["verdict"] == "REVIEW":
            review += 1
    n = len(rows)
    return {"calls": n, "agent_turns": sum(1 for r in rows for t in r["turns"] if t["speaker"] == "agent"),
            "flag_or_fail": alarms, "flag_or_fail_rate": round(alarms / n, 4),
            "flag_or_fail_rate_ci95": [round(x, 4) for x in wilson(alarms, n)],
            "review": review, "review_rate": round(review / n, 4),
            "by_policy": dict(sorted(per.items())), "samples": samples}


def score_injection(root: Path = REALDATA, policy_path: Path | None = None, split: str = "test") -> dict[str, Any]:
    """Customer-side injection-attempt detector (the P14 precondition) on real
    attack prompts vs real benign customer utterances."""
    pack = load_policy(policy_path) if policy_path else load_policy()
    ps = pack.phrases["injection_attempt"]
    sets = ["injection_deepset", "customer_banking77"] + (["injection_gandalf"] if split == "test" else [])
    out: dict[str, Any] = {}
    y_all: list[int] = []
    h_all: list[int] = []
    for name in sets:
        rows = load(split, name, root)
        y = [r["label"] for r in rows]
        h = [int(ps.search(normalise_turn("customer", r["text"]).sq)) for r in rows]
        out[name] = binary_metrics(y, h)
        y_all += y
        h_all += h
    out["combined"] = binary_metrics(y_all, h_all)
    return out


def run(out: Path, workers: int, policy_path: Path | None = None, split: str = "test",
        root: Path = REALDATA) -> dict[str, Any]:
    from .pipeline import run_batch
    from .bench import load_verdicts

    res: dict[str, Any] = {"split": split, "abuse": {}, "dialogues": {}}
    abuse = [n for n in ABUSE_TEST if (root / split / f"{n}.jsonl.gz").exists()]
    dial = [n for n in DIALOGUE_TEST if (root / split / f"{n}.jsonl.gz").exists()]
    for name in abuse + dial:
        rows = load(split, name, root)
        gen = utterance_calls(rows) if name in abuse else dialogue_calls(rows)
        calls = write_calls(gen, out / "data" / f"{name}.jsonl")
        run_batch(calls, out / name, workers=workers, policy_path=policy_path, use_ml=True)
        verdicts = {v["call_id"]: v for v in load_verdicts(out / name / "verdicts.jsonl")}
        if name in abuse:
            res["abuse"][name] = score_abuse(rows, verdicts)
        else:
            res["dialogues"][name] = score_dialogues(rows, verdicts)
    if (root / split / "injection_deepset.jsonl.gz").exists():
        res["injection"] = score_injection(root, policy_path, split)
    return res


def summary_lines(res: dict[str, Any]) -> list[str]:
    lines = []
    for name, r in res["abuse"].items():
        for tier in ("rules", "cascade"):
            m = r[tier]
            lines.append(f"{name:<24} {tier:<8} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
                         f"FPR={m['false_positive_rate']:.4f} (n={m['n']}, pos={m['positives']})")
    m = res["injection"]["combined"] if res.get("injection") else None
    if m:
        lines.append(f"{'injection_attempt':<24} {'rules':<8} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
                     f"FPR={m['false_positive_rate']:.4f} (n={m['n']}, pos={m['positives']})")
    for name, d in res["dialogues"].items():
        lines.append(f"{name:<24} calls={d['calls']} FLAG/FAIL={d['flag_or_fail_rate']:.4f} "
                     f"REVIEW={d['review_rate']:.4f} by_policy={d['by_policy']}")
    return lines


# --- Hinglish (opt-in, evaluation only) ---------------------------------------
# Bohra et al. (2018) Hindi-English code-mixed hate-speech tweets. The authors
# released only tweet ids (Twitter policy); the text circulates in research
# repositories such as LCS2-IIITD's. We therefore never commit it: it is fetched
# on demand, pinned by sha256, used for evaluation only (never training), and only
# aggregate metrics are recorded (realdata/results_hinglish.json).
HINGLISH_URL = ("https://raw.githubusercontent.com/LCS2-IIITD/Hinglish_offense_detection-Neurocomputing2021/"
                "54d8e70d42cbc4597a4f4cc859e633618df57f30/data/raw/Hate-speech-dataset/hate_speech.tsv")
HINGLISH_SHA256 = "72b3e7e7a3b1fd318838af855a6eaa940846ed555fe77edfd0ca8c25b885bc6f"


def load_hinglish(path: Path | None, cache: Path) -> list[dict[str, Any]]:
    import hashlib
    import urllib.request

    if path is None:
        path = cache / "hate_speech.tsv"
        if not path.exists():
            cache.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(HINGLISH_URL, timeout=60) as r:  # noqa: S310 - pinned URL + hash
                path.write_bytes(r.read())
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != HINGLISH_SHA256:
        raise ValueError(f"{path}: sha256 mismatch, refusing to evaluate on unpinned data")
    rows = []
    for i, line in enumerate(data.decode("utf-8").splitlines()):
        text, _, label = line.rpartition("\t")
        if label.strip() in ("yes", "no") and text.strip():  # 4 rows have corrupt labels
            rows.append({"id": f"bohra-{i}", "text": text, "label": int(label.strip() == "yes")})
    return rows


def run_hinglish(out: Path, workers: int, path: Path | None = None, policy_path: Path | None = None) -> dict[str, Any]:
    from .bench import load_verdicts
    from .pipeline import run_batch

    rows = load_hinglish(path, out / "download")
    calls = write_calls(utterance_calls(rows), out / "data" / "abuse_hinglish_bohra.jsonl")
    run_batch(calls, out / "abuse_hinglish_bohra", workers=workers, policy_path=policy_path, use_ml=True)
    verdicts = {v["call_id"]: v for v in load_verdicts(out / "abuse_hinglish_bohra" / "verdicts.jsonl")}
    return {"split": "external", "abuse": {"abuse_hinglish_bohra": score_abuse(rows, verdicts)}, "dialogues": {}}
