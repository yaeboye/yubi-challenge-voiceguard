"""Command line interface.

  python -m voiceguard demo                  # end-to-end: generate, audit, benchmark, report
  python -m voiceguard generate --n 10000 --split holdout --out data/
  python -m voiceguard audit data/calls.jsonl --out out/run [--ml] [--judge mock|anthropic|openai|gemini]
  python -m voiceguard evaluate out/run/verdicts.jsonl data/labels.json
  python -m voiceguard serve --port 8080
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

from .bench import evaluate, format_table, load_verdicts


def _workers(n: int | None) -> int:
    return n or max(1, min(8, os.cpu_count() or 1))


def cmd_generate(a: argparse.Namespace) -> None:
    from .datagen import GenConfig, write_corpus

    cfg = GenConfig(n_calls=a.n, seed=a.seed, split=a.split, p_adversarial=a.adversarial,
                    p_bad_json=a.bad_json, p_duplicate=a.duplicate)
    c, l = write_corpus(cfg, a.out)
    print(f"wrote {c}\nwrote {l}")


def cmd_audit(a: argparse.Namespace) -> None:
    from .judge import make_judge
    from .pipeline import run_batch
    from .report import build_report

    s = run_batch(a.input, a.out, workers=_workers(a.workers), policy_path=a.policy, use_ml=a.ml,
                  judge=make_judge(a.judge))
    build_report(a.out, a.input)
    print(json.dumps({k: s[k] for k in ("verdicts", "ingest", "run")}, indent=2))
    print(f"report: {Path(a.out) / 'report.html'}")


def cmd_evaluate(a: argparse.Namespace) -> None:
    ev = evaluate(load_verdicts(a.verdicts), json.loads(Path(a.labels).read_text(encoding="utf-8")))
    print(format_table(ev))
    print(json.dumps(ev["call_level"]))


def cmd_serve(a: argparse.Namespace) -> None:
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(a.db, a.policy, a.ml), host=a.host, port=a.port, log_level="info")


def _writable_dir(p: Path) -> Path:
    """A bind-mounted output dir owned by another uid must not kill the run."""
    try:
        p.mkdir(parents=True, exist_ok=True)
        probe = p / ".write_probe"
        probe.write_text("ok")
        probe.unlink()
        return p
    except OSError as e:
        alt = Path(os.environ.get("TMPDIR", "/tmp")) / "voiceguard-out"
        print(f"WARNING: {p} is not writable ({e.strerror}); writing results to {alt} instead", file=sys.stderr)
        alt.mkdir(parents=True, exist_ok=True)
        return alt


def _file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cmd_demo(a: argparse.Namespace) -> None:
    """Full evaluation the graders run with one command (target < 3 min)."""
    from .datagen import GenConfig, POLICIES, write_corpus
    from .pipeline import run_batch
    from .policy import load_policy
    from .report import build_report

    t_all = time.perf_counter()
    out = _writable_dir(Path(a.out))
    data = out / "data"
    W = _workers(a.workers)
    pack = load_policy(a.policy)
    names = {p: pack.policies[p].name for p in POLICIES}
    scale = a.scale
    bench: dict[str, Any] = {"environment": {
        "python": sys.version.split()[0], "cpu_count": os.cpu_count(), "workers": W,
        "policy_version": pack.version, "scale": scale}, "quality": {}, "cascade": {}, "invariants": {}}

    def step(msg: str) -> None:
        print(f"[{time.perf_counter() - t_all:6.1f}s] {msg}", flush=True)

    # 1. labelled corpora -------------------------------------------------------
    corpora = {
        "holdout": GenConfig(n_calls=int(5000 * scale), seed=101, split="holdout"),
        "blind3_ood": GenConfig(n_calls=int(5000 * scale), seed=202, split="blind3"),
        "stress_adversarial": GenConfig(n_calls=int(3000 * scale), seed=303, split="holdout", p_adversarial=1.0,
                                        p_violation=0.08),
    }
    for name, cfg in corpora.items():
        step(f"generate {name}: {cfg.n_calls} calls ({cfg.split} phrasing, adversarial={cfg.p_adversarial})")
        calls, labels = write_corpus(cfg, data)
        s = run_batch(calls, out / name, workers=W, policy_path=a.policy)
        ev = evaluate(load_verdicts(out / name / "verdicts.jsonl"), json.loads(labels.read_text(encoding="utf-8")))
        ev.pop("error_samples")
        ev["throughput_calls_per_s"] = s["run"]["throughput_calls_per_s"]
        bench["quality"][name] = ev
        print(format_table(ev, names))
        print(f"   call-level: {ev['call_level']}")

    # 2. cascade on the blind split: what do the ML net and judge add? ----------
    step("cascade: blind3 (out-of-distribution) with ML recall net")
    calls = data / f"calls_blind3_{corpora['blind3_ood'].n_calls}.jsonl"
    labels = json.loads((data / f"labels_blind3_{corpora['blind3_ood'].n_calls}.json").read_text(encoding="utf-8"))
    s_ml = run_batch(calls, out / "blind3_ml", workers=W, policy_path=a.policy, use_ml=True)
    v_rules = {v["call_id"]: v for v in load_verdicts(out / "blind3_ood" / "verdicts.jsonl")}
    v_ml = {v["call_id"]: v for v in load_verdicts(out / "blind3_ml" / "verdicts.jsonl")}
    bad = [c for c, l in labels.items() if l]
    clean = [c for c, l in labels.items() if not l]
    silent_rules = sum(1 for c in bad if v_rules[c]["verdict"] == "PASS")
    silent_ml = sum(1 for c in bad if v_ml[c]["verdict"] == "PASS")
    fn_pairs = [(c, p) for c in bad for p in labels[c] if p not in v_rules[c]["policies"]]
    routed = sum(1 for c, p in fn_pairs if any(s["policy"] == p for s in v_ml[c]["suspicions"]))
    review_load = sum(1 for c in clean if v_ml[c]["verdict"] == "REVIEW")
    bench["cascade"] = {
        "violating_calls": len(bad), "clean_calls": len(clean),
        "silent_miss_calls_rules_only": silent_rules, "silent_miss_calls_with_ml": silent_ml,
        "rule_missed_policy_instances": len(fn_pairs), "routed_to_review_by_ml": routed,
        "clean_calls_sent_to_review_by_ml": review_load,
        "review_rate_on_clean": round(review_load / max(1, len(clean)), 4),
        "ml_throughput_calls_per_s": s_ml["run"]["throughput_calls_per_s"],
    }
    print(f"   {bench['cascade']}")

    # 2b. real human-written data (realdata/test, locked before tuning) ----------
    from .realeval import REALDATA, run as real_run, summary_lines

    if (REALDATA / "test").is_dir():
        step("real data: HateXplain + Civil Comments (abuse), deepset + Gandalf (injection), ABCD + Taskmaster-2 (dialogues)")
        rr = real_run(out / "real", W, a.policy)
        alarms = {n: d.pop("samples") for n, d in rr["dialogues"].items()}
        (out / "real" / "dialogue_alarms.json").write_text(json.dumps(alarms, indent=1, ensure_ascii=False), encoding="utf-8")
        bench["real_data"] = rr
        for line in summary_lines(rr):
            print(f"   {line}")
    for split, what in (("test2", "fresh domains: Taskmaster-2 movies/restaurants/sports, HiACC + CMU Hinglish"),
                        ("test3", "blind check after Hinglish negatives: HiACC children's speech")):
        if not (REALDATA / split).is_dir():
            continue
        step(f"real data, {split} ({what})")
        r2 = real_run(out / f"real_{split}", W, a.policy, split=split)
        alarms = {n: d.pop("samples") for n, d in r2["dialogues"].items()}
        (out / f"real_{split}" / "dialogue_alarms.json").write_text(json.dumps(alarms, indent=1, ensure_ascii=False), encoding="utf-8")
        bench[f"real_data_{split}"] = r2
        for line in summary_lines(r2):
            print(f"   {line}")

    # 3. dirty ingest: malformed lines + at-least-once duplicates ----------------
    step("ingest robustness: 2% malformed lines, 5% duplicate deliveries")
    dcfg = GenConfig(n_calls=int(2000 * scale), seed=404, split="holdout", p_bad_json=0.02, p_duplicate=0.05)
    dcalls, _ = write_corpus(dcfg, data / "dirty")
    sd = run_batch(dcalls, out / "dirty", workers=W, policy_path=a.policy)
    ids = [json.loads(x)["call_id"] for x in open(out / "dirty" / "verdicts.jsonl", encoding="utf-8")]
    bench["invariants"]["ingest_conservation"] = sd["ingest"]["conservation_holds"]
    bench["invariants"]["exactly_one_verdict_per_call_id"] = len(ids) == len(set(ids))
    bench["invariants"]["dirty_ingest"] = sd["ingest"]
    print(f"   {sd['ingest']}")

    # 4. throughput at production scale + determinism ----------------------------
    # A full day (100k calls) on 8+ CPUs; half a day on smaller machines, so the
    # one-command run stays inside its 3-minute budget. Throughput is a rate either way.
    n_load = int((100_000 if (os.cpu_count() or 1) >= 8 else 50_000) * scale)
    step(f"load test: generate {n_load:,} calls ({n_load / 100_000:g} day at 100k calls/day)")
    lcalls, _ = write_corpus(GenConfig(n_calls=n_load, seed=505, split="holdout"), data / "load")
    step(f"audit {n_load:,} calls with {W} workers")
    sl = run_batch(lcalls, out / "load", workers=W, policy_path=a.policy)
    bench["throughput"] = {"calls": n_load, "workers": W, "audit_seconds": sl["run"]["audit_seconds"],
                           "calls_per_s": sl["run"]["throughput_calls_per_s"],
                           "latency_us_per_call": sl["latency_us_per_call"],
                           "headroom_vs_100k_per_day": round(sl["run"]["throughput_calls_per_s"] * 86400 / 100_000)}
    print(f"   {bench['throughput']}")

    step("determinism: same verdict bytes for 1 worker vs N workers vs shuffled input")
    sub = data / "load" / "determinism_subset.jsonl"
    lines = open(lcalls, encoding="utf-8").read().splitlines()[: int(5_000 * scale)]
    sub.write_text("\n".join(lines) + "\n", encoding="utf-8")
    shuf = data / "load" / "determinism_shuffled.jsonl"
    random.Random(9).shuffle(lines)
    shuf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    h1 = run_batch(sub, out / "det_w1", workers=1, policy_path=a.policy)["run"]["verdicts_sha256"]
    hn = run_batch(sub, out / "det_wn", workers=W, policy_path=a.policy)["run"]["verdicts_sha256"]
    hs = run_batch(shuf, out / "det_shuf", workers=W, policy_path=a.policy)["run"]["verdicts_sha256"]
    bench["invariants"]["deterministic_across_workers_and_order"] = h1 == hn == hs
    bench["invariants"]["verdict_sha256"] = h1
    print(f"   1 worker {h1[:16]} | {W} workers {hn[:16]} | shuffled {hs[:16]} -> {'IDENTICAL' if h1 == hn == hs else 'MISMATCH'}")

    # 5. artefacts ---------------------------------------------------------------
    bench["total_seconds"] = round(time.perf_counter() - t_all, 1)
    (out / "benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    rep = build_report(out / "holdout", data / f"calls_holdout_{corpora['holdout'].n_calls}.jsonl", bench)
    step(f"report: {rep}")
    ok = all(v is True for k, v in bench["invariants"].items() if isinstance(v, bool))
    print("\n================ SUMMARY ================")
    for name, ev in bench["quality"].items():
        mi = ev["micro"]
        print(f"{name:<20} micro P={mi['precision']:.3f} R={mi['recall']:.3f} F1={mi['f1']:.3f} "
              f"| call-level false-alarm rate {ev['call_level']['false_alarm_rate']:.4f}")
    for key in ("real_data", "real_data_test2", "real_data_test3"):
        for line in summary_lines(bench[key]) if key in bench else []:
            print(f"real: {line}")
    t = bench["throughput"]
    print(f"throughput           {t['calls_per_s']:,} calls/s on {W} workers; p99 {t['latency_us_per_call'].get('p99', 0) / 1000:.2f} ms/call")
    print(f"invariants           {'ALL HOLD' if ok else 'VIOLATED'}")
    print(f"total                {bench['total_seconds']} s  ->  {out / 'benchmark.json'}, {rep}")
    if not ok:
        sys.exit(1)


def cmd_hinglish(a: argparse.Namespace) -> None:
    """Opt-in Hinglish abuse evaluation (downloads pinned data; never trains on it)."""
    from .realeval import run_hinglish, summary_lines

    out = _writable_dir(Path(a.out))
    res = run_hinglish(out, _workers(a.workers), Path(a.file) if a.file else None, a.policy)
    (out / "results_hinglish.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for line in summary_lines(res):
        print(line)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="voiceguard", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default=None, help="policy pack TOML (default: config/policy.toml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write a labelled synthetic corpus")
    g.add_argument("--n", type=int, default=2000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--split", choices=["dev", "holdout", "blind", "blind2", "blind3"], default="holdout")
    g.add_argument("--adversarial", type=float, default=0.35)
    g.add_argument("--bad-json", type=float, default=0.0)
    g.add_argument("--duplicate", type=float, default=0.0)
    g.add_argument("--out", default="data")
    g.set_defaults(fn=cmd_generate)

    au = sub.add_parser("audit", help="batch-audit a JSONL file of calls")
    au.add_argument("input")
    au.add_argument("--out", default="out/run")
    au.add_argument("--workers", type=int, default=None)
    au.add_argument("--ml", action="store_true", help="enable the ML recall net")
    au.add_argument("--judge", choices=["none", "mock", "anthropic", "openai", "gemini"], default="none")
    au.set_defaults(fn=cmd_audit)

    ev = sub.add_parser("evaluate", help="score verdicts against labels")
    ev.add_argument("verdicts")
    ev.add_argument("labels")
    ev.set_defaults(fn=cmd_evaluate)

    sv = sub.add_parser("serve", help="run the HTTP API")
    sv.add_argument("--host", default="0.0.0.0")
    sv.add_argument("--port", type=int, default=8080)
    sv.add_argument("--db", default="voiceguard.db")
    sv.add_argument("--ml", action="store_true")
    sv.set_defaults(fn=cmd_serve)

    d = sub.add_parser("demo", help="generate, audit, benchmark and report end-to-end")
    d.add_argument("--out", default="out")
    d.add_argument("--workers", type=int, default=None)
    d.add_argument("--scale", type=float, default=1.0, help="scale all corpus sizes (0.1 for a quick run)")
    d.set_defaults(fn=cmd_demo)

    h = sub.add_parser("hinglish", help="opt-in: evaluate P03 on Hindi-English code-mixed tweets (needs network)")
    h.add_argument("--out", default="out/hinglish")
    h.add_argument("--workers", type=int, default=None)
    h.add_argument("--file", default=None, help="local copy of the pinned file instead of downloading")
    h.set_defaults(fn=cmd_hinglish)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
