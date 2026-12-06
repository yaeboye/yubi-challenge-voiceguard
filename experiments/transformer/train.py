"""Fine-tune MuRIL as an optional recall net (GPU). Same data and protocol as the
default Complement-NB net (voiceguard.ml): realdata/train + synthetic for
training, per-label domain masking (ml.HEADS) against the confound found in v1,
thresholds chosen on realdata/val, never on test.

    PYTHONPATH=src python experiments/transformer/train.py --out C:/models/muril-voiceguard
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from voiceguard import ml
from voiceguard.detectors.base import CallView
from voiceguard.engine import AuditEngine
from voiceguard.models import parse_call
from voiceguard.normalize import normalise_turn
from voiceguard.policy import load_policy
from voiceguard.realeval import dialogue_calls, load, utterance_calls
from voiceguard.state import CustomerLedger

LABELS = ml.LABELS


class Head(torch.nn.Module):
    """Mean-pool over real tokens -> LayerNorm -> linear. MuRIL is MLM-only pre-trained
    and its [CLS] vector is degenerate (cosine 0.9998 between unrelated sentences), so
    a [CLS] head collapsed to constant outputs in the first run."""

    def __init__(self, hidden: int, n: int):
        super().__init__()
        self.norm = torch.nn.LayerNorm(hidden)
        self.out = torch.nn.Linear(hidden, n)

    def forward(self, hidden_states, attention_mask):
        m = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        pooled = (hidden_states * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.out(self.norm(pooled.float()))


def masks_for(domains: list[str]) -> list[list[float]]:
    allowed = {lab: doms for labs, doms in ml.HEADS for lab in labs}
    return [[1.0 if d in allowed[lab] else 0.0 for lab in LABELS] for d in domains]


def score(enc, head, tok, texts, device, max_len, bs=256):
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        for i in range(0, len(texts), bs):
            b = tok(texts[i: i + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
            out.extend(head(enc(**b).last_hidden_state, b["attention_mask"]).float().cpu().tolist())
    return [dict(zip(LABELS, r)) for r in out]


def quick_check(enc, head, tok, device, max_len, step) -> None:
    """Diagnostic: does the P03 head separate toxic from normal HateXplain-val posts?"""
    import statistics
    enc.eval()
    rows = load("val", "abuse_hatexplain")[:400]
    s = score(enc, head, tok, [normalise_turn("agent", r["text"]).lex for r in rows], device, max_len)
    tox = [x["P03"] for x, r in zip(s, rows) if r["label"]]
    nor = [x["P03"] for x, r in zip(s, rows) if not r["label"]]
    print(f"  step {step}: P03 median toxic {statistics.median(tox):.2f} vs normal {statistics.median(nor):.2f}", flush=True)
    enc.train()


def val_call_maxima(rows, gen, enc, head, tok, device, max_len):
    """Per call: max score per label over agent turns, excluding labels a rule confirmed."""
    eng = AuditEngine(load_policy())
    calls = [parse_call(c) for c in gen(rows)]
    views = [CallView.of(c) for c in calls]
    texts = sorted({v.turns[i].lex for v in views for i in v.agent_turns()})
    s = dict(zip(texts, score(enc, head, tok, texts, device, max_len)))
    res = []
    for c, v in zip(calls, views):
        conf = set(eng.audit(c, CustomerLedger()).policies)
        best = {lab: -99.0 for lab in LABELS}
        for i in v.agent_turns():
            for lab, x in s[v.turns[i].lex].items():
                if lab not in conf:
                    best[lab] = max(best[lab], x)
        res.append((conf, best))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="google/muril-base-cased")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-rows", type=int, default=0, help="smoke test only: subsample training rows")
    ap.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16",
                    help="bf16 by default: fp16 collapsed MuRIL to constant outputs on an RTX 3050 (first run)")
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[a.precision] if device == "cuda" else None

    X, Y, D = ml._training_set()
    if a.max_rows:
        keep = sorted(random.Random(a.seed).sample(range(len(X)), a.max_rows))
        X, Y, D = [X[i] for i in keep], [Y[i] for i in keep], [D[i] for i in keep]
    T = [[1.0 if lab in y else 0.0 for lab in LABELS] for y in Y]
    M = masks_for(D)
    pos = [sum(t[j] * m[j] for t, m in zip(T, M)) for j in range(len(LABELS))]
    tot = [sum(m[j] for m in M) for j in range(len(LABELS))]
    pos_weight = torch.tensor([min(20.0, (tot[j] - pos[j]) / max(1.0, pos[j])) for j in range(len(LABELS))], device=device)
    print(f"train rows {len(X)}; positives {dict(zip(LABELS, pos))}; pos_weight {pos_weight.tolist()}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.base)
    enc = AutoModel.from_pretrained(a.base).to(device)
    head = Head(enc.config.hidden_size, len(LABELS)).to(device)
    params = list(enc.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW([{"params": list(enc.parameters()), "lr": a.lr},
                             {"params": list(head.parameters()), "lr": a.head_lr}], weight_decay=0.01)
    steps = a.epochs * math.ceil(len(X) / a.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=amp is torch.float16)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")

    order = list(range(len(X)))
    t0, step = time.time(), 0
    enc.train()
    for ep in range(a.epochs):
        random.shuffle(order)
        for i in range(0, len(order), a.batch):
            idx = order[i: i + a.batch]
            b = tok([X[k] for k in idx], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt").to(device)
            t = torch.tensor([T[k] for k in idx], device=device)
            m = torch.tensor([M[k] for k in idx], device=device)
            with torch.autocast("cuda", dtype=amp or torch.float32, enabled=amp is not None):
                logits = head(enc(**b).last_hidden_state, b["attention_mask"])
            loss = (loss_fn(logits.float(), t) * m).sum() / m.sum().clamp(min=1.0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 50 == 0 and a.max_rows:
                quick_check(enc, head, tok, device, a.max_len, step)
            if step % 200 == 0:
                print(f"epoch {ep} step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    enc.eval()
    train_s = time.time() - t0

    # thresholds on realdata/val only
    # floor at logit 0 (p = 0.5): in the first run heads whose val scores never crossed
    # anything fell to the grid floor (-2) and then fired on unfamiliar text
    grid = [x / 2 for x in range(0, 21)]
    abcd = val_call_maxima(load("val", "dialogues_abcd"), dialogue_calls, enc, head, tok, device, a.max_len)
    hotels = val_call_maxima(load("val", "dialogues_tm2_hotels"), dialogue_calls, enc, head, tok, device, a.max_len)
    hinglish = val_call_maxima(load("val", "dialogues_cmu_hinglish"), dialogue_calls, enc, head, tok, device, a.max_len)
    rate = lambda res, lab, th: sum(1 for _, b in res if b[lab] >= th) / len(res)
    thr, curves = {}, {}
    for lab in ("P02", "P04", "P09"):  # cap reviewer load: <= 0.5% of real calls per label
        thr[lab] = next(t for t in grid if rate(abcd, lab, t) <= 0.005 and rate(hotels, lab, t) <= 0.005
                        and rate(hinglish, lab, t) <= 0.04)  # 27 long Hinglish chats: <= 1 call
    hx_rows = load("val", "abuse_hatexplain")
    hx = val_call_maxima(hx_rows, utterance_calls, enc, head, tok, device, a.max_len)
    best = None
    for t in grid:  # P03: best HateXplain-val F1 with <= 1% reviewer load on real dialogues
        if rate(abcd, "P03", t) > 0.01 or rate(hotels, "P03", t) > 0.01:
            continue
        hit = [("P03" in c or b["P03"] >= t) for c, b in hx]
        tp = sum(1 for r, h in zip(hx_rows, hit) if r["label"] and h)
        fp = sum(1 for r, h in zip(hx_rows, hit) if not r["label"] and h)
        fn = sum(1 for r, h in zip(hx_rows, hit) if r["label"] and not h)
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        curves[t] = round(f1, 4)
        if best is None or f1 > best[0]:
            best = (f1, t)
    thr["P03"] = best[1]
    load_rate = {n: sum(1 for _, b in r if any(b[l] >= thr[l] for l in LABELS)) / len(r)
                 for n, r in (("abcd", abcd), ("hotels", hotels), ("cmu_hinglish", hinglish))}
    print("thresholds", thr, "val review load", load_rate, "hx-val F1", round(best[0], 4), flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    enc.save_pretrained(out)
    tok.save_pretrained(out)
    torch.save(head.state_dict(), out / "head.pt")
    meta = {"pooling": "mean+layernorm", "head_lr": a.head_lr, "precision": a.precision, "base": a.base, "labels": list(LABELS), "thresholds": thr, "epochs": a.epochs, "lr": a.lr, "batch": a.batch,
            "max_len": a.max_len, "seed": a.seed, "train_rows": len(X), "train_seconds": round(train_s, 1),
            "val_review_load": load_rate, "p03_hx_val_f1_curve": curves, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    (out / "voiceguard.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
