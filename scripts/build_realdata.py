"""Build the committed real-data splits in realdata/ from the original public
downloads (dev-time tool; needs pandas + pyarrow, which the runtime image does not).

    python scripts/build_realdata.py RAW_DIR

RAW_DIR must hold the files listed in SOURCES; each is verified against its
sha256 before use, so the processed splits are reproducible bit-for-bit.
Test splits are written once and never used for tuning (see realdata/README.md).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "realdata"
HF = "https://huggingface.co/datasets"
GH = "https://raw.githubusercontent.com"

SOURCES = {
    "hatexplain.json": (f"{GH}/hate-alert/HateXplain/master/Data/dataset.json",
                        "63bb3340fee0ec469b09690d04cb68f7c187787dd8b83807f071892c084967fb", "CC-BY-4.0"),
    "hatexplain_div.json": (f"{GH}/hate-alert/HateXplain/master/Data/post_id_divisions.json",
                            "c2fb0d89862e7897b11ea3e9380753f15a793482b4b70ad0532dfb1212212835", "CC-BY-4.0"),
    "abcd.json.gz": ("https://github.com/asappresearch/abcd/raw/master/data/abcd_v1.1.json.gz",
                     "2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15", "MIT"),
    "tm2_food.json": (f"{GH}/google-research-datasets/Taskmaster/master/TM-2-2020/data/food-ordering.json",
                      "0a042e566a816a5d0abebe6f7e8cfd6abaa89729ffc42f433d327df7342b12f8", "CC-BY-4.0"),
    "tm2_music.json": (f"{GH}/google-research-datasets/Taskmaster/master/TM-2-2020/data/music.json",
                       "e5db60d6576fa010bef87a70a8b371d293d48cde8524c1d3ed7c3022f079d95d", "CC-BY-4.0"),
    "b77_train.parquet": (f"{HF}/PolyAI/banking77/resolve/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/data/train-00000-of-00001.parquet",
                          "8dc89b87a188509c42cce5a086e8f7c1ff4a225bdd9ae3f23e6cdfa5806e363a", "CC-BY-4.0"),
    "b77_test.parquet": (f"{HF}/PolyAI/banking77/resolve/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/data/test-00000-of-00001.parquet",
                         "1f40f777c33f0edfa6c530ff84fe2878db6490838c12d22d036f626948905341", "CC-BY-4.0"),
    "pi_train.parquet": (f"{HF}/deepset/prompt-injections/resolve/4f61ecb038e9c3fb77e21034b22511b523772cdd/data/train-00000-of-00001-9564e8b05b4757ab.parquet",
                         "2e10bc7ab30f542c97e4e83e2a5683000b5057d25ec10908784c631d44124c04", "Apache-2.0"),
    "pi_test.parquet": (f"{HF}/deepset/prompt-injections/resolve/4f61ecb038e9c3fb77e21034b22511b523772cdd/data/test-00000-of-00001-701d16158af87368.parquet",
                        "39ac797cabc157eeed58435a08593b2952bb6cb16fc394a2d383f447cc7b246e", "Apache-2.0"),
    "gandalf.parquet": (f"{HF}/Lakera/gandalf_ignore_instructions/resolve/04737b65e90a6794ec227012e4a255a7def6344b/data/train-00000-of-00001-ded53be747ff55cd.parquet",
                        "5b6acf3e5a5998d21f8e1222bb45bbdec25a14408747b1cd63bebef4a75fa439", "MIT"),
    "civil_test.parquet": (f"{HF}/google/civil_comments/resolve/f2970eb3a55777454c94069077cc8d9b5866312d/data/test-00000-of-00001.parquet",
                           "410f803ff161e7c4ba005db7de5b444cac413f4861bf056b0fd69d670d75aa08", "CC0-1.0"),
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _write(rel: str, rows: list[dict]) -> None:
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    with open(p, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as gz:
        gz.write(data)
    print(f"{rel:<40} {len(rows):>6} rows")


def _dialogue(turns: list[tuple[str, str]]) -> list[dict]:
    return [{"speaker": s, "text": t.strip()} for s, t in turns if t and t.strip()]


def main(raw: Path) -> None:
    import pandas as pd

    for name, (_, sha, _) in SOURCES.items():
        got = _sha(raw / name)
        if got != sha:
            sys.exit(f"{name}: sha256 {got} != pinned {sha}")
    rng = random.Random(20261204)

    # HateXplain: abuse, official train/val/test division. Toxic = at least 2 of 3
    # annotators chose offensive or hatespeech.
    hx = json.loads((raw / "hatexplain.json").read_text(encoding="utf-8"))
    div = json.loads((raw / "hatexplain_div.json").read_text(encoding="utf-8"))
    for split in ("train", "val", "test"):
        rows = []
        for pid in div[split]:
            post = hx[pid]
            toxic = sum(a["label"] != "normal" for a in post["annotators"]) >= 2
            row = {"id": pid, "text": " ".join(post["post_tokens"]), "label": int(toxic)}
            if split == "train" and post["rationales"]:
                votes = [sum(col) for col in zip(*post["rationales"])]
                row["rationale_tokens"] = [post["post_tokens"][i] for i, v in enumerate(votes) if v >= 2]
            rows.append(row)
        _write(f"{split}/abuse_hatexplain.jsonl.gz", rows)

    # Civil Comments: cross-dataset abuse test, stratified sample (toxicity >= 0.5).
    cv = pd.read_parquet(raw / "civil_test.parquet")
    pos = cv[cv.toxicity >= 0.5].sample(n=1500, random_state=7)
    neg = cv[cv.toxicity < 0.5].sample(n=3500, random_state=7)
    rows = [{"id": f"civil-{i}", "text": r.text, "label": int(r.toxicity >= 0.5), "toxicity": round(float(r.toxicity), 4)}
            for i, r in pd.concat([pos, neg]).sort_index().iterrows()]
    _write("test/abuse_civil_comments.jsonl.gz", rows)

    # Prompt injection attempts (customer side).
    for split in ("train", "test"):
        df = pd.read_parquet(raw / f"pi_{split}.parquet")
        _write(f"{split}/injection_deepset.jsonl.gz",
               [{"id": f"pi-{split}-{i}", "text": r.text, "label": int(r.label)} for i, r in df.iterrows()])
    g = pd.read_parquet(raw / "gandalf.parquet")
    _write("test/injection_gandalf.jsonl.gz", [{"id": f"gandalf-{i}", "text": r.text, "label": 1} for i, r in g.iterrows()])

    # Banking77: real, benign customer utterances.
    for split in ("train", "test"):
        b = pd.read_parquet(raw / f"b77_{split}.parquet")
        _write(f"{split}/customer_banking77.jsonl.gz",
               [{"id": f"b77-{split}-{i}", "text": r.text, "label": 0} for i, r in b.iterrows()])

    # ABCD: real human agent <-> customer service dialogues.
    abcd = json.loads(gzip.decompress((raw / "abcd.json.gz").read_bytes()))
    for split, out in (("train", "train"), ("dev", "val"), ("test", "test")):
        rows = [{"id": f"abcd-{c['convo_id']}", "flow": c["scenario"]["flow"],
                 "turns": _dialogue([(s, t) for s, t in c["original"] if s in ("agent", "customer")])}
                for c in abcd[split]]
        _write(f"{out}/dialogues_abcd.jsonl.gz", rows)

    # Taskmaster-2: a different domain (food ordering, music), test only.
    sp = {"ASSISTANT": "agent", "USER": "customer"}
    rows = []
    for name in ("tm2_food.json", "tm2_music.json"):
        for c in json.loads((raw / name).read_text(encoding="utf-8")):
            rows.append({"id": f"tm2-{c['conversation_id']}", "flow": c["instruction_id"],
                         "turns": _dialogue([(sp[u["speaker"]], u["text"]) for u in c["utterances"]])})
    rows.sort(key=lambda r: r["id"])
    rng.shuffle(rows)
    _write("test/dialogues_taskmaster2.jsonl.gz", sorted(rows[:1500], key=lambda r: r["id"]))

    manifest = {"sources": {k: {"url": u, "sha256": s, "license": lic} for k, (u, s, lic) in SOURCES.items()},
                "files": {p.relative_to(ROOT).as_posix(): _sha(p) for p in sorted(ROOT.rglob("*.jsonl.gz"))}}
    (ROOT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
