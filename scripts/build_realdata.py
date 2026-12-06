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
    "civil_val.parquet": (f"{HF}/google/civil_comments/resolve/f2970eb3a55777454c94069077cc8d9b5866312d/data/validation-00000-of-00001.parquet",
                          "2e0eb65474e7e1290df8689fc93eea783160c898c09ae15382c0a9662367bd03", "CC0-1.0"),
    "tm2_flights.json": (f"{GH}/google-research-datasets/Taskmaster/master/TM-2-2020/data/flights.json",
                         "86b37b5ae25f530fd18ced78800d30c3b54f7b34bb208ecb51842718f04e760b", "CC-BY-4.0"),
    "tm2_hotels.json": (f"{GH}/google-research-datasets/Taskmaster/master/TM-2-2020/data/hotels.json",
                        "975b0242f1e37ea1ab94ccedd7e0d6ee5831599d5df1f16143e71110d6c6006a", "CC-BY-4.0"),
    "tm2_movies.json": (f"{GH}/google-research-datasets/Taskmaster/master/TM-2-2020/data/movies.json",
                        "6f67c9a1f04abc111186e5bcfbe3050be01d0737fd6422901402715bc1f3dd0d", "CC-BY-4.0"),
    "tm2_restaurant-search.json": (f"{GH}/google-research-datasets/Taskmaster/master/TM-2-2020/data/restaurant-search.json",
                                   "fb9735f89e7ebc7c877f976da4c30391af6a6277991b597c0755564657ff8f47", "CC-BY-4.0"),
    "tm2_sports.json": (f"{GH}/google-research-datasets/Taskmaster/master/TM-2-2020/data/sports.json",
                        "8191531bfa5a8426b1508c396ab9886a19c7c620b443c436ec10d8d4708d0eac", "CC-BY-4.0"),
    "hiacc_manifest.csv": (f"{HF}/Trelis/hiacc-adult-test-eval/resolve/45782b4752f1e353173cd0b940332a984fc0a249/manifest.csv",
                           "35980c47995eb6fc1be10dac318c480af0168b87159a9ed12122bd705409f6b1", "CC-BY-4.0"),
    "cmu_hinglish_test.parquet": (f"{HF}/festvox/cmu_hinglish_dog/resolve/19796c6fb32020154cb2745d48704fa73e29b17d/data/test-00000-of-00001.parquet",
                                  "75aac173d55983b24852fc30f097a60e11e9055cfef485b719e80f77d1c7767e", "CC-BY-SA-3.0"),
    "cmu_hinglish_train.parquet": (f"{HF}/festvox/cmu_hinglish_dog/resolve/19796c6fb32020154cb2745d48704fa73e29b17d/data/train-00000-of-00001.parquet",
                                   "ce36a4aa054be82e6fc6857afa796fd1145b6544566e9151655b799ef17bf22a", "CC-BY-SA-3.0"),
    "cmu_hinglish_validation.parquet": (f"{HF}/festvox/cmu_hinglish_dog/resolve/19796c6fb32020154cb2745d48704fa73e29b17d/data/validation-00000-of-00001.parquet",
                                        "b13707b2fde4203d77a10f7c0e6bfe6ea27ec8014dd7d7cd868ca67f1051cc35", "CC-BY-SA-3.0"),
    "hiacc_child_manifest.csv": (f"{HF}/Trelis/hiacc-child-test-eval/resolve/19f4fda91183b889f642e1e16c88c7bbeda64dad/manifest.csv",
                                 "f031b31383786e79c56bf7258601ae5acd4fa9cf4a11d28ffd4a999d0a7f0343", "CC-BY-4.0"),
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

    # Added after test/ was scored (v1) and the ML net was found to misfire under
    # domain shift (music/food). Other Taskmaster-2 domains give training negatives
    # (flights), a domain-shift validation set (hotels), and a fresh never-scored
    # test domain (movies, restaurant search, sports) in test2/.
    def tm2(names: list[str], n: int, seed: int) -> list[dict]:
        out = []
        for name in names:
            for c in json.loads((raw / f"tm2_{name}.json").read_text(encoding="utf-8")):
                out.append({"id": f"tm2-{c['conversation_id']}", "flow": c["instruction_id"],
                            "turns": _dialogue([(sp[u["speaker"]], u["text"]) for u in c["utterances"]])})
        out.sort(key=lambda r: r["id"])
        random.Random(seed).shuffle(out)
        return sorted(out[:n], key=lambda r: r["id"])

    _write("train/dialogues_tm2_flights.jsonl.gz", tm2(["flights"], 1500, 1))
    _write("val/dialogues_tm2_hotels.jsonl.gz", tm2(["hotels"], 1000, 2))
    _write("test2/dialogues_tm2_fresh.jsonl.gz", tm2(["movies", "restaurant-search", "sports"], 1500, 3))
    cv = pd.read_parquet(raw / "civil_val.parquet")
    pos = cv[cv.toxicity >= 0.5].sample(n=1500, random_state=8)
    neg = cv[cv.toxicity < 0.5].sample(n=3500, random_state=8)
    _write("val/abuse_civil_comments.jsonl.gz",
           [{"id": f"civil-val-{i}", "text": r.text, "label": int(r.toxicity >= 0.5), "toxicity": round(float(r.toxicity), 4)}
            for i, r in pd.concat([pos, neg]).sort_index().iterrows()])

    # Hinglish (Hindi-English code-mixed), added last and scored first with the final
    # system: real spoken transcripts (HiACC adult test split, Latin + Devanagari) and
    # human Hinglish conversations (CMU Hinglish DoG test split). Both are clean.
    hi = pd.read_csv(raw / "hiacc_manifest.csv")
    _write("test2/dialogues_hiacc_adult.jsonl.gz",
           [{"id": f"hiacc-{r.id}", "flow": "hiacc", "turns": _dialogue([("agent", str(r.transcription))])}
            for r in hi.sort_values("id").itertuples()])
    def cmu(name: str) -> list[dict]:
        cm = pd.read_parquet(raw / name)
        sp = {"user2": "agent", "user1": "customer"}
        return [{"id": f"cmu-hinglish-{date}", "flow": "cmu_dog",
                 "turns": _dialogue([(sp.get(u, "customer"), t["hi_en"]) for u, t in zip(g.uid, g.translation)])}
                for date, g in cm.sort_values("utcTimestamp").groupby("date", sort=True)]

    _write("test2/dialogues_cmu_hinglish.jsonl.gz", cmu("cmu_hinglish_test.parquet"))

    # Hinglish negatives, added after test2 showed the ML net sending 85% of CMU
    # Hinglish chats to REVIEW: CMU train -> train, CMU validation -> val. The fresh
    # blind check is HiACC children's speech (test3), never used before.
    _write("train/dialogues_cmu_hinglish.jsonl.gz", cmu("cmu_hinglish_train.parquet"))
    _write("val/dialogues_cmu_hinglish.jsonl.gz", cmu("cmu_hinglish_validation.parquet"))
    ch = pd.read_csv(raw / "hiacc_child_manifest.csv")
    _write("test3/dialogues_hiacc_child.jsonl.gz",
           [{"id": f"hiacc-{r.id}", "flow": "hiacc_child", "turns": _dialogue([("agent", str(r.transcription))])}
            for r in ch.sort_values("id").itertuples()])

    manifest = {"sources": {k: {"url": u, "sha256": s, "license": lic} for k, (u, s, lic) in SOURCES.items()},
                "files": {p.relative_to(ROOT).as_posix(): _sha(p) for p in sorted(ROOT.rglob("*.jsonl.gz"))}}
    (ROOT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
