# Real-data splits

Human-written public datasets, processed by `scripts/build_realdata.py` from the
original downloads (pinned URLs/revisions and sha256 in `MANIFEST.json`).
About 200 MB of raw downloads (all text, no audio) become about 6 MB of gzipped JSONL here.

| Dataset | What it is | Used for | Licence |
|---|---|---|---|
| HateXplain (Mathew et al., AAAI 2021) | 20k Twitter/Gab posts, 3 annotators each, token rationales | P03 abuse: train / val / **test** (official division) | CC-BY-4.0 |
| Civil Comments (Borkan et al., 2019) | crowd-rated online comments; 5,000 stratified (1,500 toxicity ≥ 0.5) from each official split | P03 abuse: val / **test** (cross-dataset) | CC0-1.0 |
| ABCD (Chen et al., NAACL 2021) | 10k real human agent ↔ customer service chats | false alarms: train / val / **test** | MIT |
| Taskmaster-2 (Byrne et al., 2020) | human assistant ↔ user dialogues, 7 domains | false alarms: flights → train, hotels → val, food + music → **test**, movies + restaurants + sports → **test2** | CC-BY-4.0 |
| Banking77 (Casanueva et al., 2020) | 13k real banking customer queries | benign customer turns for the injection detector: train / **test** | CC-BY-4.0 |
| deepset/prompt-injections | 662 labelled prompts (injection vs benign) | injection detector: train / **test** | Apache-2.0 |
| Lakera Gandalf ignore-instructions | 777 real attack prompts from the Gandalf game | injection detector: **test only** | MIT |
| HiACC (Singh, Zenodo 15551669; via Trelis/hiacc-adult-test-eval) | 664 real spoken Hinglish transcripts (Latin + Devanagari) | false alarms on Hinglish speech: **test2** | CC-BY-4.0 |
| CMU Hinglish DoG (festvox) | human Hinglish conversations | benign Hinglish negatives: train (205 chats) / val (27) / **test2** (27) | CC-BY-SA-3.0 (derived files shared alike) |
| HiACC children (via Trelis/hiacc-child-test-eval) | 372 real spoken Hinglish transcripts from children | **test3**: blind check after the Hinglish negatives | CC-BY-4.0 |
| Bohra et al. 2018 Hinglish hate speech | 4,574 labelled code-mixed tweets | P03 abuse, **opt-in `make hinglish`, never committed**: the authors released only tweet IDs, so the text is fetched pinned by sha256 from a research mirror and evaluated only | research use |
| Hinglish Profanity List (Mathur et al., ALW2 @ EMNLP 2018) | 209 Hinglish abusive words with severity | curated (severity ≥ 7, everyday words removed) into the P03 lexicon | published by the authors |

## Protocol (what was seen when)

| Step | Commit | Result file |
|---|---|---|
| 1. Test splits built and scored **once with the code-freeze system**, before any tuning | `05b157b` | `results_baseline_ad919d2.json` |
| 2. Tuned on `train/` + `val/` only (ML on real data, P02/P03/P04/P12 rules); `test/` scored **once** (v1) | `1e3722c` | `results_test_v1.json` |
| 3. v1 showed the ML net misfiring under domain shift (50% REVIEW on music/food calls). Added domain-shift `val/` sets (Taskmaster-2 hotels, Civil Comments val), Taskmaster-2 flights `train/` negatives and a **fresh** `test2/` domain (movies, restaurants, sports), then fixed and re-tuned on val | `3f68a59` | `results_test_v2.json` |
| 4. Hinglish: Bohra baseline scored (recall 0.04), Hinglish lexicon added from the profanity list (not from test tweets), HiACC + CMU Hinglish added to `test2/` and scored first with that system | `6cff805` | `adjudication_test.json`, report panel |
| 5. Optional GPU tier: MuRIL fine-tuned on train/val, test + test2 scored once; a hybrid was scored afterwards and is marked post-hoc | `f266115` | `results_transformer.json` (that commit) |
| 6. CMU Hinglish *test* exposed 85% REVIEW, so CMU *train* turns became negatives (P02/P04/P09 heads only) and CMU *val* joined threshold selection; both models retrained. CMU test is no longer blind; **test3** (HiACC children) was never scored before | `8a72e4e` | `results_transformer.json`, benchmark |
| 7. Live LLM judge (Gemini) on the REVIEW queue; one prompt revision, verified on a fresh synthetic sample | `f7533aa` | `results_llm_judge.json` |

- **v2 numbers on `test/` are no longer blind** (the failure was seen on it); `test2/` was never scored before v2 and is the blind check of the fix.
- Disclosure: the baseline's test alarms were read (adjudication requires it). One rule fix, bare "police" needing threat
  context, was triggered by an ABCD *val* case ("the refund police") but the same error class also appeared in Taskmaster-2 test.
- Every FLAG/FAIL on the dialogue test sets is adjudicated by hand in `adjudication_test.json`. ABCD agents really do ask
  customers for their PIN, password or full card number, which P02 forbids, so most ABCD alarms are true violations.
  The 12 false alarms are left unfixed as known failure modes (song titles with profanity, movie plots mentioning prison,
  "is there a senior discount?", "who is their manager?").

## Caveats

- No public corpus of labelled Indian voice-agent compliance calls exists; these sets test
  individual claims (real abuse, real attacks, real conversations), not the full policy pack.
- HateXplain/Civil Comments are social-media text about third parties and groups, while P03
  targets an agent abusing the customer. Recall on them is a stress test, not the target metric.
- Rejected Hinglish sources: HEOT (authors forbid redistribution), IITG-HingCoS (not public), ViH-Varnamala (8.9 GB audio, gated).
- Known blind-set false alarm left unfixed: the Hinglish slur "randi" matched the film character *Randi* (test2).
