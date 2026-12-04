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

## Protocol (what was seen when)

| Step | Commit | Result file |
|---|---|---|
| 1. Test splits built and scored **once with the code-freeze system**, before any tuning | `05b157b` | `results_baseline_ad919d2.json` |
| 2. Tuned on `train/` + `val/` only (ML on real data, P02/P03/P04/P12 rules); `test/` scored **once** (v1) | `1e3722c` | `results_test_v1.json` |
| 3. v1 showed the ML net misfiring under domain shift (50% REVIEW on music/food calls). Added domain-shift `val/` sets (Taskmaster-2 hotels, Civil Comments val), Taskmaster-2 flights `train/` negatives and a **fresh** `test2/` domain (movies, restaurants, sports), then fixed and re-tuned on val | this commit | `results_test_v2.json` |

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
- All texts are English; no Hinglish source with a redistributable licence was found.
