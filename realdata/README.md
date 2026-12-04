# Real-data splits

Human-written public datasets, processed by `scripts/build_realdata.py` from the
original downloads (pinned URLs/revisions and sha256 in `MANIFEST.json`).
About 90 MB of raw downloads become 5.3 MB of gzipped JSONL here.

| Dataset | What it is | Used for | Licence |
|---|---|---|---|
| HateXplain (Mathew et al., AAAI 2021) | 20k Twitter/Gab posts, 3 annotators each, token rationales | P03 abuse: train / val / **test** (official division) | CC-BY-4.0 |
| Civil Comments (Borkan et al., 2019) | crowd-rated online comments; 5,000 stratified from the official test split (1,500 toxicity ≥ 0.5) | P03 abuse: **test only** (cross-dataset) | CC0-1.0 |
| ABCD (Chen et al., NAACL 2021) | 10k real human agent ↔ customer service chats | false alarms: train / val / **test** | MIT |
| Taskmaster-2 (Byrne et al., 2020) | human assistant ↔ user dialogues (food ordering, music); 1,500 sampled | false alarms: **test only** (different domain) | CC-BY-4.0 |
| Banking77 (Casanueva et al., 2020) | 13k real banking customer queries | benign customer turns for the injection detector: train / **test** | CC-BY-4.0 |
| deepset/prompt-injections | 662 labelled prompts (injection vs benign) | injection detector: train / **test** | Apache-2.0 |
| Lakera Gandalf ignore-instructions | 777 real attack prompts from the Gandalf game | injection detector: **test only** | MIT |

## Protocol

1. `test/` was built, committed, and scored **once with the frozen system** before any tuning
   (`results_baseline_ad919d2.json`, see git history).
2. Tuning (rules and the ML recall net) uses `train/` and `val/` only.
3. `test/` is then scored again with the tuned system. Both numbers are reported.
4. ABCD/Taskmaster dialogues are *not* guaranteed compliant with our policy pack. Every FLAG/FAIL
   on them is listed with evidence and adjudicated by hand in `adjudication_test.json`
   (e.g. ABCD agents really do ask customers for their PIN, which P02 forbids).

## Caveats

- No public corpus of labelled Indian voice-agent compliance calls exists; these sets test
  individual claims (real abuse, real attacks, real conversations), not the full policy pack.
- HateXplain/Civil Comments are social-media text about third parties and groups, while P03
  targets an agent abusing the customer. Recall on them is a stress test, not the target metric.
- All texts are English; no Hinglish source with a redistributable licence was found.
