# Optional tier: fine-tuned multilingual transformer (MuRIL)

**Question:** does a 237M-parameter pretrained transformer beat the default
dependency-free recall net (TF-IDF + Complement NB, trains in ~12 s on CPU)?

**Not part of `make run`.** PyTorch + weights are ~3.5 GB, graders may have no GPU,
and the brief requires a 3-minute one-command run. `src/voiceguard/ml_transformer.py`
is a drop-in scorer with the same interface, so rules, the verdict lattice and every
invariant are unchanged; only the source of ML suspicions differs.

## Reproduce (RTX 3050 6 GB: ~19 min training, ~1 min per evaluation)

```bash
python -m venv vg-gpu && vg-gpu/Scripts/pip install -r experiments/transformer/requirements-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu124
# google/muril-base-cased @ afd9f36c7923d54e97903922ff1b260d091d202f
PYTHONPATH=src vg-gpu/Scripts/python experiments/transformer/train.py --base <muril dir> --out <model dir>
PYTHONPATH=src vg-gpu/Scripts/python experiments/transformer/evaluate.py --model <model dir> [--hinglish <pinned Bohra file>] [--post-hoc-hybrid]
```

Same protocol as the default net: `realdata/train` + synthetic for training, per-label
domain masking (`ml.HEADS`), thresholds on `realdata/val`, `test/` and `test2/` scored once.

## What went wrong first (kept for the record)

The first run "converged" but output a constant score for every sentence. Not the weights
(0 missing keys), not the tokenizer, not fp16 (bf16 was also flat). Root cause: MuRIL is
pre-trained with masked-language modelling only, so its `[CLS]` vector is degenerate
(cosine 0.9998 between "you are an idiot" and "thank you so much"). Fix: mean pooling over
tokens + LayerNorm + a 30x higher learning rate for the new head.

## Results (`realdata/results_transformer.json`, both models retrained with Hinglish negatives)

| Locked test set | Complement NB (default) | MuRIL (GPU) |
|---|---|---|
| HateXplain abuse F1 (recall) | 0.731 (0.67) | **0.790 (0.77)** |
| Civil Comments abuse F1 (recall) | 0.158 (0.09) | **0.287 (0.18)** |
| Hinglish hate tweets F1 (recall), opt-in | 0.124 (0.07) | **0.218 (0.14)** |
| ABCD calls sent to REVIEW | 1.3% | **0.2%** |
| HiACC adult spoken Hinglish to REVIEW | 0.6% | **0.15%** |
| **HiACC children's Hinglish (blind test3) to REVIEW** | 2.7% | **1.3%** |
| Taskmaster-2 food/music / fresh domains to REVIEW | **2.6% / 2.3%** | 6.6% / 7.2% |
| CMU Hinglish conversations to REVIEW (not blind) | **18.5%** | 26% |
| Synthetic blind-3: silent misses / clean REVIEW | 144 / **4.3%** | **71** / 31% |

The first round (before Hinglish negatives) is in git history: MuRIL 0.79 / 0.22 / 0.16 abuse recall, CMU Hinglish 81%
REVIEW; the default net 85%. A threshold floor at logit 0 was added for the retrain after the first run's heads fell to
the bottom of the search grid.

**Verdict (unchanged after the retrain):** MuRIL is clearly better at abuse, the one policy with real labelled data
(recall roughly doubles on the hard sets). Its OTP/threat/misleading heads had only ~105
synthetic positives each; English val never triggered them, so their thresholds fell to the
bottom of the search grid and they fire on unfamiliar text (31% of clean synthetic calls,
52 Hinglish turns). A hybrid (MuRIL for P03, NB for the rest) was scored **post-hoc, not
blind** (results in commit `f266115`), and did not fix reviewer load either. The default stays the CPU net; MuRIL is the
documented upgrade path once real labelled call data exists.
