**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Satvik Jindal
**Institution & Roll Identifier:** Vellore Institute of Technology, Chennai | 23BPS1123
**GitHub Repository Link:** https://github.com/yaeboye/yubi-challenge-voiceguard
**Target Commit Hash:** 996454c9119cf9f0f2f2fa336d3e93173777491e (the final commit only records this hash)

## 1. Problem Definition
At 100k calls/day humans can only sample, so the auditor must be trustworthy. It must catch paraphrased, obfuscated, ASR-garbled violations, including cross-call ones (frequency, DNC). It must not drown reviewers in false alarms and must never silently pass a call it could not check.

## 2. Solution Approach
1. Transcripts arrive as a batch (JSONL) or in real time (`POST /v1/calls`).
2. Each call gets FAIL / FLAG / REVIEW / PASS plus redacted evidence spans.
3. Reviewers work from `report.html`. Re-deliveries are idempotent.

**Trade-offs:**
- **Cascade.** Rules (explainable, ~1 ms) first. ML may only route to REVIEW. The LLM judge sees only the REVIEW queue.
- **Pure-Python classifier over scikit-learn:** cold build 119 s → 20 s.

## 3. User Interface
- HTML dashboard: KPIs, per-policy bars, CIs, integrity, call explorer with highlighted redacted evidence.
- FastAPI with OpenAPI docs.
- CLI.

## 4. System Architecture & Technical Approach
- **Formulation:** verdict = max over lattice PASS<FLAG<REVIEW<FAIL of evidence severities, so evidence only tightens.
- **Normalisation:** Unicode/homoglyph folding, ASR filler removal, spoken digits → numerals, letter-run squeezing with an offset map back to the original.
- **Detectors:**
  - 12 stateless detectors plus a per-customer ledger.
  - PII confirmed by Verhoeff/Luhn.
  - Negation resolved by scope-walking: "we will **never** ask your OTP" passes; unpunctuated "if you dont pay we will send police" fails.
  - Dialogue policies are state machines.
- **Concurrency:**
  - Batch partitions by `hash(customer_id)` (one writer per ledger) and orders by `(start_ts, call_id)`, so output is independent of workers and input order.
  - Streaming: SQLite `BEGIN IMMEDIATE`; `reconcile()` corrects verdicts stale from late arrivals.

## 5. Invariants, Concurrency & Edge Conditions
**Each has a test:**
- line conservation; exactly-once verdicts;
- byte-identical output (1/N workers, shuffled input);
- fail-closed (crash/conflict → REVIEW, malformed → quarantine);
- monotone lattice;
- no PII in outputs or LLM prompts;
- event-time DNC/frequency;
- no lost updates under contention;
- the LLM cannot remove rule violations.

**Adversarial tests:** homoglyphs, leetspeak, spacing, Hinglish, 19:00:00 boundary, NRI time zones, injection refusals, Hypothesis fuzzing.

## 6. Empirical Benchmarks
Docker, 8 workers. Brackets are 95% Wilson CIs.

**Synthetic** (5,000 labelled calls each; 35% of violating turns perturbed):

| Corpus | Precision | Recall | Call false alarms |
|---|---|---|---|
| Held-out templates | 0.997 | 0.992 | 0.20% |
| **Blind (never tuned)** | **0.999** [.997,1] | **0.899** [.888,.909] | 0.04% |
| 100% adversarial | 0.994 | 0.991 | 0.60% |

**Real, human-written** (7 public datasets; test splits locked before tuning):

| Test set | Frozen | Tuned |
|---|---|---|
| ABCD service chats: calls sent to REVIEW | 44% | 1.8% |
| **Fresh Taskmaster-2 domain (blind): REVIEW / false FLAG-FAIL** | – | **3.5% / 0.27%** |
| HateXplain abuse precision / recall | 0.73 / 0.24 | 0.81 / 0.66 |

- ABCD alarms, adjudicated by hand: 37 true (agents ask for PINs), 3 false.
- **Throughput:** 6,500 calls/s; p99 1.7 ms; 100k calls in 15 s.
- **Honesty:** Blind-1 was spent on development; Blind-2 went 0.903 → 0.994 F1 after fixes; Blind-3 is reported. Real-data fixes were verified on a never-scored domain.

## 7. Trade-Off Analysis & Scalability Limits
- **Weakness:** novel paraphrases (blind P02/P03 recall 0.56/0.60), abuse without insult words (Civil Comments recall 0.09), injection attacks (recall 0.38). Next: an embedding tier and LLM sampling of PASS calls.
- **At 10× (1M calls/day):**
  - Bottlenecks: single-node ingest/merge holding a day in memory; the streaming store's process lock; LLM cost of the REVIEW queue.
  - Remediation: Kafka keyed by `customer_id` (partition = ledger shard), stateless workers on Postgres row-locked ledgers, streaming merge to object storage.

## 8. AI Assistance Audit Log
**Tool:** Claude Code (Claude Opus 5.5) for code, tests and docs. Every change was validated by tests and benchmarks.

**Flaws caught:**
1. **Lexicon collision.** Squeezing letter runs (to defeat "stuuupid") turned the Hinglish lexicon entry "arre" into "are", so "there are many cheats online" was flagged as abuse. Caught by holdout P03 precision 0.49; regression test added.
2. **Wrong concurrency assumption.** A test expected exact frequency flags under concurrent shuffled delivery. The gap was inherent staleness, not lost updates; I restated the guarantee and added `reconcile()`.
3. **Homoglyph folding ran before lower-casing**, so Cyrillic "ОТР" evaded P02. A unit test caught it.
4. **Domain confound in its ML design.** Every real abuse example was a social-media post, so the abuse head learned "social-media style = abusive", flagging 50% of real music/food calls. Locked test data exposed it; per-domain heads fixed it.
