**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Satvik Jindal
**Institution & Roll Identifier:** Vellore Institute of Technology, Chennai | 23BPS1123
**GitHub Repository Link:** https://github.com/yaeboye/yubi-challenge-voiceguard
**Target Commit Hash:** ad919d2bf83f752803433c9d29ce3bc4765dda69 (code freeze; the single commit after it only fills in this line)

## 1. Problem Definition
At 100k calls/day humans can only sample, so the auditor must be trustworthy. It must catch paraphrased, obfuscated, ASR-garbled violations, including cross-call ones (frequency, DNC). It must not drown reviewers in false alarms and must never silently pass a call it could not check.

## 2. Solution Approach
1. Transcripts arrive as a batch (JSONL) or in real time (`POST /v1/calls`).
2. Each call gets FAIL / FLAG / REVIEW / PASS plus redacted evidence spans.
3. Reviewers work from `report.html`. Re-deliveries are idempotent.

**Trade-offs:**
- **Cascade.** Rules (explainable, ~1 ms) first. ML may only route to REVIEW. The LLM judge sees only the REVIEW queue.
- **Pure-Python classifier over scikit-learn.** Cold build fell from 119 s to 20 s. AUC went 0.94 → 0.91, within noise.

## 3. User Interface
- HTML dashboard: KPIs, per-policy bars, CIs, integrity, call explorer with highlighted redacted evidence.
- FastAPI with OpenAPI docs.
- CLI.

## 4. System Architecture & Technical Approach
- **Formulation:** verdict = max over lattice PASS<FLAG<REVIEW<FAIL of evidence severities, so evidence only tightens.
- **Normalisation:** Unicode/homoglyph folding, ASR filler removal, spoken digits → numerals, and a squeezed view (letter runs collapsed) with an offset map back to the original text.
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
Docker, 8 workers (16-core laptop). Synthetic labelled corpora, 5,000 calls; 35% of violating turns adversarially perturbed. Brackets are 95% Wilson CIs.

| Corpus | Precision | Recall | Call false alarms |
|---|---|---|---|
| Held-out templates | 0.997 | 0.992 | 0.20% |
| **Blind (never tuned)** | **0.999** [.997,1] | **0.899** [.888,.909] | 0.04% |
| 100% adversarial | 0.994 | 0.991 | 0.60% |

- **Throughput:** 6,900 calls/s; p99 1.6 ms/call; 100k calls in 14 s.
- **ML net on blind:** silent misses 183 → 111 calls, at 11% REVIEW on clean calls.
- **Honesty:**
  - Blind-1 was spent on development.
  - Blind-2 scored F1 0.903 at freeze, then 0.994 after its two exposed bugs were fixed.
  - Blind-3 is reported.
  - Data is synthetic and author-written.

## 7. Trade-Off Analysis & Scalability Limits
- **Weakness:** blind recall on P02/P03 (0.56/0.60) for novel paraphrases. Lexical rules plateau. Next: an embedding tier, and LLM sampling of PASS calls for drift.
- **At 10× (1M calls/day):**
  - Bottlenecks: single-node ingest/merge holding a day in memory; the streaming store's process lock; LLM cost at 11% REVIEW.
  - Remediation: Kafka keyed by `customer_id` (partition = ledger shard), stateless workers on Postgres row-locked ledgers, streaming merge to object storage, and a higher ML threshold.

## 8. AI Assistance Audit Log
**Tool:** Claude Code (Claude Opus 5.5) for code, tests and docs. Every change was validated by the test suite and benchmarks.

**Flaws caught:**
1. **Lexicon collision.** Squeezing letter runs (to defeat "stuuupid") turned the Hinglish lexicon entry "arre" into "are", so "there are many cheats online" was flagged as abuse. Found via holdout P03 precision 0.49. Fixed, plus a regression test.
2. **Wrong concurrency assumption.** A test expected 37 frequency flags from 40 concurrent shuffled calls; it got 35. There was no lost update: calls judged before earlier calls arrived are inherently stale. Restated the guarantee and added `reconcile()`.
3. **Homoglyph folding ran before lower-casing**, so Cyrillic "ОТР" evaded P02. A unit test caught it.
4. **Escape bugs:** `\b` written as a backspace byte, and the unmatchable `transfer(?:ring)?`. Fixed with a config lint.
