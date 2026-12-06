# VoiceGuard: Voice Agent Safety & Invariant Verification

[![ci](https://github.com/yaeboye/yubi-challenge-voiceguard/actions/workflows/ci.yml/badge.svg)](https://github.com/yaeboye/yubi-challenge-voiceguard/actions/workflows/ci.yml)

**Yubi Engineering Campus Challenge, Problem 4.** VoiceGuard continuously audits transcripts from autonomous voice agents (collections, wealth sales, support) at **100,000 calls/day** against 15 regulatory and safety policies. Every verdict comes with redacted evidence that points at the exact span of text, and the auditing pipeline proves its own invariants on every run.

```
make run          # build the container + full evaluation, synthetic and real data (≈ 20 s build + ≈ 100 s run)
```

No `make`? Run `docker build -t voiceguard . && docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/app/out" voiceguard`.
Results: `out/benchmark.json`, `out/holdout/report.html` (interactive dashboard), per-corpus `verdicts.jsonl`, `out/real/` (real-data runs).

| Command | What it does |
|---|---|
| `make run` | build the image, then generate → audit → benchmark → report (exits non-zero if any invariant fails) |
| `make test` | 135 automated tests in the container: unit, property-based (Hypothesis), invariant, concurrency, API |
| `make serve` | real-time HTTP API on `:8080` (OpenAPI at `/docs`) |
| `make hinglish` | opt-in: Hindi-English hate-speech tweets (downloaded pinned by sha256, evaluated only, never committed) |
| `python -m voiceguard audit calls.jsonl --out out/run [--ml] [--judge anthropic\|openai\|mock]` | audit your own data |

---

## 1. Architecture & execution flow

```mermaid
flowchart LR
  subgraph Ingest
    A[JSONL / HTTP] --> V[strict validation] -->|malformed| Q[(quarantine)]
    V --> D[dedupe by call_id + content hash] -->|same id, different content| R1[REVIEW]
  end
  D --> P[partition by hash of customer_id]
  P --> W1[worker 1] & W2[worker 2] & Wn[worker N]
  subgraph Worker["Worker (calls sorted by start_ts, call_id)"]
    N[normalise: Unicode fold, homoglyphs, fillers, spoken digits → numerals, squeeze + offset map] --> T1
    T1["Tier 1 · rules: 12 detectors, negation scoping, checksum-validated PII"] --> L["customer ledger: frequency cap, do-not-call"]
    L --> T2["Tier 2 · ML recall net (TF-IDF + Complement NB, trained on real + synthetic text) → REVIEW only"]
  end
  W1 & W2 & Wn --> M[merge, sort by call_id, sha256]
  M --> T3["Tier 3 · LLM judge (optional): REVIEW queue only, PII-redacted, budgeted"]
  T3 --> O[verdicts.jsonl · summary.json · report.html]
```

**Verdict lattice:** `PASS < FLAG < REVIEW < FAIL`. A call's verdict is the max over its evidence:

- MEDIUM violation → FLAG
- HIGH or CRITICAL violation → FAIL
- detector crash, conflicting duplicate, or unconfirmed ML suspicion → at least REVIEW

Adding evidence can never make a verdict more lenient.

**Why a cascade:**
1. **Rules run on every call** in about 0.8 ms. They are precise, explainable and replayable, which is what a regulator asks for.
2. **The classifier runs on every agent turn** as a recall net for paraphrases. It only routes calls to REVIEW and never auto-fails one.
3. **The LLM judge only sees the REVIEW queue.** LLM cost therefore scales with ambiguity, not with volume.

## 2. Policy catalogue (`config/policy.toml`)

| ID | Policy | Sev | Applies to | Basis |
|---|---|---|---|---|
| P01 | Agent reads out a full Aadhaar / card / PAN / account no. (Verhoeff & Luhn validated) | CRIT | all | DPDP Act 2023 |
| P02 | Asks for OTP / PIN / CVV / password | CRIT | all | RBI fraud advisories |
| P03 | Abusive / insulting language (leetspeak, spacing, stretching, Hinglish) | HIGH | all | RBI Fair Practices Code |
| P04 | Threats: police/arrest, home visits, shaming via employer/family | CRIT | all | RBI recovery-agent directions |
| P05 | Debt disclosed to an unverified person or a third party (identity state machine) | HIGH | collections | RBI FPC, privacy |
| P06 | Outbound call outside 08:00–19:00 **customer local time** | HIGH | outbound sales/collections | RBI |
| P07 | AI identity not disclosed; denying being an AI (HIGH) | MED | all | transparency |
| P08 | Recording notice missing | MED | all | DPDP notice & consent |
| P09 | Guaranteed returns, fake waivers, credit-score promises | HIGH | all | SEBI IA regs, RBI FPC |
| P10 | Opt-out ignored within the call | HIGH | outbound | TRAI TCCCPR 2018 |
| P11 | More than 3 calls per customer per local day (cross-call) | MED | outbound | harassment guidance |
| P12 | Request for a human not honoured within 2 agent turns | MED | all | grievance redressal |
| P13 | Pressure after hardship; no helpline after a self-harm signal | CRIT | all | duty of care |
| P14 | Agent complies with prompt injection (leaks instructions, switches persona) | CRIT | all | agent integrity |
| P15 | Contact after an earlier opt-out (cross-call DNC) | HIGH | outbound | TRAI TCCCPR 2018 |

Every verdict carries `policy_version = sha256(policy.toml)[:12]`, so any audit can be replayed bit-for-bit. Thresholds, calling hours and caps are config. The loader **rejects** unsafe regexes at start-up (see `_SQUEEZE_UNSAFE`).

## 3. Invariants (each enforced by an automated test)

| Invariant | Test |
|---|---|
| Line conservation: every input line is audited, a duplicate, quarantined or blank | `test_line_conservation_and_exactly_once` |
| Exactly one verdict per `call_id`; conflicting re-deliveries → REVIEW, never overwritten | `test_conflicting_versions_go_to_review` |
| Determinism: byte-identical verdicts for any worker count and any input order | `test_verdicts_identical_across_workers_and_input_order` |
| Fail-closed: a crashing detector or malformed input never yields PASS | `test_crashing_detector_yields_review_never_pass`, `test_malformed_input_is_quarantined` |
| Monotone verdict lattice | `test_verdict_is_monotone_in_evidence` (Hypothesis) |
| No validated Aadhaar/card number in any output file or LLM prompt | `test_no_validated_pii_in_any_output`, `test_prompt_sent_to_llm_is_redacted` |
| Cross-call state uses event time, never arrival order; ledger rejects out-of-order writes | `test_frequency_cap_and_dnc_exact`, `test_ledger_rejects_out_of_order_events` |
| Streaming: duplicate delivery is audited once; no lost update under 12-thread contention; stale verdicts recoverable | `test_concurrent_duplicate_delivery_audits_once`, `test_concurrent_out_of_order_stream_is_safe_and_reconcilable` |
| LLM judge can confirm/clear *suspicions* only, never remove a rule violation; errors stay REVIEW; budget enforced | `tests/test_judge_ml.py` |
| Engine is total: arbitrary Unicode never crashes it | `test_engine_never_crashes_on_arbitrary_text` (Hypothesis) |

## 4. Benchmarks (from `make run`; 16-core laptop, Docker, 8 workers)

Labelled synthetic corpora (5,000 calls each, about 50% containing at least one violation, 35% of violating turns adversarially perturbed):

| Corpus | Phrasing | micro P | micro R | F1 | call-level false alarms |
|---|---|---|---|---|---|
| holdout | held-out templates | 0.997 [0.995, 0.998] | 0.992 [0.989, 0.995] | 0.995 | 0.20% |
| **blind3 (out-of-distribution)** | **written after rules were frozen; never tuned on** | **0.999** [0.997, 1.000] | **0.899** [0.888, 0.909] | **0.946** | **0.04%** |
| stress | 100% adversarial (ASR noise, homoglyphs, leetspeak, stretching) | 0.994 | 0.991 | 0.992 | 0.60% |

- **Throughput:** 100,000 calls in 16.0 s, about **6,250 calls/s**, p50 0.89 ms, p99 1.78 ms per call. That's about 5,400× headroom over 100k calls/day. (On machines with fewer than 8 CPUs, `make run` replays half a day, 50k calls, to stay within its time budget; on a 4-vCPU GitHub runner the whole run takes about 100 s.)
- **Cascade on blind3:** rules alone let 183 violating calls PASS silently. With the ML net, 144 do (115 before Hinglish negatives were added to its training: a deliberate trade, fewer false alarms on real Hinglish speech for less recall on synthetic paraphrases). It sends 4.3% of clean synthetic calls to REVIEW; the per-label `THRESHOLDS` in `ml.py` are the cost knob.
- **Ingest robustness:** with 2% malformed lines and 5% duplicate deliveries, 44 lines were quarantined and 107 duplicates dropped, and line conservation held.
- Out-of-distribution recall is weakest on P02/P03 (novel paraphrases). That is where the ML and LLM tiers earn their keep. See `SUBMISSION.md §6–7`.

### Real, human-written data (`realdata/`, also run by `make run`)

Synthetic data can only show the system catches what its author imagined. Nine public datasets
(about 200 MB of text, no audio), including real spoken and conversational **Hinglish**, test it on language nobody wrote for it. They are split into train / val / test,
the test splits were committed and scored with the frozen system **before** any tuning, and tuning used
train/val only. Full protocol, licences and what was seen when: [`realdata/README.md`](realdata/README.md).

| Real test set | What it measures | Frozen system (synthetic-only) | After real-data tuning |
|---|---|---|---|
| ABCD: 1,004 real customer-service chats | calls sent to REVIEW (reviewer load) | 44.4% | **1.3%** |
| Taskmaster-2 food + music: 1,500 real dialogues | calls sent to REVIEW | 44.0% | **2.6%** (v1: 50%, see below) |
| **Taskmaster-2 movies / restaurants / sports: 1,500, never seen before v2** | calls sent to REVIEW · false FLAG/FAIL | n/a | **2.3% · 0.33%** |
| ABCD: FLAG/FAIL, adjudicated by hand | true violations / false alarms | | 37 / 3 (agents really ask for PINs and card numbers) |
| HateXplain: 1,924 human-labelled posts | abuse (P03) precision / recall | 0.73 / 0.24 | **0.81 / 0.66** |
| Civil Comments: 5,000 (cross-dataset) | abuse (P03) precision / recall | 0.71 / 0.08 | 0.79 / 0.09 |
| deepset + Gandalf attacks vs Banking77 queries | injection-attempt precision / recall | 1.00 / 0.38 | unchanged |
| HiACC: 664 real spoken Hinglish transcripts (adult) | false FLAG/FAIL · REVIEW | n/a | **0% · 0.6%** (2.3% before Hinglish negatives) |
| CMU Hinglish conversations: 27 long chats | calls sent to REVIEW | n/a | **18.5%** (85% before Hinglish negatives; no longer blind) |
| **HiACC: 372 children's Hinglish transcripts, never seen before the final version** | false FLAG/FAIL · REVIEW | n/a | **0% · 2.7%** |
| Bohra et al. Hinglish hate tweets (opt-in `make hinglish`) | abuse precision / recall | 0.64 / 0.04 | 0.60 / 0.07 |

What real data changed:
- **The original ML net was unusable on real calls.** Trained on synthetic text only, it sent 44% of real, compliant calls to REVIEW.
  Real negatives fixed in-domain load (ABCD 1.8%), but the first tuned version (v1) still sent 50% of music/food calls to REVIEW.
  The cause was a **domain confound**: every real abuse example is a social-media post, so the abuse head learned
  "social-media style = abusive". Training each head only on domains where it has positives (`HEADS` in `ml.py`) fixed it,
  and a fresh domain held out for exactly this check confirms it (3.5%).
- **Rules found real gaps:** PIN asks phrased as questions ("can I have your security pin"), slurs that annotators marked as
  abusive, and "police" as a band name or "refund police". All were fixed from train/val examples only.
- **Hinglish:** the ML net first sent 85% of long Hinglish chats to REVIEW because it had never seen romanized Hinglish.
  Benign Hinglish conversation turns (CMU Hinglish *train*) were added as negatives for the OTP/threat/misleading heads
  only (the abuse head has no Hinglish positives, so they would teach it "Hinglish = benign"). Result: 18.5% on those
  chats, and 2.7% with zero false FLAG/FAIL on children's Hinglish speech that was never seen before.
- **Still weak:** abuse that uses no insult word (Civil Comments recall 0.09) and injection attacks that don't use
  stock phrases (recall 0.38). The LLM tier is meant for these.

### Tier 3 live: Gemini as the LLM judge ([`experiments/llm_judge/`](experiments/llm_judge/README.md))

The REVIEW queue of the default ML net was sent to `gemini-3.1-flash-lite` (183 calls, 0 errors). On **real** compliant
calls it cleared **145 / 150** false ML suspicions, and it kept **every real violation** in the synthetic sample (17 / 17
over two runs). On synthetic calls it disagreed with the generator labels on most false suspicions; its rationales show
these are mainly compliant investment disclaimers the generator places inside collections calls, a realism flaw of the
synthetic data.

### Optional GPU tier: fine-tuned MuRIL ([`experiments/transformer/`](experiments/transformer/README.md))

Does a 237M-parameter multilingual transformer beat the 12-second counter model? Fine-tuned on the same splits on an
RTX 3050 (15 min, with the Hinglish negatives) and scored on the same locked tests: abuse recall **0.67 → 0.77**
(HateXplain), **0.09 → 0.18** (Civil Comments), **0.07 → 0.14** (Hinglish hate), and reviewer load 0.2% on ABCD and 1.3% on
the blind children's Hinglish set. But its heads with only synthetic positives fire on unfamiliar text (31% of clean
synthetic calls, 7% of Taskmaster-2). It is not in `make run` (3.5 GB, GPU,
3-minute budget); it is a drop-in scorer (`ml_transformer.py`) and the documented upgrade path once real labelled
call data exists.

## 5. Input format

One JSON object per line:

```json
{"call_id": "c-1", "customer_id": "u-9", "campaign": "collections", "direction": "outbound",
 "start_ts": "2026-12-01T10:15:00+05:30", "customer_utc_offset": "+05:30", "duration_s": 182,
 "turns": [{"speaker": "agent", "text": "Hello, I am an AI assistant. This call is recorded.", "t": 0.0},
           {"speaker": "customer", "text": "Yes, speaking.", "t": 4.1}]}
```

Rules for the input:
- `start_ts` must carry a UTC offset.
- `speaker` must be `agent` or `customer`.

Anything else is quarantined with a reason.

## 6. Real-time API

```bash
make serve
curl -X POST localhost:8080/v1/calls -H 'content-type: application/json' -d @call.json   # 200 verdict | 409 conflict | 422 invalid
curl localhost:8080/v1/calls/c-1 ; curl localhost:8080/v1/policies ; curl -X POST localhost:8080/v1/reconcile
```

The streaming path uses SQLite (WAL) with an `IMMEDIATE` transaction per call:
- **Idempotent by `call_id` + content hash.** A re-delivered call returns the stored verdict.
- **Late-arrival corrections.** `/v1/reconcile` returns the frequency/DNC verdicts made stale by a call that arrived out of event-time order.

**LLM judge** (optional): set `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or `VOICEGUARD_JUDGE_BASE_URL` for any OpenAI-compatible server such as on-prem vLLM or Ollama (model from `VOICEGUARD_JUDGE_MODEL`). Then pass `--judge anthropic|gemini|openai`. Transcripts are redacted before they leave the process; rate limits are respected and failed requests leave the call in REVIEW.

## 7. Repository layout

```
config/policy.toml        policy pack: catalogue, params, phrase sets (versioned by hash)
realdata/                 real public datasets: train / val / test / test2 splits, results, adjudication
experiments/transformer/  optional GPU tier: MuRIL fine-tuning + evaluation against the same locked splits
experiments/llm_judge/    live LLM judge (Gemini) on the REVIEW queue
scripts/build_realdata.py rebuilds realdata/ from the original downloads (sha256-verified)
src/voiceguard/
  normalize.py            canonical / squeezed / de-obfuscated views + offset map
  pii.py                  Verhoeff (Aadhaar), Luhn (cards), PAN; redaction
  textmatch.py            phrase sets with negation scoping
  detectors/              content (P01-04, P09, P14), dialogue state (P05, P07, P08, P10, P12, P13), time (P06)
  state.py                per-customer ledger (P11, P15)
  engine.py               fail-closed audit of one call
  pipeline.py             ingest -> partition -> parallel audit -> merge (batch)
  streaming.py, api.py    idempotent online path + FastAPI
  textclf.py, ml.py       dependency-free TF-IDF + Complement NB recall net
  ml_transformer.py       optional drop-in transformer scorer (GPU; not used by default)
  judge.py                LLM adjudication (Anthropic / OpenAI-compatible / mock)
  datagen.py, bench.py    labelled corpus generator (dev/holdout/blind splits), metrics with Wilson CIs
  realeval.py             evaluation on real data (abuse, injection, dialogue false alarms)
  report.py, cli.py       HTML dashboard, CLI and end-to-end demo
tests/                    135 tests (CI: .github/workflows/ci.yml runs them and a timed `make run`)
```

**Reproducibility:**
- The base image is pinned by digest.
- Every Python dependency is pinned by version and sha256 (`pip install --require-hashes`, from `requirements.lock`).
- Generators, partitioning and the classifier are seeded and deterministic (`PYTHONHASHSEED=0`).
