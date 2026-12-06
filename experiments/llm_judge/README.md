# Tier 3 live: Gemini as the LLM judge

`run.py` sends the REVIEW queue of the default ML net to a real LLM (Google Gemini via its
OpenAI-compatible endpoint, `judge.GeminiJudge`), with PII-redacted prompts, rate limiting and
retry on 429/503. Calls whose judge request fails stay in REVIEW (fail closed).

Model: `gemini-3.1-flash-lite` (free API tier; the larger flash models were returning 503 "high
demand" or taking 40-90 s per call on the day, and Pro models have no free-tier quota).

| REVIEW calls | v1 prompt | v2 prompt (fresh synthetic sample) |
|---|---|---|
| Real compliant calls (ABCD, Taskmaster-2, HiACC, CMU Hinglish): false suspicions cleared | **145 / 150** | **145 / 150** |
| Synthetic blind-3: real violations kept | **7 / 7** | **10 / 10** |
| Synthetic blind-3: false suspicions cleared | 18 / 74 | 21 / 71 |
| Errors | 0 / 183 | 0 / 183 |

**Reading it:** on real conversations the judge removes 97% of the ML net's false alarms, which is
the job tier 3 exists for, and it never cleared a real violation. On synthetic calls it disagrees
with the generator labels. Reading its rationales shows why: most disagreements are P09 on
*compliant* investment disclaimers ("returns are subject to market risk and are not guaranteed")
that the generator places inside collections calls, which the judge calls misleading because they
are off-topic, plus borderline yield statements ("this bond gives nine percent returns"). The v2
prompt told it to judge only against the policy definition; that helped little, so this is mainly
a realism flaw of the synthetic data, not something to keep tuning the prompt on.

```bash
GEMINI_API_KEY=... PYTHONPATH=src python experiments/llm_judge/run.py [--seed 8] [--model gemini-3.1-flash-lite]
python -m voiceguard audit calls.jsonl --out out/run --ml --judge gemini     # in the normal CLI
```
