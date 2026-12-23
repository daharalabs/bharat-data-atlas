# GSM8K

| Field | Value |
|---|---|
| Licence | MIT |
| Gated | no |
| Origin | human |
| Stages | RL |
| Status | green |
| Course reference | transcript L321 |
| Languages | en |
| Hugging Face id | openai/gsm8k |
| URL | https://huggingface.co/datasets/openai/gsm8k |

## Why

Verifiable maths for RL, train split only. The test split must stay sealed for evaluation.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `openai/gsm8k`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 7473 | 1752474 | 235 | 0.999999 | 0 | 0.000133815 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 4014.45 | 535.26 | GSM8K test | 0.07414 | 9.40425 | 100000 | 1751420 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| en | b7d71ce9d52e6ed7c527b5a480ff04be9c271a8efbbce4ebadc8d9c954c38e59 | 740312add88f781978c0658806c59bc2815b9866 | 2026-12-22 | 20000000 |

Older definitions (en): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
