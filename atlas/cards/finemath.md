# FineMath

| Field | Value |
|---|---|
| Licence | ODC-By-1.0 |
| Gated | no |
| Origin | human |
| Stages | PT, MID |
| Status | green |
| Course reference | widget 6 |
| Languages | en |
| Hugging Face id | HuggingFaceTB/finemath |
| URL | https://huggingface.co/datasets/HuggingFaceTB/finemath |

## Why

Filtered maths web text. English only.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `HuggingFaceTB/finemath`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 3751 | 19997796 | 5331 | 0.997836 | 0 | 0.000266596 | aadhaar: 3.19915, pan: 0, mobile: 20.2613, email: 54.3855 | aadhaar: 0.600066, pan: 0, mobile: 3.80042, email: 10.2011 | 15995.7 | 2132.76 | MBPP, MILU-1.5 test | 0.08428 | 9.79872 | 100000 | 19864710 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| en | 3310940d230224118dc2620f59e6132c10b21f79c673867b98a6379b963e71cd | e92b25a616738fe95dc186b64dfb19f9c8525594 | 2026-12-22 | 20000000 |

Older definitions (en): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
