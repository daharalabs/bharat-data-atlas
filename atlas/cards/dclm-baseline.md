# DCLM baseline

| Field | Value |
|---|---|
| Licence | CC-BY-4.0 |
| Gated | no |
| Origin | human |
| Stages | PT, MID |
| Status | green |
| Course reference | transcript L320, 432, 457, 547 |
| Languages | en |
| Hugging Face id | mlfoundations/dclm-baseline-1.0 |
| URL | https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0 |

## Why

High-quality English web, and a source for an Indian-English slice. Its quality filters may drop Indian registers.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `mlfoundations/dclm-baseline-1.0`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 3572 | 19997745 | 5598 | 0.999087 | 0.00111982 | 0.00111982 | aadhaar: 0.279955, pan: 0, mobile: 2.23964, email: 26.3158 | aadhaar: 0.0500056, pan: 0, mobile: 0.400045, email: 4.70053 | 0 | 0 | none | 0.133325 | 10.4262 | 99914 | 19996569 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| en | 3cba5f4ebee61dc566d36f54ada554c6242e5806f430e7d9b24c1cb92e76cbbe | a3b142c183aebe5af344955ae20836eb34dcf69b | 2026-12-22 | 20000000 |

Older definitions (en): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
