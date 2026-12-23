# Magicoder OSS-Instruct (Self-OSS-Instruct)

| Field | Value |
|---|---|
| Licence | MIT |
| Gated | no |
| Origin | synthetic |
| Stages | SFT |
| Status | green |
| Course reference | widget 1 |
| Languages | en |
| Hugging Face id | ise-uiuc/Magicoder-OSS-Instruct-75K |
| URL | https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K |

## Why

Synthetic coding instructions seeded from open code. Teacher-model terms may apply.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `ise-uiuc/Magicoder-OSS-Instruct-75K`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 19404 | 19999228 | 1031 | 0.999825 | 0 | 0.000206143 | aadhaar: 0.154607, pan: 0, mobile: 0.257679, email: 9.74026 | aadhaar: 0.150006, pan: 0, mobile: 0.25001, email: 9.45036 | 927.644 | 103.072 | MILU-1.5 test | 0.120912 | 10.3386 | 96566 | 19995326 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| en | 819ebd43383efd407477b6a187e47f68e074fc4b7c106e2a08f5221c16589ddc | 5f839b1f368a76b161028bb9edff055db34022b2 | 2026-12-22 | 20000000 |

Older definitions (en): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
