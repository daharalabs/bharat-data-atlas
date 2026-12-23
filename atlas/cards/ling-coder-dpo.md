# Ling-Coder DPO

| Field | Value |
|---|---|
| Licence | Apache-2.0 |
| Gated | no |
| Origin | synthetic |
| Stages | PREF |
| Status | green |
| Course reference | widget 1 |
| Languages | en |
| Hugging Face id | inclusionAI/Ling-Coder-DPO |
| URL | https://huggingface.co/datasets/inclusionAI/Ling-Coder-DPO |

## Why

Synthetic code preference pairs. Teacher-model terms may apply.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `inclusionAI/Ling-Coder-DPO`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 14358 | 19998649 | 1393 | 0.998168 | 0.0422761 | 0.0447834 | aadhaar: 0.208943, pan: 0, mobile: 0.27859, email: 0.0696476 | aadhaar: 0.15001, pan: 0, mobile: 0.200014, email: 0.0500034 | 6059.34 | 487.533 | MILU-1.5 test | 0.0472439 | 8.2149 | 96838 | 19029018 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| en | bfebd532a1f7cb0e4b906fe8d36f3592e8c2dff01085bcd3df3df44f1b4709cc | b1bb40cc21ad3b8b0a7336d548f3c8b6bc20fa4a | 2026-12-22 | 20000000 |

Older definitions (en): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
