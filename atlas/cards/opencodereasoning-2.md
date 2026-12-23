# OpenCodeReasoning-2

| Field | Value |
|---|---|
| Licence | CC-BY-4.0 |
| Gated | no |
| Origin | synthetic |
| Stages | SFT |
| Status | green |
| Course reference | widget 1 |
| Languages | en |
| Hugging Face id | nvidia/OpenCodeReasoning-2 |
| URL | https://huggingface.co/datasets/nvidia/OpenCodeReasoning-2 |

## Why

Synthetic code reasoning traces. Teacher-model terms may apply.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `nvidia/OpenCodeReasoning-2`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 569 | 19954433 | 35069 | 0.999958 | 0 | 0 | aadhaar: 5.27241, pan: 0, mobile: 19.3322, email: 149.385 | aadhaar: 0.150343, pan: 0, mobile: 0.551256, email: 4.25971 | 0 | 0 | none | 0.024 | 8.2368 | 100000 | 19954433 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| en | 13477452787da069713e7e0dfa02c7cd07bc8235e699bab326b9eba55bc9f55c | eadf535931451525f3e5621d0f960c240bc62fd9 | 2026-12-22 | 20000000 |

Older definitions (en): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
