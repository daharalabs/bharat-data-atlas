# Nemotron Personas India

| Field | Value |
|---|---|
| Licence | CC-BY-4.0 |
| Gated | no |
| Origin | synthetic |
| Stages | SFT, PREF |
| Status | green |
| Course reference | none |
| Languages | en, hi |
| Hugging Face id | nvidia/Nemotron-Personas-India |
| URL | https://huggingface.co/datasets/nvidia/Nemotron-Personas-India |

## Why

Census-grounded Indian personas to seed instruction and preference data. Stereotype risk.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `nvidia/Nemotron-Personas-India`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-23.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hi | 92733 | 19999873 | 216 | 0.9974 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 0 | 0 | none | 0.08315 | 8.98178 | 100000 | 19999873 |
| en | 90162 | 19999975 | 222 | 0.999821 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 0 | 0 | none | 0.08116 | 9.2776 | 100000 | 19999975 |

| lang | manifest_sha256 | revision | sample_date | max_chars | reader | audit_version |
|---|---|---|---|---|---|---|
| hi | a11023d15d5d6864c6dcc77e253199598f73282c8071af0b00f937ba9c6d8783 | adefeefcc0fc3f85726d20bed0e4ed8d66372a54 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| en | bc5da3da5c4e0f8871c0519ed1a3702f0c70a9cb9ac6bfec6df881b2e228c1c7 | adefeefcc0fc3f85726d20bed0e4ed8d66372a54 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
