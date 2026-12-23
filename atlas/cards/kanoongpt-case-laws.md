# KanoonGPT Indian case laws

| Field | Value |
|---|---|
| Licence | Apache-2.0 |
| Gated | no |
| Origin | human |
| Stages | PT |
| Status | green |
| Course reference | none |
| Languages | en |
| Hugging Face id | KanoonGPT/indian-case-laws |
| URL | https://huggingface.co/datasets/KanoonGPT/indian-case-laws |

## Why

Parsed Indian case law. The licence is declared by the scraper.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `KanoonGPT/indian-case-laws`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-23.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 47327 | 19999778 | 423 | 1 | 0.00234538 | 0.00255668 | aadhaar: 19.8618, pan: 0, mobile: 0, email: 0.0845184 | aadhaar: 47.0005, pan: 0, mobile: 0, email: 0.200002 | 0 | 0 | none | 0.09463 | 8.64726 | 100000 | 19945520 |

| lang | manifest_sha256 | revision | sample_date | max_chars | reader | audit_version |
|---|---|---|---|---|---|---|
| en | 3e76c7fa8e78e91fa7936076ee929c5b4dbf0f273be4775e757c0bd8b6876ab3 | 42dd6a97345e9811b3d6219f15c250f1ce2bc5af | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
