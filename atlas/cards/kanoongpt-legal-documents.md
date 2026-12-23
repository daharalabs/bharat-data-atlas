# KanoonGPT Indian legal documents

| Field | Value |
|---|---|
| Licence | Apache-2.0 |
| Gated | no |
| Origin | human |
| Stages | PT |
| Status | green |
| Course reference | none |
| Languages | en |
| Hugging Face id | KanoonGPT/indian-legal-documents |
| URL | https://huggingface.co/datasets/KanoonGPT/indian-legal-documents |

## Why

About 35,851 Indian acts and rules. The licence is declared by the scraper.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `KanoonGPT/indian-legal-documents`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-23.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 407 | 19740319 | 48502 | 0.94882 | 0 | 0.002457 | aadhaar: 0, pan: 0, mobile: 496.314, email: 707.617 | aadhaar: 0, pan: 0, mobile: 10.2329, email: 14.5894 | 56511.1 | 14742 | MILU-1.5 test | 0.06923 | 9.28588 | 100000 | 19348919 |

| lang | manifest_sha256 | revision | sample_date | max_chars | reader | audit_version |
|---|---|---|---|---|---|---|
| en | 288006fb8083c157b2c48fde2b03419545d9197d1fe2b1d36f1dbdd08e40b498 | 2076bfec32606be71d5d86d5964678b9ee5fac9a | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
