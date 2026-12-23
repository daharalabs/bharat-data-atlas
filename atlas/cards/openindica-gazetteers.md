# OpenIndica gazetteers, censuses and commissions

| Field | Value |
|---|---|
| Licence | CC0-1.0 |
| Gated | no |
| Origin | ocr |
| Stages | PT |
| Status | green |
| Course reference | none |
| Languages | en |
| Hugging Face id | bebhuvan/openindica |
| URL | https://huggingface.co/datasets/bebhuvan/openindica |

## Why

Deep Indian historical and regional detail, 1880-1965. It has a colonial viewpoint, so cap and downweight it.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `bebhuvan/openindica`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-23.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 7276 | 19996982 | 2748 | 0.999903 | 0.0017867 | 0.00316108 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 137.438 | 137.438 | MILU-1.5 test | 0.13026 | 10.6356 | 100000 | 19965950 |

| lang | manifest_sha256 | revision | sample_date | max_chars | reader | audit_version |
|---|---|---|---|---|---|---|
| en | 5f9049f8b94fe300cd1375b6c03add1b87bbd24cc50af84f9d7e7c8e497626b3 | 531c1fbfc5dcba649449b829132377574b0c714a | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
