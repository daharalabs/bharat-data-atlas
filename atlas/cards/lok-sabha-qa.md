# Lok Sabha questions and answers

| Field | Value |
|---|---|
| Licence | CC-BY-4.0 |
| Gated | no |
| Origin | human |
| Stages | PT, SFT |
| Status | green |
| Course reference | none |
| Languages | en |
| Hugging Face id | opensansad/lok-sabha-qa |
| URL | https://huggingface.co/datasets/opensansad/lok-sabha-qa |

## Why

Dated Indian question and answer pairs from Parliament. Answers give the government side.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `opensansad/lok-sabha-qa`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-23.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 2405 | 19996092 | 8314 | 0.996021 | 0 | 0 | aadhaar: 0.4158, pan: 0, mobile: 3.7422, email: 4.5738 | aadhaar: 0.0500098, pan: 0, mobile: 0.450088, email: 0.550107 | 3326.4 | 2079 | MILU-1.5 test | 0.1345 | 10.5688 | 100000 | 19975468 |

| lang | manifest_sha256 | revision | sample_date | max_chars | reader | audit_version |
|---|---|---|---|---|---|---|
| en | cedcdab3455d998393b3f3f1e4b9a1eb7e75b3b2900c1e98dd7ae9ac73f80a15 | 3726236b9f85858fbee625fe3eb9383f78270ade | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
