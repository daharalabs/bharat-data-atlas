# UltraFeedback

| Field | Value |
|---|---|
| Licence | MIT |
| Gated | no |
| Origin | synthetic |
| Stages | PREF |
| Status | green |
| Course reference | transcript L320; widget 1 |
| Languages | en |
| Hugging Face id | openbmb/UltraFeedback |
| URL | https://huggingface.co/datasets/openbmb/UltraFeedback |

## Why

Model-rated preference data. It reflects model, not Indian, preferences.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `openbmb/UltraFeedback`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-23.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 34697 | 19997932 | 576 | 0.991286 | 0.000461135 | 0.00711877 | aadhaar: 0.0864628, pan: 0, mobile: 0.201747, email: 2.79563 | aadhaar: 0.150016, pan: 0, mobile: 0.350036, email: 4.8505 | 1325.76 | 144.105 | GSM8K test, MILU-1.5 test | 0.12354 | 10.3399 | 100000 | 19701303 |

| lang | manifest_sha256 | revision | sample_date | max_chars | reader | audit_version |
|---|---|---|---|---|---|---|
| en | a50e23730cf64bc6110e74e17acba62968dc73ae828c5d418875554571a6331a | 40b436560ca83a8dba36114c22ab3c66e43f6d5e | 2026-12-23 | 20000000 | datasets-5.2.0 | 2 |
