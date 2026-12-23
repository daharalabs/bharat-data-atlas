# FineWeb-Edu

| Field | Value |
|---|---|
| Licence | ODC-By-1.0 |
| Gated | no |
| Origin | human |
| Stages | PT, MID |
| Status | green |
| Course reference | transcript L320, 432, 457, 547 |
| Languages | en |
| Hugging Face id | HuggingFaceFW/fineweb-edu |
| URL | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu |

## Why

Educational English web. Its quality filter may drop Indian-English registers.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `HuggingFaceFW/fineweb-edu`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 3943 | 19997878 | 5072 | 0.99978 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 2.53614, email: 26.1222 | aadhaar: 0, pan: 0, mobile: 0.500053, email: 5.15055 | 0 | 0 | none | 0.13832 | 10.595 | 100000 | 19997878 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| en | 80c387de1e8e3b0c1280124168906441a84a50c679f67da6da9e78403c715289 | 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 | 2026-12-22 | 20000000 |

Older definitions (en): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
