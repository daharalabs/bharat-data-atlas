# finephrase

| Field | Value |
|---|---|
| Licence | ODC-By-1.0 |
| Gated | no |
| Origin | synthetic |
| Stages | MID |
| Status | green |
| Course reference | widgets 16, 22 |
| Languages | en |
| Hugging Face id | HuggingFaceFW/finephrase |
| URL | https://huggingface.co/datasets/HuggingFaceFW/finephrase |

## Why

Synthetic rephrasings for mid-training. Synthetic text adds no new India knowledge.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `HuggingFaceFW/finephrase`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 4325 | 19985948 | 4621 | 0.999723 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 1.15607, email: 43.6994 | aadhaar: 0, pan: 0, mobile: 0.250176, email: 9.45664 | 9710.98 | 462.428 | MILU-1.5 test | 0.135375 | 10.459 | 99908 | 19981270 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| en | 5a14f0a0597558a20f5a50d42d835113bc3e5dd21a8bfb25e0dd3a470c03e95f | 78cf4a5ed0099214979c094c963e699c19163838 | 2026-12-22 | 20000000 |

Older definitions (en): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
