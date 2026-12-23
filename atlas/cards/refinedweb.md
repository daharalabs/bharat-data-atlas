# RefinedWeb

| Field | Value |
|---|---|
| Licence | ODC-By-1.0 |
| Gated | no |
| Origin | human |
| Stages | PT |
| Status | green |
| Course reference | transcript L67 |
| Languages | en |
| Hugging Face id | tiiuae/falcon-refinedweb |
| URL | https://huggingface.co/datasets/tiiuae/falcon-refinedweb |

## Why

Large filtered English web corpus. Useful only for the English base, not for Indic coverage.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `tiiuae/falcon-refinedweb`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 7958 | 19996973 | 2513 | 0.999624 | 0 | 0 | aadhaar: 1.8849, pan: 0, mobile: 8.29354, email: 54.7876 | aadhaar: 0.750114, pan: 0, mobile: 3.3005, email: 21.8033 | 1759.24 | 125.66 | MILU-1.5 test | 0.135713 | 10.5473 | 99578 | 19990763 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| en | c9f429bf34679dee5ec26a048716f86fd767819ddec4e9a363b894c766afaa48 | c735840575b629292b41da8dde11dcd523d4f91c | 2026-12-22 | 20000000 |

Older definitions (en): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
