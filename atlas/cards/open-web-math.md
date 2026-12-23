# OpenWebMath

| Field | Value |
|---|---|
| Licence | ODC-By-1.0 |
| Gated | no |
| Origin | human |
| Stages | PT, MID |
| Status | green |
| Course reference | widget 6 |
| Languages | en |
| Hugging Face id | open-web-math/open-web-math |
| URL | https://huggingface.co/datasets/open-web-math/open-web-math |

## Why

About 6.3M maths web documents. English only.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `open-web-math/open-web-math`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 2553 | 19999668 | 7834 | 0.99896 | 0 | 0 | aadhaar: 1.95848, pan: 0, mobile: 4.70035, email: 58.7544 | aadhaar: 0.250004, pan: 0, mobile: 0.60001, email: 7.50012 | 17626.3 | 1175.09 | MILU-1.5 test | 0.11214 | 10.303 | 100000 | 19955272 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| en | daa8d0d265e39e26c64ce4d336e46bc2e311b29bb52c65da19c2cd2c69075041 | fde8ef8de2300f5e778f56261843dab89f230815 | 2026-12-22 | 20000000 |

Older definitions (en): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
