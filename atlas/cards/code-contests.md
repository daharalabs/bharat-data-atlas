# CodeContests

| Field | Value |
|---|---|
| Licence | CC-BY-4.0 |
| Gated | no |
| Origin | human |
| Stages | RL |
| Status | green |
| Course reference | transcript L321; widget 1 |
| Languages | en |
| Hugging Face id | deepmind/code_contests |
| URL | https://huggingface.co/datasets/deepmind/code_contests |

## Why

Code problems with unit tests for verifiable RL. Watch contamination and weak tests.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `deepmind/code_contests`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 11312 | 19999199 | 1768 | 0.999937 | 0.0673621 | 0.072401 | aadhaar: 2.29844, pan: 0, mobile: 16.0007, email: 2.82885 | aadhaar: 1.30005, pan: 0, mobile: 9.05036, email: 1.60006 | 8928.57 | 530.41 | MILU-1.5 test | 0.0592293 | 8.9102 | 96979 | 18288224 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| en | bae934bb84741713e150759a86dbfa0aace5daebcbcd2902da5f3613fd780638 | 802411c3010cb00d1b05bad57ca77365a3c699d6 | 2026-12-22 | 20000000 |

Older definitions (en): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
