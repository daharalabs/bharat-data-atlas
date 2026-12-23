# HelpSteer3

| Field | Value |
|---|---|
| Licence | CC-BY-4.0 |
| Gated | no |
| Origin | mixed |
| Stages | PREF |
| Status | green |
| Course reference | transcript L320; widget 1 |
| Languages | en |
| Hugging Face id | nvidia/HelpSteer3 |
| URL | https://huggingface.co/datasets/nvidia/HelpSteer3 |

## Why

Human-rated preference data. It has no Indic languages.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `nvidia/HelpSteer3`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 10291 | 19995190 | 1943 | 0.999515 | 0.215237 | 0.216208 | aadhaar: 0.194345, pan: 0, mobile: 0.0971723, email: 18.3656 | aadhaar: 0.100024, pan: 0, mobile: 0.050012, email: 9.45227 | 9522.88 | 583.034 | MILU-1.5 test | 0.122354 | 10.5282 | 97283 | 15576203 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| en | 89e03b7b998c173654ccb3e810a128a28eaf2d803fcbce667168dfb49333fa99 | f6d145777bcbde96137596340fab89793acd1031 | 2026-12-22 | 20000000 |

Older definitions (en): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
