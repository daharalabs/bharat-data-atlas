# Nemotron Indic Specialized v1

| Field | Value |
|---|---|
| Licence | LicenseRef-mixed-cc-by-sa-gfdl |
| Gated | no |
| Origin | synthetic |
| Stages | PT, MID |
| Status | amber |
| Course reference | none |
| Languages | hi, bn, ta, te, mr, ur, gu, kn, ml, pa, or, as, ne, sa |
| Hugging Face id | nvidia/Nemotron-Pretraining-Indic-Specialized-v1 |
| URL | https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Indic-Specialized-v1 |

## Why

About 295.8B published tokens of synthetic Indic text, mostly CC-BY-4.0 with share-alike parts. It is translationese and Gemma-derived.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `nvidia/Nemotron-Pretraining-Indic-Specialized-v1`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hi | 5517 | 19999707 | 3625 | 0.818631 | 0 | 0 | aadhaar: 0.543774, pan: 0, mobile: 3.62516, email: 4.89396 | aadhaar: 0.150002, pan: 0, mobile: 1.00001, email: 1.35002 | 725.032 | 181.258 | MILU-1.5 test | 0.0849418 | 9.90537 | 97973 | 19992011 |
| bn | 4194 | 19993062 | 4767 | 0.851618 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 2.38436, email: 1.19218 | aadhaar: 0, pan: 0, mobile: 0.500174, email: 0.250087 | 0 | 0 | none | 0.120532 | 10.901 | 94921 | 19993062 |
| te | 2856 | 19993983 | 7001 | 0.922503 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 15406.2 | 700.28 | MILU-1.5 test | 0.176365 | 11.7664 | 96748 | 19985555 |
| kn | 3768 | 19999017 | 5308 | 0.90748 | 0 | 0 | aadhaar: 1.59236, pan: 0, mobile: 1.06157, email: 5.30786 | aadhaar: 0.300015, pan: 0, mobile: 0.20001, email: 1.00005 | 2123.14 | 265.393 | MILU-1.5 test | 0.198184 | 11.8563 | 95386 | 19990725 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| hi | 1713c5db48aae18e398968bb95eff5daebf6d7234cf3cb534275b3bbe9dea0b3 | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-22 | 20000000 |
| bn | 006a4eef6c3327e8346e37e74eb7a045ba4148d6b5f5d3b43b47a7972350b14b | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-22 | 20000000 |
| te | 85ade81d745361f2db998c6328ae732c8c0ebd44e53a20e82918e74241f0c548 | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-22 | 20000000 |
| kn | 2694f940be5fcea75a97c726fb0e09669ae0c8144fbf00e028c436b661e3e927 | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-22 | 20000000 |

Older definitions (hi, bn, te, kn): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).

Not sampled, mr: pending: not reached in this run

Not sampled, ta: pending: not reached in this run

Not sampled, gu: pending: not reached in this run

Not sampled, ur: pending: not reached in this run

Not sampled, or: pending: not reached in this run

Not sampled, ml: pending: not reached in this run

Not sampled, pa: pending: not reached in this run

Not sampled, as: pending: not reached in this run
