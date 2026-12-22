# Pralekha

| Field | Value |
|---|---|
| Licence | CC-BY-4.0 |
| Gated | no |
| Origin | human |
| Stages | PT, SFT |
| Status | green |
| Course reference | none |
| Languages | hi, bn, ta, te, mr, ur, gu, kn, ml, pa, or, en |
| Hugging Face id | ai4bharat/Pralekha |
| URL | https://huggingface.co/datasets/ai4bharat/Pralekha |

## Why

Document-aligned human translations. Origin looks like PIB (unverified), so it carries the government view.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `ai4bharat/Pralekha`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hi | 5623 | 19997559 | 3556 | 0.976845 | 0.0419705 | 0.0476614 | aadhaar: 0, pan: 0, mobile: 4.44603, email: 5.33523 | aadhaar: 0, pan: 0, mobile: 1.25015, email: 1.50018 | 0 | 0 | none | 0.107349 | 10.188 | 97039 | 19009109 |
| mr | 6935 | 19999188 | 2884 | 0.951726 | 0.0819034 | 0.0860851 | aadhaar: 0, pan: 0, mobile: 4.18169, email: 6.20043 | aadhaar: 0, pan: 0, mobile: 1.45006, email: 2.15009 | 0 | 0 | none | 0.198066 | 11.9402 | 98144 | 18223443 |
| gu | 6109 | 19989918 | 3272 | 0.95225 | 0.14405 | 0.158127 | aadhaar: 0, pan: 0, mobile: 4.41971, email: 5.40187 | aadhaar: 0, pan: 0, mobile: 1.35068, email: 1.65083 | 0 | 0 | none | 0.17427 | 11.5388 | 99363 | 16986316 |

| lang | manifest_sha256 | revision | sample_date |
|---|---|---|---|
| hi | f0707284a215ea87ed57314fded7d07c0f654a9e4c1f1bf5a9f1567aa8412ad4 | 4c16a270141891dd5c3e98f6f4f207f11bd11236 | 2026-12-22 |
| mr | 8cc21d4fe7cc3a25335c9124ef9b955aef50c86d10fcf7981b55a1bb81ac5d69 | 4c16a270141891dd5c3e98f6f4f207f11bd11236 | 2026-12-22 |
| gu | 3072f77a333be4c0a9efd3eec5d401d76081bf4a57827eb87627e0b823013b9f | 4c16a270141891dd5c3e98f6f4f207f11bd11236 | 2026-12-22 |

Not sampled, bn: pending: not reached in this run

Not sampled, te: pending: not reached in this run

Not sampled, ta: pending: not reached in this run

Not sampled, ur: pending: not reached in this run

Not sampled, kn: pending: not reached in this run

Not sampled, or: pending: not reached in this run

Not sampled, ml: pending: not reached in this run

Not sampled, pa: pending: not reached in this run

Not sampled, en: pending: not reached in this run
