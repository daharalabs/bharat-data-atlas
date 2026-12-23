# NuminaMath-CoT

| Field | Value |
|---|---|
| Licence | Apache-2.0 |
| Gated | no |
| Origin | mixed |
| Stages | SFT, RL |
| Status | green |
| Course reference | transcript L689; widgets 16, 22 |
| Languages | en |
| Hugging Face id | project-numina/NuminaMath-CoT |
| URL | https://huggingface.co/datasets/project-numina/NuminaMath-CoT |

## Why

Human maths problems with model solutions (the survey's AI-MO id now redirects here). Watch contest overlap with AIME.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `project-numina/NuminaMath-CoT`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 17183 | 19999693 | 1164 | 0.99883 | 0.000523773 | 0.000581971 | aadhaar: 0.349182, pan: 0, mobile: 1.22214, email: 0 | aadhaar: 0.300005, pan: 0, mobile: 1.05002, email: 0 | 581.971 | 116.394 | MILU-1.5 test | 0.0479177 | 8.81622 | 97730 | 19981798 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| en | 41036a1f92a4ddd3886903240ef0696b57331d9942b76835c1ea4f2b29f71b3d | 9d8d210c9f6a36c8f3cd84045668c9b7800ef517 | 2026-12-22 | 20000000 |

Older definitions (en): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
