# Hinglish Everyday Conversations

| Field | Value |
|---|---|
| Licence | MIT |
| Gated | no |
| Origin | synthetic |
| Stages | SFT |
| Status | green |
| Course reference | none |
| Languages | hi, en |
| Hugging Face id | Abhishekcr448/Hinglish-Everyday-Conversations-1M |
| URL | https://huggingface.co/datasets/Abhishekcr448/Hinglish-Everyday-Conversations-1M |

## Why

Romanised Hindi-English chat. Likely synthetic and repetitive, so cap it.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `Abhishekcr448/Hinglish-Everyday-Conversations-1M`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-23.

| lang | docs | chars | mean_doc_chars | top_scripts | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 170369 | 19999963 | 117 | Latin: 0.9999, Devanagari: 0.0001, Arabic: 0 | 0.00933268 | 0.0127488 | aadhaar: 0, pan: 0, mobile: 0.0117392, email: 0 | aadhaar: 0, pan: 0, mobile: 0.1, email: 0 | 0 | 0 | none | 0.04276 | 8.3281 | 100000 | 19935725 |

| lang | manifest_sha256 | revision | sample_date | max_chars | reader | audit_version |
|---|---|---|---|---|---|---|
| all | 11e9b5f4d293d920e2a28b59f179a49fe540610d6a2549507f3e8d3398f3864b | cf040b1b80857c6038eb73ddad441f0b435e02a6 | 2026-12-23 | 20000000 | datasets-5.2.0 | 2 |
