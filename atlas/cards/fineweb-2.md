# FineWeb-2 (FineWeb family)

| Field | Value |
|---|---|
| Licence | ODC-By-1.0 |
| Gated | no |
| Origin | human |
| Stages | PT |
| Status | green |
| Course reference | transcript L320, 446, 457, 547; widgets 11, 14 |
| Languages | hi, bn, ta, te, mr, ur, gu, kn, ml, pa, or, as, ne |
| Hugging Face id | HuggingFaceFW/fineweb-2 |
| URL | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 |

## Why

Recent human Indic web text with a clear licence (plus Common Crawl terms). It has no English, and language-ID errors are possible.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `HuggingFaceFW/fineweb-2`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hi | 8334 | 19999584 | 2400 | 0.95483 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 9.23926, email: 8.15935 | aadhaar: 0, pan: 0, mobile: 3.85008, email: 3.40007 | 119.99 | 119.99 | MILU-1.5 test | 0.134271 | 10.54 | 99746 | 19986507 |
| bn | 8165 | 19999715 | 2449 | 0.98296 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 0.857318, email: 7.34844 | aadhaar: 0, pan: 0, mobile: 0.350005, email: 3.00004 | 0 | 0 | none | 0.21558 | 12.3976 | 100000 | 19999715 |
| mr | 7412 | 19999354 | 2698 | 0.977176 | 0 | 0 | aadhaar: 0.134916, pan: 0, mobile: 13.6266, email: 20.5073 | aadhaar: 0.0500016, pan: 0, mobile: 5.05016, email: 7.60025 | 0 | 0 | none | 0.295678 | 12.9518 | 99348 | 19999354 |
| te | 5358 | 19999410 | 3733 | 0.972391 | 0 | 0 | aadhaar: 0.186637, pan: 0, mobile: 13.4378, email: 10.4517 | aadhaar: 0.0500015, pan: 0, mobile: 3.60011, email: 2.80008 | 0 | 0 | none | 0.35414 | 13.5312 | 100000 | 19999410 |
| ta | 6318 | 19996836 | 3165 | 0.966103 | 0 | 0 | aadhaar: 0.158278, pan: 0, mobile: 7.75562, email: 9.18012 | aadhaar: 0.0500079, pan: 0, mobile: 2.45039, email: 2.90046 | 0 | 0 | none | 0.37082 | 13.6488 | 100000 | 19996836 |
| gu | 7033 | 19999778 | 2844 | 0.972875 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 8.81558, email: 27.4421 | aadhaar: 0, pan: 0, mobile: 3.10003, email: 9.65011 | 0 | 0 | none | 0.233385 | 11.9213 | 99968 | 19999778 |
| ur | 7715 | 19998507 | 2592 | 0.988755 | 0 | 0 | aadhaar: 0.259235, pan: 0, mobile: 1.94426, email: 5.57356 | aadhaar: 0.100007, pan: 0, mobile: 0.750056, email: 2.15016 | 0 | 0 | none | 0.128758 | 10.4009 | 99714 | 19998507 |
| kn | 7233 | 19972653 | 2761 | 0.979126 | 0 | 0 | aadhaar: 0.138255, pan: 0, mobile: 35.1168, email: 8.0188 | aadhaar: 0.0500685, pan: 0, mobile: 12.7174, email: 2.90397 | 0 | 0 | none | 0.364633 | 13.6538 | 99788 | 19972653 |
| or | 12098 | 19999345 | 1653 | 0.981497 | 0 | 8.26583e-05 | aadhaar: 0, pan: 0, mobile: 7.76988, email: 3.71962 | aadhaar: 0, pan: 0, mobile: 4.70015, email: 2.25007 | 82.6583 | 82.6583 | MILU-1.5 test | 0.216711 | 12.309 | 96788 | 19971250 |
| ml | 7037 | 19987314 | 2840 | 0.977548 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 10.5158, email: 9.23689 | aadhaar: 0, pan: 0, mobile: 3.70235, email: 3.25206 | 0 | 0 | none | 0.448088 | 14.1841 | 99592 | 19987314 |
| pa | 6438 | 19997512 | 3106 | 0.968694 | 0 | 0 | aadhaar: 0.155328, pan: 0, mobile: 10.8729, email: 45.511 | aadhaar: 0.0500062, pan: 0, mobile: 3.50044, email: 14.6518 | 155.328 | 155.328 | MILU-1.5 test | 0.140648 | 10.7236 | 99653 | 19996310 |
| as | 8210 | 19993637 | 2435 | 0.980312 | 0 | 0 | aadhaar: 0, pan: 0.365408, mobile: 5.23752, email: 4.14129 | aadhaar: 0, pan: 0.150048, mobile: 2.15068, email: 1.70054 | 0 | 0 | none | 0.233576 | 12.452 | 99929 | 19993637 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| hi | f0d3625163eef5f3d32c738d992e0f554ff98c5da4b720b7e0dff4c8a8d2a69e | af9c13333eb981300149d5ca60a8e9d659b276b9 | 2026-12-22 | 20000000 |
| bn | 74a5d226749442ca801d2b22f12b889c49fdfddb35f3d5258912e9a18ec1c444 | af9c13333eb981300149d5ca60a8e9d659b276b9 | 2026-12-22 | 20000000 |
| mr | 02e0f38dfa5a57e3c8540acf6bc41ebfb1d183aa89fb57c093109154302efa65 | af9c13333eb981300149d5ca60a8e9d659b276b9 | 2026-12-22 | 20000000 |
| te | 9f9137c85960d49c1f057221ec5bdff3c469bb689f1e3dd2f54671ab893391b0 | af9c13333eb981300149d5ca60a8e9d659b276b9 | 2026-12-22 | 20000000 |
| ta | bf42ae6c049750ea7b56db4e49618c9537e5e122a0ad55b2c61465ba4a9c7385 | af9c13333eb981300149d5ca60a8e9d659b276b9 | 2026-12-22 | 20000000 |
| gu | 80e234c500b1862b15d2b734d674ee887e58706b628acec72bc0ddd948209c12 | af9c13333eb981300149d5ca60a8e9d659b276b9 | 2026-12-22 | 20000000 |
| ur | 2c9eceac8a70d0db4fd6757445260906a2248d3ff44cb60b39e7eba9f0a493db | af9c13333eb981300149d5ca60a8e9d659b276b9 | 2026-12-22 | 20000000 |
| kn | df4362d85a2c56458bf0b7f66135a9361d9835d812ac4d068d3d3a8ff06f7c9f | af9c13333eb981300149d5ca60a8e9d659b276b9 | 2026-12-22 | 20000000 |
| or | 421a6896a3d9d4cc9f659dc8560415e5654ed4cfa0f5db04565c88f4629bda3a | af9c13333eb981300149d5ca60a8e9d659b276b9 | 2026-12-22 | 20000000 |
| ml | aaeb9afcf4af378365f0cd8511622bb1cc5cc3c7effeee82298c8ed99584d61f | af9c13333eb981300149d5ca60a8e9d659b276b9 | 2026-12-22 | 20000000 |
| pa | bb3ed1d848aeb52ab796e55166bb14ab9b329f3bb93b598a929c49192a7e4970 | af9c13333eb981300149d5ca60a8e9d659b276b9 | 2026-12-22 | 20000000 |
| as | d6a737484ec7d63ae169184837dfb6f2176ba07e3eb599ab0e6019031bc47552 | af9c13333eb981300149d5ca60a8e9d659b276b9 | 2026-12-22 | 20000000 |

Older definitions (hi, bn, mr, te, ta, gu, ur, kn, or, ml, pa, as): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
