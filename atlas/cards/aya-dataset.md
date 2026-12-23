# Aya dataset

| Field | Value |
|---|---|
| Licence | Apache-2.0 |
| Gated | no |
| Origin | human |
| Stages | SFT |
| Status | green |
| Course reference | none |
| Languages | hi, bn, mr, te, ta, gu, ur, kn, ml, pa, en |
| Hugging Face id | CohereLabs/aya_dataset |
| URL | https://huggingface.co/datasets/CohereLabs/aya_dataset |

## Why

Human-written instructions, not translations. The Indic share is small.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `CohereLabs/aya_dataset`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-23.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hi | 1153 | 480795 | 417 | 0.995677 | 0.0737207 | 0.129228 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 13876.8 | 1734.61 | Belebele hi/bn/ta/te, FLORES-200 devtest | 0.0992215 | 10.0295 | 92480 | 410687 |
| bn | 1534 | 811330 | 529 | 0.999054 | 0.0325945 | 0.0443286 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 0 | 0 | none | 0.18194 | 11.9619 | 100000 | 787613 |
| mr | 3545 | 910349 | 257 | 0.988743 | 0.0829337 | 0.13653 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 0 | 0 | none | 0.22391 | 12.2504 | 100000 | 795391 |
| te | 8439 | 4508876 | 534 | 0.996976 | 0.0572343 | 0.071454 | aadhaar: 0, pan: 0, mobile: 0.118497, email: 0 | aadhaar: 0, pan: 0, mobile: 0.221785, email: 0 | 0 | 0 | none | 0.35454 | 13.5763 | 100000 | 4201751 |
| ta | 14133 | 12323022 | 872 | 0.998224 | 0.111229 | 0.209297 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 0 | 0 | none | 0.36597 | 13.6365 | 100000 | 9813470 |
| gu | 3989 | 2749019 | 689 | 0.996183 | 0.0882427 | 0.140135 | aadhaar: 0, pan: 0, mobile: 0, email: 0.501379 | aadhaar: 0, pan: 0, mobile: 0, email: 0.727532 | 0 | 0 | none | 0.23354 | 12.0789 | 100000 | 2226960 |
| ur | 654 | 1282146 | 1960 | 0.964324 | 0.0550459 | 0.154434 | aadhaar: 0, pan: 0, mobile: 0, email: 3.0581 | aadhaar: 0, pan: 0, mobile: 0, email: 1.55988 | 0 | 0 | none | 0.11068 | 10.1951 | 100000 | 1131976 |
| kn | 334 | 79701 | 239 | 0.998139 | 0.0898204 | 0.107784 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 0 | 0 | none | 0.455551 | 11.1687 | 9674 | 68649 |
| ml | 1749 | 460523 | 263 | 0.997013 | 0.0937679 | 0.117782 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 0 | 0 | none | 0.403685 | 12.9614 | 46997 | 411758 |
| pa | 6385 | 5723111 | 896 | 0.996163 | 0.0223962 | 0.120439 | aadhaar: 0, pan: 0, mobile: 0.313234, email: 0 | aadhaar: 0, pan: 0, mobile: 0.34946, email: 0 | 0 | 0 | none | 0.1194 | 10.1677 | 100000 | 4483141 |
| en | 3943 | 2045710 | 519 | 0.997615 | 0.078874 | 0.132387 | aadhaar: 0, pan: 0, mobile: 0, email: 8.62288 | aadhaar: 0, pan: 0, mobile: 0, email: 16.6201 | 0 | 0 | none | 0.12803 | 10.5469 | 100000 | 1671134 |

| lang | manifest_sha256 | revision | sample_date | max_chars | reader | audit_version |
|---|---|---|---|---|---|---|
| hi | dced59f75a81fb4af29abd4018c005da048baf7197171bab22567d5952429ffe | f9ea04583f02a8f86404ff6c58bf75fe637df8a2 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| bn | f87e3db9ec20647c04455cdd89f603c841d91cd20e2d777aa538ca63335c8b84 | f9ea04583f02a8f86404ff6c58bf75fe637df8a2 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| mr | 52ee52ad010947e392cc26ca80017718ae230f8cb1921f389f28968bc68871c5 | f9ea04583f02a8f86404ff6c58bf75fe637df8a2 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| te | 68ebc2115cdec90b3c9afa0364c590b2bc590f34b284788f394409b8f721a68e | f9ea04583f02a8f86404ff6c58bf75fe637df8a2 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| ta | a40cb39aa7c1f356eed6e92e79edb4c081b707b05c09afd3221bec799d6a28ae | f9ea04583f02a8f86404ff6c58bf75fe637df8a2 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| gu | 9d63e9d0f61816e4cd3d1d19ae73fe41231b69b767bdbf5543acb53236118b8f | f9ea04583f02a8f86404ff6c58bf75fe637df8a2 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| ur | a725ae61dbac7c163a9a3062db71cd07fa5fa4a3d082d1d9b860e47d0d40e985 | f9ea04583f02a8f86404ff6c58bf75fe637df8a2 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| kn | 97db13c9395ed63d324b0c71f691117925eb14030f4231adc5fd0994a7c0c4dc | f9ea04583f02a8f86404ff6c58bf75fe637df8a2 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| ml | 13900e968cdb6d59ad1da85b0060371c1352d7ad73f38ba2a7ba8e5b3e95a5ad | f9ea04583f02a8f86404ff6c58bf75fe637df8a2 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| pa | ea3f624e0073a50dd59078d86ddeae37af6d1d84b771ebc3cbab65ea494ad8b7 | f9ea04583f02a8f86404ff6c58bf75fe637df8a2 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| en | b1c176a4a5f5e3b260e9ce759c0dc8d2f5585ba5492650b452758c11e728577c | f9ea04583f02a8f86404ff6c58bf75fe637df8a2 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
