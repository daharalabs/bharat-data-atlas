# IndicCorp v2

| Field | Value |
|---|---|
| Licence | CC0-1.0 |
| Gated | no |
| Origin | human |
| Stages | PT |
| Status | green |
| Course reference | transcript L67, 261, 525; widgets 6, 11, 22 |
| Languages | hi, bn, ta, te, mr, ur, gu, kn, ml, pa, or, as, ne, sa |
| Hugging Face id | ai4bharat/IndicCorpV2 |
| URL | https://huggingface.co/datasets/ai4bharat/IndicCorpV2 |

## Why

Large human Indic web and news corpus. CC0 is stated in the card text only, over news copyright, and three Hindi files have identical sizes, so check for duplicates.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `ai4bharat/IndicCorpV2`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22, 2026-12-23.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hi | 68032 | 19999702 | 294 | 0.992018 | 0.00042627 | 0.000543862 | aadhaar: 0, pan: 0, mobile: 0.764346, email: 0.132291 | aadhaar: 0, pan: 0, mobile: 2.60004, email: 0.450007 | 0 | 0 | none | 0.14614 | 10.5653 | 100000 | 19997565 |
| bn | 67088 | 19999905 | 298 | 0.993333 | 0.00961424 | 0.00970367 | aadhaar: 0, pan: 0, mobile: 0.119246, email: 0.208681 | aadhaar: 0, pan: 0, mobile: 0.400002, email: 0.700003 | 0 | 0 | none | 0.23027 | 12.4464 | 100000 | 19989031 |
| mr | 70261 | 19999958 | 285 | 0.99528 | 0.00462561 | 0.00515222 | aadhaar: 0, pan: 0, mobile: 0.313118, email: 0.0711632 | aadhaar: 0, pan: 0, mobile: 1.1, email: 0.250001 | 0 | 0 | none | 0.28395 | 12.7058 | 100000 | 19957553 |
| te | 72771 | 19999697 | 275 | 0.996179 | 0.0429017 | 0.0441522 | aadhaar: 0, pan: 0, mobile: 0.453477, email: 0.109934 | aadhaar: 0, pan: 0, mobile: 1.65002, email: 0.400006 | 0 | 0 | none | 0.33255 | 13.3646 | 100000 | 19823417 |
| ta | 65683 | 19988516 | 304 | 0.989941 | 0.0221062 | 0.0224259 | aadhaar: 0, pan: 0.0152246, mobile: 0.243594, email: 0.213145 | aadhaar: 0, pan: 0.0500287, mobile: 0.80046, email: 0.700402 | 0 | 0 | none | 0.38905 | 13.7767 | 100000 | 19939112 |
| gu | 80271 | 19999769 | 249 | 0.99466 | 0.000361276 | 0.000647806 | aadhaar: 0, pan: 0, mobile: 0.485854, email: 0.11212 | aadhaar: 0, pan: 0, mobile: 1.95002, email: 0.450005 | 0 | 0 | none | 0.25296 | 12.1035 | 100000 | 19987812 |
| ur | 56083 | 19995747 | 357 | 0.994383 | 0.00467165 | 0.00583064 | aadhaar: 0, pan: 0, mobile: 0.0534921, email: 0.160476 | aadhaar: 0, pan: 0, mobile: 0.150032, email: 0.450096 | 0 | 0 | none | 0.14479 | 10.5904 | 100000 | 19951905 |
| kn | 92964 | 19999915 | 215 | 0.997715 | 0.00124779 | 0.00139839 | aadhaar: 0, pan: 0, mobile: 1.46293, email: 0.0322706 | aadhaar: 0, pan: 0, mobile: 6.80003, email: 0.150001 | 0 | 0 | none | 0.36835 | 13.6028 | 100000 | 19990375 |
| or | 113992 | 19999270 | 175 | 0.99742 | 0.00217559 | 0.00893922 | aadhaar: 0, pan: 0, mobile: 0.0789529, email: 0.0263176 | aadhaar: 0, pan: 0, mobile: 0.450016, email: 0.150005 | 8.77255 | 8.77255 | MILU-1.5 test | 0.21656 | 12.1067 | 100000 | 19793131 |
| ml | 69055 | 19999729 | 290 | 0.997439 | 0.00125987 | 0.00137572 | aadhaar: 0.0144812, pan: 0, mobile: 1.31779, email: 0.173775 | aadhaar: 0.0500007, pan: 0, mobile: 4.55006, email: 0.600008 | 0 | 0 | none | 0.47357 | 14.3494 | 100000 | 19995927 |
| pa | 74164 | 19999921 | 270 | 0.99505 | 0.00182029 | 0.00207648 | aadhaar: 0, pan: 0, mobile: 0.229222, email: 0.0809018 | aadhaar: 0, pan: 0, mobile: 0.850003, email: 0.300001 | 0 | 0 | none | 0.15181 | 10.7117 | 100000 | 19991646 |
| as | 75503 | 19999868 | 265 | 0.995021 | 0.00801293 | 0.00878111 | aadhaar: 0, pan: 0.0132445, mobile: 0.317868, email: 0.0927115 | aadhaar: 0, pan: 0.0500003, mobile: 1.20001, email: 0.350002 | 0 | 0 | none | 0.24555 | 12.516 | 100000 | 19944807 |

| lang | manifest_sha256 | revision | sample_date | max_chars | reader | audit_version |
|---|---|---|---|---|---|---|
| hi | 786f988a2273f86821a3bc9689db5719d244e37c0fee9560a6e029c6acb7e0b0 | 2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f | 2026-12-23 | 20000000 | text-lines/1 | 2 |
| bn | 3aad212e49be0471fa79d7f8e37514c0de584daa7efa11f321b6f9b7f453b263 | 2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f | 2026-12-22 | 20000000 | datasets text loader (older reader) | 2 |
| mr | 98401f4aace44bce67aff7fd157b1e7e2e18be3fe1ee7f5bbf290cc54f54c2ab | 2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f | 2026-12-22 | 20000000 | datasets text loader (older reader) | 2 |
| te | 58a8b5bbd1d3c5207ff7b09cb60fbdff66eb9191a379798c9bf2e83987bae599 | 2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f | 2026-12-22 | 20000000 | datasets text loader (older reader) | 2 |
| ta | 58231cef0d689ac9573ee1ea47c1bdd92273ec12909d978e80071e0871c605af | 2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f | 2026-12-22 | 20000000 | datasets text loader (older reader) | 2 |
| gu | 7d9c532e36a53bdba251ee09d2f25caf9bed0a38a4f50f8718ca8789b79ef419 | 2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f | 2026-12-22 | 20000000 | datasets text loader (older reader) | 2 |
| ur | d2e4798cac07b96d6aff4b0a66d4e9d8ab2f6e9fb76158d93e19a2dee76d676f | 2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f | 2026-12-22 | 20000000 | datasets text loader (older reader) | 2 |
| kn | 43ec5672ac6cbb310ecf6ac014442c700eddde2f7459049b3a42466bb44f001f | 2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f | 2026-12-22 | 20000000 | datasets text loader (older reader) | 2 |
| or | 16719b6be385ee4cba228d81d5a6e8e09453406ff4a30cbd66324a93d5798c52 | 2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f | 2026-12-22 | 20000000 | datasets text loader (older reader) | 2 |
| ml | 06dccf6558050d4cac771dd9f5d41a5c6c57e312e115835ab26d933217bca4de | 2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f | 2026-12-22 | 20000000 | datasets text loader (older reader) | 2 |
| pa | 19d4bb833c3be6bbfde83149a9cd0f87bf88b7750e9b763ebf0e94a7486609f5 | 2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f | 2026-12-22 | 20000000 | datasets text loader (older reader) | 2 |
| as | a58d55c8b03d294bfba12b392a6024f858862a9b1c2a48656d5ddbe593c17cc1 | 2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f | 2026-12-22 | 20000000 | datasets text loader (older reader) | 2 |

Sampled with an older text reader (bn, mr, te, ta, gu, ur, kn, or, ml, pa, as): the sampler now decodes text files itself, so a new sample may hold different documents.
