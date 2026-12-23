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

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `ai4bharat/Pralekha`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22, 2026-12-23.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hi | 5623 | 19997559 | 3556 | 0.976845 | 0.0419705 | 0.0476614 | aadhaar: 0, pan: 0, mobile: 4.44603, email: 5.33523 | aadhaar: 0, pan: 0, mobile: 1.25015, email: 1.50018 | 0 | 0 | none | 0.10619 | 10.1998 | 100000 | 19009109 |
| bn | 7495 | 19998130 | 2668 | 0.980769 | 0.12475 | 0.12982 | aadhaar: 0, pan: 0, mobile: 2.53502, email: 1.73449 | aadhaar: 0, pan: 0, mobile: 0.950089, email: 0.650061 | 0 | 0 | none | 0.16072 | 11.6461 | 100000 | 17235880 |
| mr | 6935 | 19999188 | 2884 | 0.951726 | 0.0819034 | 0.0860851 | aadhaar: 0, pan: 0, mobile: 4.18169, email: 6.20043 | aadhaar: 0, pan: 0, mobile: 1.45006, email: 2.15009 | 0 | 0 | none | 0.19836 | 11.9639 | 100000 | 18223443 |
| te | 6130 | 19998346 | 3262 | 0.985008 | 0.0908646 | 0.100816 | aadhaar: 0, pan: 0, mobile: 2.77325, email: 3.75204 | aadhaar: 0, pan: 0, mobile: 0.85007, email: 1.1501 | 0 | 0 | none | 0.2276 | 12.4931 | 100000 | 17923032 |
| ta | 8926 | 19997992 | 2240 | 0.976863 | 0.0922026 | 0.0998207 | aadhaar: 0, pan: 0, mobile: 4.36926, email: 4.25723 | aadhaar: 0, pan: 0, mobile: 1.9502, email: 1.90019 | 0 | 0 | none | 0.24407 | 12.5858 | 100000 | 17844212 |
| gu | 6109 | 19989918 | 3272 | 0.95225 | 0.14405 | 0.158127 | aadhaar: 0, pan: 0, mobile: 4.41971, email: 5.40187 | aadhaar: 0, pan: 0, mobile: 1.35068, email: 1.65083 | 0 | 0 | none | 0.17381 | 11.5412 | 100000 | 16986316 |
| ur | 6136 | 19997008 | 3259 | 0.958991 | 0.0399283 | 0.0428618 | aadhaar: 0, pan: 0, mobile: 1.7927, email: 2.44459 | aadhaar: 0, pan: 0, mobile: 0.550082, email: 0.750112 | 0 | 0 | none | 0.11022 | 10.3083 | 100000 | 19211103 |
| kn | 5554 | 19998956 | 3601 | 0.983619 | 0.137739 | 0.152323 | aadhaar: 0, pan: 0, mobile: 3.60101, email: 2.88081 | aadhaar: 0, pan: 0, mobile: 1.00005, email: 0.800042 | 0 | 0 | none | 0.24326 | 12.4372 | 100000 | 16844380 |
| or | 5937 | 19998630 | 3368 | 0.978535 | 0.14536 | 0.15715 | aadhaar: 0, pan: 0, mobile: 2.35809, email: 1.51592 | aadhaar: 0, pan: 0, mobile: 0.700048, email: 0.450031 | 0 | 0 | none | 0.15715 | 11.5687 | 100000 | 16811464 |
| ml | 6976 | 19997735 | 2867 | 0.968993 | 0.119839 | 0.129157 | aadhaar: 1.00344, pan: 0, mobile: 21.9323, email: 4.15711 | aadhaar: 0.35004, pan: 0, mobile: 7.65087, email: 1.45016 | 0 | 0 | none | 0.31149 | 13.165 | 100000 | 17596982 |
| pa | 5932 | 19999434 | 3371 | 0.964629 | 0.0923803 | 0.0981119 | aadhaar: 0, pan: 0, mobile: 1.51719, email: 3.03439 | aadhaar: 0, pan: 0, mobile: 0.450013, email: 0.900025 | 0 | 0 | none | 0.11408 | 10.3497 | 100000 | 18127847 |
| en | 5730 | 19999436 | 3490 | 0.998563 | 0.030192 | 0.0340314 | aadhaar: 0, pan: 0, mobile: 9.07504, email: 4.71204 | aadhaar: 0, pan: 0, mobile: 2.60007, email: 1.35004 | 9249.56 | 872.6 | MILU-1.5 test | 0.12087 | 10.3564 | 100000 | 19290340 |

| lang | manifest_sha256 | revision | sample_date | max_chars | reader | audit_version |
|---|---|---|---|---|---|---|
| hi | f0707284a215ea87ed57314fded7d07c0f654a9e4c1f1bf5a9f1567aa8412ad4 | 4c16a270141891dd5c3e98f6f4f207f11bd11236 | 2026-12-22 | 20000000 | n/a | 2 |
| bn | ae302a60c67ea830c2b84fa675ef1354495abf75b8fe39d65a442dab4214b3f6 | 4c16a270141891dd5c3e98f6f4f207f11bd11236 | 2026-12-22 | 20000000 | n/a | 2 |
| mr | 8cc21d4fe7cc3a25335c9124ef9b955aef50c86d10fcf7981b55a1bb81ac5d69 | 4c16a270141891dd5c3e98f6f4f207f11bd11236 | 2026-12-22 | 20000000 | n/a | 2 |
| te | 58e382142d760d2c07691bb2d05a75639dac4cc98a524b8019b58d3cbab42f1f | 4c16a270141891dd5c3e98f6f4f207f11bd11236 | 2026-12-22 | 20000000 | n/a | 2 |
| ta | da79456151b9279d4be2bb67b65589164dd45c3ed57c728b235273d8fdee1779 | 4c16a270141891dd5c3e98f6f4f207f11bd11236 | 2026-12-22 | 20000000 | n/a | 2 |
| gu | 3072f77a333be4c0a9efd3eec5d401d76081bf4a57827eb87627e0b823013b9f | 4c16a270141891dd5c3e98f6f4f207f11bd11236 | 2026-12-22 | 20000000 | n/a | 2 |
| ur | 34975e352d12e3c9c988b123710d3bd98d760dbd60e3480042555e768aff0fac | 4c16a270141891dd5c3e98f6f4f207f11bd11236 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| kn | 7da5d153d7e52223ab0f44dea7ed593f00abfe92e5909c1eafb02f732899ad66 | 4c16a270141891dd5c3e98f6f4f207f11bd11236 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| or | 06ee3a6fbee61f4267a5bd25bc755188600f1c00750a5f3e45c2c37a7109922e | 4c16a270141891dd5c3e98f6f4f207f11bd11236 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| ml | 10d6785917a9806bf22ba0c8e3975ed321fa1ba59c9221a8a953c18e44840f6d | 4c16a270141891dd5c3e98f6f4f207f11bd11236 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| pa | 789d4d7df17e370d21cea66768bea0d69aa23f48e87014d6b1e4f42afbcc8859 | 4c16a270141891dd5c3e98f6f4f207f11bd11236 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| en | 7b23e658462e86d5261a97ed2bd70749fad44aa5197c11742018d048ead1d544 | 4c16a270141891dd5c3e98f6f4f207f11bd11236 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
