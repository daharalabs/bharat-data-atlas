# Sangraha (verified)

| Field | Value |
|---|---|
| Licence | CC-BY-4.0 |
| Gated | no |
| Origin | human |
| Stages | PT, MID |
| Status | green |
| Course reference | transcript L446-457, 525; lesson §8; widgets 5, 6, 10, 11, 14 |
| Languages | hi, bn, ta, te, mr, ur, gu, kn, ml, pa, or, as, ne, sa, ks, en |
| Hugging Face id | ai4bharat/sangraha |
| URL | https://huggingface.co/datasets/ai4bharat/sangraha |

## Why

The largest verified Indic source found, and open. It includes OCR, speech transcripts and English, and also has small mai, gom, mni, brx, sat and doi parts.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `ai4bharat/sangraha`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hi | 8969 | 19998298 | 2230 | 0.979554 | 0.0171703 | 0.0189542 | aadhaar: 0, pan: 0, mobile: 3.23336, email: 0.445981 | aadhaar: 0, pan: 0, mobile: 1.45012, email: 0.200017 | 0 | 0 | none | 0.14694 | 10.6543 | 100000 | 19687860 |
| bn | 7876 | 19997111 | 2539 | 0.985991 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 0.253936, email: 1.14271 | aadhaar: 0, pan: 0, mobile: 0.100014, email: 0.450065 | 0 | 0 | none | 0.24906 | 12.6132 | 100000 | 19997111 |
| mr | 9375 | 19999410 | 2133 | 0.979522 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 4.69333, email: 0.853333 | aadhaar: 0, pan: 0, mobile: 2.20006, email: 0.400012 | 0 | 0 | none | 0.2622 | 12.6562 | 100000 | 19999410 |
| te | 9892 | 19999592 | 2022 | 0.979886 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 2.32511, email: 0.404367 | aadhaar: 0, pan: 0, mobile: 1.15002, email: 0.200004 | 1415.29 | 101.092 | MILU-1.5 test | 0.38806 | 13.7996 | 100000 | 19991598 |
| ta | 7767 | 19998926 | 2575 | 0.980481 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 2.3175, email: 1.545 | aadhaar: 0, pan: 0, mobile: 0.900048, email: 0.600032 | 0 | 0 | none | 0.36066 | 13.6561 | 100000 | 19998926 |
| gu | 8168 | 19999580 | 2449 | 0.980353 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 2.08129, email: 1.83643 | aadhaar: 0, pan: 0, mobile: 0.850018, email: 0.750016 | 0 | 0 | none | 0.25658 | 12.1073 | 100000 | 19999580 |
| ur | 7435 | 19999727 | 2690 | 0.990709 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 1.21049, email: 0 | aadhaar: 0, pan: 0, mobile: 0.450006, email: 0 | 0 | 0 | none | 0.17063 | 10.8541 | 100000 | 19999727 |
| kn | 9575 | 19999912 | 2089 | 0.968834 | 0 | 0 | aadhaar: 0.104439, pan: 0, mobile: 10.1305, email: 0.626632 | aadhaar: 0.0500002, pan: 0, mobile: 4.85002, email: 0.300001 | 0 | 0 | none | 0.34705 | 13.5147 | 100000 | 19999912 |
| or | 10601 | 19999886 | 1887 | 0.987894 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 1.2263, email: 44.6184 | aadhaar: 0, pan: 0, mobile: 0.650004, email: 23.6501 | 0 | 0 | none | 0.25718 | 12.6803 | 100000 | 19999886 |
| ml | 10664 | 19999703 | 1875 | 0.989162 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 4.2198, email: 0.375094 | aadhaar: 0, pan: 0, mobile: 2.25003, email: 0.200003 | 0 | 0 | none | 0.40937 | 13.9988 | 100000 | 19999703 |
| pa | 8365 | 19999184 | 2391 | 0.977265 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 1.43455, email: 1.91273 | aadhaar: 0, pan: 0, mobile: 0.600024, email: 0.800033 | 0 | 0 | none | 0.15259 | 10.7953 | 100000 | 19999184 |
| as | 7032 | 19995407 | 2843 | 0.923268 | 0 | 0 | aadhaar: 0.284414, pan: 0, mobile: 1.84869, email: 2.84414 | aadhaar: 0.100023, pan: 0, mobile: 0.650149, email: 1.00023 | 142.207 | 142.207 | MILU-1.5 test | 0.28105 | 12.8996 | 100000 | 19994222 |
| en | 7373 | 19990942 | 2711 | 0.996146 | 0 | 0.00027126 | aadhaar: 0, pan: 0, mobile: 1.89882, email: 4.20453 | aadhaar: 0, pan: 0, mobile: 0.700317, email: 1.5507 | 7595.28 | 678.15 | IndicQuest-v2, MILU-1.5 test | 0.15163 | 10.7092 | 100000 | 19882567 |

| lang | manifest_sha256 | revision | sample_date | max_chars | audit_version |
|---|---|---|---|---|---|
| hi | 84360cc4f3ad7a4156312edaf5d23740c0d77c5caca0bbff3298a9e3c8b729b7 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 | 2 |
| bn | d1bf517a1d58fdd397befc555e9f999e5ab11f319ade5ea42720136b48157266 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 | 2 |
| mr | 414969c7cd76986f5ffdae7eb230385573c3845c57d124b993697827fe0c0d34 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 | 2 |
| te | 3dc87c77b920bcff515ff3771a485c727d2347c33c3f044f0e77d7e4b0a71a64 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 | 2 |
| ta | ea78137603692bce89c5456a25f275c9eb2765a1c2a9d56b895db2304a7431b1 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 | 2 |
| gu | f3dec0ce187c3d93824ea847fd5d0fa59589d1e186e2885155351ad5af764943 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 | 2 |
| ur | 0360217d52c3f91e249f3d83fb618af165055cf171b9e8c47a054f51bf03f949 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 | 2 |
| kn | 24224ebb42955b0d792c79777ecfb8d50ca893fa62759577c39fd2e9eaafdf56 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 | 2 |
| or | 9ce3129770713042a1bd243bb488cd2f1c3473c263fd1221f55034d3f042791a | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 | 2 |
| ml | 3ef64e539efeb13c64f7fb54a3fc39d4309a7d6152485bbef2b1ca1944de62a8 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 | 2 |
| pa | fad055118ed5cba2b3bdb23770d36fbaff82819f18eb8be4cae201a50f809a07 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 | 2 |
| as | 75fc5267477392b328d3a2ecce34fac1bc442921fe7a650573d0318368cdafda | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 | 2 |
| en | 0c6108f947eacac1481f0bf958fd44d32c68404f6e4da1700ca9a16ab9c13666 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 | 2 |
