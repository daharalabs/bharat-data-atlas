# Sangraha (synthetic)

| Field | Value |
|---|---|
| Licence | CC-BY-4.0 |
| Gated | no |
| Origin | translated |
| Stages | PT |
| Status | green |
| Course reference | transcript L446-457, 525; lesson §8; widgets 5, 6, 10, 11, 14 |
| Languages | hi, bn, ta, te, mr, ur, gu, kn, ml, pa, or, as, ne, sa |
| Hugging Face id | ai4bharat/sangraha |
| URL | https://huggingface.co/datasets/ai4bharat/sangraha |

## Why

About 65% of Sangraha's tokens. It is translated English Wikimedia, so it carries no India-first viewpoint.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `ai4bharat/sangraha`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hi | 6603 | 19981077 | 3026 | 0.998079 | 0 | 0.000908678 | aadhaar: 0, pan: 0, mobile: 0.151446, email: 0 | aadhaar: 0, pan: 0, mobile: 0.0500474, email: 0 | 2877.48 | 454.339 | Belebele hi/bn/ta/te | 0.12046 | 10.1548 | 100000 | 19929680 |
| bn | 6631 | 19999041 | 3016 | 0.998535 | 0.000754034 | 0.00482582 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 4222.59 | 301.614 | MILU-1.5 test | 0.18504 | 11.7202 | 100000 | 19987395 |
| mr | 6344 | 19998242 | 3152 | 0.99892 | 0.000472888 | 0.00457125 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 4413.62 | 315.259 | MILU-1.5 test | 0.23999 | 12.2152 | 100000 | 19989350 |
| te | 6028 | 19982125 | 3315 | 0.99747 | 0.00066357 | 0.00348374 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 0 | 0 | none | 0.25913 | 12.6403 | 100000 | 19977335 |
| ta | 4415 | 19982411 | 4526 | 0.996661 | 0.000226501 | 0.0011325 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 0 | 0 | none | 0.26958 | 12.68 | 100000 | 19981026 |
| gu | 5608 | 19997897 | 3566 | 0.998387 | 0.000891583 | 0.00178317 | aadhaar: 0, pan: 0, mobile: 0.178317, email: 0 | aadhaar: 0, pan: 0, mobile: 0.0500053, email: 0 | 178.317 | 178.317 | MILU-1.5 test | 0.19945 | 11.6411 | 100000 | 19994683 |
| ur | 5649 | 19769634 | 3500 | 0.997265 | 0.000354045 | 0.00407152 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 0 | 0 | none | 0.09395 | 9.8888 | 100000 | 19763693 |
| kn | 5275 | 19998956 | 3791 | 0.997305 | 0.00056872 | 0.00379147 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 2654.03 | 189.573 | MILU-1.5 test | 0.29642 | 12.9044 | 100000 | 19993625 |
| or | 6126 | 19999559 | 3265 | 0.998618 | 0.000979432 | 0.00359125 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 18282.7 | 1305.91 | MILU-1.5 test | 0.176687 | 11.5746 | 98802 | 19988331 |
| ml | 6011 | 19983585 | 3325 | 0.99898 | 0.00182998 | 0.00682083 | aadhaar: 0, pan: 0, mobile: 0.166362, email: 0 | aadhaar: 0, pan: 0, mobile: 0.0500411, email: 0 | 0 | 0 | none | 0.33906 | 13.3559 | 100000 | 19975439 |
| pa | 5918 | 19998566 | 3379 | 0.997904 | 0 | 0.00337952 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 23656.6 | 1689.76 | MILU-1.5 test | 0.11378 | 10.1913 | 100000 | 19982801 |
| as | 6062 | 19993334 | 3298 | 0.998833 | 0.000329924 | 0.00395909 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 2309.47 | 164.962 | MILU-1.5 test | 0.19024 | 11.637 | 100000 | 19987106 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| hi | c8561214c8eb2954d2b4677b6aded7da20656bee480e5692f12f42a2c4897e08 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| bn | e60bb3266b4988fe671b64d6ba2ec4699b49464f98a5b27471f2e799aa3eee0d | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| mr | f423c4f4d477864218b38c757bf2454fc12741fe5892cd84ec4b01658aa2003c | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| te | 67d1e8dc00ca10903ee21012034be374562d12e88f278a1c4b0ccd52d69cd0a1 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| ta | 03f47c15c9e00e5fbff7360523f77c027de736c0b04f024d45b71740ede86deb | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| gu | cc613a0b79fb24ea14843a9e381de76ab03c07f8be75ec46a6105b834e9f6af6 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| ur | a545ca43bdb3308736fe717e643eef74ea9c2a6393548b557e64a01aafb4c8a7 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| kn | 50e12fed3c2e6794bfc8892aa80c678de86bfd43345e8dca5ae863976fec8217 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| or | 011f190da94c3006d856fdb38040000fe659a47361f6859127cf727e6697668c | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| ml | 38d058a27fdd1cab27304c99251ae364dd6caa57b51f222289e2e30e99491e56 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| pa | a586998af93670c58924fde9f788c456ffdc6c43ddc69e480b0bc3e222db1260 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| as | 7b0b247049091a26506f1a7e8803269441569de858c55ca09cd4cc0c1216ed16 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |

Older definitions (hi, bn, mr, te, ta, gu, ur, kn, or, ml, pa, as): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
