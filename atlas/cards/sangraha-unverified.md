# Sangraha (unverified)

| Field | Value |
|---|---|
| Licence | CC-BY-4.0 |
| Gated | no |
| Origin | human |
| Stages | PT |
| Status | green |
| Course reference | transcript L446-457, 525; lesson §8; widgets 5, 6, 10, 11, 14 |
| Languages | hi, bn, ta, ur, te, mr, gu |
| Hugging Face id | ai4bharat/sangraha |
| URL | https://huggingface.co/datasets/ai4bharat/sangraha |

## Why

Extra human Indic web text, mostly Hindi and Bengali. It is unverified, so it needs filtering first.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `ai4bharat/sangraha`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hi | 7727 | 19999675 | 2588 | 0.978057 | 0 | 0.000129416 | aadhaar: 0, pan: 0, mobile: 5.5649, email: 4.91782 | aadhaar: 0, pan: 0, mobile: 2.15003, email: 1.90003 | 1682.41 | 258.833 | MILU-1.5 test | 0.13095 | 10.4483 | 100000 | 19905142 |
| bn | 9516 | 19999712 | 2102 | 0.990779 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 0.420345, email: 4.30853 | aadhaar: 0, pan: 0, mobile: 0.200003, email: 2.05003 | 0 | 0 | none | 0.2133 | 12.318 | 100000 | 19999712 |
| mr | 8568 | 19999795 | 2334 | 0.98747 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 3.15126, email: 2.56769 | aadhaar: 0, pan: 0, mobile: 1.35001, email: 1.10001 | 0 | 0 | none | 0.26124 | 12.669 | 100000 | 19999795 |
| te | 8062 | 19999272 | 2481 | 0.96898 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 3.22501, email: 3.72116 | aadhaar: 0, pan: 0, mobile: 1.30005, email: 1.50005 | 1736.54 | 124.039 | MILU-1.5 test | 0.33947 | 13.4952 | 100000 | 19996742 |
| ta | 6888 | 19999136 | 2903 | 0.978161 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 4.3554, email: 9.4367 | aadhaar: 0, pan: 0, mobile: 1.50006, email: 3.25014 | 0 | 0 | none | 0.35833 | 13.5927 | 100000 | 19999136 |
| gu | 8384 | 19998778 | 2385 | 0.976154 | 0 | 0 | aadhaar: 0.119275, pan: 0, mobile: 3.45897, email: 5.96374 | aadhaar: 0.0500031, pan: 0, mobile: 1.45009, email: 2.50015 | 0 | 0 | none | 0.22221 | 11.8382 | 100000 | 19998778 |
| ur | 6081 | 19998000 | 3289 | 0.993641 | 0 | 0 | aadhaar: 0, pan: 0.164447, mobile: 0.164447, email: 0 | aadhaar: 0, pan: 0.050005, mobile: 0.050005, email: 0 | 0 | 0 | none | 0.120467 | 10.2798 | 97363 | 19998000 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| hi | 7d49e05fff32571d81c09222595fc1a61dbc3e5152e126487eb717ab02826df3 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| bn | 21a889e56b21d69546290e3cd1c6da251583801f71a91817de45cd220b64c0ea | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| mr | 040edf912e53292140f3c4760902d02993bf9cd1a6d109bd386839ca68d3901b | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| te | a0f64a73d27ca6a011c549d637e813048afe24d3f25c86152c3ace11ac1b28b8 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| ta | 00676c1a14d42cff68ec6aba9075d4db1dfd311788a71e8b452c1d8c44f3bd46 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| gu | dd2877aea375f55cb19a5c8de8a7319d18000a5137e9575fc96a5116b575da7f | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |
| ur | a7cf971e3baed44f405a160291c090665c22b55d60adc569ae1d8dc413254a59 | 8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8 | 2026-12-22 | 20000000 |

Older definitions (hi, bn, mr, te, ta, gu, ur): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
