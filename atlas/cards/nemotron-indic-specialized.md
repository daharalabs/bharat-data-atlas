# Nemotron Indic Specialized v1

| Field | Value |
|---|---|
| Licence | LicenseRef-mixed-cc-by-sa-gfdl |
| Gated | no |
| Origin | synthetic |
| Stages | PT, MID |
| Status | amber |
| Course reference | none |
| Languages | hi, bn, ta, te, mr, ur, gu, kn, ml, pa, or, as, ne, sa |
| Hugging Face id | nvidia/Nemotron-Pretraining-Indic-Specialized-v1 |
| URL | https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Indic-Specialized-v1 |

## Why

About 295.8B published tokens of synthetic Indic text, mostly CC-BY-4.0 with share-alike parts. It is translationese and Gemma-derived.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `nvidia/Nemotron-Pretraining-Indic-Specialized-v1`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22, 2026-12-23.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hi | 5517 | 19999707 | 3625 | 0.818631 | 0 | 0 | aadhaar: 0.181258, pan: 0, mobile: 3.62516, email: 4.89396 | aadhaar: 0.0500007, pan: 0, mobile: 1.00001, email: 1.35002 | 725.032 | 181.258 | MILU-1.5 test | 0.08507 | 9.92878 | 100000 | 19992011 |
| bn | 4194 | 19993062 | 4767 | 0.851618 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 2.38436, email: 1.19218 | aadhaar: 0, pan: 0, mobile: 0.500174, email: 0.250087 | 0 | 0 | none | 0.11743 | 10.8879 | 100000 | 19993062 |
| mr | 4058 | 19994486 | 4927 | 0.889401 | 0 | 0 | aadhaar: 0.246427, pan: 0, mobile: 1.47856, email: 4.43568 | aadhaar: 0.0500138, pan: 0, mobile: 0.300083, email: 0.900248 | 0 | 0 | none | 0.16426 | 11.4068 | 100000 | 19994486 |
| te | 2856 | 19993983 | 7001 | 0.922503 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | aadhaar: 0, pan: 0, mobile: 0, email: 0 | 15406.2 | 700.28 | MILU-1.5 test | 0.17359 | 11.7599 | 100000 | 19985555 |
| ta | 3323 | 19982434 | 6013 | 0.873873 | 0 | 0 | aadhaar: 0.300933, pan: 0, mobile: 2.10653, email: 6.31959 | aadhaar: 0.050044, pan: 0, mobile: 0.350308, email: 1.05092 | 0 | 0 | none | 0.17395 | 11.657 | 100000 | 19982434 |
| gu | 4889 | 19998854 | 4091 | 0.792766 | 0 | 0 | aadhaar: 0.204541, pan: 0, mobile: 3.88628, email: 1.0227 | aadhaar: 0.0500029, pan: 0, mobile: 0.950054, email: 0.250014 | 0 | 0 | none | 0.13151 | 10.8754 | 100000 | 19998854 |
| ur | 4394 | 19999964 | 4552 | 0.790211 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 1.82066, email: 1.13792 | aadhaar: 0, pan: 0, mobile: 0.400001, email: 0.25 | 0 | 0 | none | 0.09642 | 10.2142 | 100000 | 19999964 |
| kn | 3768 | 19999017 | 5308 | 0.90748 | 0 | 0 | aadhaar: 1.59236, pan: 0, mobile: 1.06157, email: 5.30786 | aadhaar: 0.300015, pan: 0, mobile: 0.20001, email: 1.00005 | 2123.14 | 265.393 | MILU-1.5 test | 0.19447 | 11.8586 | 100000 | 19990725 |
| or | 4069 | 19997002 | 4914 | 0.833045 | 0 | 0 | aadhaar: 0.491521, pan: 0, mobile: 2.21185, email: 9.58466 | aadhaar: 0.100015, pan: 0, mobile: 0.450067, email: 1.95029 | 0 | 0 | none | 0.11092 | 10.8141 | 100000 | 19997002 |
| ml | 3524 | 19999573 | 5675 | 0.876309 | 0 | 0 | aadhaar: 0.283768, pan: 0, mobile: 2.27015, email: 2.55392 | aadhaar: 0.0500011, pan: 0, mobile: 0.400009, email: 0.45001 | 1986.38 | 567.537 | MILU-1.5 test | 0.19217 | 11.7415 | 100000 | 19982908 |
| pa | 6716 | 19998515 | 2978 | 0.787179 | 0 | 0 | aadhaar: 0, pan: 0, mobile: 4.16915, email: 2.53127 | aadhaar: 0, pan: 0, mobile: 1.4001, email: 0.850063 | 0 | 0 | none | 0.13977 | 10.867 | 100000 | 19998515 |
| as | 2195 | 19999668 | 9111 | 0.855803 | 0 | 0 | aadhaar: 0.911162, pan: 0, mobile: 2.2779, email: 0 | aadhaar: 0.100002, pan: 0, mobile: 0.250004, email: 0 | 0 | 0 | none | 0.08622 | 10.4787 | 100000 | 19999668 |

| lang | manifest_sha256 | revision | sample_date | max_chars | reader | audit_version |
|---|---|---|---|---|---|---|
| hi | 1713c5db48aae18e398968bb95eff5daebf6d7234cf3cb534275b3bbe9dea0b3 | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-22 | 20000000 | n/a | 2 |
| bn | 006a4eef6c3327e8346e37e74eb7a045ba4148d6b5f5d3b43b47a7972350b14b | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-22 | 20000000 | n/a | 2 |
| mr | 4d3478d1c54ca7dfa76b6f3e18ee8e2ae27874d69336262d7456ca559dcccb4f | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| te | 85ade81d745361f2db998c6328ae732c8c0ebd44e53a20e82918e74241f0c548 | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-22 | 20000000 | n/a | 2 |
| ta | b53bf0a9eed13a0789cb84cb5b0bff6f9a49bd41c07915dd38a49fbeccf3aa90 | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| gu | 4c4a173a5d6259eee803f6c5c33e6426c7916bc2f8e09b531d2cae5072366db5 | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| ur | 429f8f3205e37d0fb59efe1508590af17ae61535e86287b323d8178bf77c3dad | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| kn | 2694f940be5fcea75a97c726fb0e09669ae0c8144fbf00e028c436b661e3e927 | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-22 | 20000000 | n/a | 2 |
| or | 225bdf5a80bd52866fd723c8c67c3438097e9184783c743036f3bb0add5e9967 | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| ml | 60a39e8a17ad78767b4733ab999bee2f3f2e2c5dbbc57349c922335ce781d5dc | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| pa | 492c585c940d344f2a24c027d6c686c1f507b7ec634d69dbc8a7b5d90639c4c7 | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
| as | eae292478f400011d43fc1d92109faab29e3851a72fbaea3cd290986b764cff7 | 72d7d77ab56569cf0a09069542df42d0a39c6185 | 2026-12-23 | 20000000 | parquet-rows/1 | 2 |
