# Wikipedia

| Field | Value |
|---|---|
| Licence | CC-BY-SA-3.0 |
| Gated | no |
| Origin | human |
| Stages | PT, MID |
| Status | amber |
| Course reference | transcript L39, 457, 577-611, 756; widget 14 |
| Languages | hi, bn, ta, te, mr, ur, gu, kn, ml, pa, or, as, ne, sa, en |
| Hugging Face id | wikimedia/wikipedia |
| URL | https://huggingface.co/datasets/wikimedia/wikipedia |

## Why

Clean human text in every major Indian language. It is share-alike (also GFDL) and feeds many benchmarks; omarkamali/wikipedia-monthly is a fresher build.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `wikimedia/wikipedia`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hi | 7760 | 19999791 | 2577 | 0.972281 | 0.0208763 | 0.0268041 | aadhaar: 0, pan: 0, mobile: 1.80412, email: 0.386598 | aadhaar: 0, pan: 0, mobile: 0.700007, email: 0.150002 | 6056.7 | 644.33 | MILU-1.5 test | 0.161964 | 10.7914 | 99510 | 19936558 |
| bn | 5046 | 19990781 | 3962 | 0.975344 | 0 | 0.000990884 | aadhaar: 0, pan: 0, mobile: 0.396354, email: 0.198177 | aadhaar: 0, pan: 0, mobile: 0.100046, email: 0.0500231 | 396.354 | 198.177 | MILU-1.5 test | 0.22201 | 12.2742 | 100000 | 19935913 |
| mr | 17914 | 19996089 | 1116 | 0.967958 | 0.0372893 | 0.0506308 | aadhaar: 0, pan: 0, mobile: 0.334934, email: 0.614045 | aadhaar: 0, pan: 0, mobile: 0.300059, email: 0.550108 | 0 | 0 | none | 0.293862 | 12.8473 | 99533 | 19906012 |
| te | 6648 | 19995785 | 3008 | 0.981977 | 0.00436221 | 0.00466306 | aadhaar: 0, pan: 0, mobile: 1.50421, email: 0.150421 | aadhaar: 0, pan: 0, mobile: 0.500105, email: 0.0500105 | 0 | 0 | none | 0.306185 | 12.973 | 99492 | 19994546 |
| ta | 7976 | 19995242 | 2507 | 0.966396 | 0.000125376 | 0.000125376 | aadhaar: 0.125376, pan: 0, mobile: 0.250752, email: 0.877633 | aadhaar: 0.0500119, pan: 0, mobile: 0.100024, email: 0.350083 | 3510.53 | 125.376 | MILU-1.5 test | 0.368401 | 13.6284 | 99104 | 19989855 |
| gu | 14363 | 19982650 | 1391 | 0.968842 | 0.00215832 | 0.53046 | aadhaar: 0.0696233, pan: 0, mobile: 1.25322, email: 0.20887 | aadhaar: 0.0500434, pan: 0, mobile: 0.900781, email: 0.15013 | 0 | 0 | none | 0.18916 | 10.8959 | 100000 | 16362674 |
| ur | 7173 | 19910453 | 2776 | 0.976693 | 0.00697058 | 0.00920117 | aadhaar: 0, pan: 0, mobile: 0.139412, email: 0.975882 | aadhaar: 0, pan: 0, mobile: 0.0502249, email: 0.351574 | 0 | 0 | none | 0.125298 | 10.3768 | 99411 | 19904345 |
| kn | 3037 | 19988730 | 6582 | 0.980331 | 0.0724399 | 0.0744155 | aadhaar: 0, pan: 0, mobile: 1.97563, email: 1.97563 | aadhaar: 0, pan: 0, mobile: 0.300169, email: 0.300169 | 3292.72 | 329.272 | MILU-1.5 test | 0.392 | 13.6863 | 100000 | 19978402 |
| or | 12647 | 19997807 | 1581 | 0.942575 | 0.00925121 | 0.0396932 | aadhaar: 0, pan: 0, mobile: 0.790701, email: 0.15814 | aadhaar: 0, pan: 0, mobile: 0.500055, email: 0.100011 | 0 | 0 | none | 0.248822 | 12.3957 | 95064 | 19846977 |
| ml | 5575 | 19999073 | 3587 | 0.968218 | 0.00340807 | 0.00340807 | aadhaar: 0, pan: 0, mobile: 9.50673, email: 0.717489 | aadhaar: 0, pan: 0, mobile: 2.65012, email: 0.200009 | 0 | 0 | none | 0.44066 | 14.1179 | 100000 | 19997550 |
| pa | 16079 | 19998910 | 1244 | 0.954466 | 0.0110081 | 0.143541 | aadhaar: 0.0621929, pan: 0, mobile: 1.18167, email: 0.124386 | aadhaar: 0.0500027, pan: 0, mobile: 0.950052, email: 0.100005 | 870.701 | 62.1929 | MILU-1.5 test | 0.16959 | 10.9588 | 100000 | 19663736 |
| as | 7160 | 19999050 | 2793 | 0.943213 | 0.00027933 | 0.000698324 | aadhaar: 0.27933, pan: 0, mobile: 4.18994, email: 0.27933 | aadhaar: 0.100005, pan: 0, mobile: 1.50007, email: 0.100005 | 1675.98 | 279.33 | MILU-1.5 test | 0.25184 | 12.494 | 100000 | 19965878 |
| en | 4501 | 19999579 | 4443 | 0.999534 | 0 | 0.012886 | aadhaar: 0.222173, pan: 0, mobile: 0, email: 0.222173 | aadhaar: 0.0500011, pan: 0, mobile: 0, email: 0.0500011 | 0 | 0 | none | 0.170758 | 10.9217 | 99474 | 19989911 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| hi | 5d601812c0b0b906d5dfb9edc8c1defb52bd4de0937a81129f1fdca563a08eff | b04c8d1ceb2f5cd4588862100d08de323dccfbaa | 2026-12-22 | 20000000 |
| bn | adea8f2fb2ebaa124a6f3d5529d85fd07e98f002006fdab1018aec120231e155 | b04c8d1ceb2f5cd4588862100d08de323dccfbaa | 2026-12-22 | 20000000 |
| mr | d06054008682ee27f258622722f6d9307719f24f9c3904f216da1e35164e66e9 | b04c8d1ceb2f5cd4588862100d08de323dccfbaa | 2026-12-22 | 20000000 |
| te | 03cebee6cd3189a914aec38a8a211341bde470dd5f21f5ee286f217e40c5b431 | b04c8d1ceb2f5cd4588862100d08de323dccfbaa | 2026-12-22 | 20000000 |
| ta | 3e20169f16914f577dec5ea905778d0a750217184c116c884c9a1c4b8874873a | b04c8d1ceb2f5cd4588862100d08de323dccfbaa | 2026-12-22 | 20000000 |
| gu | 214e803ce32c0497aeff29a686d473d52bf3446af6dce4e78ce6960f39b25ec9 | b04c8d1ceb2f5cd4588862100d08de323dccfbaa | 2026-12-22 | 20000000 |
| ur | 5dbb030b34fe4ab385aa9f3ff47776e0d72d428308e045661543d77aed4fb29e | b04c8d1ceb2f5cd4588862100d08de323dccfbaa | 2026-12-22 | 20000000 |
| kn | ea1a61f2ffbcda0dfc97c8bafbbf0913fb29b7680ad8ce7dc7407b6fdda91e0d | b04c8d1ceb2f5cd4588862100d08de323dccfbaa | 2026-12-22 | 20000000 |
| or | 3527a339bc84e6b9051b9fa206c00655912aa484ee72dbf69a9b1a598ee22ce7 | b04c8d1ceb2f5cd4588862100d08de323dccfbaa | 2026-12-22 | 20000000 |
| ml | 8a7955b551ac3506ff8642372e9e7f16be5d50e807da4f7d90b160315a99a10a | b04c8d1ceb2f5cd4588862100d08de323dccfbaa | 2026-12-22 | 20000000 |
| pa | 4f2e37b201ccbc2179e07078ca1af39065217838ec543a3dcc6e7aa901d485a6 | b04c8d1ceb2f5cd4588862100d08de323dccfbaa | 2026-12-22 | 20000000 |
| as | a07e75afa9d30324f74cda5a2904292418074d969fb0acfee9cbaa8b86708f06 | b04c8d1ceb2f5cd4588862100d08de323dccfbaa | 2026-12-22 | 20000000 |
| en | 9ae93cc04b4d45f4adfc1fc1425038519fea88e2987c970449c642aca73745de | b04c8d1ceb2f5cd4588862100d08de323dccfbaa | 2026-12-22 | 20000000 |

Older definitions (hi, bn, mr, te, ta, gu, ur, kn, or, ml, pa, as, en): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
