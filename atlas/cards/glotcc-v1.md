# GlotCC V1

| Field | Value |
|---|---|
| Licence | CC0-1.0 |
| Gated | no |
| Origin | human |
| Stages | PT |
| Status | green |
| Course reference | none |
| Languages | hi, bn, mr, te, ta, gu, ur, kn, or, ml, pa, as, en |
| Hugging Face id | cis-lmu/GlotCC-V1 |
| URL | https://huggingface.co/datasets/cis-lmu/GlotCC-V1 |

## Why

Clean human web text with language labels. It is small for Indic languages.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `cis-lmu/GlotCC-V1`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: 2026-12-22.

| lang | docs | chars | mean_doc_chars | script_purity | exact_dup_rate | near_dup_rate | pii_per_1k_docs | pii_per_1m_chars | bench_hits_per_1m_docs | bench_docs_per_1m_docs | benchmarks_hit | ttr | unigram_entropy | ttr_words | clean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hi | 4408 | 19998582 | 4537 | 0.972464 | 0.00657895 | 0.0142922 | aadhaar: 0.453721, pan: 0, mobile: 24.9546, email: 36.2976 | aadhaar: 0.100007, pan: 0, mobile: 5.50039, email: 8.00057 | 0 | 0 | none | 0.133212 | 10.5239 | 99180 | 19804848 |
| bn | 4502 | 19997411 | 4442 | 0.983589 | 0.00422035 | 0.00977343 | aadhaar: 0, pan: 0, mobile: 1.11062, email: 118.836 | aadhaar: 0, pan: 0, mobile: 0.250032, email: 26.7535 | 0 | 0 | none | 0.216804 | 12.5102 | 99998 | 18852332 |
| mr | 4092 | 19998011 | 4887 | 0.96569 | 0.0249267 | 0.0327468 | aadhaar: 0, pan: 0.733138, mobile: 28.348, email: 53.7634 | aadhaar: 0, pan: 0.150015, mobile: 5.80058, email: 11.0011 | 0 | 0 | none | 0.25751 | 12.7026 | 100000 | 19283870 |
| te | 4096 | 19999482 | 4883 | 0.969718 | 0.00952148 | 0.0195312 | aadhaar: 0, pan: 0, mobile: 17.5781, email: 58.5938 | aadhaar: 0, pan: 0, mobile: 3.60009, email: 12.0003 | 3417.97 | 244.141 | MILU-1.5 test | 0.320934 | 13.4739 | 99547 | 19209930 |
| ta | 3497 | 19999749 | 5719 | 0.967339 | 0.0128682 | 0.0245925 | aadhaar: 0.571919, pan: 0, mobile: 16.5856, email: 57.7638 | aadhaar: 0.100001, pan: 0, mobile: 2.90004, email: 10.1001 | 0 | 0 | none | 0.332504 | 13.384 | 99683 | 18631068 |
| gu | 4026 | 19994009 | 4966 | 0.957442 | 0.0188773 | 0.0370094 | aadhaar: 0, pan: 0.248385, mobile: 52.4093, email: 54.148 | aadhaar: 0, pan: 0.050015, mobile: 10.5532, email: 10.9033 | 0 | 0 | none | 0.215807 | 12.0106 | 99033 | 18567720 |
| ur | 3783 | 19993708 | 5285 | 0.982148 | 0.0235263 | 0.0306635 | aadhaar: 0, pan: 0, mobile: 5.81549, email: 92.2548 | aadhaar: 0, pan: 0, mobile: 1.10035, email: 17.4555 | 0 | 0 | none | 0.104763 | 10.1678 | 99243 | 17989930 |
| kn | 5603 | 19989051 | 3568 | 0.971808 | 0.00696056 | 0.0101731 | aadhaar: 0, pan: 0, mobile: 119.579, email: 38.0153 | aadhaar: 0, pan: 0, mobile: 33.5183, email: 10.6558 | 0 | 0 | none | 0.32657 | 13.4112 | 100000 | 19693115 |
| or | 6711 | 19998461 | 2980 | 0.967416 | 0.0101326 | 0.0149009 | aadhaar: 0, pan: 0, mobile: 47.0869, email: 52.3022 | aadhaar: 0, pan: 0, mobile: 15.8012, email: 17.5514 | 0 | 0 | none | 0.204656 | 12.3846 | 96054 | 19507761 |
| ml | 3735 | 19997997 | 5354 | 0.973633 | 0.0787149 | 0.0977242 | aadhaar: 0, pan: 0, mobile: 21.9545, email: 28.3802 | aadhaar: 0, pan: 0, mobile: 4.10041, email: 5.30053 | 0 | 0 | none | 0.36036 | 13.7693 | 100000 | 17260531 |
| pa | 3446 | 19983800 | 5799 | 0.972202 | 0.0188624 | 0.0554266 | aadhaar: 0.290192, pan: 0, mobile: 33.6622, email: 123.041 | aadhaar: 0.0500405, pan: 0, mobile: 5.8047, email: 21.2172 | 0 | 0 | none | 0.12875 | 10.6671 | 100000 | 17717073 |
| as | 3809 | 19998496 | 5250 | 0.960805 | 0.00498819 | 0.00630087 | aadhaar: 0, pan: 0, mobile: 25.9911, email: 26.7787 | aadhaar: 0, pan: 0, mobile: 4.95037, email: 5.10038 | 0 | 0 | none | 0.20613 | 12.3271 | 100000 | 19877128 |
| en | 4402 | 19889133 | 4518 | 0.999665 | 0.0129487 | 0.0170377 | aadhaar: 0.908678, pan: 0, mobile: 4.08905, email: 94.9568 | aadhaar: 0.201115, pan: 0, mobile: 0.905017, email: 21.0165 | 6360.75 | 454.339 | MILU-1.5 test | 0.12726 | 10.569 | 100000 | 19004196 |

| lang | manifest_sha256 | revision | sample_date | max_chars |
|---|---|---|---|---|
| hi | afb85a7805938b4642328672e2c980ba55cfc5ef58cc09c4a078d1298dc5c11b | 9ad140b6be3ac7b539606a2b4809b49d122823de | 2026-12-22 | 20000000 |
| bn | 7c0b0d1c227f69377fb53b80d40b68462de003f0a77425c686a7bdd5127a3880 | 9ad140b6be3ac7b539606a2b4809b49d122823de | 2026-12-22 | 20000000 |
| mr | 04888da0cbed23867dcc98875a06862c1c79f1ba3a227e6904b592cfbdcabed6 | 9ad140b6be3ac7b539606a2b4809b49d122823de | 2026-12-22 | 20000000 |
| te | 531956b0a461498d145c16f1efbb4d7e80b933ffdcf46f6dbac87c5234a1683d | 9ad140b6be3ac7b539606a2b4809b49d122823de | 2026-12-22 | 20000000 |
| ta | c83203aeb9e25630b2929c32d9be476c3e73a35f41ea3dcf8f03e039e4702c41 | 9ad140b6be3ac7b539606a2b4809b49d122823de | 2026-12-22 | 20000000 |
| gu | 99797a060dd28bf2ef4b1f38711d0d4ad13cecfdae6104e5ca9fe1f975015712 | 9ad140b6be3ac7b539606a2b4809b49d122823de | 2026-12-22 | 20000000 |
| ur | 4e20f7521ea308aba536021419a4ebe3d6bf97b93e569740e1aca2e34cb0a5ec | 9ad140b6be3ac7b539606a2b4809b49d122823de | 2026-12-22 | 20000000 |
| kn | 16a10a97271112c534996a67a8bafbf2527757ea75797f1c888ea094877128cb | 9ad140b6be3ac7b539606a2b4809b49d122823de | 2026-12-22 | 20000000 |
| or | 420b9f3f064f8d680f3c74542c39a244ddd233dcd5947429e3ae4a19ef4c767b | 9ad140b6be3ac7b539606a2b4809b49d122823de | 2026-12-22 | 20000000 |
| ml | 83ca956f68a11aa4d6be0570ef8c62f8b36a092f250c64e4e8cff20e5227d96a | 9ad140b6be3ac7b539606a2b4809b49d122823de | 2026-12-22 | 20000000 |
| pa | 9c29ab9e0e542795701bc727676f6f1116097c2417d36c9ac169a682bf560cf9 | 9ad140b6be3ac7b539606a2b4809b49d122823de | 2026-12-22 | 20000000 |
| as | 253ba775ed722a748a6d9e53465168ace7bea956b27d1e1fc99cf4390340272d | 9ad140b6be3ac7b539606a2b4809b49d122823de | 2026-12-22 | 20000000 |
| en | 77e119e6164e7b72edab5c4f9e788ae9c45aaaee315df54e005572bd06f95883 | 9ad140b6be3ac7b539606a2b4809b49d122823de | 2026-12-22 | 20000000 |

Older definitions (hi, bn, mr, te, ta, gu, ur, kn, or, ml, pa, as, en): these values were measured before the current audit version. Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens (94,140 to 100,000 words).
