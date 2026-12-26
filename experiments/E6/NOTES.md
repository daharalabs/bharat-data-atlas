# E6: source ablations

## Arm pools

**Setup.** All numbers are **measured**, from `results/pools.json` unless a line names another command. Data: a new sample of each arm's source (revisions and sha256s per pack in `pools.json`), screened and written as `bda-shard-v1` shards under `data/E6/shards` beside copies of B0's 16 train and 18 eval shards (never committed). Tokenizer: the E4b proxy tokenizer, sha256 `bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3` (research use only). Seed 1234. Hardware: Apple M6, 32 GB. Date: 2026-12-26 (UTC). Reproduce with `experiments/E6/run_pools.sh`; in this build some arms ran as separate `arm_pools --arm` processes, up to three at a time, with the same commands. Four arms built twice from the same samples gave the same token and screen counts.

Each arm is B0's mix with every lane x 0.9 and a lane `e6.<source>` at 0.10 (`arms/`). A run of 99,991,552 tokens draws 9,999,155 from that lane, and a pool holds at least 1.1 times that: **1.1 x, 10,999,071 tokens**. All 14 arms are built; none is `supply_limited`; 121 arm packs, 308,656,956 bytes of `.bin`. `bda.proxy.capacity --margin 1.1` on every arm mix: no pool wraps or is short, the fullest at 0.909. Train and eval share no document (intersection 0); the eval set is B0's, sha256 `82537fc3c9069f8c94e51010f05720c7537d7fed9848be9c325da62694697d95`; the train set is `2fa3c63aaf40fa33a4c0b46fd5796fac913b2dc11b4a83a307160689e8e222a5`.

> **Open: the Supreme Court arm is mostly not English.** The arm is declared English, but `arm_pools --scripts` finds its pack's letters 0.437 Latin, 0.263 Gurmukhi and 0.148 Devanagari, with 718 of its 1,081 documents (0.560 of the characters) under half Latin: the source holds translated judgments beside the English ones and has no language column, and some translated text is garbled by its PDF's font encoding. It needs a ruling (filter to English and rebuild this arm, or keep it and say so) before the dataset is staged or the arm trained.

### Packs, tokens and words

Words are whitespace-separated words of the documents in the pool.

| Arm (`E6-`) | Licence | Atlas status, pool | Packs | Tokens | Documents | Words | Words a token |
|---|---|---|---|---:|---:|---:|---:|
| sangraha-verified | CC-BY-4.0 | green, built | 12: hi, bn, mr, te, ta, gu, ur, kn, or, ml, pa, as | 11,011,106 | 15,908 | 5,750,810 | 0.522 |
| sangraha-synthetic | CC-BY-4.0 | green, built | 12: hi, bn, mr, te, ta, gu, ur, kn, or, ml, pa, as | 11,046,150 | 10,359 | 5,302,377 | 0.480 |
| indiccorp-v2 | CC0-1.0 | green, built | 12: hi, bn, mr, te, ta, gu, ur, kn, or, ml, pa, as | 10,999,929 | 131,766 | 5,673,521 | 0.516 |
| madlad-400 | ODC-By-1.0 | green, built | 12: hi, bn, mr, te, ta, gu, ur, kn, or, ml, pa, as | 11,025,119 | 9,245 | 5,435,171 | 0.493 |
| hplt-3 | CC0-1.0 | amber, built | 12: hi, bn, mr, te, ta, gu, ur, kn, or, ml, pa, as | 11,017,544 | 12,179 | 5,823,091 | 0.529 |
| nemotron-indic-specialized | LicenseRef-mixed-cc-by-sa-gfdl | amber, built | 12: hi, bn, mr, te, ta, gu, ur, kn, or, ml, pa, as | 11,017,687 | 7,097 | 5,030,731 | 0.457 |
| wikipedia | CC-BY-SA-4.0 | amber, built | 12: hi, bn, mr, te, ta, gu, ur, kn, or, ml, pa, as | 11,014,290 | 13,540 | 5,029,757 | 0.457 |
| sansad-debates | CC0-1.0 | green, built | 2: en, hi | 11,014,551 | 874 | 6,478,622 | 0.588 |
| lok-sabha-qa | CC-BY-4.0 | green, built | 1: en | 11,001,766 | 5,261 | 4,595,631 | 0.418 |
| supreme-court-judgments | CC-BY-4.0 | green, built | 1: en | 10,999,244 | 1,081 | 4,902,501 | 0.446 |
| pralekha | CC-BY-4.0 | green, built | 11: hi, bn, mr, te, ta, gu, ur, kn, or, ml, pa | 11,005,716 | 12,409 | 5,700,197 | 0.518 |
| pmindia | CC-BY-4.0 | green, built | 12: hi, bn, mr, te, ta, gu, ur, kn, or, ml, pa, as | 11,013,135 | 5,885 | 6,493,546 | 0.590 |
| wikisource-indic | CC-BY-SA-4.0 | amber, built | 9: ta, te, kn, ml, mr, or, as, pa, gu | 11,162,720 | 5,246 | 4,039,847 | 0.362 |
| indian-english-slice | ODC-By-1.0 | green, built | 1: en | 10,999,521 | 15,107 | 7,345,579 | 0.668 |

The proxy tokenizer was trained on E4's corpus (FineWeb-2, among others), so arms differ in words a token; an arm swaps tokens, not words, and the words-delivered column of the results discloses it.

### Screened out

Counted over the documents sampled, not only those the pools took. `exact`: the text of an eval document. `contained`: holds at least half of one eval document's distinct 8-word shingles. `fragment`: has at least half of its own in one eval document. `duplicate`: the same text as an earlier document of the arm. `near_duplicate`: Jaccard similarity of 0.8 or more on 5-word shingles with a kept document of the arm (screened for Wikipedia only, which promised it).

| Arm (`E6-`) | Documents sampled | exact | contained | fragment | near_duplicate | duplicate | Short languages | Tokens available |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| sangraha-verified | 24,314 | 0 | 1 | 1 | not screened | 74 | none | 16,982,392 |
| sangraha-synthetic | 16,629 | 0 | 0 | 0 | not screened | 2 | none | 17,991,903 |
| indiccorp-v2 | 208,334 | 0 | 0 | 50 | not screened | 1,197 | none | 17,228,124 |
| madlad-400 | 14,736 | 0 | 1 | 0 | not screened | 0 | none | 17,590,053 |
| hplt-3 | 18,813 | 0 | 0 | 1 | not screened | 0 | none | 16,826,210 |
| nemotron-indic-specialized | 12,050 | 0 | 0 | 0 | not screened | 0 | none | 18,640,376 |
| wikipedia | 24,126 | 0 | 1 | 1 | 1,668 | 155 | none | 18,351,857 |
| sansad-debates | 1,425 | 0 | 0 | 0 | not screened | 0 | none | 17,630,796 |
| lok-sabha-qa | 8,989 | 0 | 0 | 0 | not screened | 6 | none | 18,334,862 |
| supreme-court-judgments | 2,951 | 0 | 0 | 0 | not screened | 2 | none | 28,550,631 |
| pralekha | 18,797 | 0 | 1 | 0 | not screened | 534 | none | 16,180,919 |
| pmindia | 12,966 | 0 | 0 | 0 | not screened | 0 | ur | 24,620,498 |
| wikisource-indic | 8,676 | 0 | 1 | 0 | not screened | 13 | pa, gu | 18,998,610 |
| indian-english-slice | 22,638 | 0 | 32 | 39 | not screened | 0 | none | 16,467,425 |

**Short languages (ruling R-M4-5, clarified before any pool was built).** A language that cannot supply its share keeps all it has, and only the remainder goes to the others. PMIndia's Urdu keeps 655,561 tokens (0.060 of the lane, alpha 0.3 share 0.101). Wikisource's Gujarati keeps 358,611 (0.033, share 0.118) and its Punjabi 1,135,388 (0.103, share 0.100): Punjabi could supply its own share but not the larger one it had once Gujarati's remainder was spread.

### Source by source

- **HPLT 3.0.** Assamese's `asm_Beng/10_1` file ends after 5 documents, 296,634 characters short of its share (read twice; a cut stream would fail the draw). `7_1`, read after it, made it up (ruling R-M4-13). Packaging is CC0; page copyright stays with authors.
- **Sansad.** Whole documents are screened, then each gives one window of at most 50,000 characters, cut at its `<!-- page: N -->` anchors. 155 of the 1,425 sampled documents have no anchor and are cut from their start. Rows labelled `en+hi` are in the `hi` pack (R-M4-4), whose letters are 0.687 Devanagari and 0.310 Latin.
- **PMIndia.** A document is 32 aligned pairs, English then the Indic language, so its packs are about half Latin. The 12 TSVs' sha256s are in `pools.json`.
- **Nemotron-Indic-Specialized.** Synthetic text with a good share of Latin letters (0.07 to 0.21 by language).
- **Indian English.** FineWeb pages on `.in` hosts, from files E5 did not read, without E5's documents; a `.in` filter is only a proxy. The draw read 5 of the 11 files (8.57 GB of column chunks) and was not short.

### Limits

- B0's shards are used as they were frozen: they were screened from the eval side (an eval document half contained in a train document was left out), not for train fragments of eval documents. Every arm and B0 read them alike, an arm at 0.9.
- 12 of the 500 `code` eval documents are a single shingle (8 words or fewer). The 10 with fewer than 8 words can be matched only by the exact-text screen.
- Text of the amber sources (HPLT, Nemotron, Wikipedia, Wikisource) goes only into the private Kaggle dataset, with its licence notice. No shard or text is committed.
