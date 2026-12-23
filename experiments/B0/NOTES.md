# B0: the English-first baseline of E6

## Pools and held-out slices

**Setup.** All numbers are **measured**: counts from `results/pools.json`, times and memory from `run_pools.sh`'s own `/usr/bin/time`, unless a line says otherwise. Data: the shards `experiments/B0/run_pools.sh` builds under `data/B0/shards` (never committed). Tokenizer: the E4b proxy tokenizer, sha256 `bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3` (research use only). Seed 1234. Hardware: Apple M6, 32 GB. Date: 2026-12-23 (UTC). A build with the downloads cached took 459 s and gave the same shard set sha256s as the build that downloaded them; peak memory footprint 7.6 GB.

B0 is English web 55 / code 15 / math-STEM 15 / Indic 15 (spec decision 8). One 100M-token run needs 55, 15, 15 and 15M tokens; each pool holds at least 1.1 times that, so a run reads a pool at most once. The pool sizes do not set the mix: the training mix file sets each lane's share of what is sampled.

### Train pools

| Pack | Lane | Target tokens | Tokens | Documents | Bytes (`.bin`) | Licence |
|---|---|---:|---:|---:|---:|---|
| `fineweb-edu` | english | 60,500,000 | 60,501,912 | 53,023 | 121,003,824 | ODC-By-1.0 |
| `code` | code | 16,500,000 | 16,532,704 | 11,344 | 33,065,408 | per repository (permissive only) |
| `finemath` | math_stem | 8,250,000 | 8,250,133 | 5,451 | 16,500,266 | ODC-By-1.0 |
| `pes2o` | math_stem | 8,250,000 | 8,266,132 | 2,866 | 16,532,264 | ODC-By-1.0 |
| `fineweb-2.hi` | indic | 2,536,832 | 2,537,169 | 3,786 | 5,074,338 | ODC-By-1.0 |
| `fineweb-2.bn` | indic | 2,121,173 | 2,121,287 | 3,058 | 4,242,574 | ODC-By-1.0 |
| `fineweb-2.mr` | indic | 1,400,211 | 1,400,568 | 1,831 | 2,801,136 | ODC-By-1.0 |
| `fineweb-2.te` | indic | 1,187,957 | 1,188,071 | 1,031 | 2,376,142 | ODC-By-1.0 |
| `fineweb-2.ta` | indic | 1,499,509 | 1,506,123 | 2,000 | 3,012,246 | ODC-By-1.0 |
| `fineweb-2.gu` | indic | 1,204,924 | 1,205,074 | 1,295 | 2,410,148 | ODC-By-1.0 |
| `fineweb-2.ur` | indic | 1,662,710 | 1,663,733 | 2,055 | 3,327,466 | ODC-By-1.0 |
| `fineweb-2.kn` | indic | 1,127,580 | 1,134,173 | 1,381 | 2,268,346 | ODC-By-1.0 |
| `fineweb-2.or` | indic | 884,823 | 885,514 | 1,817 | 1,771,028 | ODC-By-1.0 |
| `fineweb-2.ml` | indic | 1,249,412 | 1,249,603 | 1,582 | 2,499,206 | ODC-By-1.0 |
| `fineweb-2.pa` | indic | 1,012,346 | 1,013,128 | 1,165 | 2,026,256 | ODC-By-1.0 |
| `fineweb-2.as` | indic | 612,528 | 612,899 | 846 | 1,225,798 | ODC-By-1.0 |
| **16 shards** | | | **110,068,223** | **94,531** | **220,136,446** | |

Tokens by lane: english 60,501,912, code 16,532,704, math_stem 16,516,265, indic 16,517,342. Indic packs are sized by E4's alpha 0.3 shares (`indic_shares` in `results/pools.json`).

- `fineweb-edu`, `code`, `finemath` and the Indic packs are the first documents of E4's pools (seeded order, FLORES lines and E3's documents already removed). `code` takes an equal share of tokens from each of the eight languages.
- `pes2o` is a new sample of [peS2o](https://huggingface.co/datasets/allenai/peS2o) v2 (3,398 documents drawn, at the registry's revision, ODC-By).
- 94,531 documents, 94,516 distinct by text hash: the pools are not deduplicated against themselves or each other.
- **Tokenizer-training overlap.** The documents taken from E4's pools are also in the corpus the tokenizer was trained on (alpha 0.3 takes the same pools' first documents). This does not bias bpb comparisons between arms, which all use this tokenizer and these slices; it does mean bpb on these pools would not be a held-out number.

### Held-out eval slices

Up to 500 documents each, every document scored in full.

**Screening**, at build time, slice by slice in the order of the table. A candidate is dropped if:

1. it is a train document: same sha256 of the NFC text with whitespace collapsed;
2. at least 50% of its distinct 8-word shingles are in **one** train document (containment; words as in `bda.audit.text`, lower case; a document under 8 words is a single shingle, so it is caught only if the train document is that short too);
3. it duplicates a document already kept in this or an earlier slice: MinHash candidates over word 5-grams, verified at Jaccard 0.8 or more (`bda.audit.dup.NearDupIndex`; the first is kept).

A slice is then filled from further candidates of the same source (the same language file for `code`, the same Wikipedia file for `india_knowledge`); one that ran out would keep fewer. None did: all 18 have 500. The built shards of both splits are decoded and compared again: train ∩ eval is **0**, and no document is in two eval slices.

| Slice | Tokens | Documents | Dropped: half in a train document | Dropped: duplicate in slice | Dropped: duplicate across slices | Licence | Atlas status | Text |
|---|---:|---:|---:|---:|---:|---|---|---|
| `indic.hi` | 391,185 | 500 | 2 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 51,242 of 55,242 rows left after E5's |
| `indic.bn` | 354,834 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 55,078 of 59,078 rows left after E5's |
| `indic.mr` | 355,606 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 34,137 of 38,137 rows left after E5's |
| `indic.te` | 463,325 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 14,933 of 18,933 rows left after E5's |
| `indic.ta` | 342,058 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 37,100 of 41,100 rows left after E5's |
| `indic.gu` | 358,951 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 16,231 of 20,231 rows left after E5's |
| `indic.ur` | 328,313 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 45,136 of 49,136 rows left after E5's |
| `indic.kn` | 307,141 | 500 | 1 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 20,196 of 24,196 rows left after E5's |
| `indic.or` | 226,426 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 9,449 of 13,449 rows left after E5's |
| `indic.ml` | 378,341 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 30,542 of 34,542 rows left after E5's |
| `indic.pa` | 357,117 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 5,653 of 9,653 rows left after E5's |
| `indic.as` | 341,979 | 500 | 0 | 0 | 0 | ODC-By-1.0 | green | FineWeb-2 test, 681 of 2,681 rows left after E5's |
| `en_global` | 336,053 | 500 | 0 | 0 | 0 | ODC-By-1.0 | not in the atlas | E5's spare FineWeb, non-`.in` hosts |
| `en_indian` | 350,995 | 500 | 0 | 0 | 0 | ODC-By-1.0 | not in the atlas | E5's spare FineWeb, `.in` hosts |
| `india_knowledge` | 570,204 | 500 | 0 | 1 | 0 | CC-BY-SA-4.0 | amber | English Wikipedia, 24,067 matching articles in 6 of 41 files |
| `code` | 1,091,807 | 500 | 38 | 0 | 0 | per repository (permissive only) | amber | E3's code, 62 or 63 files per language |
| `math` | 759,986 | 500 | 5 | 0 | 0 | ODC-By-1.0 | green | E3's FineMath |
| `agentic_json` | 170,989 | 500 | 0 | 10 | 0 | CC-BY-4.0 | amber, research only | E3's xLAM calls, eval only |
| **18 slices** | **7,485,310** | **9,000** | **46** | **11** | **0** | | | |

No candidate reached was an exact train document. The dropped counts are of the candidates read before each slice filled.

**Before the screen.** The first build (commit `e0ecc09`) excluded exact matches only. A review of it reported that 33 of its 500 `code` documents shared more than 50% with a train document, and 291 pairs within `agentic_json`. Measured once on that build with the screen above (not by `run_pools.sh`): half or more in one train document, `code` 34, `math` 5, `indic.hi` 2, `indic.kn` 1; duplicates at Jaccard 0.8 within `agentic_json`, 9.

**`india_knowledge` and page ids.** Rows are sorted by page id inside each Wikipedia file, so one file covers one stretch of ids, roughly one period of page creation; the file numbers do not follow the ids across the whole set (`train-00037` holds ids 379,233 to 1,300,580, `train-00003` 8,125,088 to 11,436,523). The first build scanned 2 files (the 19th and 25th of 41); this one takes an equal share from each of 6 files evenly spaced by file number (the 4th, 11th, 18th, 24th, 31st and 38th). The spread did **not** lower the share of first paragraphs that mention "village": 118 of 500, against 115 of 500 in the first build (measured once). The village share reflects the mix of India articles on English Wikipedia, not the order of the files. About a quarter of the slice still names a village; what the spread buys is that no one era decides it. The slice also got longer: 570,204 tokens against 345,814.

Limits of these slices:

- `agentic_json` still has much shared text: xLAM rows that offer the same tools repeat their schemas. The 0.8 Jaccard screen removes near copies, not that. Measured once on this build (not by `run_pools.sh`): 344 pairs of its documents have half or more of the smaller one's 5-grams in common. These documents are kept on purpose: removing them would gut the slice. The 500 documents are therefore not independent (241 of them are in at least one such pair, measured once), so a bootstrap over documents gives intervals that are too narrow; Task 10 flags the `agentic_json` confidence intervals as optimistic.
- `indic.as` had only the 681 FineWeb-2 test rows E5 had not taken; the Indic slices are text that passed FineWeb-2's own filters.
- `en_global` and `en_indian` are E5's 500 spares each, with nothing to refill from: a spare the screen dropped would leave the slice short. `.in` hosting is not proof of Indian authorship.
- `india_knowledge` keeps an article when its first paragraph has "India" or one of the 36 state and union territory names as whole words, so "Indian" alone does not count, and "Punjab" also names a province of Pakistan.
- `code` and `math` are the documents E3 measured, which E4's pools leave out.
- **Wikipedia's licence.** `india_knowledge` is recorded as CC-BY-SA-4.0: [dumps.wikimedia.org/legal.html](https://dumps.wikimedia.org/legal.html) gives CC BY-SA 4.0 (and the GFDL) for the text of the dumps `published`. The Hugging Face card of `wikimedia/wikipedia` still says CC-BY-SA-3.0 and GFDL `published`.
- Indian-language instruction and tool-call (IPI) slices are not here; they come in M5.

### Licences

`results/pools.json` gives every shard its `licence`, `research_only` and atlas `status`. `agentic_json` is research use only. `wikipedia`, `github-code-clean` and `xlam-60k` are amber; FineWeb has no atlas entry (its Hub licence tag is `odc-by`). The CC BY-SA text of `india_knowledge` is not committed to the public repo; it is uploaded only to the private Kaggle dataset, with licence notices, in batch 0 after owner approval.
