# B0: the English-first baseline of E6

## Pools and held-out slices

**Setup.** All numbers are **measured**: counts from `results/pools.json`, times and memory from `run_pools.sh`'s own `/usr/bin/time`. Data: the shards `experiments/B0/run_pools.sh` builds under `data/B0/shards` (never committed). Tokenizer: the E4b proxy tokenizer, sha256 `bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3` (research use only). Seed 1234. Hardware: Apple M6, 32 GB. Date: 2026-12-23. The first run took 1,319 s, most of it downloads; a second run, with the downloads cached, took 576 s and gave the same shard set sha256s. Peak memory footprint 5.4 GB.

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

500 documents each, every document scored in full. Disjoint from every train pool by the sha256 of the NFC text with whitespace collapsed: the built shards of both splits are decoded and compared, and the intersection is **0**.

| Slice | Tokens | Documents | Bytes (`.bin`) | Licence | Text |
|---|---:|---:|---:|---|---|
| `indic.hi` | 391,171 | 500 | 782,342 | ODC-By-1.0 | FineWeb-2 test, 51,242 of 55,242 rows left after E5's |
| `indic.bn` | 354,834 | 500 | 709,668 | ODC-By-1.0 | FineWeb-2 test, 55,078 of 59,078 rows left after E5's |
| `indic.mr` | 355,606 | 500 | 711,212 | ODC-By-1.0 | FineWeb-2 test, 34,137 of 38,137 rows left after E5's |
| `indic.te` | 463,325 | 500 | 926,650 | ODC-By-1.0 | FineWeb-2 test, 14,933 of 18,933 rows left after E5's |
| `indic.ta` | 342,058 | 500 | 684,116 | ODC-By-1.0 | FineWeb-2 test, 37,100 of 41,100 rows left after E5's |
| `indic.gu` | 358,951 | 500 | 717,902 | ODC-By-1.0 | FineWeb-2 test, 16,231 of 20,231 rows left after E5's |
| `indic.ur` | 328,313 | 500 | 656,626 | ODC-By-1.0 | FineWeb-2 test, 45,136 of 49,136 rows left after E5's |
| `indic.kn` | 306,894 | 500 | 613,788 | ODC-By-1.0 | FineWeb-2 test, 20,196 of 24,196 rows left after E5's |
| `indic.or` | 226,426 | 500 | 452,852 | ODC-By-1.0 | FineWeb-2 test, 9,449 of 13,449 rows left after E5's |
| `indic.ml` | 378,341 | 500 | 756,682 | ODC-By-1.0 | FineWeb-2 test, 30,542 of 34,542 rows left after E5's |
| `indic.pa` | 357,117 | 500 | 714,234 | ODC-By-1.0 | FineWeb-2 test, 5,653 of 9,653 rows left after E5's |
| `indic.as` | 341,979 | 500 | 683,958 | ODC-By-1.0 | FineWeb-2 test, 681 of 2,681 rows left after E5's |
| `en_global` | 336,053 | 500 | 672,106 | ODC-By-1.0 | E5's spare FineWeb, non-`.in` hosts |
| `en_indian` | 350,995 | 500 | 701,990 | ODC-By-1.0 | E5's spare FineWeb, `.in` hosts |
| `india_knowledge` | 345,814 | 500 | 691,628 | CC-BY-SA-3.0 | English Wikipedia, 10,903 matching articles in 2 of 41 files |
| `code` | 975,400 | 500 | 1,950,800 | per repository (permissive only) | E3's code, 62 or 63 files per language |
| `math` | 761,546 | 500 | 1,523,092 | ODC-By-1.0 | E3's FineMath |
| `agentic_json` | 170,129 | 500 | 340,258 | CC-BY-4.0 | E3's xLAM calls (research use, eval only) |
| **18 slices** | **7,144,952** | **9,000** | **14,289,904** | | |

Limits of these slices:

- `indic.as` had only the 681 FineWeb-2 test rows E5 had not taken; the Indic slices are text that passed FineWeb-2's own filters.
- `en_global` and `en_indian` are exactly E5's 500 spares each: there is no slack, and a spare that entered a train pool would stop the build. `.in` hosting is not proof of Indian authorship.
- `india_knowledge` keeps an article when its first paragraph has "India" or one of the 36 state and union territory names as whole words, so "Indian" alone does not count, and "Punjab" also names a province of Pakistan. It is drawn from 2 of the 41 files, not from all of English Wikipedia. CC BY-SA: the text stays local.
- `code` and `math` are the documents E3 measured, which E4's pools leave out.
- Indian-language instruction and tool-call (IPI) slices are not here; they come in M5.
