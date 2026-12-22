# E4: tokenizer training corpus

**Setup.** 3·10⁹ characters per alpha; shares `size^alpha` over 12 Indic languages, English, code and math, after a
fixed 1% of tool-call JSON. Data: FineWeb-2 `af9c1333`, FineWeb-Edu `87f09149`, FineMath-4plus `e92b25a6`,
github-code-clean `c48d40f9`, xLAM-60k `26d14ebf`; FLORES-200 dev+devtest left out. No tokenizer. Apple M6, 32 GB.
2026-12-22. Run: `experiments/E4/run.sh`.

Characters written in millions (share). `available` is in 10⁹ characters and is an **estimate**: the source's file
bytes times a text ratio from parquet footers (`results/available_chars.json`). The other columns are **measured**.

| part | available (estimate) | alpha 0.3 | alpha 0.5 | alpha 0.7 |
|---|---|---|---|---|
| hi | 52.14 | 218.0 (7.27%) | 152.0 (5.07%) | 76.7 (2.56%) |
| bn | 35.64 | 194.3 (6.48%) | 125.6 (4.19%) | 58.7 (1.96%) |
| mr | 9.24 | 129.7 (4.32%) | 64.0 (2.13%) | 22.8 (0.76%) |
| te | 5.90 | 113.3 (3.78%) | 51.1 (1.70%) | 16.7 (0.56%) |
| ta | 14.86 | 149.6 (4.99%) | 81.2 (2.71%) | 31.8 (1.06%) |
| gu | 4.93 | 107.4 (3.58%) | 46.7 (1.56%) | 14.7 (0.49%) |
| ur | 12.12 | 140.7 (4.69%) | 73.3 (2.44%) | 27.6 (0.92%) |
| kn | 5.20 | 109.1 (3.64%) | 48.0 (1.60%) | 15.3 (0.51%) |
| or | 1.99 | 81.9 (2.73%) | 29.7 (0.99%) | 7.8 (0.26%) |
| ml | 8.78 | 127.7 (4.26%) | 62.4 (2.08%) | 22.0 (0.73%) |
| pa | 2.41 | 86.6 (2.89%) | 32.7 (1.09%) | 8.9 (0.30%) |
| as | 0.57 | 56.2 (1.87%) | 15.9 (0.53%) | 3.2 (0.11%) |
| en | 7,320.05 | 960.7 (32.03%) | 1,801.5 (60.05%) | 2,441.8 (81.39%) |
| math | 33.93 | 191.6 (6.39%) | 122.6 (4.09%) | 56.7 (1.89%) |
| code | 156.10 | 302.9 (10.10%) | 263.1 (8.77%) | 165.2 (5.51%) |
| json | – | 30.0 (1.00%) | 30.0 (1.00%) | 30.0 (1.00%) |
| all 12 Indic | – | 1,514.6 (50.49%) | 782.6 (26.09%) | 306.3 (10.21%) |

- **Alpha moves the Indic share a lot.** English has about 140 times the characters of Hindi, so a higher alpha gives
  the Indic languages less. E4's sweep should be read with this range in mind.
- **FLORES:** 0 lines matched exactly. A FLORES sentence inside a longer line would not be caught.
- **E3 overlap:** 780 FineMath documents that E3 measured were left out. Code comes from parquet files E3 did not
  read, and JSON from the 57,806 xLAM rows E3 did not draw.
- **Code mix** (characters): Java, Python, JavaScript and C++ 21% each, Go 7%, TypeScript 5%, Rust 2%, SQL 1%. The
  quotas are equal, but Go, TypeScript, Rust and SQL have too few files in the 32 row groups read to fill theirs.
- **Newlines.** A document is one line, with its newlines written as U+2028. Train through
  `bda.tokenizer.corpus.read_corpus`, which restores them.
- **Disk.** Each alpha file is a prefix of one pool per part (`data/E4/pool`, 6.6 GB). On macOS the prefixes are APFS
  clones, so `du` counts them again but the three corpora add almost no disk. Elsewhere they are full copies
  (about 13 GB more).
