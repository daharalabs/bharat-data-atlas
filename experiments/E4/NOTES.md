# E4: tokenizer training corpus

**Setup.** 3·10⁹ characters per alpha. Domain weights, the same at every alpha: Indic 40, English 30, code 18, math 8,
JSON 2. They add up to 98, so each share is its weight over 98. Alpha divides only the Indic share, `words^alpha` over
FineWeb-2's published word counts. Code is equal over E3's 8 languages. Data: FineWeb-2 `af9c1333`, FineWeb-Edu
`87f09149`, FineMath-4plus `e92b25a6`, github-code-clean `c48d40f9`, xLAM-60k `26d14ebf`; FLORES-200 dev+devtest left
out. No tokenizer. Apple M6, 32 GB; code files read on Modal (CPU). 2026-12-22. Run: `experiments/E4/run.sh`.

Characters written in millions (share), **measured**. The word counts are **published**
([per-language list](https://github.com/huggingface/fineweb-2/blob/d0defb24f193bb9a5a11b8b14524a03c4858e1b6/fineweb2-language-distribution.csv),
linked by the FineWeb-2 card).

| part | FineWeb-2 words, M (published) | alpha 0.3 | alpha 0.5 | alpha 0.7 |
|---|---|---|---|---|
| hi | 11,174 | 188.3 (6.28%) | 263.6 (8.79%) | 349.6 (11.65%) |
| bn | 6,154 | 157.4 (5.25%) | 195.6 (6.52%) | 230.2 (7.68%) |
| mr | 1,541 | 103.9 (3.46%) | 97.9 (3.26%) | 87.4 (2.91%) |
| te | 891 | 88.2 (2.94%) | 74.4 (2.48%) | 59.5 (1.98%) |
| ta | 1,937 | 111.3 (3.71%) | 109.8 (3.66%) | 102.5 (3.42%) |
| gu | 934 | 89.4 (2.98%) | 76.2 (2.54%) | 61.5 (2.05%) |
| ur | 2,733 | 123.4 (4.11%) | 130.4 (4.35%) | 130.5 (4.35%) |
| kn | 749 | 83.7 (2.79%) | 68.2 (2.27%) | 52.7 (1.76%) |
| or | 334 | 65.7 (2.19%) | 45.6 (1.52%) | 29.9 (1.00%) |
| ml | 1,054 | 92.7 (3.09%) | 81.0 (2.70%) | 67.0 (2.23%) |
| pa | 523 | 75.1 (2.50%) | 57.0 (1.90%) | 41.0 (1.37%) |
| as | 98 | 45.5 (1.52%) | 24.7 (0.82%) | 12.7 (0.42%) |
| **all Indic** | – | 1,224.4 (40.82%) | 1,224.4 (40.82%) | 1,224.5 (40.82%) |
| en | – | 918.4 (30.61%) | 918.4 (30.61%) | 918.4 (30.61%) |
| code (8 languages) | – | 550.9 (18.36%) | 550.9 (18.36%) | 550.9 (18.36%) |
| code.python | – | 68.9 (2.30%) | 68.9 (2.30%) | 68.9 (2.30%) |
| code.javascript | – | 68.9 (2.30%) | 68.9 (2.30%) | 68.9 (2.30%) |
| code.typescript | – | 68.9 (2.30%) | 68.9 (2.30%) | 68.9 (2.30%) |
| code.java | – | 68.9 (2.30%) | 68.9 (2.30%) | 68.9 (2.30%) |
| code.go | – | 68.9 (2.30%) | 68.9 (2.30%) | 68.9 (2.30%) |
| code.rust | – | 68.9 (2.30%) | 68.9 (2.30%) | 68.9 (2.30%) |
| code.cpp | – | 68.8 (2.29%) | 68.8 (2.29%) | 68.8 (2.29%) |
| code.sql | – | 68.8 (2.29%) | 68.8 (2.29%) | 68.8 (2.29%) |
| math (LaTeX) | – | 244.9 (8.16%) | 244.9 (8.16%) | 244.9 (8.16%) |
| json (tool calls) | – | 61.2 (2.04%) | 61.2 (2.04%) | 61.2 (2.04%) |

- **What alpha changes.** Only the split inside the Indic 40.8%: Hindi goes from 6.3% to 11.7% of the corpus and
  Assamese from 1.5% to 0.42%.
- **Words, not characters.** The sizes are word counts and the shares are character counts.
- **FLORES:** 0 lines matched exactly. A FLORES sentence inside a longer line would not be caught.
- **E3 overlap:** 781 FineMath documents that E3 measured were left out. Code comes from parquet files E3 did not
  read, and JSON from the xLAM rows E3 did not draw.
- **Code reading.** Equal shares needed 678 row groups (about 19 GB), mostly for SQL and Rust. They were read on
  Modal with `gather_code_modal.py`, the same code and filters; a run without its output reads them locally only with
  `--read-code-here`.
- **Newlines.** A document is one line, with its newlines written as U+2028. Train through
  `bda.tokenizer.corpus.read_corpus`, which restores them.
- **Line separators.** As a normalisation, a literal U+2028 or U+2029 in a source is a line break, like `\n`, and the
  FLORES check splits on it. These corpora were built before that rule and were not redrawn:
  - 2 code documents (Go and SQL) hold 7 literal U+2028 between them. In the pools they are stored the way the rule
    stores them, so they read back as `\n`.
  - 1 math document holds 299 literal U+2029. It reads back with U+2029 until that pool is next rebuilt. So the
    committed `math.txt` sha256 reflects the rule from before this normalisation for that one document.
  - Splitting every pool on U+2028, U+2029 and `\n` finds 0 FLORES lines.
- **Disk.** Each alpha file is a prefix of one pool per part (`data/E4/pool`, 7.3 GB). On macOS the prefixes are APFS
  clones, so `du` counts them again but the three corpora add almost no disk. Elsewhere they are full copies
  (about 15 GB more).
