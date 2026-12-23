# E3: fertility by domain (code, math, science, agentic)

**Setup.** What: the eight E2 tokenizers on domain text, encoding only, no special tokens. Tokenizer revisions:
gemma-4 `842da379`, sarvam-30b `071ae95e`, qwen3.8 `1d4bf0f2`, llama-4 `afd8e498`, deepseek-v4 `8855555d`,
krutrim-2 `b2f44114`, brahmic-131k `93df154c`, o200k `tiktoken-0.14.0` (full ids in
[E2](../E2/NOTES.md) and the CSV). Hardware: Apple M6, 32 GB (CPU only). Python 3.12, tokenizers 0.23.3,
tiktoken 0.14.0, pygments 2.21.0, datasets 5.2.0. Date: 2026-12-22.

Run with `bash experiments/E3/run.sh` (needs `HF_TOKEN` with the xLAM terms accepted). It writes
`results/domain_fertility.csv`, `results/unit_examples.csv`, `results/manifests/` and
`figures/e3_domain_{light,dark}.svg`, and fails without writing either CSV if a published lab value does not reproduce.

**Course link.** ERA V5 (The School of AI), Session 3: the assignment's fertility question asks for code, math,
science and agentic work as well as languages. The next heading is the instructor's open question.

## How can one talk about fertility for code?

Fertility is `tokens / units`. It only needs a unit that (1) means something in the domain and (2) is fixed without
looking at any tokenizer. For prose the whitespace word does both. For code it does neither: how many "words" a line
has depends on how it was formatted.

Setup: small inputs, o200k (`tiktoken-0.14.0`), Apple M6, 2026-12-22. From `results/unit_examples.csv`.

| Text | Whitespace words | Lexemes | o200k tokens | Tag |
|---|---:|---:|---:|---|
| `total=sum(prices[0:n])` (Python) | 1 | 11 | 8 | measured |
| `total = sum( prices[ 0 : n ] )` (Python) | 9 | 11 | 12 | measured |
| `{"city":"Pune","days":3}` (JSON) | 1 | 9 | 10 | measured |
| `#include <iostream>` (C++) | 2 | 3 | 4 | measured |
| `# a long comment that says many things about the code` (Python) | 11 | 1 | 11 | measured |

Per word, the first line has a fertility of 8 and the second 1.3. Per lexeme they are 0.73 and 1.09, and the
difference is the real extra tokens the spaces cost. So each domain gets the unit its own grammar defines:

| Domain | Unit | Counted by |
|---|---|---|
| Code | lexeme (name, keyword, operator, bracket, literal, comment) | the language's pygments lexer |
| Math | LaTeX lexeme (command, word, number, symbol) | a regular expression |
| Science prose, agent queries | whitespace word | `str.split` |
| Tool definitions and calls | JSON lexeme (brace, key, string, number) | the pygments JSON lexer |

How to read the numbers:

- **Within one set, the unit does not change the ranking.** Every tokenizer is divided by the same count, so the ratio
  between two tokenizers is the ratio of their tokens. The unit sets the scale and gives it a meaning: "gemma-4
  spends 1.90 tokens per code lexeme, o200k 1.57".
- **Across domains, fertilities cannot be compared**, because a JSON lexeme and a word are different things. To budget
  tokens for a mix of domains, use tokens per character (second table).
- **Per lexeme is not per idea.** A whole comment, docstring or JSON description is one unit, so it raises fertility.
  The last example above and the sensitivity rows below show it.

## Samples

Setup: what was sampled, seed 1234, revisions below, 2026-12-22. Only manifests are committed (`results/manifests/`),
never the text.

| Set | Dataset @ revision | Licence | Documents | Characters | Units | Tag |
|---|---|---|---:|---:|---:|---|
| code | `codeparrot/github-code-clean` @ `c48d40f9` | GitHub repo-level, unverified per file | 4,000 (500 × 8) | 23,139,968 | 3,749,696 | measured |
| math | `HuggingFaceTB/finemath`, `finemath-4plus` @ `e92b25a6` | ODC-By-1.0 | 2,000 | 10,385,090 | 2,702,898 | measured |
| science | `allenai/peS2o`, v2 train @ `636a503e` | ODC-By-1.0 | 2,000 | 23,999,300 | 3,839,002 | measured |
| agent queries | `Salesforce/xlam-function-calling-60k` @ `26d14ebf`, `query` | CC-BY-4.0, research use only per its card | 2,000 | 222,918 | 39,003 | measured |
| tool calls | the same rows, `tools` + `answers` | CC-BY-4.0, research use only per its card | 2,000 | 2,540,208 | 320,628 | measured |

- **Code selection.** The Stack is gated and its terms are not accepted, so this is `github-code-clean`. One row group
  from each of 21 files (picked by the seed) gave the candidates. Kept: files whose `license` field is MIT, Apache-2.0,
  BSD-2/3-Clause, ISC, CC0-1.0 or Unlicense. That field is **GitHub's repository-level licence, unverified per file**.
  Then 500 files per language, drawn at random; all eight languages reached 500. Rust had only 518 candidates and SQL
  581, so those samples are most of the files that passed.
- **Quality filters**, applied before a file counts towards the 500, in this order. A dropped file is counted under
  the first rule it fails, in each manifest. All counts below are `measured`, per language.

  | Rule | Drops a file when | Candidates dropped |
  |---|---|---|
  | XML | it starts `<?xml`, `<!DOCTYPE` or `<TS ` | 268 TypeScript (Qt `*.ts` translations), 1 each in Python and Java |
  | Line length, alphanumeric share | longest line > 1,000, mean > 100, or under 25% alphanumeric | none |
  | Generated or minified | "generated by", "do not edit", "auto-generated", "@generated" or "sourceMappingURL" in the first 5 lines, or `.min.` in the path | 3 (Rust, SQL) to 348 (Java) |
  | Size | over 100,000 bytes | 2 (Rust) to 220 (JavaScript) |
  | Vendored | a directory named `dist`, `build`, `vendor`, `node_modules` or `third_party` | 6 (Rust) to 1,418 (JavaScript) |
  | Bundle | a signature in the first 2 KB (below) | 44 JavaScript, 1 TypeScript |

  - **`github-code-clean` already applies the line-length and alphanumeric filters**, so they drop nothing here.
  - Bundle signatures: `__webpack_require__`, `webpackBootstrap`, `require=(function`, `(function(f){if(typeof exports`,
    `typeof require=="function"&&require` and `map of requireuires`; `!function(e){`
    followed by a module map; and a `.js` file opening with a `/*!` banner that has more than 5 unindented `define(` or
    `require(` calls. The list is `FILTERS` in `src/bda/tokenizer/e3.py`.
  - The last two strings match browserify's older minified prelude (`browser-pack` 6.0.2 and earlier) and its
    unminified prelude. The 6.1.0 minified form (`"function"==typeof require&&require`) is not matched; no sampled
    file contains it (`measured`).
  - These are heuristics: a concatenated script without any of the signatures still passes.
- **finemath and peS2o are not uniform samples**: the Task 5 sampler reads the starts of a few files through a
  10,000-document shuffle buffer. In peS2o, 1,162 of the 2,000 documents are under 3,000 characters (`measured`,
  `docs_under_3000_chars` in its manifest).
  The xLAM and code rows are random draws from what was read.

## Fertility (tokens per unit, lower is better)

Setup: total tokens over total units, data above, tokenizer revisions above, Apple M6, 2026-12-22. Compare along a
row, not down a column.

| Set (unit) | gemma-4 | sarvam-30b | qwen3.8 | llama-4 | deepseek-v4 | krutrim-2 | brahmic-131k | o200k | Tag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Code, all** (lexeme) | 1.90 | 1.90 | 1.73 | 1.58 | 1.70 | 1.71 | 1.60 | 1.57 | measured |
| Python | 1.91 | 1.91 | 1.68 | 1.56 | 1.68 | 1.67 | 1.58 | 1.56 | measured |
| JavaScript | 1.86 | 1.86 | 1.70 | 1.56 | 1.67 | 1.66 | 1.57 | 1.55 | measured |
| TypeScript | 1.79 | 1.79 | 1.66 | 1.52 | 1.62 | 1.61 | 1.52 | 1.51 | measured |
| Java | 2.08 | 2.08 | 1.89 | 1.76 | 1.88 | 1.88 | 1.77 | 1.75 | measured |
| Go | 1.93 | 1.93 | 1.78 | 1.62 | 1.74 | 1.73 | 1.64 | 1.62 | measured |
| Rust | 1.75 | 1.75 | 1.60 | 1.44 | 1.56 | 1.54 | 1.46 | 1.44 | measured |
| C++ | 1.88 | 1.88 | 1.70 | 1.55 | 1.68 | 1.68 | 1.56 | 1.54 | measured |
| SQL | 2.04 | 2.04 | 1.93 | 1.69 | 1.81 | 1.97 | 1.78 | 1.71 | measured |
| **Math** (LaTeX lexeme) | 1.20 | 1.20 | 1.18 | 1.06 | 1.08 | 1.16 | 1.10 | 1.09 | measured |
| **Science** (word) | 1.38 | 1.39 | 1.42 | 1.34 | 1.35 | 1.40 | 1.39 | 1.37 | measured |
| **Agent queries** (word) | 1.64 | 1.64 | 1.64 | 1.49 | 1.52 | 1.68 | 1.50 | 1.49 | measured |
| **Tool calls** (JSON lexeme) | 2.21 | 2.21 | 2.16 | 2.09 | 2.17 | 2.22 | 2.11 | 2.10 | measured |

**Note.** The pooled code level depends on which files the filters let in and on comments (o200k 1.57, 1.31 without
them). It does not hang on a few large files: without the 10 largest of each language it is still 1.57. The order of
the tokenizers is the same in all three, except that gemma-4 and sarvam-30b (within 0.0003 tokens per lexeme of each
other) swap when comments are removed. All `measured`. finemath and peS2o are not uniform samples of their datasets.

![Tokens per unit by domain](../../figures/e3_domain_light.svg)

## Tokens per character (lower is better)

Setup: total tokens over total NFC characters, data above, tokenizer revisions above, Apple M6, 2026-12-22.

| Set | gemma-4 | sarvam-30b | qwen3.8 | llama-4 | deepseek-v4 | krutrim-2 | brahmic-131k | o200k | Tag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Code, all | 0.3074 | 0.3074 | 0.2805 | 0.2560 | 0.2751 | 0.2766 | 0.2593 | 0.2551 | measured |
| Math | 0.3119 | 0.3130 | 0.3067 | 0.2761 | 0.2814 | 0.3032 | 0.2876 | 0.2841 | measured |
| Science | 0.2207 | 0.2216 | 0.2277 | 0.2150 | 0.2153 | 0.2235 | 0.2230 | 0.2192 | measured |
| Agent queries | 0.2877 | 0.2877 | 0.2874 | 0.2611 | 0.2658 | 0.2935 | 0.2628 | 0.2611 | measured |
| Tool calls | 0.2787 | 0.2787 | 0.2728 | 0.2638 | 0.2741 | 0.2801 | 0.2663 | 0.2648 | measured |
| HumanEval | 0.3340 | 0.3340 | 0.3170 | 0.2933 | 0.2976 | 0.3073 | 0.2951 | 0.2934 | measured |
| MBPP | 0.3876 | 0.3876 | 0.3318 | 0.3176 | 0.3265 | 0.3377 | 0.3195 | 0.3169 | measured |
| GSM8K (test) | 0.3511 | 0.3511 | 0.3529 | 0.3022 | 0.3032 | 0.3512 | 0.3027 | 0.3014 | measured |
| GSM8K (train) | 0.3505 | 0.3505 | 0.3525 | 0.3006 | 0.3015 | 0.3508 | 0.3010 | 0.2995 | measured |

**HumanEval, MBPP (sanitized test) and GSM8K are evaluation sets: measurement only.** Their text is read from the
Hugging Face cache, never written under `data/`, never committed and never used for training.

**Reference check: passed, 18 of 18 within 5e-5.** HumanEval, MBPP and GSM8K-train for six tokenizers equal the
`published` values in the
[lab's comparison table](https://github.com/theschoolofai/era-v5-lab/blob/3af7741b/teams/03-tokenizer/COMPARE.md)
(copied to `reference.json`). The lab's GSM8K row is the train split, so it is measured here too.

## Sensitivity of the code numbers

Setup: the code files above (and the same files with comments removed, or without the 10 longest of each language),
tokenizer revisions above, Apple M6, 2026-12-22. Per-language rows are in the CSV.

| Code, all (tokens per lexeme) | gemma-4 | sarvam-30b | qwen3.8 | llama-4 | deepseek-v4 | krutrim-2 | brahmic-131k | o200k | Tag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| As sampled | 1.90 | 1.90 | 1.73 | 1.58 | 1.70 | 1.71 | 1.60 | 1.57 | measured |
| Comments and docstrings removed | 1.61 | 1.61 | 1.45 | 1.31 | 1.41 | 1.43 | 1.33 | 1.31 | measured |
| 10 largest files per language removed | 1.90 | 1.90 | 1.72 | 1.58 | 1.69 | 1.70 | 1.60 | 1.57 | measured |

- Comments are 15% (SQL, TypeScript) to 26% (Python, Rust) of non-space characters (`measured`, `comment_char_share`
  in the manifests). A whole comment is one lexeme, so removing them lowers the level by 15% to 17%.
- The 10 largest of each language's 500 files hold 18% (C++) to 31% (SQL) of its characters, and 29% for JavaScript
  (`measured`, `top10_char_share`). Removing them moves the pooled level by less than 1%.
- C and C++ preprocessor lines are comment tokens to pygments, so an `#include` line is only a few lexemes. They are
  kept when comments are removed.

## Findings

1. **o200k and llama-4 are the cheapest on code** (1.57 and 1.58 tokens per lexeme), then brahmic-131k (1.60).
   gemma-4 and sarvam-30b need 21% more tokens than o200k (1.90). o200k is cheapest in six languages; llama-4 in Rust
   and SQL.
2. **llama-4 is the cheapest, or tied, on math, science, agent queries and tool calls.**
3. **The spread depends on the domain.** Most to least expensive tokenizer: 1.21× on code, 1.13× on math, 1.12× on
   agent queries, 1.06× on science prose and on tool calls.
4. **gemma-4 and sarvam-30b, the cheapest on Indic text in E2, are the most expensive on code and math.**
5. **The lab's small code sets rank the tokenizers much as GitHub code does**: o200k, llama-4 and brahmic-131k first,
   gemma-4 and sarvam-30b last. With comments, GitHub code is cheaper per character (o200k 0.255) than HumanEval
   (0.293) or MBPP (0.317), so those two overstate the per-character token cost of GitHub code. With comments removed
   it is still cheaper (0.259).

## Not covered

- **NPTEL science** (lectures with human translations, the India-first science source) is not measured: the registry
  holds it (`nptel`, `hold`) because the NPTEL site terms are unverified.
- **Agentic traces beyond xLAM**, such as multi-turn coding or tool-use trajectories, are not measured: E3 set up no
  such dataset, so "agentic" here means xLAM's single-query tool calls.
