# E3: fertility by domain (code, math, science, agentic)

**Setup.** What: the eight E2 tokenizers on domain text, encoding only, no special tokens. Tokenizer revisions:
gemma-4 `842da379`, sarvam-30b `071ae95e`, qwen3.8 `1d4bf0f2`, llama-4 `afd8e498`, deepseek-v4 `8855555d`,
krutrim-2 `b2f44114`, brahmic-131k `93df154c`, o200k `tiktoken-0.14.0` (full ids in
[E2](../E2/NOTES.md) and the CSV). Hardware: Apple M6, 32 GB (CPU only). Python 3.12, tokenizers 0.23.3,
tiktoken 0.14.0, pygments 2.21.0, datasets 5.2.0. Date: 2026-12-22.

Run with `bash experiments/E3/run.sh` (needs `HF_TOKEN` with the xLAM terms accepted). It writes
`results/domain_fertility.csv`, `results/manifests/` and `figures/e3_domain_{light,dark}.svg`, and fails without
writing the CSV if a published lab value does not reproduce.

## How can one talk about fertility for code?

Fertility is `tokens / units`. It only needs a unit that (1) means something in the domain and (2) is fixed without
looking at any tokenizer. For prose the whitespace word does both. For code it does neither: how many "words" a line
has depends on how it was formatted.

Setup: two spellings of one Python line, o200k, Apple M6, 2026-12-22. Tag: `observed` (one-off check, not in run.sh).

| Text | Whitespace words | Code lexemes | o200k tokens |
|---|---:|---:|---:|
| `total=sum(prices[0:n])` | 1 | 11 | 8 |
| `total = sum( prices[ 0 : n ] )` | 9 | 11 | 12 |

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
  spends 2.10 tokens per code lexeme, o200k 1.73".
- **Across domains, fertilities cannot be compared**, because a JSON lexeme and a word are different things. To budget
  tokens for a mix of domains, use tokens per character (second table).
- **Per lexeme is not per idea.** A whole comment, docstring or JSON description is one unit, so it raises fertility.
  The sensitivity rows below show by how much.

## Samples

Setup: what was sampled, seed 1234, revisions below. Counts are `measured`. Only manifests are committed
(`results/manifests/`), never the text.

| Set | Dataset @ revision | Licence | Documents | Characters | Units |
|---|---|---|---:|---:|---:|
| code | `codeparrot/github-code-clean` @ `c48d40f9` | per file, permissive only | 4,000 (500 × 8) | 35,739,681 | 5,510,383 |
| math | `HuggingFaceTB/finemath`, `finemath-4plus` @ `e92b25a6` | ODC-By-1.0 | 2,000 | 10,385,090 | 2,702,898 |
| science | `allenai/peS2o`, v2 train @ `636a503e` | ODC-By-1.0 | 2,000 | 23,999,300 | 3,839,002 |
| agent queries | `Salesforce/xlam-function-calling-60k` @ `26d14ebf`, `query` | CC-BY-4.0 | 2,000 | 222,918 | 39,003 |
| tool calls | the same rows, `tools` + `answers` | CC-BY-4.0 | 2,000 | 2,540,208 | 320,628 |

- **Code selection.** The Stack is gated and its terms are not accepted, so this is `github-code-clean`. One row group
  from each of 21 files (picked by the seed) gave the candidates. Kept: MIT, Apache-2.0, BSD-2/3-Clause, ISC, CC0-1.0
  and Unlicense, by the dataset's per-file `license` field. Then 500 files per language, drawn at random; all eight
  languages reached 500. Rust had only 529 candidates and SQL 598, so those samples are most of the permissive files that were read.
- **XML is left out.** GitHub files Qt translation XML (`*.ts`) under TypeScript. In a first run, 27 such files were
  45% of the TypeScript characters and the lexer read them character by character (`observed`, one-off check).
  Files that start with `<?xml`, `<!DOCTYPE` or `<TS ` are now skipped.
- **finemath and peS2o are not uniform samples**: the Task 5 sampler reads the starts of a few files through a
  10,000-document shuffle buffer. In peS2o, 1,162 of the 2,000 documents are under 3,000 characters (`observed`).
  The xLAM and code rows are random draws from what was read.

## Fertility (tokens per unit, lower is better)

Setup: total tokens over total units, data above, tokenizer revisions above, Apple M6, 2026-12-22. Compare along a
row, not down a column.

| Set (unit) | gemma-4 | sarvam-30b | qwen3.8 | llama-4 | deepseek-v4 | krutrim-2 | brahmic-131k | o200k | Tag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Code, all** (lexeme) | 2.10 | 2.10 | 1.94 | 1.74 | 1.85 | 1.90 | 1.76 | 1.73 | measured |
| Python | 1.83 | 1.83 | 1.63 | 1.51 | 1.62 | 1.61 | 1.52 | 1.50 | measured |
| JavaScript | 2.14 | 2.14 | 1.98 | 1.81 | 1.90 | 1.91 | 1.81 | 1.80 | measured |
| TypeScript | 2.08 | 2.08 | 1.96 | 1.79 | 1.88 | 1.88 | 1.79 | 1.78 | measured |
| Java | 2.10 | 2.10 | 1.91 | 1.76 | 1.89 | 1.90 | 1.76 | 1.74 | measured |
| Go | 2.42 | 2.42 | 2.30 | 2.09 | 2.23 | 2.28 | 2.12 | 2.08 | measured |
| Rust | 2.06 | 2.06 | 1.88 | 1.68 | 1.81 | 1.85 | 1.69 | 1.67 | measured |
| C++ | 1.87 | 1.87 | 1.70 | 1.55 | 1.68 | 1.67 | 1.57 | 1.55 | measured |
| SQL | 2.29 | 2.29 | 2.14 | 1.73 | 1.84 | 2.14 | 1.82 | 1.74 | measured |
| **Math** (LaTeX lexeme) | 1.20 | 1.20 | 1.18 | 1.06 | 1.08 | 1.16 | 1.10 | 1.09 | measured |
| **Science** (word) | 1.38 | 1.39 | 1.42 | 1.34 | 1.35 | 1.40 | 1.39 | 1.37 | measured |
| **Agent queries** (word) | 1.64 | 1.64 | 1.64 | 1.49 | 1.52 | 1.68 | 1.50 | 1.49 | measured |
| **Tool calls** (JSON lexeme) | 2.21 | 2.21 | 2.16 | 2.09 | 2.17 | 2.22 | 2.11 | 2.10 | measured |

![Tokens per unit by domain](../../figures/e3_domain_light.svg)

## Tokens per character (lower is better)

Setup: total tokens over total NFC characters, data above, tokenizer revisions above, Apple M6, 2026-12-22.

| Set | gemma-4 | sarvam-30b | qwen3.8 | llama-4 | deepseek-v4 | krutrim-2 | brahmic-131k | o200k | Tag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Code, all | 0.3234 | 0.3234 | 0.2989 | 0.2676 | 0.2857 | 0.2936 | 0.2711 | 0.2670 | measured |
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

Setup: the code files above, tokenizer revisions above, Apple M6, 2026-12-22.

| Code, all (tokens per lexeme) | gemma-4 | sarvam-30b | qwen3.8 | llama-4 | deepseek-v4 | krutrim-2 | brahmic-131k | o200k | Tag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| As sampled | 2.10 | 2.10 | 1.94 | 1.74 | 1.85 | 1.90 | 1.76 | 1.73 | measured |
| Comments and docstrings removed | 1.75 | 1.75 | 1.59 | 1.41 | 1.51 | 1.57 | 1.43 | 1.41 | measured |
| 10 largest files per language removed | 1.88 | 1.88 | 1.72 | 1.57 | 1.68 | 1.69 | 1.59 | 1.56 | observed (one-off) |

- Comments are 9% (SQL) to 36% (JavaScript) of non-space characters (`measured`, `comment_char_share` in the
  manifests). They cost about as many tokens per character as code, but a whole comment is one lexeme.
- A few large files carry much of the weight: the 10 largest of 500 hold 68% of the JavaScript characters
  (`observed`, one-off check).
- **The level moves by 10% to 19%; the order of the tokenizers on pooled code does not.**
- C and C++ preprocessor lines are comment tokens to pygments, so `#include <iostream>` is only 3 lexemes. They are
  kept when comments are removed.

## Findings

1. **o200k and llama-4 are the cheapest on code** (1.73 and 1.74 tokens per lexeme), then brahmic-131k (1.76).
   gemma-4 and sarvam-30b need 21% more tokens than o200k (2.10). o200k is cheapest or tied in seven languages;
   llama-4 is cheapest in SQL.
2. **llama-4 is the cheapest, or tied, on math, science, agent queries and tool calls.**
3. **The spread depends on the domain.** Most to least expensive tokenizer: 1.21× on code, 1.13× on math, 1.12× on
   agent queries, 1.06× on science prose and on tool calls.
4. **gemma-4 and sarvam-30b, the cheapest on Indic text in E2, are the most expensive on code and math.**
5. **The lab's small code sets rank the tokenizers much as GitHub code does**: o200k, llama-4 and brahmic-131k first,
   gemma-4 and sarvam-30b last. GitHub code is cheaper per character (o200k 0.267) than HumanEval (0.293) or MBPP
   (0.317), so those two overstate the per-character token cost of GitHub code.
