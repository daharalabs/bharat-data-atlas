# E4: vocabulary sweep and the vocab decision

**Result: no size in the sweep passes the frozen rule, so E4 picks no vocabulary size.** The rule was not changed.
What blocks the largest size is Urdu (1.29× English) and Punjabi (1.31×) against a limit of 1.25×
(`results/decision.json`). What to do about it is an open decision: see "What would have to give".

**Setup.** What: our byte-level BPE with a script split (`src/bda/tokenizer/train_bpe.py`), 327,680 tokens trained
once per alpha and cut to each size. Data: the corpora of "Training corpus" below, **all of it** (2,999.8 M characters,
4.93 GB of UTF-8 per alpha); FLORES-200 dev+devtest; E3's code, math, science and agentic documents. Tokenizer file
sha256: `results/sweep.csv`. Apple M6, 32 GB (CPU only), on battery with other applications open. Python 3.12,
tokenizers 0.23.3, tiktoken 0.14.0, pygments 2.21.0. 2026-12-23. Run: `experiments/E4/run.sh`.

**Course link.** ERA V5 (The School of AI), Session 3: this answers the assignment's fertility question (fertility per
language and domain, and the vocabulary size that follows), and dividing the Indic share by temperature sampling
(`words^alpha`) is the course's idea.

## The rule (frozen before the run)

The smallest V of 64K to 320K at which, for some alpha:

1. every one of the 12 Indian languages has parity at most 1.25, **or** the next size lowers the mean Indic fertility
   by less than 1%;
2. at most 5% of the non-special ids are under-trained (seen fewer than 100,000 times in a 10T-token budget);
3. code and math tokens per unit are each at most 2% above o200k's.

Ties go to the smaller V, then alpha is the one with the best mean Indic parity there. Mean Indic fertility and parity
are unweighted means over the 12 languages. "Within 2% of o200k" is read as "at most 2% above"; ours is above o200k
at every size and alpha, so reading it as two-sided changes nothing.

**What the "none" result depends on.** Only one reading changes it: what clause 1 means at the largest size.

- **The largest size has no next size**, so at 327,680 clause 1 can only be met by parity at most 1.25. It is not met
  by the knee: the last measured step, 262,144 to 327,680, still lowers the mean Indic fertility by about 3%. If "no
  next size" counted as meeting the knee clause, the rule would return 327,680 at alpha 0.3.
- **"For some alpha"** is our reading too (the rule says which alpha to pick at the chosen V, not how to test V across
  alphas), and it is the most lenient one. No size passes even so, so a stricter reading also gives none.

## Sweep

Setup: data and tokenizers above, 2026-12-23. Tag: **measured**, except the embedding share, an **estimate**
(`2·V·d/N`, d = 6,144, N = 40·10⁹, not tied). "Over" counts the languages above 1.25 parity. Code and math are against
o200k. "Under" is the under-trained share, "half" the same from half the sample, "never" the ids not seen at all.

| V | alpha | en fertility | Indic fertility | Indic parity | Over | Code | Math | Under | half | never | Embedding |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 65,536 | 0.3 | 1.366 | 2.136 | 1.391 | 11 | +11.9% | +8.6% | 0.11% | 0.15% | 0.06% | 2.0% |
| 65,536 | 0.5 | 1.363 | 2.168 | 1.413 | 11 | +11.6% | +8.4% | 0.11% | 0.18% | 0.07% | 2.0% |
| 65,536 | 0.7 | 1.358 | 2.217 | 1.448 | 10 | +11.4% | +8.2% | 0.15% | 0.27% | 0.09% | 2.0% |
| 98,304 | 0.3 | 1.315 | 1.968 | 1.333 | 10 | +8.1% | +6.2% | 0.18% | 0.26% | 0.11% | 3.0% |
| 98,304 | 0.5 | 1.313 | 1.994 | 1.351 | 10 | +7.9% | +6.1% | 0.17% | 0.29% | 0.12% | 3.0% |
| 98,304 | 0.7 | 1.309 | 2.035 | 1.381 | 9 | +7.7% | +5.9% | 0.27% | 0.44% | 0.17% | 3.0% |
| 131,072 | 0.3 | 1.288 | 1.855 | 1.285 | 9 | +5.8% | +4.9% | 0.27% | 0.40% | 0.18% | 4.0% |
| 131,072 | 0.5 | 1.287 | 1.880 | 1.303 | 8 | +5.7% | +4.8% | 0.28% | 0.43% | 0.18% | 4.0% |
| 131,072 | 0.7 | 1.285 | 1.915 | 1.328 | 8 | +5.4% | +4.6% | 0.40% | 0.64% | 0.26% | 4.0% |
| 163,840 | 0.3 | 1.271 | 1.785 | 1.255 | 8 | +4.4% | +3.9% | 0.38% | 0.59% | 0.26% | 5.0% |
| 163,840 | 0.5 | 1.269 | 1.805 | 1.270 | 7 | +4.2% | +3.8% | 0.40% | 0.65% | 0.28% | 5.0% |
| 163,840 | 0.7 | 1.267 | 1.837 | 1.293 | 8 | +4.0% | +3.7% | 0.59% | 1.00% | 0.40% | 5.0% |
| 196,608 | 0.3 | 1.259 | 1.730 | 1.230 | 4 | +3.3% | +3.3% | 0.52% | 0.81% | 0.36% | 6.0% |
| 196,608 | 0.5 | 1.257 | 1.749 | 1.243 | 7 | +3.1% | +3.2% | 0.54% | 0.88% | 0.39% | 6.0% |
| 196,608 | 0.7 | 1.255 | 1.778 | 1.265 | 7 | +2.9% | +3.1% | 0.80% | 1.40% | 0.56% | 6.0% |
| 229,376 | 0.3 | 1.250 | 1.688 | 1.210 | 2 | +2.4% | +2.8% | 0.67% | 1.07% | 0.48% | 7.0% |
| 229,376 | 0.5 | 1.249 | 1.706 | 1.223 | 5 | +2.3% | +2.7% | 0.71% | 1.16% | 0.52% | 7.0% |
| 229,376 | 0.7 | 1.247 | 1.732 | 1.242 | 7 | +2.1% | +2.6% | 1.04% | 1.88% | 0.73% | 7.0% |
| 262,144 | 0.3 | 1.243 | 1.655 | 1.194 | 2 | +1.7% | +2.5% | 0.87% | 1.40% | 0.63% | 8.1% |
| 262,144 | 0.5 | 1.242 | 1.671 | 1.206 | 2 | +1.6% | +2.4% | 0.93% | 1.53% | 0.68% | 8.1% |
| 262,144 | 0.7 | 1.240 | 1.696 | 1.224 | 6 | +1.4% | +2.3% | 1.36% | 2.51% | 0.97% | 8.1% |
| 327,680 | 0.3 | 1.233 | 1.605 | 1.169 | 2 | +0.6% | +2.0% | 1.35% | 2.16% | 0.99% | 10.1% |
| 327,680 | 0.5 | 1.232 | 1.618 | 1.179 | 2 | +0.5% | +1.9% | 1.43% | 2.37% | 1.07% | 10.1% |
| 327,680 | 0.7 | 1.230 | 1.640 | 1.195 | 3 | +0.3% | +1.8% | 2.12% | 3.99% | 1.52% | 10.1% |

![Mean Indic fertility by vocabulary size](../../figures/e4_knee_light.svg)

- **Parity is the clause that fails.** At 262,144 and 327,680 (alpha 0.3 and 0.5) only Urdu and Punjabi are above
  1.25. At alpha 0.3 they are 1.30 and 1.33 at 262,144, and 1.29 and 1.31 at 327,680.
- **The knee is never reached.** Every step still lowers the mean Indic fertility by 1.97% or more; the last one,
  262,144 to 327,680, by 3.0% to 3.3%.
- **Code passes from 262,144, math only at 327,680**, and there by 0.04 to 0.18 points.
- **Under-training does not bind** (2.1% at most).
- **Alpha 0.3 is best at every size**: the most room for the small languages. It is the lowest alpha tried.

### Why math is above o200k

A digit is one token in our split, while o200k keeps up to three together. In E3's documents, splitting digits singly
adds at most 162,552 tokens in math and 126,110 in code, 5.5% and 2.1% of o200k's totals (measured: a count of the
digit runs, `results/digit_bound.csv`, written by `e4 checks`). That bound is above the math gap at 262,144 and
327,680 (+1.8% to +2.5%), so the single-digit rule alone could account for it there. It cannot account for all of the
8.6% at 65,536, where the vocabulary size matters too.

## What would have to give

Setup: `decide_vocab` run again on `results/sweep.csv` with one or two limits changed, by
`python -m bda.tokenizer.e4 checks` (`results/rule_variants.csv`). **These are not the decision**; they show which
limit binds. Tag: measured.

| Change to the rule | Smallest passing V | alpha |
|---|---:|---:|
| none (as frozen) | none | – |
| parity limit 1.30 | none | – |
| parity limit 1.35 | 327,680 | 0.3 |
| no parity clause | 327,680 | 0.3 |
| code and math slack 2.5% | none | – |
| parity 1.35 and slack 2.5% | 262,144 | 0.3 |
| knee at 3.5% and slack 2.5% | 262,144 | 0.3 |
| if "no next size" counted as meeting the knee clause, the rule would return | 327,680 | 0.3 |

- **Closest to the frozen rule: 327,680 at alpha 0.3.** It meets every limit except parity for Urdu and Punjabi.
- **Recommendation (a judgement, not the rule): 262,144 at alpha 0.3.** It is Gemma 4's size. Against 327,680 it
  gives up 3% of mean Indic fertility and half a point of math, and saves 2 points of a 40B's parameters. It needs
  exceptions to parity, Urdu 1.301 and Punjabi 1.332 (measured 1.3002 and 1.3312), or a single limit of 1.35, and to
  math, 2.5% above o200k instead of 2%.
- **Untested levers** for Urdu and Punjabi: a larger share of the corpus for them (Punjabi is 2.5% at alpha 0.3, and
  its parity improves as alpha falls), or a lower alpha than 0.3. Both need new trainings.

## Fertility targets (question 4 of the ERA V5 Session 3 assignment)

Since the rule picks no size, these are the measured values of the recommended tokenizer (262,144, alpha 0.3) and of
the closest one to the rule (327,680, alpha 0.3). **Neither is rule-chosen.** They are what the 40B's tokenizer can
reach today.

Setup: tokens per whitespace word on FLORES-200 dev+devtest; ours 2026-12-23 on an Apple M6, 32 GB, CPU only
(`tokenizer.json` sha256: 262K `34008c4a53ebafc4eb5477849864d7ac4b5febed696e80ecbbb5f29e86f4420f`,
327K `8761ca006eac86ef883b6d56b083d3cc0fc6852e26ece68861689012a1d3ffab`), the others from
[E2](../E2/NOTES.md). "Best published" is the best of E2's eight tokenizers. Parity is tokens per sentence against
the same tokenizer's English. Tag: measured. Lower is better.

| Language | **ours 262K** (recommended, not rule-chosen) | ours 327K (not rule-chosen) | gemma-4 | sarvam-30b | o200k | brahmic-131k | Best published | ours parity, 262K / 327K |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| en | **1.243** | 1.233 | 1.237 | 1.237 | 1.223 | 1.235 | 1.223 o200k | – |
| hi | **1.302** | 1.281 | 1.386 | 1.386 | 1.643 | 1.643 | 1.386 gemma-4 | 1.23 / 1.22 |
| bn | **1.480** | 1.444 | 1.676 | 1.676 | 2.333 | 2.330 | 1.676 gemma-4 | 1.06 / 1.05 |
| mr | **1.601** | 1.556 | 1.999 | 1.999 | 2.574 | 2.572 | 1.999 gemma-4 | 1.12 / 1.09 |
| te | **1.823** | 1.759 | 2.830 | 2.319 | 3.049 | 3.029 | 2.319 sarvam-30b | 1.14 / 1.11 |
| ta | **1.837** | 1.775 | 2.365 | 2.365 | 3.150 | 3.117 | 2.365 gemma-4 | 1.13 / 1.11 |
| gu | **1.583** | 1.535 | 2.401 | 1.934 | 2.290 | 2.275 | 1.934 sarvam-30b | 1.22 / 1.19 |
| ur | **1.276** | 1.256 | 1.490 | 1.490 | 1.601 | 7.370 | 1.490 gemma-4 | 1.30 / 1.29 |
| kn | **2.015** | 1.936 | 3.261 | 2.562 | 3.304 | 3.273 | 2.562 sarvam-30b | 1.19 / 1.15 |
| or | **1.655** | 1.600 | 4.834 | 1.966 | 6.795 | 4.129 | 1.966 sarvam-30b | 1.20 / 1.17 |
| ml | **2.196** | 2.106 | 3.327 | 2.935 | 3.496 | 3.474 | 2.935 sarvam-30b | 1.21 / 1.17 |
| pa | **1.406** | 1.371 | 2.824 | 1.631 | 2.719 | 2.595 | 1.631 sarvam-30b | 1.33 / 1.31 |
| as | **1.688** | 1.638 | 2.816 | 2.816 | 2.762 | 2.754 | 2.754 brahmic-131k | 1.20 / 1.17 |
| **Indic mean** | **1.655** | 1.605 | 2.601 | 2.090 | 2.976 | 3.213 | – | 1.19 / 1.17 |

Setup: tokens per unit on E3's documents (units as in [E3](../E3/NOTES.md)); ours 2026-12-23 on an Apple M6, 32 GB,
CPU only (`tokenizer.json` sha256: 262K `34008c4a53ebafc4eb5477849864d7ac4b5febed696e80ecbbb5f29e86f4420f`,
327K `8761ca006eac86ef883b6d56b083d3cc0fc6852e26ece68861689012a1d3ffab`). "Best published" is the
best of E3's eight. Tag: measured. Compare along a row, not down a column.

| Domain (unit) | **ours 262K** (recommended, not rule-chosen) | ours 327K (not rule-chosen) | gemma-4 | sarvam-30b | o200k | brahmic-131k | Best published |
|---|---:|---:|---:|---:|---:|---:|---|
| Code (lexeme) | **1.602** | 1.584 | 1.897 | 1.897 | 1.574 | 1.600 | 1.574 o200k |
| Math (LaTeX lexeme) | **1.118** | 1.113 | 1.198 | 1.202 | 1.091 | 1.105 | 1.061 llama-4 |
| Science (word) | **1.383** | 1.370 | 1.380 | 1.385 | 1.370 | 1.394 | 1.344 llama-4 |
| Agent queries (word) | **1.629** | 1.621 | 1.644 | 1.644 | 1.492 | 1.502 | 1.492 llama-4 |
| Tool calls (JSON lexeme) | **2.052** | 2.044 | 2.208 | 2.208 | 2.098 | 2.110 | 2.090 llama-4 |

Code by language, tokens per lexeme, ours at 262,144 alpha 0.3 (measured): Python 1.58, JavaScript 1.59, TypeScript
1.53, Java 1.77, Go 1.60, Rust 1.44, C++ 1.58, SQL 1.81.

Our tokenizers here are for research use only: see the licence note under "Training corpus".

## Against Gemma 4 and the others

Setup: the tables above; ours is 262,144 at alpha 0.3, **recommended, not rule-chosen**. Tag: measured.

- **Gemma 4 (262,144, the same size):** 36% fewer tokens on the mean of the 12 Indian languages (1.655 against
  2.601), parity 1.19 against 1.88, 16% fewer on code, 7% fewer on math, 7% fewer on tool calls, level on science
  and agent queries (within 1%). The 2.70 quoted for Gemma 4 elsewhere is its mean over 11 languages, without Urdu.
- **Sarvam-30B (262,144):** 21% fewer Indic tokens (1.655 against 2.090), the same code and math advantage as over
  Gemma 4.
- **o200k (200,019):** 44% fewer Indic tokens. Ours needs 1.7% more tokens than o200k on code, 2.5% more on math and
  9% more on agent queries.
- **BrahmicTokenizer-131K:** at its own size, ours at 131,072 has a mean of 1.855 against 3.213 (2.84 without
  Urdu, where it needs 7.37 tokens per word).
- **English is not what flatters our parity:** 1.243 tokens per word, against 1.237 for Gemma 4 and 1.223 for o200k.
- **The comparison favours us in one way:** our training mix was chosen for this language set, 40.8% Indic.

## The 64K proxy tokenizer (for M4)

The first 65,536 ids of the alpha 0.3 training (the recommended alpha, and the best mean parity at every size):
mean Indic fertility 2.136, parity 1.391, code 1.761 tokens per lexeme (measured). Ids fit in uint16. Its
`tokenizer.json` is 6,036,403 bytes, over the 5 MB limit, so it is **not committed**:

- sha256 `ff8846215575595609d5554d597fe60dd5c2577c8469b728421f688e43fd52f6`
- rebuild: the command in `results/decision.json` (`proxy.rebuild`), after the corpus has been built.

Research use only: see the licence note under "Training corpus".

## Training and memory

Setup: `RAYON_NUM_THREADS`, `/usr/bin/time -l` (macOS); slices are the same share of every part of the alpha 0.5
corpus. GB is 10⁹ bytes. Tag: measured, by the commands below. On battery with other applications open, so times are
rough.

```bash
# slices: F is 0.05, 0.1015, 0.203 and 0.406 (150 M to 1,218 M characters)
.venv/bin/python -m bda.tokenizer.e4 slice --corpus data/E4/alpha0.5 --fraction $F --out data/E4/slices/alpha0.5_$F
# 4 threads; drop RAYON_NUM_THREADS=4 for the default of 12. "peak memory footprint" and "maximum resident set size"
# are printed in bytes
RAYON_NUM_THREADS=4 caffeinate -ims /usr/bin/time -l .venv/bin/python -m bda.tokenizer.e4 train \
  --corpus data/E4/slices/alpha0.5_$F --out data/E4/calib/f$F.json
shasum -a 256 data/E4/calib/f$F.json  # the same file twice, or with another thread count
# the full corpus: A is 0.3, 0.5 and 0.7
RAYON_NUM_THREADS=4 caffeinate -ims /usr/bin/time -l .venv/bin/python -m bda.tokenizer.e4 train \
  --corpus data/E4/alpha$A --out data/E4/tok/alpha$A/tokenizer_327680.json
# the sweep (it rewrites results/sweep.csv; run e4 decide after it)
caffeinate -ims /usr/bin/time -l .venv/bin/python -m bda.tokenizer.e4 sweep
```

| Characters | Threads | Peak footprint, GB | Max RSS, GB | Wall, s |
|---:|---:|---:|---:|---:|
| 150 M | default (12) | 3.4 and 3.2 (two runs) | 3.9 and 4.0 | 31, 30 |
| 304 M | default | 6.4 | 6.4 | 39 |
| 304 M | 4 | 5.4 | 4.5 | 57 |
| 609 M | default | 9.4 | 9.8 | 54 |
| 609 M | 4 | 9.6 | 8.3 | 73 |
| 1,218 M | 4 | 13.3 | 9.1 | 159 |
| 3,000 M, alpha 0.3 | 4 | 24.9 | 13.1 | 556 |
| 3,000 M, alpha 0.5 | 4 | 24.0 | 13.8 | 645 |
| 3,000 M, alpha 0.7 | 4 | 22.3 | 13.9 | 459 |

- The slices predicted 20 to 25 GB for the full corpus, under the 26 GB limit set for this run, so nothing was cut.
- Fewer threads lowered the peak at 304 M characters and not at 609 M.
- Training gave the same file twice (150 M), and with 4 and 12 threads (304 M, 609 M). The full trainings were run
  once.
- The sweep (24 tokenizers) took 1,330 s with a peak footprint of 8.2 GB.

## How the under-trained share is measured

The sample is text the tokenizer was not trained on: what follows the training prefix in each part's pool (English
capped at 400 M characters), plus E3's code, math and tool-call documents, which the corpus leaves out. It is 212 to
269 M tokens. Each part's counts are weighted by its share of the training corpus, so the frequencies are those of
the training mix. The threshold is a frequency of 10⁻⁸, about two or three occurrences here, so the share depends on
the sample's size and would fall with a larger one (compare "half"). It assumes the 40B reads the same mix.

Setup: characters of held-out text, millions; every part is in `results/held_out.csv` (`e4 checks`). Tag: measured.

| alpha | smallest Indic part | code (8 languages) | math | JSON | English | all parts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 12.5 (as) | 39.1 | 13.4 | 4.4 | 400.0 | 964.8 |
| 0.5 | 14.3 (ur) | 39.1 | 13.4 | 4.4 | 400.0 | 964.8 |
| 0.7 | 6.9 (bn) | 39.1 | 13.4 | 4.4 | 400.0 | 964.8 |

## Not covered

- One BPE over one mixed corpus: there are no per-script merge budgets (the spec's E4 method names them), and no
  romanized or code-mixed text in the mix (E20).
- FLORES is translated news and encyclopaedia text.

## Training corpus

**Setup.** 3·10⁹ characters per alpha. Domain weights, the same at every alpha: Indic 40, English 30, code 18, math 8,
JSON 2. They add up to 98, so each share is its weight over 98. Alpha divides only the Indic share, `words^alpha` over
FineWeb-2's published word counts. Code is equal over E3's 8 languages. Data: FineWeb-2 `af9c1333`, FineWeb-Edu
`87f09149`, FineMath-4plus `e92b25a6`, github-code-clean `c48d40f9`, xLAM-60k `26d14ebf`; FLORES-200 dev+devtest left
out. No tokenizer. Apple M6, 32 GB; code files read on Modal (CPU). 2026-12-22. Run: `experiments/E4/run.sh`.

Licence note: the JSON share (2% of the corpus) comes from Salesforce/xlam-function-calling-60k, whose card is CC-BY-4.0
but limits use to research purposes. The E4 tokenizers (every size and alpha, including the 64K proxy cut) are therefore
for research use only; a release would retrain without xLAM or with a permissively licensed tool-call source.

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
    committed `math.txt` sha256 reflects the rule from before this normalisation for that one document. Rebuilding
    `math.txt` may therefore change the tokenizer sha256 and the sweep values slightly.
  - Splitting every pool on U+2028, U+2029 and `\n` finds 0 FLORES lines.
- **Disk.** Each alpha file is a prefix of one pool per part (`data/E4/pool`, 7.3 GB). On macOS the prefixes are APFS
  clones, so `du` counts them again but the three corpora add almost no disk. Elsewhere they are full copies
  (about 15 GB more).
