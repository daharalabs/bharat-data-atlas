# E4b: a merge budget for each script, for Urdu and Punjabi parity

**Result: setting S1 (Arabic and Gurmukhi budgets ×1.5) is adopted under the frozen rule of
[#26](https://github.com/daharalabs/bharat-data-atlas/issues/26).** Urdu parity falls from 1.300 to 1.256 and Punjabi
from 1.331 to 1.270; no other language's parity rises by more than 0.006, and code and math change by 0.3% and 0.2%.

**S1 is adopted under #26 only; it does not meet E4's rule:** Urdu/Punjabi parity 1.256/1.270 (limit 1.25), math
+2.66% over o200k (limit 2%), and code newly failing at +2.07% (E4 +1.74%). See "Against E4's rule".

**Setup.** What: one BPE per script bucket, combined under each setting's merge budgets (`settings.yaml`,
`src/bda/tokenizer/budget.py`, `e4b.py`), 262,144 tokens each (256 bytes, 256 special tokens). Data: E4's α = 0.3
corpus (2,999.8 M characters); 964.8 M characters of held-out documents for the allocation and the interference;
FLORES-200 dev+devtest; E3's code, math, science and agentic documents. Tokenizer sha256: `results/settings_rows.csv`
(E4's: `34008c4a53ebafc4eb5477849864d7ac4b5febed696e80ecbbb5f29e86f4420f`). Apple M6, 32 GB, CPU only, on AC power.
Python 3.12, tokenizers 0.23.3. 2026-12-23. Run: `experiments/E4b/run.sh`. All numbers are **measured** unless tagged
otherwise. The settings and the readings of the rule were
[posted on #26](https://github.com/daharalabs/bharat-data-atlas/issues/26#issuecomment-7996231925) before any training.

**Course link.** ERA V5 (The School of AI), Session 3: fertility and parity per language are the assignment's measures.

## The rule (frozen before the run)

Against E4's α = 0.3, 262,144 row (recomputed here, equal to `E4/results/sweep.csv` at its six decimals), a setting is
adopted only if:

- Urdu and Punjabi parity each fall by at least 0.03;
- no other focus language's parity rises by more than 0.01 (English, whose parity is 1 by definition, by its
  fertility);
- code and math tokens per unit each change by less than 1%.

Of the passing settings, the lowest Urdu + Punjabi parity wins, ties going to the earlier one. S0 is a control and is
never adopted. Comparisons are rounded to 1e-9.

## Allocation and budgets

Setup: as above. `e4_ids` is where E4's α = 0.3, 262,144 tokenizer put its 261,632 merge ids: each to the bucket in
whose held-out pieces it occurs most; "unseen" occurs in none, and is spread over the buckets in proportion. Source:
`results/allocation.csv`.

| bucket | e4_ids | S0 | S1 | S2 | S3 | depth trained |
|---|---:|---:|---:|---:|---:|---:|
| Latin | 85,018 | 85,547 | 81,236 | 76,923 | 85,548 | 94,103 |
| Devanagari | 29,603 | 29,788 | 28,286 | 26,785 | 24,877 | 32,767 |
| Bengali | 26,713 | 26,880 | 25,525 | 24,170 | 22,448 | 29,568 |
| Gurmukhi | 10,454 | 10,519 | 15,779 | 21,039 | 21,039 | 23,143 |
| Gujarati | 14,035 | 14,123 | 13,411 | 12,699 | 11,794 | 15,536 |
| Oriya | 11,297 | 11,368 | 10,794 | 10,221 | 9,493 | 12,505 |
| Tamil | 15,868 | 15,967 | 15,162 | 14,357 | 13,334 | 17,564 |
| Telugu | 16,146 | 16,247 | 15,428 | 14,609 | 13,568 | 17,872 |
| Kannada | 14,830 | 14,923 | 14,170 | 13,418 | 12,462 | 16,416 |
| Malayalam | 15,939 | 16,038 | 15,230 | 14,422 | 13,394 | 17,642 |
| Arabic | 13,359 | 13,442 | 20,164 | 26,885 | 26,885 | 29,574 |
| other | 1,689 | 1,700 | 1,614 | 1,528 | 1,700 | 1,870 |
| common | 5,058 | 5,090 | 4,833 | 4,576 | 5,090 | 5,599 |
| unseen | 1,623 | – | – | – | – | – |

Every bucket learned its whole depth, and every setting took exactly its budget from every bucket: none ran out.

## Settings and the rule

Setup: as above; `results/settings_rows.csv` and `results/decision.json`. Falls and rises are against E4; code and
math are the change in tokens per unit against E4.

| setting | Urdu parity (fall) | Punjabi parity (fall) | largest other rise | English fertility rise | code | math | Urdu + Punjabi | passes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| E4 (one BPE) | 1.3002 | 1.3312 | – | – | – | – | 2.6314 | – |
| S0 control | 1.2992 (0.0010) | 1.3295 (0.0017) | −0.0011 (hi) | +0.0008 | +0.05% | +0.04% | 2.6287 | no (not adoptable) |
| **S1 ×1.5** | **1.2565 (0.0437)** | **1.2699 (0.0612)** | +0.0057 (kn) | +0.0035 | +0.33% | +0.18% | 2.5264 | **yes** |
| S2 ×2 | 1.2321 (0.0681) | 1.2377 (0.0935) | +0.0151 (te) | +0.0063 | +0.63% | +0.34% | 2.4698 | no |
| S3 ×2, Indic only | 1.2376 (0.0626) | 1.2431 (0.0881) | +0.0373 (ml) | +0.0008 | +0.05% | +0.04% | 2.4807 | no |

- **S2 fails** because te, ta, kn, or and ml parity rise by more than 0.01.
- **S3 fails** because ten of the other Indic languages rise by more than 0.01 (by 0.017 to 0.037): taking the extra
  from the 8 other Indic buckets alone costs those languages much more than taking it from everything.
- **Decision:** S1 is the only setting that passes every clause, so it is adopted.

![Parity by language under each merge budget](../../figures/e4b_parity_light.svg)

**Bucketing alone leaves the numbers within 0.01 at 262,144, but not at 65,536 (the two sizes measured).** S0 has E4's own allocation, and differs
from E4 by at most 0.0027 in any language's parity or fertility. At 65,536 it does not: S0's fertility differs from
E4's cut by more than 0.01 in English, bn, mr, te, ta, gu, ur, kn, or, ml and as (all but hi and pa; see "The 64K proxy
tokenizer").

## Against E4's rule

Setup: `results/settings_rows.csv`; E4's limits from `E4/results/decision.json`. Tag: measured.

| at 262,144, α 0.3 | E4 (one BPE) | S1 | E4's limit |
|---|---:|---:|---|
| Urdu / Punjabi parity | 1.300 / 1.331 | 1.256 / 1.270 | at most 1.25: **still over** |
| under-trained share | 0.87% | 0.86% | at most 5% |
| code against o200k | +1.74% | **+2.07%** | at most +2%: **S1 now fails** |
| math against o200k | +2.47% | +2.66% | at most +2%: fails in both |

E4 had one clause fail on parity and one on math at this size; S1 also fails on code, by 0.07 points. The knee clause
is not evaluated, as there is no larger budgeted tokenizer. So the vocabulary stays a judgement: the budgets lower
Urdu and Punjabi parity, at a little code and math.

Mean Indic fertility is 1.656 under S1 against 1.655 under E4, mean Indic parity 1.189 against 1.194.

## Interference

Setup: the held-out pieces of each bucket; the share that the combined tokenizer reads differently from that bucket's
own tokenizer cut at the merges taken from it (byte strings compared). Source: `results/interference.csv`. Tag:
measured. Flag line: over 1%. **No bucket is over it.**

| bucket | S0 | S1 | S2 | S3 | S1 at 65,536 |
|---|---:|---:|---:|---:|---:|
| Latin | 0.002% | 0.002% | 0.002% | 0.002% | 0.005% |
| Devanagari | 0.003% | 0.003% | 0.003% | 0.003% | 0.007% |
| Bengali | 0.006% | 0.006% | 0.006% | 0.006% | 0.010% |
| Gurmukhi | 0.008% | 0.004% | 0.002% | 0.002% | 0.036% |
| Gujarati | 0.003% | 0.003% | 0.003% | 0.003% | 0.010% |
| Oriya | 0.008% | 0.008% | 0.008% | 0.008% | 0.032% |
| Tamil | 0.005% | 0.005% | 0.005% | 0.005% | 0.008% |
| Telugu | 0.006% | 0.006% | 0.006% | 0.006% | 0.017% |
| Kannada | 0.004% | 0.006% | 0.006% | 0.006% | 0.025% |
| Malayalam | 0.006% | 0.006% | 0.006% | 0.006% | 0.028% |
| Arabic | 0.038% | 0.032% | 0.031% | 0.031% | 0.034% |
| other | 0.671% | 0.695% | 0.836% | 0.671% | 0.771% |
| common | 0.126% | 0.126% | 0.126% | 0.126% | 0.129% |

## The 64K proxy tokenizer (for M4)

S1 combined to 65,536 tokens, byte-identical to the first 65,536 of S1's 262,144
(`results/proxy_tokenizer.json`; `bda.tokenizer.e4b.load_proxy_tokenizer` returns it and checks its sha256).
sha256 `bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3`, 6,177,357 bytes, so not committed;
`<|endoftext|>` is id 65280. Research use only (the corpus has xLAM rows, see E4's licence note).

Setup: as above; `results/settings_rows_64k.csv`, written by the `decide` step: E4's 64K cut (checked against
`E4/results/sweep.csv`), S0 combined to 65,536 tokens and the proxy, all measured in one process. Tag: measured. The
first change is what bucketing does at this size, the second what the S1 boost adds.

| | E4 64K cut | S0 64K | proxy (S1 64K) | E4 → S0 | S0 → S1 | E4 → S1 |
|---|---:|---:|---:|---:|---:|---:|
| mean Indic fertility | 2.136 | 2.100 | 2.100 | −1.7% | +0.0% | −1.7% |
| mean Indic parity | 1.391 | 1.352 | 1.339 | −2.8% | −1.0% | −3.8% |
| Urdu fertility | 1.499 | 1.527 | 1.430 | +1.8% | −6.4% | −4.6% |
| Punjabi fertility | 1.749 | 1.740 | 1.618 | −0.5% | −7.0% | −7.5% |
| Urdu parity | 1.391 | 1.396 | 1.299 | +0.4% | −7.0% | −6.6% |
| Punjabi parity | 1.508 | 1.479 | 1.366 | −1.9% | −7.6% | −9.4% |
| English fertility | 1.366 | 1.385 | 1.394 | +1.4% | +0.6% | +2.1% |
| Hindi fertility | 1.524 | 1.529 | 1.542 | +0.3% | +0.8% | +1.1% |
| Marathi fertility | 2.006 | 2.016 | 2.036 | +0.5% | +1.0% | +1.5% |
| Bengali fertility | 1.848 | 1.835 | 1.851 | −0.7% | +0.9% | +0.2% |
| Odia fertility | 2.196 | 2.186 | 2.207 | −0.5% | +1.0% | +0.5% |
| Assamese fertility | 2.157 | 2.141 | 2.163 | −0.7% | +1.0% | +0.3% |
| code tokens per unit | 1.761 | 1.783 | 1.793 | +1.2% | +0.5% | +1.8% |
| math tokens per unit | 1.185 | 1.195 | 1.199 | +0.8% | +0.4% | +1.2% |

- **At 64K, bucketing's proportional interleave accounts for about two thirds of the English, code and math cost, and
  all of the mean Indic fertility gain.** A cut of a budgeted tokenizer keeps each bucket's share of the merges, while a
  cut of E4's keeps the merges learned first, whichever script they are from. The S1 boost lowers only Urdu and Punjabi
  (fertility −6.4% and −7.0% against S0); every other Indian language needs 0.8% to 1.1% more tokens for it.
- **Against E4's 64K cut, the proxy is worse in Hindi (+1.1%) and Marathi (+1.5%) fertility,** and by 0.5% or less in
  Bengali, Odia and Assamese. Its parity gains are inflated by the larger English denominator (+2.1% tokens).
- **At 64K, S1 against E4's cut would fail #26's English, code and math clauses** (English fertility +0.028 against at
  most 0.01; code +1.8% and math +1.2% against under 1%). The rule judges 262,144 only. Proxy comparisons are
  bits-per-byte within one tokenizer, so the arms are unaffected, but absolute bpb is not comparable with runs on E4's
  cut.

## Time, memory and disk

Setup: `experiments/E4b/run.sh` under `caffeinate -ims`, each step under `/usr/bin/time -l` (macOS),
`RAYON_NUM_THREADS=4`, 8 processes for the splitting. GB is 10⁹ bytes. Tag: measured, one run.

| step | wall, s | peak footprint, GB | max RSS, GB |
|---|---:|---:|---:|
| split (corpus and held-out) | 256 | 5.10 | 5.06 |
| allocate | 21 | 1.28 | 1.48 |
| train Latin (259 M pieces) | 392 | 5.06 | 4.84 |
| train Devanagari | 175 | 4.14 | 3.61 |
| train Bengali | 126 | 4.34 | 4.13 |
| train Gurmukhi | 67 | 0.96 | 1.10 |
| train Gujarati | 65 | 2.07 | 2.56 |
| train Oriya | 36 | 1.42 | 1.75 |
| train Tamil | 54 | 5.16 | 5.50 |
| train Telugu | 41 | 3.71 | 5.07 |
| train Kannada | 39 | 3.89 | 5.06 |
| train Malayalam | 48 | 7.06 | 6.93 |
| train Arabic | 51 | 0.82 | 0.98 |
| train other | 2 | 0.32 | 0.38 |
| train common (163 M pieces) | 223 | 0.29 | 0.34 |
| combine (4 settings) | 4 | 0.69 | 0.90 |
| measure (5 tokenizers, interference) | 835 | 12.06 | 5.44 |
| decide (with the proxy and the 64K rows) | 488 | 7.67 | 5.52 |

- About 49 minutes in all. The `decide` row is from a second run of that step alone, with the 64K rows added; it left
  the other results unchanged. `data/E4b` is 5.4 GB, nearly all of it the bucket corpora.
- **Memory check before the run:** Latin on 40% of its pieces peaked at 2.7 GB, so about 6.8 GB for all of them
  (estimate, linear), far under the limit; `min_frequency` stayed 2 for every bucket. `MEMCHECK=1 experiments/E4b/run.sh`
  repeats it before the full trainings. The command:
  `RAYON_NUM_THREADS=4 caffeinate -ims /usr/bin/time -l .venv/bin/python -m bda.tokenizer.e4b train --only Latin --fraction 0.4`

## Not covered

- The E4 limits (parity 1.25, code and math within 2% of o200k) are not re-applied to other budgets or sizes: only the
  three frozen settings and the control were run.
- The allocation counts raw occurrences in the held-out pieces, which have more English than the training mix (English
  is capped at 400 M characters, the other parts are what follows their training prefix).
- No romanized or code-mixed text (E20). FLORES is translated news and encyclopaedia text.
