# E1: source audits (atlas)

**Setup:** duplicate, script, PII, benchmark-overlap and lexical audits of streamed samples of the green and amber
sources in `atlas/sources.yaml`; at most 20M characters per (source, language); revisions pinned in the registry;
tokenizer: none; Apple M6, 32 GB, on battery; 23 Dec 2026 IST (cards and manifests carry the UTC date, 22 Dec). Every number below is `measured` unless tagged otherwise.

```
experiments/E1/run.sh          # builds the benchmark index, samples and audits (resumes), rewrites cards and figure
```

Results: `results/audits.json` (what the cards and `figures/atlas_map_*.svg` are built from), `results/summary.csv`
(one row per audited pair), `results/manifests/` (sample sha256, rows, revision), `results/bench_index.json`.

**104 of 141 (source, language) pairs audited, from 22 of 32 sampleable sources, 2.06B characters.**

## Method

- **Sample:** `bda.fetch.sample`, seed 1234, documents in a shuffled order until the next would pass 20M characters.
  It is not uniform over a split: it comes from the starts of a few files through a 10,000-row buffer (1,000 for the
  long-document sources in `SHUFFLE_BUFFERS`; the manifest records it). The plan allows 200M; 20M was chosen for every
  source so that rates are comparable and the download stays small. Near-duplicate rates rise with sample size, so
  these understate the full corpora.
- **Script purity:** share of script characters in the language's own script; spaces, digits, punctuation, the danda
  and ZWJ/ZWNJ are left out. This is not language identification (Hindi and Marathi share a script).
- **Exact duplicates:** sha256 of NFC, whitespace-collapsed text. **Near duplicates:** MinHash LSH (112 permutations,
  14 bands of 8), word 5-gram shingles, each candidate confirmed at true Jaccard >= 0.8 against an earlier kept
  document. Exact duplicates are included. A "document" is a line in IndicCorp and a page elsewhere.
- **PII:** pattern matches, not confirmed identifiers. About 1 in 10 random 12-digit numbers passes Verhoeff, and any
  10-digit number starting 6-9 counts as a mobile, so code and maths rows are inflated. Only counts are kept.
- **Benchmark overlap:** word 13-grams (whitespace 20-grams for code), lower case, NFC, against MILU-1.5 test (11
  configs), Belebele hi/bn/ta/te, IndicQuest-v2 (13 languages), GSM8K test, HumanEval, MBPP and FLORES-200 devtest.
  All were open and indexed. Items shorter than n cannot be matched (counts in `results/bench_index.json`: two
  thirds of IndicQuest-v2 texts, mostly answers, and 12% of MILU items), so these are lower bounds for verbatim reuse. A hit is a shared 13-gram;
  none was checked by hand, so it can be stock exam wording and not leakage.
- **Translationese signals:** type-token ratio and unigram entropy over the first 100,000 words. Compare within one
  language only. LaBSE matching is left to E5.
- **Clean characters:** characters left after dropping near duplicates and documents with a benchmark hit.

The run took under an hour of wall time and about 15 GB of download. `indiccorp-v2` was sampled with the `datasets`
text reader; the sampler now decodes text files itself, so a fresh run may draw different IndicCorp documents.

## Results by source

Rates are pooled over the source's audited languages.

| Source | Langs | Docs | M chars | Script purity % | Exact dup % | Near dup % | Bench-hit docs % | Mobile /1M chars | Email /1M chars | Aadhaar-pattern /1M chars | PAN-pattern /1M chars |
|---|---|---|---|---|---|---|---|---|---|---|---|
| code-contests | 1 | 11,312 | 20.0 | 100.0 | 6.74 | 7.24 | 0.053 | 9.05 | 1.60 | 1.300 | 0.000 |
| dclm-baseline | 1 | 3,572 | 20.0 | 99.9 | 0.11 | 0.11 | 0.000 | 0.40 | 4.70 | 0.050 | 0.000 |
| finemath | 1 | 3,751 | 20.0 | 99.8 | 0.00 | 0.03 | 0.213 | 3.80 | 10.20 | 0.600 | 0.000 |
| finephrase | 1 | 4,325 | 20.0 | 100.0 | 0.00 | 0.00 | 0.046 | 0.25 | 9.46 | 0.000 | 0.000 |
| fineweb-2 | 12 | 91,351 | 239.9 | 97.5 | 0.00 | 0.00 | 0.003 | 3.83 | 4.69 | 0.029 | 0.013 |
| fineweb-edu | 1 | 3,943 | 20.0 | 100.0 | 0.00 | 0.00 | 0.000 | 0.50 | 5.15 | 0.000 | 0.000 |
| glotcc-v1 | 13 | 56,110 | 259.8 | 97.3 | 1.68 | 2.64 | 0.005 | 7.29 | 13.62 | 0.035 | 0.015 |
| gsm8k | 1 | 7,473 | 1.8 | 100.0 | 0.00 | 0.01 | 0.054 | 0.00 | 0.00 | 0.000 | 0.000 |
| helpsteer3 | 1 | 10,291 | 20.0 | 100.0 | 21.52 | 21.62 | 0.058 | 0.05 | 9.45 | 0.100 | 0.000 |
| indiccorp-v2 | 11 | 837,835 | 220.0 | 99.5 | 0.84 | 0.97 | 0.000 | 1.81 | 0.41 | 0.009 | 0.009 |
| ling-coder-dpo | 1 | 14,358 | 20.0 | 99.8 | 4.23 | 4.48 | 0.049 | 0.20 | 0.05 | 0.150 | 0.000 |
| magicoder-oss-instruct | 1 | 19,404 | 20.0 | 100.0 | 0.00 | 0.02 | 0.010 | 0.25 | 9.45 | 0.150 | 0.000 |
| nemotron-indic-specialized | 4 | 16,335 | 80.0 | 87.5 | 0.00 | 0.00 | 0.024 | 0.43 | 0.65 | 0.113 | 0.000 |
| numinamath-cot | 1 | 17,183 | 20.0 | 99.9 | 0.05 | 0.06 | 0.012 | 1.05 | 0.00 | 0.300 | 0.000 |
| open-web-math | 1 | 2,553 | 20.0 | 99.9 | 0.00 | 0.00 | 0.118 | 0.60 | 7.50 | 0.250 | 0.000 |
| opencodereasoning-2 | 1 | 569 | 20.0 | 100.0 | 0.00 | 0.00 | 0.000 | 0.55 | 4.26 | 0.150 | 0.000 |
| pralekha | 6 | 41,218 | 120.0 | 97.1 | 9.70 | 10.46 | 0.000 | 1.30 | 1.50 | 0.000 | 0.000 |
| refinedweb | 1 | 7,958 | 20.0 | 100.0 | 0.00 | 0.00 | 0.013 | 3.30 | 21.80 | 0.750 | 0.000 |
| sangraha-synthetic | 12 | 70,670 | 239.7 | 99.8 | 0.06 | 0.36 | 0.040 | 0.01 | 0.00 | 0.000 | 0.000 |
| sangraha-unverified | 7 | 55,226 | 140.0 | 98.2 | 0.00 | 0.00 | 0.005 | 1.14 | 1.76 | 0.007 | 0.007 |
| sangraha-verified | 13 | 113,092 | 260.0 | 97.8 | 0.14 | 0.15 | 0.006 | 1.29 | 2.32 | 0.015 | 0.000 |
| wikipedia | 13 | 115,879 | 259.9 | 96.9 | 1.27 | 10.32 | 0.009 | 0.66 | 0.19 | 0.023 | 0.000 |

## Findings

1. **Gujarati Wikipedia is half templated stubs.** 53% of the 14,363 sampled Gujarati articles are near
   duplicates of an earlier one, against 0.2% exact duplicates, so exact-hash dedup misses almost all of it.
   Two flagged articles read locally are village pages written from one template. Punjabi is next at
   14%.
2. **The translated set has a narrower vocabulary than human text.** `sangraha-synthetic` has a lower type-token ratio
   than every human source compared (Sangraha verified, FineWeb-2, IndicCorp, Wikipedia) in 11 of 12 languages,
   and lower unigram entropy in 11 of 12. The sources are not paired by topic, so this mixes translation with genre.
3. **Verbatim benchmark overlap is rare but not zero.** The highest pair has 0.21% of documents with a hit,
   far below the spec's 5% drop rule. MILU-1.5 accounts for most hits.

| Lang | TTR translated (sangraha-synthetic) | TTR human, range | Entropy translated | Entropy human, range |
|---|---|---|---|---|
| hi | 0.120 | 0.134-0.162 (3) | 10.15 | 10.54-10.79 |
| bn | 0.185 | 0.216-0.251 (4) | 11.72 | 12.27-12.61 |
| mr | 0.240 | 0.262-0.296 (4) | 12.22 | 12.65-12.95 |
| te | 0.259 | 0.306-0.390 (4) | 12.64 | 12.97-13.80 |
| ta | 0.270 | 0.361-0.389 (4) | 12.68 | 13.63-13.78 |
| gu | 0.199 | 0.189-0.257 (4) | 11.64 | 10.90-12.11 |
| ur | 0.094 | 0.125-0.173 (4) | 9.89 | 10.38-10.85 |
| kn | 0.296 | 0.347-0.392 (4) | 12.90 | 13.51-13.69 |
| or | 0.177 | 0.217-0.264 (4) | 11.57 | 12.10-12.67 |
| ml | 0.339 | 0.409-0.474 (4) | 13.36 | 14.00-14.35 |
| pa | 0.114 | 0.141-0.170 (4) | 10.19 | 10.71-10.96 |
| as | 0.190 | 0.234-0.282 (4) | 11.64 | 12.45-12.90 |

## Not sampled or not finished

| Source | Languages | Reason |
|---|---|---|
| dolmino-mix | en | sampling failed (CastError) |
| aya-dataset | hi, bn, mr, te, ta, gu, ur, kn, ml, pa, en | pending: not reached in this run |
| hinglish-everyday | all | pending: not reached in this run |
| indiccorp-v2 | hi | pending: not reached in this run |
| kanoongpt-case-laws | en | pending: not reached in this run |
| kanoongpt-legal-documents | en | pending: not reached in this run |
| lok-sabha-qa | en | pending: not reached in this run |
| nemotron-indic-specialized | mr, ta, gu, ur, or, ml, pa, as | pending: not reached in this run |
| nemotron-personas-india | hi, en | pending: not reached in this run |
| openindica-gazetteers | en | pending: not reached in this run |
| pralekha | ur, kn, or, ml, pa, en | pending: not reached in this run |
| sansad-debates | hi, en | pending: not reached in this run |
| ultrafeedback | en | pending: not reached in this run |

- `pending` pairs were not reached: the Mac was running on battery and the run was stopped to save the results.
  `experiments/E1/run.sh` finishes them (finished pairs are kept under `data/E1`).
- The other sources have no sample by design: 56 are on hold (rights unverified), 8 are red, and 56 green or amber
  ones have no `sample` block (27 of them evaluation-only sets; the rest include the Supreme Court and High Court
  judgments, PIB and sources without a Hugging Face repo). IndicSafe was not downloaded.

## Not measured here

Language identification, KenLM perplexity, garbage-token and repetition rates, embedding near matches and human-origin
share, which the design spec lists under E1, are not part of this run.
