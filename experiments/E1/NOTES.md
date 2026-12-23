# E1: source audits (atlas)

**Setup:** duplicate, script, PII, benchmark-overlap and lexical audits of streamed samples of the green and amber
sources in `atlas/sources.yaml`; at most 20M characters per (source, language); revisions pinned in the registry;
tokenizer: none; Apple M6, 32 GB, on battery; sampled 22 and 23 Dec 2026 (UTC dates, as in cards and manifests). Every
number below is `measured` unless tagged otherwise.

```
experiments/E1/run.sh          # builds the benchmark index, samples and audits (resumes), rewrites cards, figure, tables
```

Results: `results/audits.json` (what the cards and `figures/atlas_map_*.svg` are built from), `results/summary.csv`
(one row per audited pair, tagged, with its `audit_version`: 1 is the older definitions below, 2 the current ones),
`results/manifests/` (sample sha256, rows, revision), `results/bench_index.json`.
Collating keeps a committed measurement unless there is a new result for that pair, so a fresh clone loses nothing.

## State of the run

All 141 pairs have been attempted: **138 are audited and 3 failed**. A first run on battery stopped at 104 pairs; a
second run audited those again from their local samples and drew the rest, so every audited pair follows one definition
(`audit_version` 2) and none is marked ‡. The three failures:

- `sansad-debates` hi and en: `ReadTimeout`. The language filter runs over all 104 parquet files (5.9 GB) of documents
  that are long; one attempt was lost to a network drop and one to a read timeout, and a third was not started, to keep
  the download down.
- `dolmino-mix`: `CastError`. Its default config mixes files with different columns, so it needs a choice of subset.

The two runs downloaded about 35 GB in all (network counter of the whole interface), above the planned 25 GB; the
Sansad attempts were a large part of the second run.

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
  document. Exact duplicates are included. LSH 14x8 finds a pair at Jaccard 0.8 with probability about 92%
  (`estimate`: 1 - (1 - 0.8^8)^14), so the near-duplicate rate is a slight lower bound. A "document" is a line in
  IndicCorp and a page elsewhere.
- **PII:** pattern matches, not confirmed identifiers. About 1 in 10 random 12-digit numbers passes Verhoeff, and any
  10-digit number starting 6-9 counts as a mobile, so code and maths rows are inflated. Only counts are kept. Rates are
  per 1k documents; the per-1M-character columns compare sources whose documents differ in length.
- **Benchmark overlap:** word 13-grams (whitespace 20-grams for code), lower case, NFC, against MILU-1.5 test (11
  configs), Belebele hi/bn/ta/te, IndicQuest-v2 (13 languages), GSM8K test, HumanEval, MBPP and FLORES-200 devtest.
  All were open and indexed. Items shorter than n cannot be matched (counts in `results/bench_index.json`: two
  thirds of IndicQuest-v2 texts, mostly answers, and 12% of MILU items), so these are lower bounds for verbatim reuse.
  A hit is a shared 13-gram; none was checked by hand, so it can be stock exam wording and not leakage.
- **Translationese signals:** type-token ratio and unigram entropy over the first 100,000 words (all the words of a
  smaller sample: three `aya-dataset` languages, from 9,674). Compare within one
  language only. LaBSE matching is left to E5.
- **Clean characters:** characters left after dropping near duplicates and documents with a benchmark hit.

## Findings

From the 138 audited pairs; the tables below are generated, these sentences are not.

1. **Gujarati Wikipedia: 53% of the sampled articles are near duplicates** of an earlier one (14,363 sampled), against
   0.2% exact duplicates, so exact-hash dedup misses almost all of it. Two flagged pages read by hand are village pages
   written from one template. Punjabi Wikipedia is next at 14%.
2. **The translated set has a narrower vocabulary than human text.** `sangraha-synthetic` has a lower type-token ratio
   than every human source compared in 11 of 12 languages (Gujarati is the exception), and lower unigram entropy in 11
   of 12. The sources are not paired by topic, so this mixes translation with genre.
3. **Benchmark overlap stays under the spec's 5% drop rule, but not negligible in long legal documents.** The highest
   pair is `kanoongpt-legal-documents`: 6 of 407 documents (14,742 per 1M, 1.47%) share a 13-gram with MILU-1.5. These
   documents average 48,500 characters, which raises the chance of a hit per document. Next is `finemath` at 2,133 per
   1M. Hindi `aya-dataset`, a post-training set, has 2 of 1,153 documents that share a 13-gram with Belebele or FLORES
   devtest. MILU-1.5 accounts for most hits. No hit was checked by hand.
4. **Exact duplicates are high in two sources.** `helpsteer3` `response1` repeats in 21.5% of rows and `pralekha` in
   9.6% (pooled over 12 languages).

**Aadhaar-pattern counts in `kanoongpt-case-laws` are very likely false positives.** Its 940 matches are 10.5% of 8,987
ungrouped 12-digit strings, the rate at which random digits pass Verhoeff, with one per document in 940 documents
(shapes and counts only were inspected; no match was read).

## Results

<!-- tables:begin (python -m bda.audit.run --tables) -->

**138 of 141 (source, language) pairs audited, from 30 of 32 sampleable sources, 2.55B characters.**

### Script, duplicates and benchmark overlap

| Source | Langs | Docs | M chars | Script purity % | Exact dup % | Near dup % | Bench hits /1M docs | Bench-hit docs /1M docs | Benchmarks hit |
|---|---|---|---|---|---|---|---|---|---|
| aya-dataset | 11 | 45,858 | 31.4 | 99.6 | 7.68 | 14.08 | 349 | 44 | Belebele hi/bn/ta/te, FLORES-200 devtest |
| code-contests | 1 | 11,312 | 20.0 | 100.0 | 6.74 | 7.24 | 8929 | 530 | MILU-1.5 test |
| dclm-baseline | 1 | 3,572 | 20.0 | 99.9 | 0.11 | 0.11 | 0 | 0 | none |
| finemath | 1 | 3,751 | 20.0 | 99.8 | 0.00 | 0.03 | 15996 | 2133 | MBPP, MILU-1.5 test |
| finephrase | 1 | 4,325 | 20.0 | 100.0 | 0.00 | 0.00 | 9711 | 462 | MILU-1.5 test |
| fineweb-2 | 12 | 91,351 | 239.9 | 97.5 | 0.00 | 0.00 | 33 | 33 | MILU-1.5 test |
| fineweb-edu | 1 | 3,943 | 20.0 | 100.0 | 0.00 | 0.00 | 0 | 0 | none |
| glotcc-v1 | 13 | 56,110 | 259.8 | 97.3 | 1.68 | 2.64 | 749 | 53 | MILU-1.5 test |
| gsm8k | 1 | 7,473 | 1.8 | 100.0 | 0.00 | 0.01 | 4014 | 535 | GSM8K test |
| helpsteer3 | 1 | 10,291 | 20.0 | 100.0 | 21.52 | 21.62 | 9523 | 583 | MILU-1.5 test |
| hinglish-everyday | 1 | 170,369 | 20.0 | n/a | 0.93 | 1.27 | 0 | 0 | none |
| indiccorp-v2 † | 12 | 905,867 | 240.0 | 99.5 | 0.78 | 0.90 | 1 | 1 | MILU-1.5 test |
| kanoongpt-case-laws | 1 | 47,327 | 20.0 | 100.0 | 0.23 | 0.26 | 0 | 0 | none |
| kanoongpt-legal-documents | 1 | 407 | 19.7 | 94.9 | 0.00 | 0.25 | 56511 | 14742 | MILU-1.5 test |
| ling-coder-dpo | 1 | 14,358 | 20.0 | 99.8 | 4.23 | 4.48 | 6059 | 488 | MILU-1.5 test |
| lok-sabha-qa | 1 | 2,405 | 20.0 | 99.6 | 0.00 | 0.00 | 3326 | 2079 | MILU-1.5 test |
| magicoder-oss-instruct | 1 | 19,404 | 20.0 | 100.0 | 0.00 | 0.02 | 928 | 103 | MILU-1.5 test |
| nemotron-indic-specialized | 12 | 49,503 | 240.0 | 85.0 | 0.00 | 0.00 | 1273 | 121 | MILU-1.5 test |
| nemotron-personas-india | 2 | 182,895 | 40.0 | 99.9 | 0.00 | 0.00 | 0 | 0 | none |
| numinamath-cot | 1 | 17,183 | 20.0 | 99.9 | 0.05 | 0.06 | 582 | 116 | MILU-1.5 test |
| open-web-math | 1 | 2,553 | 20.0 | 99.9 | 0.00 | 0.00 | 17626 | 1175 | MILU-1.5 test |
| opencodereasoning-2 | 1 | 569 | 20.0 | 100.0 | 0.00 | 0.00 | 0 | 0 | none |
| openindica-gazetteers | 1 | 7,276 | 20.0 | 100.0 | 0.18 | 0.32 | 137 | 137 | MILU-1.5 test |
| pralekha | 12 | 77,483 | 240.0 | 97.3 | 9.59 | 10.37 | 684 | 65 | MILU-1.5 test |
| refinedweb | 1 | 7,958 | 20.0 | 100.0 | 0.00 | 0.00 | 1759 | 126 | MILU-1.5 test |
| sangraha-synthetic | 12 | 70,670 | 239.7 | 99.8 | 0.06 | 0.36 | 5037 | 396 | Belebele hi/bn/ta/te, MILU-1.5 test |
| sangraha-unverified | 7 | 55,226 | 140.0 | 98.2 | 0.00 | 0.00 | 489 | 54 | MILU-1.5 test |
| sangraha-verified | 13 | 113,092 | 260.0 | 97.8 | 0.14 | 0.15 | 628 | 62 | IndicQuest-v2, MILU-1.5 test |
| ultrafeedback | 1 | 34,697 | 20.0 | 99.1 | 0.05 | 0.71 | 1326 | 144 | GSM8K test, MILU-1.5 test |
| wikipedia | 13 | 115,879 | 259.9 | 96.9 | 1.27 | 10.32 | 975 | 95 | MILU-1.5 test |

### PII pattern counts

| Source | Aadhaar /1k docs | PAN /1k docs | Mobile /1k docs | Email /1k docs | Mobile /1M chars | Email /1M chars |
|---|---|---|---|---|---|---|
| aya-dataset | 0.000 | 0.000 | 0.065 | 0.829 | 0.10 | 1.21 |
| code-contests | 1.768 | 0.000 | 16.001 | 2.829 | 9.05 | 1.60 |
| dclm-baseline | 0.280 | 0.000 | 2.240 | 26.316 | 0.40 | 4.70 |
| finemath | 2.666 | 0.000 | 20.261 | 54.385 | 3.80 | 10.20 |
| finephrase | 0.000 | 0.000 | 1.156 | 43.699 | 0.25 | 9.46 |
| fineweb-2 | 0.044 | 0.033 | 10.049 | 12.315 | 3.83 | 4.69 |
| fineweb-edu | 0.000 | 0.000 | 2.536 | 26.122 | 0.50 | 5.15 |
| glotcc-v1 | 0.107 | 0.071 | 33.773 | 63.055 | 7.29 | 13.62 |
| gsm8k | 0.000 | 0.000 | 0.000 | 0.000 | 0.00 | 0.00 |
| helpsteer3 | 0.194 | 0.000 | 0.097 | 18.366 | 0.05 | 9.45 |
| hinglish-everyday | 0.000 | 0.000 | 0.012 | 0.000 | 0.10 | 0.00 |
| indiccorp-v2 † | 0.001 | 0.002 | 0.497 | 0.109 | 1.88 | 0.41 |
| kanoongpt-case-laws | 19.862 | 0.000 | 0.000 | 0.085 | 0.00 | 0.20 |
| kanoongpt-legal-documents | 0.000 | 0.000 | 496.314 | 707.617 | 10.23 | 14.59 |
| ling-coder-dpo | 0.209 | 0.000 | 0.279 | 0.070 | 0.20 | 0.05 |
| lok-sabha-qa | 0.416 | 0.000 | 3.742 | 4.574 | 0.45 | 0.55 |
| magicoder-oss-instruct | 0.103 | 0.000 | 0.258 | 9.740 | 0.25 | 9.45 |
| nemotron-indic-specialized | 0.303 | 0.000 | 2.505 | 3.353 | 0.52 | 0.69 |
| nemotron-personas-india | 0.000 | 0.000 | 0.000 | 0.000 | 0.00 | 0.00 |
| numinamath-cot | 0.233 | 0.000 | 1.222 | 0.000 | 1.05 | 0.00 |
| open-web-math | 1.958 | 0.000 | 4.700 | 58.754 | 0.60 | 7.50 |
| opencodereasoning-2 | 1.757 | 0.000 | 19.332 | 149.385 | 0.55 | 4.26 |
| openindica-gazetteers | 0.000 | 0.000 | 0.000 | 0.000 | 0.00 | 0.00 |
| pralekha | 0.090 | 0.000 | 5.356 | 3.794 | 1.73 | 1.23 |
| refinedweb | 1.885 | 0.000 | 8.294 | 54.788 | 3.30 | 21.80 |
| sangraha-synthetic | 0.000 | 0.000 | 0.042 | 0.000 | 0.01 | 0.00 |
| sangraha-unverified | 0.018 | 0.018 | 2.897 | 4.454 | 1.14 | 1.76 |
| sangraha-verified | 0.027 | 0.000 | 2.971 | 5.323 | 1.29 | 2.32 |
| ultrafeedback | 0.086 | 0.000 | 0.202 | 2.796 | 0.35 | 4.85 |
| wikipedia | 0.026 | 0.000 | 1.476 | 0.431 | 0.66 | 0.19 |

† Sampled with the older reader (`datasets`' text loader): indiccorp-v2 (bn, mr, te, ta, gu, ur, kn, or, ml, pa, as). The sampler now decodes text files itself, so a new sample may hold different documents.

### Translated against human text

`sangraha-synthetic` against sangraha-verified, fineweb-2, indiccorp-v2, wikipedia. It is below every human source in type-token ratio in 11 of 12 languages, and in unigram entropy in 11 of 12.

| Lang | TTR translated | TTR human, range (sources) | Entropy translated | Entropy human, range |
|---|---|---|---|---|
| hi | 0.120 | 0.134-0.162 (4) | 10.15 | 10.54-10.79 |
| bn | 0.185 | 0.216-0.249 (4) | 11.72 | 12.27-12.61 |
| mr | 0.240 | 0.262-0.295 (4) | 12.22 | 12.66-12.95 |
| te | 0.259 | 0.306-0.388 (4) | 12.64 | 12.98-13.80 |
| ta | 0.270 | 0.361-0.389 (4) | 12.68 | 13.63-13.78 |
| gu | 0.199 | 0.189-0.257 (4) | 11.64 | 10.90-12.11 |
| ur | 0.094 | 0.125-0.171 (4) | 9.89 | 10.38-10.85 |
| kn | 0.296 | 0.347-0.392 (4) | 12.90 | 13.51-13.69 |
| or | 0.176 | 0.214-0.257 (4) | 11.58 | 12.11-12.68 |
| ml | 0.339 | 0.409-0.474 (4) | 13.36 | 14.00-14.35 |
| pa | 0.114 | 0.140-0.170 (4) | 10.19 | 10.71-10.96 |
| as | 0.190 | 0.233-0.281 (4) | 11.64 | 12.45-12.90 |

### Pairs not finished or failed

| Source | Languages | Reason |
|---|---|---|
| dolmino-mix | en | sampling failed (CastError) |
| sansad-debates | hi, en | sampling failed (ReadTimeout) |

### Sources not sampled

Status and reason are the registry's (`atlas/sources.yaml`).

| Source | Status | Gated | Why no sample | Registry reason |
|---|---|---|---|---|
| bhasha-wiki | amber | no | no Hugging Face repo | Translated wiki-based instruction data. Share-alike, and it duplicates other sets. |
| common-crawl | amber | no | no Hugging Face repo | Raw web that needs the full cleaning pipeline to reach Indic pages. Only CC terms of use apply; page copyright stays with authors. |
| culturax | amber | auto | gated, no sample block | Older human web mix that overlaps mC4 and OSCAR. Their terms apply and the gate is not yet accepted. |
| github-code-clean | amber | no | no sample block | GitHub code used for E3 and to train the E4 tokenizers. The dataset card declares Apache-2.0, but each file carries its repository's licence. Only files marked MIT, Apache-2.0, BSD, ISC, CC0-1.0 or Unlicense are kept; that mark is repository-level and unverified per file. |
| hplt-3 | amber | no | no Hugging Face repo | Large human web corpus with more Indic text to draw on. CC0 covers only the packaging: HPLT does not own the text, so page copyright stays with authors. |
| il-tur | amber | auto | evaluation only | Eight Indian legal tasks in English and 9 Indic languages. Non-commercial. |
| indic-align | amber | no | no sample block | Indic instruction and safety data, translated plus Llama 2 synthetic. The Llama 2 licence restricts using its outputs to improve other LLMs, so the synthetic parts carry that risk. |
| indicsafe | amber | no | evaluation only | 6,000 safety prompts over 12 Indic languages, for evaluation only. Non-commercial; deliberately not downloaded. |
| mosip | amber | no | no Hugging Face repo | Indian-built identity platform code under MPL-2.0, which is file-level copyleft. Only mosip/registration was checked; other MOSIP repos are not covered. |
| nemotron-cc | amber | manual | gated, no sample block | Large English web plus synthetic rephrasings (v2 is nvidia/Nemotron-CC-v2). NVIDIA terms and a manual gate apply. |
| nemotron-indic-cc | amber | manual | gated, no sample block | About 2,156B published tokens of synthetic translated Indic text. Terms are training-only and the manual gate is not accepted. |
| pib-releases | amber | no | no Hugging Face repo | Official multilingual positions, free to reproduce with accuracy and credit. It is the government's view, so label and balance it. |
| project-madurai | amber | no | no Hugging Face repo | Tamil classics, redistributable with the header intact. They ask to be contacted before online distribution. |
| sangraha-tox | amber | no | evaluation only | Cultural toxicity in images and text. Research use only. |
| starcoderdata | amber | auto | gated, no sample block | Smaller code set from the StarCoder line. Its licence is 'other' and per repository, so it needs filtering. |
| the-stack-v2 | amber | auto | gated, no sample block | Main code pretraining source. Licences are per repository, so it needs licence filtering and the gate is not yet accepted. |
| wikisource-indic | amber | no | no sample block | Indian literature and history, often public-domain text under share-alike. The HF dump looks broken for bn and hi, so use fresh dumps. |
| xlam-60k | amber | auto | gated, no sample block | Synthetic tool calls (teachers DeepSeek-V2-Chat and Mixtral-8x22B), used for E3 and to train the E4 tokenizers. The licence is CC-BY-4.0, but the card also says the release is for research purposes only, so its use here, tokenizer training included, is research use only. Teacher-model terms may apply. |
| apps | green | no | no sample block | Code problems with unit tests for verifiable RL. Watch contamination and weak tests. |
| aya-redteaming | green | no | no sample block | Human red-teaming prompts including Hindi. Keep part held out for evaluation. |
| belebele | green | no | evaluation only | Reading comprehension on FLORES passages in many Indic variants. |
| bharatbbq | green | no | evaluation only | Question-answering bias tests in 8 languages for Indian social groups. |
| bhashabench-multi | green | no | evaluation only | Indian domain knowledge. Exam-based, and made by a model builder, so not neutral for their models. |
| blend | green | no | evaluation only | Everyday cultural knowledge across regions. Original India coverage is Assam only. |
| code-feedback | green | no | no sample block | Synthetic code feedback dialogues. Teacher-model terms may apply. |
| culturalbench | green | no | evaluation only | Cross-cultural knowledge in 45 regions. The India slice is tiny. |
| data-gov-in | green | no | no Hugging Face repo | Indian open tables for tool-use tasks, commercial use allowed under GODL. It has little prose. |
| digit | green | no | no Hugging Face repo | Indian public-service code and a seed for agent tasks, mostly Java and JavaScript. Only egovernments/DIGIT-OSS and egovernments/Digit-Core were checked (MIT); other repos are not covered. |
| flores-plus | green | auto | evaluation only | Human translations used for the fertility tables. Long public, so contamination risk is high. |
| global-mmlu | green | no | evaluation only | MMLU in 42 languages. Its culturally sensitive split is mostly Western, not India-specific. |
| gsm8k-test | green | no | evaluation only | The sealed test split of GSM8K. Indexed for the contamination check, never trained on. |
| high-court-judgments | green | no | no Hugging Face repo | Very large Indian legal corpus, to be sampled. Heavy procedural boilerplate and personal data. |
| humaneval | green | no | evaluation only | 164 Python problems. Indexed for the contamination check, never trained on. |
| in22-conv | green | auto | evaluation only | India-centric conversational translation test in 22 languages. |
| in22-gen | green | auto | evaluation only | India-centric translation test in 22 languages. |
| include-44 | green | no | evaluation only | Questions from local exams in 44 languages, including several Indian ones. |
| indic-gsm8k | green | no | evaluation only | Translated maths word problems. Training data must be decontaminated against them. |
| indic-mmlu-pro | green | no | evaluation only | MMLU-Pro in 14 languages. Translated Western content, so it measures language rather than India knowledge. |
| indic-swe-bench | green | no | evaluation only | Translated software issues in 14 languages; code and tests are unchanged. |
| indica | green | no | evaluation only | Tests regional balance inside India across 5 regions. Small and English only. |
| indicifeval | green | no | evaluation only | Rule-checkable instruction following in 14 languages, no judge needed. |
| indicqa | green | no | evaluation only | Extractive question answering in 11 languages. Tests language skill, not India's viewpoint. |
| indicquest-v2 | green | no | evaluation only | Short-answer India knowledge in 20 languages. Needs a judge and covers curriculum facts. |
| jeebench | green | no | evaluation only | JEE Advanced STEM reasoning. Old, so high contamination risk, and it tests no Indian perspective. |
| ling-coder-sft | green | no | no sample block | Synthetic coding instruction data. Teacher-model terms may apply. |
| madlad-400 | green | no | no sample block | Human web text in clean and noisy splits. The crawl ends Aug 2022 and the noisy split has a detached-virama bug. |
| mbpp | green | no | evaluation only | Basic Python problems. Indexed for the contamination check, never trained on. |
| milu | green | auto | evaluation only | Closest Indian knowledge benchmark, 11 languages and 41 subjects. Built from public exams, so contamination risk is high. |
| milu-1.5 | green | no | evaluation only | MILU with 3,851 defective items removed. Wrong answer keys remain and contamination risk is high. |
| pes2o | green | no | no sample block | About 40M scientific papers. Rights of individual papers still need care. |
| pmindia | green | no | no Hugging Face repo | Parallel text in 13 languages. It is small and gives the government's view. |
| sahamati-account-aggregator | green | no | no Hugging Face repo | Indian finance API specs usable as agent tool schemas. Tiny. |
| samvaad-hi | green | no | no sample block | English, Hindi and Hinglish conversations. Likely synthetic. |
| sanskriti | green | no | evaluation only | India culture questions covering 28 states and 8 UTs. Built from web sources, so contamination risk is high. |
| sunbird | green | no | no Hugging Face repo | Indian education platform code. Only Sunbird-Ed/SunbirdEd-portal and Sunbird-RC/sunbird-rc-core were checked (MIT); other Sunbird repos are not covered. |
| supreme-court-judgments | green | no | no Hugging Face repo | Primary, dated and citable Indian reasoning. PDF extraction and personal data are the risks. |
| taco | green | no | no sample block | Code problems with unit tests for verifiable RL. Watch contamination and weak tests. |
| tulu-3-sft-mixture | green | no | no sample block | General instruction mix, mostly synthetic. GPT-4 distillation is the main risk. |
| ai4bharat-speech-transcripts | hold | auto | rights unverified | Colloquial Indian speech transcripts. Gated, licences not read, short utterances. |
| aikosh | hold | no | rights unverified | A catalogue of over 15,000 datasets, not one source. Check each item; some need contributor approval. |
| airavata-instruct | hold | no | rights unverified | Mostly translated English and Hindi instructions. Per-source licences were not read. |
| aksharantar | hold | no | rights unverified | 26M transliteration word pairs, useful for the tokenizer and romanised input. The CC variant is unspecified. |
| api-setu | hold | no | rights unverified | Government API specs for mock tool calls. Terms are unverified. |
| arxiv | hold | no | rights unverified | Scientific text named by the course. Rights are set per paper and were not checked. |
| aya-collection | hold | no | rights unverified | Large templated and translated instruction data, so translationese. Licence not read in the survey. |
| banks-rbi-agencies | hold | no | rights unverified | Large Indian official text, but mostly not public and with personal data. Only public RBI circulars look usable. |
| beckn-specs | hold | no | rights unverified | Open-network specs, only as task seeds. The licence is not a recognised SPDX one and needs reading. |
| bhasha-sft | hold | no | rights unverified | Aggregated and translated Indic instructions that duplicate other sets. Licences are mixed and not read. |
| bhashabench-domains | hold | auto | rights unverified | Indian law, finance, agriculture and Ayurveda questions. Only the Legal card licence (CC-BY-4.0) is noted; the other three were not read. |
| books-historical-documents | hold | no | rights unverified | The history and literature the instructor asked for, via Wikisource and DLI. Only public-domain items are usable and OCR quality varies. |
| bpcc | hold | auto | rights unverified | Parallel data for 22 languages. The licence was not read. |
| cc-news | hold | no | rights unverified | News text whose card states an unknown licence. |
| constitution-of-india | hold | no | rights unverified | Core India text, usable for fact lookup. Reuse terms are not confirmed and translation quality varies. |
| cvit-pib | hold | no | rights unverified | 407K mined sentence pairs across 10 language pairs. No licence is stated. |
| diksha-nroer | hold | no | rights unverified | School-level material that can stand in for NCERT. Each item's licence must be checked; some are NC. |
| dosa | hold | no | rights unverified | Social artifacts from 19 Indian subcultures gathered from participants. The licence is unverified. |
| egazette-india-code | hold | no | rights unverified | Official law text; Gazette matter looks exempt under s.52(1)(q) (secondary source), but portal terms are unverified. Legacy Indic fonts break extraction. |
| flan-v2 | hold | no | rights unverified | Instruction data named by the course. No licence is declared and it contains benchmark training tasks. |
| globalopinionqa-wvs | hold | no | rights unverified | Closest measure of whose worldview a model holds (94 divergent questions, 10 WVS items). The licence is unverified. |
| golden-proxy-sets | hold | no | rights unverified | The sets all training data must be decontaminated against, with their Indic translations. Licences differ per set. |
| hindi-dpo | hold | no | rights unverified | Small translated preference baseline. It carries no Indian perspective and the licence was not read. |
| hindi-english-function-calling | hold | no | rights unverified | Indic tool-calling data with unknown provenance and no declared licence. |
| indiafinbench | hold | no | rights unverified | SEBI and RBI finance questions. Size and licence are unverified. |
| indian-english-slice | hold | no | rights unverified | Keeps Indian English registers that quality filters drop. It has to be built from FineWeb (ODC-By) or DCLM (CC-BY), inheriting their licence, and a .in filter is only a proxy. |
| indian-kanoon | hold | no | rights unverified | Broad Indian case law behind a paid API with unconfirmed terms. Prefer the AWS sets. |
| indibias | hold | no | rights unverified | Indian bias sentence pairs adapted from CrowS-Pairs. The licence is unverified. |
| indic-bias | hold | auto | rights unverified | Bias probes over 85 Indian identity groups (caste, religion, region, tribe). Gated and the licence is unverified. |
| indic-code-math-evals | hold | auto | rights unverified | Translated code and maths benchmarks. Licences were not read and some are gated. |
| indic-safety-other | hold | manual | rights unverified | Listed only, never opened (also anna-sarvam/indic-safety-eval and r1-b/indic-safety). Licences not read, some gated. |
| indiceval | hold | no | rights unverified | UPSC, JEE and NEET questions in English and Hindi. Availability is unverified. |
| indicgenbench | hold | no | rights unverified | Indic generation tasks in 29 languages. Only XorQA (MIT) and FLORES (CC-BY-SA-4.0) have known licences; the other tasks' licences were not read. |
| indicparam | hold | no | rights unverified | Graduate-level knowledge in 11 languages by BharatGen authors. The licence was not checked. |
| indictrans2-mt-corpus | hold | no | rights unverified | Machine-translated Indic text, so translationese. The exact dataset repo was not identified, so licence and gating are unknown. |
| indicxlit-romanised | hold | no | rights unverified | Romanised Indic text made by transliteration, not native writing. The exact dataset repo was not identified, so licence and gating are unknown. |
| indicxtreme | hold | no | rights unverified | Nine Indic understanding tasks in up to 20 languages. The licence is unverified and some parts are machine-translated. |
| indivibe | hold | no | rights unverified | LLM-judged Indic chat prompts in 22 languages. Public availability is unverified. |
| injudgements | hold | auto | rights unverified | Indian judgments for legal NLP. The gate is not accepted and the licence was not read. |
| internet-archive-dli | hold | no | rights unverified | Hundreds of thousands of Indian scans, including Sanskrit, Hindi and Bengali. Only the public-domain subset is usable, and rights and OCR are unverified. |
| mann-ki-baat | hold | auto | rights unverified | Indian spoken-address text from one speaker. The gate is not accepted and the licence was not read. |
| mathcoder2 | hold | no | rights unverified | Course-named maths-with-code data. The dataset repo was not found. |
| ncert-textbooks | hold | no | rights unverified | School knowledge the instructor hoped for. It is copyrighted (June 2026 advisory against unauthorised copying, which does not mention AI training) and hard to extract. |
| nptel | hold | auto | rights unverified | Indian STEM lectures with human translations (8 languages in Shiksha). The AI4Bharat page lists CC-BY-4.0 but NPTEL site terms are unverified. |
| ondc | hold | no | rights unverified | Indian commerce protocol specs, only as task seeds. No recognised licence. |
| openhermes-2.5 | hold | no | rights unverified | Mostly synthetic chat data with no declared licence and possible GPT-4 distillation. |
| parambench | hold | no | rights unverified | Graduate-level Hindi knowledge. The licence was not checked. |
| proof-pile-2 | hold | no | rights unverified | Maths-heavy corpus of about 55B tokens. No licence is declared. |
| reddit | hold | no | rights unverified | Conversational human text. Platform terms leave the rights unverified, and it was not probed. |
| sahitya-akademi | hold | no | rights unverified | Indian literature in many languages. Rights are not verified. |
| sarvam-indic-evals | hold | no | rights unverified | Translated benchmarks from an Indian lab (also sarvamai/gsm8k-indic). Licences were not read in the survey. |
| servants-of-knowledge | hold | no | rights unverified | About 92K scanned Indian items. Rights are per item and OCR is needed. |
| sharegpt | hold | no | rights unverified | User-shared model chats, marked weak by the course. No dataset or licence was identified. |
| skywork-reward-preference | hold | no | rights unverified | Mostly model-rated preference pairs with no declared licence. |
| smoltalk2 | hold | no | rights unverified | Mostly synthetic chat data with no declared licence and possible GPT-4 distillation. |
| vedas-epics-sanskrit-wikisource | hold | no | rights unverified | Sanskrit heritage text, though the instructor calls it small. Rights vary by edition. |
| air-newsonair | red | no | red: not for training | Indian broadcast news, but personal and non-commercial use only. |
| bharatavani | red | no | red: not for training | Multilingual Indian reference works, but educational use only with no derivatives. |
| claude-api-traces | red | no | red: not for training | Named in the course. Provider terms likely prohibit training on them (not verified), so avoid. |
| rekhta | red | no | red: not for training | Urdu poetry and literature, but copyrighted. |
| samanantar | red | no | red: not for training | Large Indic parallel corpus, human and mined. It is non-commercial, so research use only. |
| scraped-news-torrents-forums | red | no | red: not for training | Named in the course as warnings. Rights are unclear or infringing, so they are excluded. |
| times-of-india-news | red | no | red: not for training | Publisher copyright and litigation risk, so no direct scraping. AI4Bharat news is already inside IndicCorp. |
| upi-npci-spec | red | no | red: not for training | No public specification was found, so it is excluded; use public circulars only. |

<!-- tables:end -->

`experiments/E1/run.sh` retries the failed pairs and leaves finished ones alone. Sources with no `sample` block (among
them the Supreme Court and High Court judgments and PIB) are not sampled by design. IndicSafe was
not downloaded.

## Not measured here

Language identification, KenLM perplexity, garbage-token and repetition rates, embedding near matches and human-origin
share, which the design spec lists under E1, are not part of this run.
