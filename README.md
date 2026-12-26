# Bharat Data Atlas

**A data recipe for an India-first 40B model, written from measurements.**

We do not train a 40B. We audit India-relevant data sources, measure tokenizers directly, and will rank sources and
cleaning choices with small proxy models. The recipe for the large model is then written from that evidence. Numbers
are marked measured, published or estimate, and the runs behind them are in this repository.

Status (interim, 26 December 2026): M0–M2 done (E4b decided), M3: E5 first pass done, M4: [plan](docs/superpowers/plans/2026-12-25-m4-studies-e6-sources.md) in progress. B0 baseline run on Kaggle T4 (three seeds) and δ fixed; [cut decision](docs/decisions/2026-12-25-kaggle-cut-order.md) made: all of Tier 3 and A5's 31B leg are cut, and what is left needs 147.16–154.16 of 162 usable session-hours (`estimate`). E6 code is merged ([#58](https://github.com/daharalabs/bharat-data-atlas/pull/58), [#59](https://github.com/daharalabs/bharat-data-atlas/pull/59), [#60](https://github.com/daharalabs/bharat-data-atlas/pull/60)) and its data pools are being built; E6 has not run, so no arm is compared yet.
[Public project board](https://github.com/orgs/daharalabs/projects/2) ·
[Design spec](docs/specs/2026-12-22-bharat-data-atlas-design.md) ·
[Data licence policy](DATA_LICENSES.md) · [Origins and credits](CREDITS.md)

## Findings so far

All figures in this section are **measured** in this repository.

### 1. Script allocation, not vocabulary size, sets the Indic cost

Sarvam-30B and Gemma 4 both have 262,144 tokens. On FLORES-200 parallel sentences they are level on Hindi, Bengali,
Marathi, Tamil, Urdu and Assamese, and Sarvam-30B is cheaper on Telugu, Gujarati, Kannada, Odia, Malayalam and Punjabi.
Odia is Gemma 4's worst case at 3.51× the tokens of English (Llama 4: 8.45×, Krutrim-2: 12.90×), while the
Brahmic-focused BrahmicTokenizer-131K needs 7.56× on Urdu. [E2 notes](experiments/E2/NOTES.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/e2_parity_dark.svg">
  <img alt="Bar chart of tokens per FLORES sentence relative to English for eight tokenizers in 12 Indian languages, with a 1.25 parity line; the longest bars are 12.9 and 8.4 for Odia and 7.6 for Urdu." src="figures/e2_parity_light.svg">
</picture>

*The same 2,009 sentences cost very different token counts by language and tokenizer (English = 1, lower is cheaper).*

### 2. Gemma 4 and Sarvam-30B, cheapest on Indic text, are the most expensive on code

With generated, vendored, bundled and oversized files filtered out, Gemma 4 and Sarvam-30B spend 1.90 tokens per code
lexeme against o200k's 1.57, about 21% more. With comments and docstrings removed the figures are 1.61 and 1.31.
[E3 notes](experiments/E3/NOTES.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/e3_domain_dark.svg">
  <img alt="Grouped bar chart of tokens per unit for eight tokenizers on code, math, science, agent queries and tool calls; on code, Gemma 4 and Sarvam-30B are at 1.90 and o200k at 1.57." src="figures/e3_domain_light.svg">
</picture>

*Tokens per unit by domain: each domain has its own unit, so compare bars within a group, never between groups.*

### 3. No vocabulary size passes our frozen rule

We trained our own byte-level BPE with a script split and swept 64K to 320K. The rule asks each of 12 Indian languages
to be within 1.25× of English (or the next size to gain under 1%), with limits on under-trained tokens and on code and
math cost. Even at 327,680 (α 0.3), Urdu (1.29×) and Punjabi (1.31×) stay above the parity line. There are two readings
of the largest size:

- **As frozen and run:** it has no next size, so only parity can pass it there. No size is chosen.
- **If "no next size" counted as meeting the gain clause:** the rule would return 327,680 at α 0.3. We did not adopt
  this.

Urdu splits the same 2,009 sentences into 54,297 whitespace words against English's 42,855
([counts](experiments/E2/results/fertility.csv)), so its per-sentence parity is high even though its per-word fertility
is low (1.276 at 262,144).

The provisional choice is **262,144 at α 0.3**: a recommendation, not a rule-chosen size. Its mean Indic fertility
(tokens per word, 12 languages) is **1.655, against 2.601 for Gemma 4**. It would need parity exceptions for Urdu and
Punjabi, and math at 2.5% above o200k instead of 2%. Our training mix (40.8% Indic) was chosen for this language set,
which favours us in that comparison. These tokenizers are **research use only**, because part of the training corpus
comes from xLAM. [E4 notes](experiments/E4/NOTES.md) · [decision](experiments/E4/results/decision.json) ·
[sweep](experiments/E4/results/sweep.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/e4_knee_dark.svg">
  <img alt="Line chart of mean Indic fertility against vocabulary size from 64K to 320K for three alpha values, falling at every step, with reference lines for Gemma 4, Sarvam-30B, o200k and BrahmicTokenizer-131K." src="figures/e4_knee_light.svg">
</picture>

*Fertility is still falling at the largest size tried; no size is marked, because none passes the rule.*

**E4b gave the Arabic and Gurmukhi scripts 1.5× merge budgets at 262,144 (setting S1).** Under its own frozen rule
([#26](https://github.com/daharalabs/bharat-data-atlas/issues/26)) S1 is adopted: Urdu parity falls from 1.300 to 1.256
and Punjabi from 1.331 to 1.270. It is adopted under #26 only and still does not meet E4's rule: both parities stay
above 1.25, code newly fails at 2.07% above o200k (limit 2%) and math is 2.66% above. So the size is still a judgement.
The proxy models use S1 cut to 65,536 tokens. [E4b notes](experiments/E4b/NOTES.md) ·
[decision](experiments/E4b/results/decision.json)

### 4. The source audits find what exact deduplication misses

**138 of 141 (source, language) pairs are audited, from 30 of 32 sampleable sources (2.55B characters, at most 20M characters
per pair); 3 failed and are listed in the notes.** In the sampled Gujarati Wikipedia, 53% of articles are near
duplicates of an earlier one, against 0.2% exact duplicates. The translated Sangraha set has a lower type-token ratio
than every human source compared in 11 of 12 languages, and lower unigram entropy in 11 of 12 (the sources are not
topic-matched, so genre is mixed in). Verbatim benchmark overlap is highest in `kanoongpt-legal-documents`: 6 of 407
documents (1.47%) share a 13-gram with MILU-1.5, not yet checked by hand. [E1 notes](experiments/E1/NOTES.md) ·
[per-pair results](experiments/E1/results/summary.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/atlas_map_dark.svg">
  <img alt="Horizontal bars of clean characters in each audited sample, grouped by origin (human, translated, mixed, synthetic) and licence status, with the sources not yet sampled listed below." src="figures/atlas_map_light.svg">
</picture>

*The audited samples so far, by origin and licence status; a bar is the capped sample, not the size of the source.*

### 5. Reused unchanged, English cleaning rules keep little of many Indic languages' web text

We ran the Gopher and C4 heuristics and the FineWeb-Edu classifier, unchanged and with script-aware rules, on web
slices of 2,000 documents each and on matched government text. "Unchanged" on Indic text is a counterfactual, the English
recipe reused as it is: FineWeb routes non-English text out before these filters. The web text had also already passed
FineWeb's or FineWeb-2's own filters.

- **Gopher quality** keeps 2.4–8.6% of Indic web documents against 85.7% of English; for 81.8–97.4% of each language's
  documents the first failing rule is the English stop-word list. Script-aware rules keep 78.3–100.0% (English 98.5%).
  English's rise from 85.7% to 98.5% comes from our re-implementation's tokenizer, not from script-awareness: it also
  keeps 98.5% with the English rules. Malayalam, at 78.3%, stays materially biased even with script-aware rules.
- **C4 with DEFAULT arguments** removes every line not ending in `. ? ! " '` (so lines ending `।`, `۔` or `؟`). Hindi,
  Bengali, Urdu, Odia, Punjabi and Assamese then keep 3.6–28.4% (English 87.9%), and 73.7–95.0% with the script's own
  sentence ends. FineWeb's own pipeline sets `filter_no_terminal_punct=False`; with that argument Gujarati, Malayalam
  and Urdu still keep 15 points or more less than English (73.8%, 70.2% and 83.7% against 99.8%).
- **FineWeb-Edu** (`int_score >= 3`) keeps 0.0–0.2% of Indic web documents and 5.2% of English ones. Its bias is not
  decidable under the frozen rule, because the English share is under the 15% the rule needs. Per-language thresholds
  could be calibrated for Urdu only.
- **Indian-English web pages** (`.in` hosts, which is not proof of Indian authorship) are not disadvantaged among pages
  that had passed FineWeb's filters. Raw Lok Sabha text is: datatrove's Gopher quality keeps 9.7% of it, mostly because
  markdown and punctuation count as tokens under its alpha-word rule. The same rules with whitespace words keep 69.2%,
  still under English web's 98.5% (raw text against filtered web text, so confounded).

The script-aware rates on web text are partly circular, because those documents had passed language-tuned filters. On
raw government text (Pralekha) script-aware Gopher quality keeps 44.2% of Malayalam documents against 89.6% of their
English versions. [E5 notes](experiments/E5/NOTES.md) · [retention table](experiments/E5/results/retention.csv)

A later fix to how stop-word tokens treat zero-width characters ([#57](https://github.com/daharalabs/bharat-data-atlas/pull/57)) changes none of these figures: E5, run
again on 25 December 2026 from the saved slices, gave identical tables, figures and per-document scores.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/e5_filter_bias_dark.svg">
  <img alt="Dot chart of documents kept per language. Unchanged, Gopher quality keeps under 9% of Indic web documents against 86% of English; script-aware rules raise this to 78–100%; unchanged, FineWeb-Edu keeps 0.2% or less of Indic web documents." src="figures/e5_filter_bias_light.svg">
</picture>

*Share of documents each filter keeps, unchanged and script-aware; rows marked † are raw text.*

### 6. The proxy pipeline runs on the Mac

It has its own shard format, a mixture sampler, a training loop (Muon and AdamW), bits-per-byte scoring on held-out
slices and a paired-bootstrap analysis. A 10M-token smoke run of B0, the English-first baseline (M6, MPS), passed its
four checks: the first loss was close to chance, the loss fell, all 18 eval slices ended with fewer bits per byte than
an untrained model, and a run resumed from step 500 stayed within 0.001 of its control for the next 10 steps.

Real training steps on the Mac (M6, MPS) run at 8,407 tok/s with a 64K vocabulary (mains power). The earlier bench (random tokens, no loader
or Muon, on battery) gave 8,841 tok/s at 64K and 6,145 at 131K. MPS runs do not repeat exactly: two runs of one seed
at 10M tokens ended 0.019 bits per byte apart pooled, and up to 0.23 on one slice (one pair). On a Kaggle T4 × 2, three seeds of B0 at 100M tokens scored 0.9275 ± 0.0018 bits per byte pooled and 0.8232 ± 0.0026 in `indic_mean` (mean ± sample SD); one same-seed repeat ended 0.0002 apart pooled and 0.010 on one slice, `agentic_json` (measured: 58.5M proxy, 64K vocabulary, fp16, 2026-12-24).
[B0 notes](experiments/B0/NOTES.md) · [E0 notes](experiments/E0/NOTES.md)

## The four questions

The assignment asks for the data plan of a 40B model as good as Gemma 4, strong at coding, agentic work and Indic
languages, and India-first.

| Question | Where it is answered | Status |
|---|---|---|
| 1. Data for pretraining, post-training and RL | [E1](experiments/E1/NOTES.md) source atlas; [E6](https://github.com/daharalabs/bharat-data-atlas/issues/7) source value ([B0 baseline](experiments/B0/NOTES.md)); [E9](https://github.com/daharalabs/bharat-data-atlas/issues/10) preferences; [E11](https://github.com/daharalabs/bharat-data-atlas/issues/20) synthetic data | Atlas measured (138 of 141 pairs); B0 baseline run (three seeds) and δ fixed; the rest planned |
| 2. Cleaning | [E1](experiments/E1/NOTES.md) duplicates and PII; [E5](experiments/E5/NOTES.md) filter bias; [E7](https://github.com/daharalabs/bharat-data-atlas/issues/8) cleaning choices | Audits and filter bias measured; the rest planned |
| 3. Testing | [E1](experiments/E1/NOTES.md) benchmark overlap; [E8](https://github.com/daharalabs/bharat-data-atlas/issues/9) India Perspective Index; E12 capability scorecard ([spec](docs/specs/2026-12-22-bharat-data-atlas-design.md)) | Overlap measured; the rest planned |
| 4. Fertility per language and domain, and vocabulary size | [E2](experiments/E2/NOTES.md), [E3](experiments/E3/NOTES.md), [E4](experiments/E4/NOTES.md), [E4b](experiments/E4b/NOTES.md) (targets per language and domain) | Fertility measured; vocabulary size still a judgement (finding 3) |

## How it works

```mermaid
flowchart LR
  A[Sources] --> B[Registry and cards]
  B --> C[Samplers with provenance]
  C --> D[Audits and tokenizer measurements]
  D --> E[Proxy ablations]
  E --> F[Recipe]
```

The proxy ablations and the recipe are still to come. The method rules:

- **Decision rules are frozen before a run.** If nothing passes, the notes say so, as in E4.
- **Numbers carry a tag:** measured here, published (with a link) or estimate.
- **Every experiment has a `run.sh`**, with pinned revisions and sample manifests behind its results.
- **The real-money budget is $0:** a Mac, the free Kaggle T4 quota and one account's free Modal credit. Nothing is
  published that a source's licence forbids.

## What's next

**The first three Kaggle batches ran on 24 December 2026**, each with the owner's approval ([batch request](experiments/B0/BATCH_REQUEST.md), [budget log](experiments/BUDGET.md), [M4 setup](https://github.com/daharalabs/bharat-data-atlas/issues/36)). Results: [B0 on Kaggle T4](experiments/B0/NOTES.md#b0-on-kaggle-t4-measured).

| Batch | What | Ceiling | Used |
|---|---|---|---|
| 0 | upload the private dataset of shards | no GPU hours | no GPU hours |
| 1 | E0 probe on a T4 × 2 | 1.0 session-hours | 0.29 |
| 2 | B0 × 3 seeds and one same-seed repeat | 6.0 session-hours | 4.60 |

The rest of Tier 1 of the [design spec](docs/specs/2026-12-22-bharat-data-atlas-design.md), in brief. All of these are
planned.

- **Filter bias, the rest:** IndicLID routing, Tanglish and Banglish, and the E15 classifier
  ([E5](https://github.com/daharalabs/bharat-data-atlas/issues/6) stays open).
- **Proxy ablations:** which sources and cleaning choices earn their place?
  ([E6](https://github.com/daharalabs/bharat-data-atlas/issues/7),
  [E7](https://github.com/daharalabs/bharat-data-atlas/issues/8))
- **Always-on Indic channel:** the share of each batch that should be Indic (E14).
- **Two-stage classifier:** model labels, then a cheap scorer and router, checked against hand labels (E15).
- **Synthetic data** ([E11](https://github.com/daharalabs/bharat-data-atlas/issues/20)), including dialect
  back-generation for Sylheti, Noakhali and Khas Bangla; Kokborok is reported as metrics only and its data is not
  published here.
- **India Perspective Index:** a test of India-default against Western-default answers
  ([E8](https://github.com/daharalabs/bharat-data-atlas/issues/9)).
- **Preference sources:** where alignment data for India could come from
  ([E9](https://github.com/daharalabs/bharat-data-atlas/issues/10)).

## Reproduce

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). From a clone:

```bash
uv venv --python 3.12
uv pip install -e '.[dev]'
# the filter-bias experiment (E5) and its tests also need datatrove, spaCy and transformers
# (E5 downloads the ~440 MB FineWeb-Edu classifier on first use; so does the `net` test of it)
uv pip install -e '.[filters]'
.venv/bin/pytest -q -m "not net and not slow"
```

There is no lockfile, so a new install may resolve newer packages. The versions behind the committed results are in
[experiments/ENVIRONMENT.md](experiments/ENVIRONMENT.md). The runs were made on an Apple M6 with 32 GB.

| Run | What it does | Needs |
|---|---|---|
| `bash experiments/E0/run_mac.sh` | proxy-model throughput | Apple MPS and `caffeinate` (macOS); random data |
| `bash experiments/E1/run.sh` | source audits, cards, atlas map | network (Hugging Face, FLORES); about 35 GB of download (measured over two runs, including failed Sansad attempts) |
| `bash experiments/E2/run.sh` | fertility and parity on FLORES-200 | network (FLORES, tokenizers) |
| `bash experiments/E3/run.sh` | fertility by domain | network; xLAM terms accepted, `HF_TOKEN` set |
| `bash experiments/E4/run.sh` | tokenizer training and vocabulary sweep | E2 and E3 run first; network; xLAM terms and `HF_TOKEN`; about 25 GB of memory and of free disk |
| `bash experiments/E4b/run.sh` | per-script merge budgets and the 64K proxy tokenizer | E4 run first; FLORES; about 15 GB of free disk |
| `bash experiments/E5/run.sh` | filter bias | `filters` extra; E1 and E4b run first; network |
| `bash experiments/B0/run_pools.sh` | B0's train pools and eval slices | E3, E4, E4b and E5 run first; network |
| `bash experiments/B0/smoke_mac.sh` | 10M-token smoke run | `run_pools.sh` first; Apple MPS on mains power; about 40 min |

E4 also reads about 19 GB of code files. The header of `experiments/E4/run.sh` explains how to read them on Modal
(install `modal` separately) or locally with `--read-code-here`. The scripts write into `experiments/`, so a run
replaces the committed results with yours.

## Repository map

```text
atlas/          sources.yaml (the registry) and one card per source
docs/           design spec, research notes, plan
experiments/    E0 to E5 and B0: run scripts, results, NOTES.md; the cloud budget log
figures/        SVG figures, light and dark
src/bda/        atlas, audit, fetch, tokenizer, filters, proxy and figure code
tests/          pytest suite
```

## Licences

- **Code:** Apache-2.0 ([LICENSE](LICENSE)).
- **Our own data artefacts:** CC BY-SA 4.0.
- **Third-party data:** each source keeps its own licence. See [DATA_LICENSES.md](DATA_LICENSES.md) and the cards in
  [atlas/cards/](atlas/cards/).
- **E4 and E4b tokenizers**, including the 64K proxy tokenizer: research use only (see finding 3).

## Origins and credits

This is research first. It began as the Session 3 assignment of the ERA V5 course by The School of AI, which remains the
primary reference and is cited where its ideas are used. People and prior work are credited in [CREDITS.md](CREDITS.md).

To cite the project, use [CITATION.cff](CITATION.cff).
