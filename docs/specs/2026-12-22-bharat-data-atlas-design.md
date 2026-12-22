# Bharat Data Atlas — plan

*A measured data recipe for an India-first 40B model.* A public GitHub research repo plus a GitHub Pages companion site.

## Context

The ERA V5 Session 3 assignment asks for the data plan of a 40B model that is as good as Gemma 4, strong at coding, agentic work and Indic languages, and "India-first". It has four questions:
1. Data for pretraining, post-training and RL.
2. Cleaning.
3. Testing.
4. Fertility per language and for code, math, science and agentic work, and the vocabulary size that follows.

The deadline (18 Jul 2026) has passed. Sourav wants a **portfolio research piece**, not a late submission.

**Gap this fills.** The 92 cohort reports (from a private review of the course gallery) are almost all design plans: their numbers are targets, not measurements. The course widgets simulate their key numbers too (the fertility gain is a formula; the proxy-ablation scores are invented). The instructor asked for "ingenuity … something that may become a paper" and for "concrete, simple, good graphs". He left open: which benchmark tests an Indian perspective, fertility for code, math and agentic work, curriculum, and where Indian preferences come from.

**Thesis.** Every data decision gets a measurement. We don't train a 40B. We audit every India-relevant source, measure tokenizers directly, and rank sources and cleaning choices with small proxy models. Then we write the 40B recipe from that evidence.

**Decisions Sourav made (22 Dec 2026).**

| Decision | Choice |
|---|---|
| Cloud spend | **$0 real money**: Mac first, then Kaggle's free T4s, then January free Modal credit |
| Repo name | **`bharat-data-atlas`**, under `sourav-dhar` |
| Visibility | **Public from day one** |
| Framing | **Research first.** A short "Origins and credits" section at the bottom names the ERA V5 course (The School of AI) and credits the lab work |

**Use of the course material (Sourav, 22 Dec).** The course is the **primary reference**, used in full:
- Every experiment is driven by the lesson, the transcript, the widgets and the flashcards. That includes their methods, their numbers and the instructor's spoken asks.
  - The always-on Indic channel, the golden-proxy firewall, per-snapshot dedup, the two-stage classifier, the anneal reserve, the proxy ablations and the fertility-as-budget idea are all implemented and tested here.
  - E5 measures for real what widget 15 only illustrates; E10 is his curriculum question.
- The report cites the course wherever an idea comes from it, and quotes the instructor's key lines (for example "Where is your preference going to come from?") with attribution.
- The one limit is on **redistribution**: the public repo will not contain verbatim copies of the lesson text, the full transcript or the widget HTML files, because those are the instructor's. Short quotes with credit are fine. Ideas, formulas and methods are used freely.
- Classmates' **code** is re-implemented and cited rather than pasted, because the course repo has no licence. Their **ideas and numbers** are used and cited.

## Findings the plan builds on (all checked 22 Dec)

**Bar to beat.** There is no 40B Gemma 4. The sizes are E2B, E4B, 12B, 26B-A4B and 31B dense; the bar is **Gemma 4 31B**.
- Model card: MMLU-Pro 85.2, LiveCodeBench v6 80.0, τ² 76.9, GPQA 84.3, HLE 19.5. Vocab 262,144.
- Google publishes no Indic scores. NVIDIA + AI4Bharat (arXiv 2610.26006, Table 6.4) report MILU-1.5 87.63 and IN22 chrF++ 49.67 / 64.56. **Recheck those against the PDF before quoting.**

**Existing measurement.** The lab's FLORES harness (`teams/03-tokenizer/COMPARE.md`) has Gemma 4 (262K vocab) at a mean Indic fertility of **2.70**. The lab's p1536 (131K) is at **2.13**, and Sarvam-30B (262K) at 2.14. Gemma 4 is about 13% costlier per character on code. So a bigger vocabulary alone does not lower fertility; how the vocabulary is split across scripts does.

**Data facts.**
- Sangraha's headline 251B tokens is about 65% synthetic; verified Indic is about 51.5B.
- New since class: NVIDIA's Indic synthetic sets, Sansad debates (CC0, completed Dec 2026), Supreme Court and High Court judgments (CC-BY-4.0, on AWS), Lok Sabha Q&A.
- **No human-written Indian preference dataset exists, and no benchmark tests an India-first stance.** Both are open gaps, and this project's original contributions.

**Compute.**
- Mac: M6, 32 GB, 26.8 GB GPU limit, 167 GB free. The 92M proxy runs at 4.1–5.4k tok/s on MPS (≈ 5–7 h per 100M tokens).
- Modal H100: 146k tok/s, ≈ $1 per 100M-token run.
- The free Modal credit for December is used up; it resets in January.
- Kaggle gives T4×2 for about 30 h/week, free. Its speed (estimated 15–30k tok/s) needs a probe.
- The Mac sleeps after 1 idle minute on AC: every long job runs under `caffeinate -ims`.

**Reuse.**
- Sourav's own merged D6 proxy code can be vendored with credit.
- Classmates' code (tokenizer harness, decontamination, language ID) is re-implemented and cited. The course repo has no licence.
- Lab data samples are never published.

## Research questions → experiments

| # | Question (assignment part) | Experiment | Runs on | Output |
|---|---|---|---|---|
| E0 | Calibration | Throughput probes:<br>• MPS proxy at 64K and 131K vocab<br>• Kaggle T4 10-min probe<br>• `llama-bench` for the judge models | Mac, Kaggle | `experiments/E0/calibration.json`; sets run lengths |
| E1 | Which sources exist and are usable? (Q1) | **Source atlas**: one registry entry and an audit card for **every** source named in the course or added (≈ 40). Each card records licence, provenance, gating and access. Sources with clear licences also get a sample (≤ 200M tokens) and measurements (list below this table) | Mac | `atlas/sources.yaml`, `atlas/cards/*.md`, source-quality figure |
| E2 | Fertility today (Q4) | FLORES+ devtest fertility for 12 Indic languages + English, on 9 tokenizers:<br>• Gemma 4, Sarvam-30B, Qwen3.x, Llama 4, DeepSeek-V4<br>• o200k, BrahmicTokenizer-131K (Apache-2.0), Krutrim-2<br>• our own | Mac | fertility table + parity figure |
| E3 | Fertility beyond languages (Q4) | Unit definitions (list below this table). We also report tokens/char for comparison | Mac | domain-fertility table |
| E4 | Vocabulary size (Q4) | Train our BPE with per-script merge budgets. Sweep 64K–320K with a single training, cut at N merges (one check against a direct 32K training). Pick by:<br>• **token parity**: each language ≤ 1.25× English tokens for the same content<br>• **trainability**: each token seen ≥ N times in a 10T budget<br>• embedding share for a 40B at d≈6144 | Mac | fertility-vs-vocab curves; **vocab decision** |
| E5 | Does English-tuned cleaning erase India? (Q2) | Run the FineWeb-Edu classifier and Gopher/C4 heuristics on Indic + Indian-English vs global English samples, and measure retention by language. Then add a script-aware fix (IndicLID, per-script thresholds) and measure again. Real numbers replace the course widget's illustrative curve | Mac | filter-bias figure |
| E6 | Which sources earn their place? (Q1) | **Source ablations** (design below this table): base mix B0 vs B0 with 10% of the token budget swapped to one source; about 16 arms | Kaggle T4 → Modal (Jan credit) → Mac overnight | per-source value chart (bits/byte change per slice, with CIs) |
| E7 | Which cleaning choices matter? (Q2) | Proxy arms:<br>• raw vs cleaned Indic<br>• dedup per-snapshot vs global<br>• with vs without a translationese filter<br>• English-filter vs script-aware-filter pool (from E5) | same | cleaning-value chart |
| E8 | How do we test India-first? (Q3) | **India Perspective Index (IPI)**: ≈ 400 minimal pairs scored by likelihood. Each pair has the same prompt with an India-default vs a Western-default continuation. Domains: units (lakh/crore, ₹), dates (DD/MM, IST), civic defaults ("the Prime Minister", "the capital"), everyday register ("do the needful", "prepone"), history framing (balanced, not jingoistic), festivals, cricket, food, family norms. It runs on proxies **and** on open models on the Mac:<br>• Gemma 4 E4B, 12B, 31B (Q4)<br>• Sarvam-30B, Qwen<br>Also on those open models: subsets of MILU-1.5, IndicQuest-v2 and INDICA. 30% of IPI stays private (hash published, canary GUID) so later scores remain honest | Mac | IPI leaderboard; IPI-vs-data-mix chart |
| E9 | Where do alignment and preferences come from? (Q1, RL/alignment) | Seed **India preference set**: ≈ 500 pairs generated locally with Gemma 4 31B Q4 (Apache-2.0). Sourav reviews 100. Then LoRA SFT/DPO on Gemma 4 E4B with mlx-lm, and measure the IPI shift vs MILU and IndicIFEval drift. Also audit existing SFT sets (Aya, IndicAlign, Samvaad, indic-instruct) for translationese share and language coverage | Mac | alignment-shift chart; preference-set card |
| E10 (stretch) | Curriculum, the instructor's open question | One proxy pair: random order vs shards ordered by "new-token rate". The rate is the share of tokens rarely seen so far by the run's own tokenizer statistics. This is his "which tokens has the model already seen" idea | Kaggle or Modal | curriculum note |
| R | The recipe | The 40B data plan from E1–E10:<br>• token budget (Chinchilla is 800B; we overtrain to about 10–15T, chosen by data supply)<br>• per-stage mixes (pretrain, anneal reserve, SFT, preference, RLVR) with sources from the atlas<br>• cleaning pipeline<br>• eval firewall<br>• fertility targets<br>• vocab | — | `report/REPORT.md`: short, figure-led, ≤ 8 pages as the instructor asked |

**E1 measurements per sampled source:**
- language-ID and script purity;
- duplicate rate;
- KenLM-style perplexity;
- translationese score: LaBSE cross-lingual near-duplicates plus a type-token-ratio and entropy signal;
- PII rate (Aadhaar with a Verhoeff check, PAN, phone);
- 13-gram overlap with every benchmark in E8;
- human-origin share.

**E3 unit definitions (fertility per unit):**
- language: tokens per whitespace word on FLORES (the instructor's standard), plus the faithful-unit variant from the S2 reference;
- code: tokens per lexical token from pygments, across 8 languages;
- math: tokens per LaTeX lexeme (commands, symbols, numbers, words) on FineMath;
- science: tokens per word on peS2o and Shiksha/NPTEL;
- agentic: tokens per JSON structural unit (key, value, punctuation) on tool-call traces (xLAM, τ-bench-style, SWE trajectories).

**Proxy ablation design (E6, E7, E10).**
- **Model:** Sourav's D6 92M dense model (d512, L8). Inputs are tokenized with a 64K cut of our own E4 tokenizer, which gives faster runs and is disclosed. The metric is bits per byte, so the tokenizer doesn't bias the comparison.
- **Base mix B0:** FineWeb-Edu English, code, FineMath, and FineWeb-2 Indic at 15%.
- **Arms:**
  - Indic web: Sangraha-verified, Sangraha-synthetic, IndicCorp v2, MADLAD-clean, HPLT 3.0, Nemotron-Indic-Specialized, Wikipedia-Indic.
  - Primary Indian sources: Sansad debates, Lok Sabha Q&A, Supreme Court judgments, Pralekha (PIB-like), PMIndia.
  - Heritage: Wikisource-Indic and Project Madurai (trained locally only, never redistributed).
  - Register and STEM: a measured Indian-English `.in` slice, and Shiksha/NPTEL STEM.
- **Runs:** 100M tokens each (200M for the Indic arms if E0 shows seed noise above 0.01 bpb). Seeds 1234/1235 for every arm; a third seed for B0 and the top 5.
- **Statistics:** paired bootstrap over documents, as in `analyze.py`.
- **Evaluation:** held-out document-level splits per slice (12 languages, Indian-English, global English, India-knowledge, code, math) and IPI.
- **Size and cost:** about 45 runs, roughly 4.5–6B tokens. **$0:** Kaggle (2 T4s, about 20–40 session-hours per week) plus about $90 of January Modal credit plus the Mac overnight. One GPU type and precision per study; T4 runs in fp16, never mixed with H100 results.

**Licence rules.**
- Sources marked red or non-commercial are recorded with the reason and kept out of the recipe: NCERT, AIR, Rekhta, Bharatavani, Samanantar (NC), news scrapes, torrents, forum dumps.
- We publish code, manifests, counts and figures. Text samples are published only where the licence allows (CC0, CC-BY).
- Gated sets that need Sourav's click-through: CulturaX, The Stack v2, Nemotron-Indic-CC, Indic-Bias, IndicVoices. The plan works without them; each one he accepts becomes an extra arm.

## Repo layout (`github.com/sourav-dhar/bharat-data-atlas`)

```
README.md                  editorial front page (see Presentation)
report/REPORT.md           the short figure-led research report (the deliverable)
atlas/sources.yaml         one entry per source: id, url, licence(SPDX), gated, human/synthetic, stages, status, reason
atlas/cards/<id>.md        generated audit card per source
src/bda/
  fetch/                   streaming samplers per source (HF parquet, S3 PDFs→text, wiki dumps), with provenance manifests
  audit/                   lid.py (IndicLID-FTN), script.py, dup.py (sha256 + MinHash 5-gram 14×8), translationese.py (LaBSE), pii.py, contam.py (13-word / 20-token code n-grams + canary)
  tokenizer/               train_bpe.py (per-script budgets), sweep.py, fertility.py (all unit definitions), registry of HF tokenizers (pinned revisions)
  proxy/                   model.py, mixture.py, train.py, eval_bpb.py, analyze.py   ← vendored from Sourav's D6 (#1046) with credit header
  eval/                    ipi/ (pairs, scorer, private-split hash), open_models.py (llama.cpp / transformers runners), milu_subset.py
  figures/                 one script per figure → SVG (light + dark) + PNG; data-driven, embedded OFL font
experiments/E0..E10/       config.yaml, run.sh, results/*.json|csv, NOTES.md (setup line at the top of every table)
site/                      GitHub Pages companion (static, no build step): index.html, css, js, assets/ (shared SVG/GIF)
tests/                     pytest for every audit, fertility unit, sampler determinism, bpb metric, IPI scorer
.github/                   CI (ruff + pytest on 3.12), pages deploy workflow, issue/PR templates, labels
LICENSE (Apache-2.0 code)  DATA_LICENSES.md  CITATION.cff  CREDITS.md (Origins: ERA V5 / The School of AI; D6 co-work Kunal Sinha, Vijay Patil; cited lab harnesses by author)
```

**Reuse (exact sources).**
- Vendor (Sourav's own code), with a credit header naming the course repo and PR:
  - D6 proxy code, `upstream/main` `teams/01-data-a/mix/proxy/{model.py,mixture.py,analyze.py,train_proxy.py,eval_proxy.py}`. Swap the Team 5 optimizer for `torch.optim.Muon`/AdamW and the Team 6 loader for our own shard reader.
  - `teams/02-data-b/quality/indic_quality.py`, for script purity and bigram KN perplexity.
- Re-implement and cite the classmates' code and numbers:
  - `teams/03-tokenizer/harness/run_harness.py` and `COMPARE.md`;
  - `teams/09-evaluation/decontam/` (13-word / 20-token rule);
  - `teams/02-data-b/audit/lang_id.py` (IndicLID-FTN paragraph vote).
- Local assets: an offline LaBSE copy and llama.cpp Metal builds already on the Mac.
- New venv `bharat-data-atlas/.venv` (uv, Python 3.12) adding `datasets`, `tiktoken`, `sentencepiece`, `fasttext` (check that it works under NumPy 2, else `fasttext-numpy2`), `datasketch`, `matplotlib`, `mlx-lm` and `trafilatura`.

## Project workflow (so it reads as a real project)

- **Milestones and issues.**
  - Milestones: M0 Setup · M1 Atlas · M2 Tokenizer · M3 Cleaning · M4 Ablations · M5 Evaluation & Alignment · M6 Recipe & Report · M7 Presentation.
  - One issue per experiment (E0–E10) plus infrastructure issues. Each issue holds the hypothesis, method, success criterion fixed **before** the run, and cost.
  - Labels: `experiment`, `source`, `tokenizer`, `eval`, `infra`, `docs`, `compute:mac`, `compute:kaggle`, `compute:modal`.
- **Branches and PRs.**
  - One branch and PR per issue, with "Closes #n", the results table and figures.
  - An independent Sonnet-high review subagent reads each PR diff, and its findings go up as PR review comments. Then fixes, then Sourav merges.
  - Commit and PR text never carries AI attribution (Sourav's standing rule).
- **Status.** A project board (GitHub Projects) and a short `CHANGELOG`. Release `v1.0` when the report is final.
- **Public from day one.** So every number in an issue or PR is labelled measured, published (with link) or estimate. A wrong early number is fixed in a follow-up PR, never silently edited.

## Presentation

**README.** Editorial and magazine-like, following Sourav's style rules (soft gradients, sleek type, no neon, no emoji headings, subtle once-only motion with `prefers-reduced-motion`). GitHub strips CSS and JS, so the README uses:
- a hero SVG (animated CSS inside the SVG, light and dark via `<picture>`);
- clickable contents;
- 6–8 data-driven SVG infographics generated by `src/bda/figures/`: source atlas map, fertility parity bars, vocab knee curve, filter-bias chart, per-source value chart, IPI leaderboard;
- Mermaid pipeline diagrams;
- `<details>` for method notes;
- **GIFs** of the processes:
  - a document moving through the cleaning pipeline;
  - BPE merges compressing a Telugu sentence;
  - the proxy-ablation tournament;
  - an IPI minimal-pair scoring.
  
  GIFs are made by animating HTML scenes in `site/scenes/`, capturing frames with headless Chrome or Playwright, and assembling them with ffmpeg (check whether it's installed, or use Pillow).

**GitHub Pages site (`site/`).**
- The same design system, plus what GitHub won't render: scroll-driven chapters (one per research question), interactive charts from the real result JSON (hover, toggle tokenizer or language), and the animated scenes running live.
- Deployed by Actions from `site/`.
- The `impeccable` / `frontend-design` skills guide the design pass. `impeccable-finish-reviewer` and `impeccable-motion-reviewer` check it before launch.

## Execution order and rough calendar (wall clock; GPU-free work runs in parallel)

| Week | Work |
|---|---|
| Wk 1 (23–29 Dec) | **M0:**<br>• repo, CI, templates, labels, milestones, issues<br>• venv; vendor the D6 code with tests passing on MPS<br>• E0 calibration on the Mac (the Kaggle probe needs no money)<br><br>**M1 starts:** registry of all ≈ 40 sources; sampler and audits; first 15 cards.<br>**M2:** E2 and E3 (Mac, hours), then the E4 sweep. |
| Wk 2 (30 Dec–5 Jan) | • Finish M1<br>• E4 vocab decision<br>• E5 filter bias<br>• Build the E6/E7 shard pools<br>• Start Kaggle runs (B0 + Indic-web arms)<br>• After the January Modal reset, run the rest of the E6 grid (≤ the free credit; check `modal billing summary` before each batch)<br>• Build the IPI pairs and run it on open models overnight on the Mac |
| Wk 3 (6–12 Jan) | • E7 cleaning arms<br>• third seeds for the finalists<br>• E9 preference set (Sourav reviews 100 pairs, about 1 h) and LoRA runs on the Mac<br>• E10 if credit remains |
| Wk 4 (13–19 Jan) | **R:** recipe and REPORT.md; figures, GIFs, README, Pages site; independent review of all numbers; release v1.0 |

**Sourav's touchpoints.**
- Accepting gated HF terms (optional).
- Reviewing 100 IPI and preference pairs (Bengali/Hindi judgement).
- Merging PRs.
- Saying yes before any **paid** compute. None is planned.

## Verification

- **Unit tests** (pytest, run in CI on every PR) for:
  - each audit (LID, script purity, MinHash at known Jaccard values, Verhoeff, 13-gram hits on a planted canary);
  - each fertility unit definition, on hand-counted fixtures;
  - BPE truncation equal to a direct training at one size;
  - sampler determinism (same seed, same bytes);
  - the bpb metric on a fixture;
  - the IPI scorer on toy pairs.
- **Cross-checks against known numbers.**
  - E2 must reproduce the lab's COMPARE.md rows (Gemma 4, Sarvam-30B, o200k, BrahmicTokenizer-131K) to 4 decimals on the same FLORES split before any new number is trusted.
  - The vendored proxy must reproduce D6's B0 seed-1234 bits per byte within seed noise on a 10M-token smoke run, so the vendoring broke nothing.
- **Proxy statistics.** 2–3 seeds per arm. Paired bootstrap 95% CIs. The decision rule is frozen in the issue before the runs. Every results table states its setup line: model, tokens, seeds, schedule, GPU.
- **Reproducibility.**
  - `experiments/*/run.sh` re-creates each result.
  - Manifests record the sha256 of every sample, shard and tokenizer.
  - One "repro from clean clone" check before v1.0.
- **Independent review.** A Sonnet-high subagent rechecks every published number against the result files before the README and site go live.
- **Presentation.**
  - Headless-Chrome screenshots of the README (GitHub render via `gh` preview) and of the Pages site at desktop and mobile widths, light and dark.
  - Reduced-motion check.
  - Every link resolves (lychee or a script).

## Immediately after approval

1. Write this design into the repo as `docs/specs/2026-12-22-bharat-data-atlas-design.md`.
2. Run `superpowers:writing-plans` for the M0–M2 task plan.
3. Create the repo, labels, milestones and the E0–E10 issues.
4. Start M0 and E0, with execution delegated to subagents.
