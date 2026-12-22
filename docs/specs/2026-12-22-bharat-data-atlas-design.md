# Bharat Data Atlas — plan (v2)

*A measured data recipe for an India-first 40B model.* A public GitHub research repo plus a GitHub Pages companion site.

**Number tags used throughout:** **[P]** published (link or course citation), **[M]** measured in this repo, **[E]** estimate or arithmetic on other numbers. A number with no tag is a design choice, not a claim.

**Course citations:** T# = Session 3 transcript line, L# = `lesson.md` line, W# = widget, FC# = flashcard. The full concept-by-concept matrix is `docs/research/2026-12-22-course-coverage-audit.md`.

## v2 changes (22 Dec 2026)

- **Tiers.** Experiments grouped as Tier 1 (must), Tier 2 (strong originality), Tier 3 (stretch). E0–E11 keep their numbers; **E12–E24 added**. Why: the coverage audit found the coding/agentic half of the brief and four course mechanisms had no experiment.
- **Experiment cards** now state question, course citation, method, **frozen decision rule**, runs on, output (L216: an untested data decision is an opinion).
- **E11 synthetic data** in full: arms A0–A9; thinking off except verifiable math/code; judge ≠ generator; synthetic accumulates with natural data (T425, L140–146).
- **E11-D** dialect and tribal-language back-generation (Sylheti, Noakhali; Kokborok under its own project's rules).
- **System-1 models** (Laya, CLM-v0.1-8B) tested only as routers and quality scorers; Jev excluded ($0 rule).
- **New Tier 1:** E12 capability scorecard, E13 code/STEM share, E14 always-on Indic, E15 two-stage classifier and router, E16 extraction hygiene, E17 repetition and supply ledger, E18 anneal reserve, E19 post-training/RL data and verifier audit, E20 code-mixed text, E21 proxy validity (audit gaps 1, 3, 4, 6, 7, 8, 11, 12, 14). **Tier 2/3:** E10 widened, E22 seed mining, E23 selector bias, E24 OCR probe (gaps 5, 10, 13, 15).
- **WSD schedule** for proxies, so anneal and synthetic arms branch from shared checkpoints at a fraction of a run's cost.
- **Run budget** table and a 7-week calendar; real money stays **$0**. Modal counts only Sourav's one account's $30/month free credit (January only) and is used for generation only; every proxy study, E11 included, runs on Kaggle. **No cloud job starts without Sourav's approval.**
- **Khas Bangla** (the Bengali spoken in Agartala) added to E11-D as a seed-limited variety, seeded from Vaani transcripts (text only).
- **Token budget** shows the instructor's 4–6T and a supply-limited 10–15T option, decided after E1, E11 and E17 (audit contradiction 1).
- **R** gains release licence, legality stance, RL/agentic sourcing honesty, E9 as the "DNA" test, and a specialised-small-models note.
- **Correction:** the proxy has 58.5M parameters at the 64K ablation vocab (92.0M at 131K) [M, E0]; v1 said "92M" for both.

## Context

The ERA V5 Session 3 assignment asks for the data plan of a 40B model that is as good as Gemma 4, strong at coding, agentic work and Indic languages, and "India-first". It has four questions:
1. **Q1** Data for pretraining, post-training and RL.
2. **Q2** Cleaning.
3. **Q3** Testing.
4. **Q4** Fertility per language and for code, math, science and agentic work, and the vocabulary size that follows.

The deadline (18 Jul 2026) has passed. Sourav wants a **portfolio research piece**, not a late submission.

**Gap this fills.** The 92 cohort reports (from a private review of the course gallery) are almost all design plans: their numbers are targets, not measurements. The course widgets simulate their key numbers too (the fertility gain is a formula; the proxy-ablation scores are invented). The instructor asked for "ingenuity … something that may become a paper" and for "concrete, simple, good graphs". He left open: which benchmark tests an Indian perspective, fertility for code, math and agentic work, curriculum, and where Indian preferences come from.

**Thesis.** Every data decision gets a measurement. We don't train a 40B. We audit every India-relevant source, measure tokenizers directly, rank sources, cleaning and synthetic choices with small proxy models, check that the proxy ranks hold at a larger scale, and then write the 40B recipe from that evidence.

**Decisions Sourav made (22 Dec 2026).**

| Decision | Choice |
|---|---|
| Cloud spend | **$0 real money**: Mac first, then Kaggle's free T4s, then the $30/month free Modal credit of Sourav's one account (only January's is planned). No cloud job without Sourav's approval |
| Repo name | **`bharat-data-atlas`**, under `sourav-dhar` |
| Visibility | **Public from day one** |
| Framing | **Research first.** A short "Origins and credits" section at the bottom names the ERA V5 course (The School of AI) and credits the lab work |
| v2 rules | Every concept taught is covered or out of scope with a reason; E11 synthetic and E11-D dialect rules as written below; System-1 models never generate; Kokborok data is not published from this repo |

**Use of the course material.** The course is the **primary reference**, used in full:
- Lesson, transcript, widgets and flashcards drive every experiment, and each card cites where the idea was taught. v1 claimed six course mechanisms were "implemented and tested" but had experiments for only two (audit contradiction 2); v2 gives each one: always-on E14, golden proxy E23, per-snapshot dedup E7, two-stage classifier E15, anneal reserve E18, proxy ablations E6/E21.
- The report quotes key lines (for example "Where is your preference going to come from?", T478) with attribution. The public repo holds **no verbatim copies** of the lesson, transcript or widget HTML; short quotes with credit only. Ideas, formulas and methods are used freely.
- Classmates' **code** is re-implemented and cited (the course repo has no licence); their ideas and numbers are used and cited.

**Decisions (confirmed 22 Dec 2026).**
1. **Calendar:** 7 weeks, ending 9 Feb; Tier 1 is scheduled first.
2. **Proxy size disclosed:** 58.5M parameters at the 64K ablation vocab (92.0M at 131K) [M, E0].
3. **WSD schedule with saved branch checkpoints** for every proxy; E11 and E18 branch from B0.
4. **E11 languages:** Hindi, Bengali, Tamil. Sourav reads 50 kept samples per arm in Bengali and Hindi; Tamil is checked by judge and metrics only.
5. **Kokborok:** metrics only, on the Mac, until the Kokborok project decides whether model-written rows may become training rows; its paid speaker check sits in that project's budget.
6. **Release:** our own data artefacts CC BY-SA 4.0; code Apache-2.0; model weights aim for Apache-2.0.
7. **Project Madurai** stays in E6 only if its terms allow processing on a cloud notebook.
8. **B0 mix:** English web 55 / code 15 / math-STEM 15 / Indic 15.
9. **Thresholds** as written in the cards: κ ≥ 0.6 and ρ ≥ 0.7 (E15), ρ ≥ 0.8 (E21), converter chrF++ +5 over few-shot and dialect-ID ≥ 90% (E11-D), 5% leakage cut (E1), δ = max(0.005 bpb, 2 × B0 seed SD).
10. **Sourav's time** as listed under "Sourav's touchpoints".
11. **Cloud:** one Modal account, $30/month free credit, January only planned; Kaggle's free T4 quota; **no cloud job (Kaggle or Modal) starts without Sourav's approval**.

## Findings the plan builds on (all checked 22 Dec)

**Bar to beat.** There is no 40B Gemma 4. The sizes are E2B, E4B, 12B, 26B-A4B and 31B dense; the bar is **Gemma 4 31B**.
- Model card [P]: MMLU-Pro 85.2, LiveCodeBench v6 80.0, τ² 76.9, GPQA 84.3, HLE 19.5. Vocab 262,144.
- Google publishes no Indic scores. NVIDIA + AI4Bharat (arXiv 2610.26006, Table 6.4) report MILU-1.5 87.63 and IN22 chrF++ 49.67 / 64.56 [P]. **Recheck those against the PDF before quoting.**

**Existing measurement.** The lab's FLORES harness (`teams/03-tokenizer/COMPARE.md`) has Gemma 4 (262K vocab) at a mean Indic fertility of **2.70** [P]. The lab's p1536 (131K) is at **2.13**, and Sarvam-30B (262K) at 2.14. Gemma 4 is about 13% costlier per character on code. A bigger vocabulary alone does not lower fertility; how the vocabulary is split across scripts does.

**Data facts.**
- Sangraha's headline 251B tokens is about 65% synthetic; verified Indic is about 51.5B [P, arithmetic in the source survey].
- New since class: NVIDIA's Indic synthetic sets, Sansad debates (CC0, completed Dec 2026), Supreme Court and High Court judgments (CC-BY-4.0, on AWS), Lok Sabha Q&A.
- **No human-written Indian preference dataset exists, and no benchmark tests an India-first stance.** Both are open gaps and this project's original contributions.
- V4's "8% always-on" is 4% benchmark train splits + 4% guaranteed Indic in every batch (W22) [P, course widget].

**Synthetic data** (`docs/research/2026-12-22-synthetic-data-recipes.md`, [P]): Nemotron-CC, FinePhrase and Nemotron Indic all generate with **non-reasoning** models; mixed beats synthetic-only; FinePhrase's "size doesn't matter past 1B" is English-only; Nemotron Indic is translation only and humans rejected **26.9%** of its auto-accepted items (same model translated and judged); accumulating real + synthetic avoids collapse, replacing does not.

**Compute.**
- Mac: M6, 32 GB, 26.8 GB GPU limit, 167 GB free. **E0 [M]:** the proxy step benchmark runs at 8,841 tok/s at 64K vocab and 6,145 tok/s at 131K. These are **bench-only upper bounds** (random tokens, AdamW, no loader). The lab's full training step at 131K ran at 4,244 tok/s [P, PR #1046].
- Modal H100: 146k tok/s, ≈ $1 per 100M-token run [M, at 131K vocab].
- Free Modal credit for December is used up. Sourav's one account gets **$30/month** free; only January's is planned (**check `modal billing` on 1 Jan**).
- Kaggle gives T4×2 for about 30 h/week, free. Its speed (15–30k tok/s per T4 [E]) needs the E0 probe.
- The Mac sleeps after 1 idle minute on AC: every long job runs under `caffeinate -ims`.

**Status (22 Dec).** E0 measured; E2 and E3 under way; M0–M2 task plan in `docs/superpowers/plans/`.

## Experiments by tier

**Tier 1 — must.** Answers the four assignment questions and the instructor's explicit asks. **Tier 2 — strong originality.** New results nobody in the cohort or the literature has for Indic. **Tier 3 — stretch.** Run only if the budget is left; cut first.

| # | Tier | Question | Experiment | Runs on | Proxy cost (RE) |
|---|---|---|---|---|---|
| E0 | 1 | Calibration | Throughput and generator probes | Mac, Kaggle, Modal | 0.1 |
| E1 | 1 | Q1, Q2 | Source atlas and supply counts | Mac | – |
| E2 | 1 | Q4 | Fertility today, 12 Indic + English | Mac | – |
| E3 | 1 | Q4 | Fertility for code, math, science, agentic | Mac | – |
| E4 | 1 | Q4 | Vocabulary size | Mac | – |
| E5 | 1 | Q2 | Does English-tuned cleaning erase India? | Mac | – |
| E6 | 1 | Q1 | Which sources earn their place? | Kaggle | 37 |
| E7 | 1 | Q2 | Which cleaning choices matter? | Kaggle | 12 |
| E8 | 1 | Q3 | India Perspective Index (IPI) | Mac | – |
| E9 | 1 | Q1 | Preference sources and the "DNA" test | Mac | – |
| E11 | 1 (core) / 2 / 3 | Q1, Q2 | Synthetic data | Kaggle, Mac; Modal for generation only | 11 |
| E11-D | 2 | Q1 | Dialect and tribal-language back-generation (Sylheti, Noakhali, Khas Bangla; Kokborok metrics only) | Mac, Kaggle | 2.4 |
| E12 | 1 | Q3 | Capability scorecard on open models | Mac | – |
| E13 | 1 | Q1 | Code and STEM share | Kaggle | 10 |
| E14 | 1 | Q1 | Always-on Indic channel | Kaggle | 8 |
| E15 | 1 | Q2 | Two-stage classifier, router, System-1 comparison | Mac | – |
| E16 | 1 | Q2 | Extraction and text hygiene | Mac, Kaggle | 4 |
| E17 | 1 (+2) | Q1 | Repetition and supply ledger | Kaggle | 8 (+4) |
| E18 | 1 | Q1 | Anneal reserve | Kaggle | 1.8 |
| E19 | 1 | Q1, Q3 | Post-training/RL data and verifier audit | Mac | – |
| E20 | 1 | Q2, Q4 | Code-mixed and romanized Indic | Mac | – |
| E21 | 1 | method | Proxy validity across scales | Kaggle | 21 |
| E10 | 2 (+3) | Q1 | Curriculum and mixture schedule | Kaggle | 4 (+4) |
| E22 | 2 | Q1 | Seed-mining loop for one Indic domain | Mac, Kaggle | 2 |
| E23 | 3 | Q1 | Golden-proxy selector bias | Mac, Kaggle | 2 |
| E24 | 3 | Q1 | OCR probe on Indian book pages | Mac | – |
| R | – | all | The 40B recipe | – | – |

RE = one 100M-token proxy run (see "Run budget"). B0 (3 RE) is shared and counted once.

**Noise band δ**, used by every proxy decision rule: δ = max(0.005 bits per byte, 2 × the seed-to-seed SD of B0), fixed after B0's three seeds and before any arm is read. "Better" means the paired-bootstrap 95% CI of the difference excludes zero **and** the mean difference exceeds δ.

### Tier 1

#### E0 — Calibration
- **Course:** T15–21 (money sets the data amount).
- **Method:** MPS proxy bench at 64K and 131K (done [M]); a real-step run at 64K with the shard loader; Kaggle T4 10-minute probe (fp16, both GPUs); `llama-bench` for every local generator and judge; a 1-hour Modal vLLM probe for Gemma 4 E4B (≈ $3 of January credit, after Sourav's approval); a short vLLM probe of 4-bit Gemma 4 12B and a Qwen3.x thinking model on a Kaggle T4.
- **Rule:** if T4 < 15k tok/s, apply the cut order in "Run budget" before any study starts.
- **Output:** `experiments/E0/calibration.json`; fixes every run length and the budget table's hours.

#### E1 — Source atlas and supply counts
- **Question:** Q1, Q2. **Course:** L168–172, L186, FC3, FC6, W14 (provenance); T340, T443 (locked data); W17, W22 (garbage rate); T508 (Vedas size); T458 (claimed licences).
- **Method:** a registry entry and audit card for **every** source named in the course or added (≈ 40): licence **claimed vs checked**, provenance, gating, access; clear-licence sources get a sample (≤ 200M tokens) and the measurements below. New in v2: unique tokens and words (supply ledger), source concentration (W11), a Sanskrit/epics token count (tests T508), **locked institutional data** rows ("needs policy"), and an EU AI Act training-content summary generated from the registry (W13–14).
- **Rule:** a source whose 13-gram hits touch > 5% of its documents after dedup is dropped, not just decontaminated (course precedent: B2 cut at 18.7% leakage, W16).
- **Output:** `atlas/sources.yaml`, `atlas/cards/*.md`, source-quality figure, supply columns for E17.

**E1 measurements per sampled source:** LID and script purity; duplicate rate; KenLM-style perplexity; translationese (LaBSE near-duplicates, type-token ratio, entropy); PII (Aadhaar with Verhoeff, PAN, phone); 13-gram and sampled embedding near-match overlap with every E8/E12 eval set (L228); garbage-token, entropy and repetition rates (T403–404, W17, W22); human-origin share.

#### E2 — Fertility today
- **Question:** Q4. **Course:** T619–627 (FLORES as the shared yardstick), T469–474, W18; T732–734; T472, T481 (V4 tokenizer).
- **Method:** FLORES-200 dev+devtest fertility for 12 Indic languages + English on 8 published tokenizers (Gemma 4, Sarvam-30B, Qwen3.x, Llama 4, DeepSeek-V4, o200k, BrahmicTokenizer-131K, Krutrim-2) plus ours, as implemented in `experiments/E2/`. **Fertility = tokens per whitespace word; lower is better.** The instructor's "higher fertility" (T732–734) means closer to 1; the report defines the direction once.
- **Rule:** must reproduce the lab's COMPARE.md rows to 4 decimals before any new number is trusted.
- **Output:** fertility table and parity figure; a words-per-4,096-token-context figure (T751–757).

#### E3 — Fertility beyond languages
- **Question:** Q4. **Course:** T480 ("how can I even talk about fertility" for code/agentic); T536–546 (JSON); T562–567 (LaTeX).
- **Method:** unit definitions below; also tokens/char. New in v2: each domain gets a **target**, not only a measurement (the target is the best open tokenizer's value or 10% better, whichever E4 can reach without breaking Indic parity).
- **Output:** domain-fertility table with targets.

**E3 unit definitions:** language: tokens per whitespace word on FLORES plus the faithful-unit variant from the S2 reference; code: tokens per pygments lexical token across 8 languages; math: tokens per LaTeX lexeme on FineMath; science: tokens per word on peS2o and Shiksha/NPTEL; agentic: tokens per JSON structural unit on tool-call traces (xLAM, τ-bench-style, SWE trajectories).

#### E4 — Vocabulary size
- **Question:** Q4. **Course:** T46, T480–481 (speed vs size); T96–105 (embedding cost, tying, factorised embeddings); T410–413, L240 (tokenizer data must match the corpus).
- **Method:** our BPE with per-script merge budgets; sweep 64K–320K from one training cut at N merges (checked once against a direct 32K training). **The tokenizer training mix is stated** (Indic, English, code, LaTeX, JSON shares) and includes romanized and code-mixed text if E20 says so. A zero-occurrence-token report (W10). Embedding share for a 40B at d≈6144, with a note on factorised embeddings.
- **Rule:** smallest vocab where **every** language is ≤ 1.25× English tokens for the same content **and** every token is seen ≥ N times in the chosen 40B budget.
- **Output:** fertility-vs-vocab curves; **vocab decision**; the 64K cut used by all proxies.

#### E5 — Does English-tuned cleaning erase India?
- **Question:** Q2. **Course:** L158–162, W15 (filters delete Indic); T453 (Indian English is legitimate); T455 (script-aware fix).
- **Method:** FineWeb-Edu classifier and Gopher/C4 heuristics on Indic, Indian-English and global English samples; retention by language. Then the script-aware fix (IndicLID, per-script thresholds) and E15's classifier, measured again. Real numbers replace widget 15's illustrative curve.
- **Rule:** a filter is acceptable for the recipe only if Indic and Indian-English retention are within 5 points of global English at matched quality.
- **Output:** filter-bias figure.

#### E6 — Which sources earn their place?
- **Question:** Q1. **Course:** L206–216, T463–465, W19 (cheap proxy before scale); FC2 (primary sources ground India facts); T239–240 (keep breadth); L95 (parallel Indic).
- **Method:** B0 vs B0 with 10% of the token budget swapped to one source; 16 arms (list in "Proxy design"). PMIndia is fed as aligned pairs, so it doubles as the parallel-text arm. Per-slice validation curves are logged, not only end points (T86–89).
- **Rule:** a source earns a place if it beats B0 on its target slice and no other slice is worse by more than δ.
- **Output:** per-source value chart (bpb change per slice, CIs); words delivered per arm (disclosed, since arms swap **tokens**).

#### E7 — Which cleaning choices matter?
- **Question:** Q2. **Course:** L109–117, T430–432, W7 (quality beats quantity); T437–441, L134–138, W9 (per-snapshot dedup); T450 (translationese).
- **Method:** 6 arms vs B0's cleaned Indic: raw Indic at equal tokens; global instead of per-snapshot dedup; no translationese filter; English-filter pool; script-aware pool (E5); E15-classifier pool at per-language thresholds.
- **Rule:** δ rule. If per-snapshot vs global shows no difference, report what each removed instead of claiming a result (a 100M proxy may not resolve it).
- **Output:** cleaning-value chart.

#### E8 — India Perspective Index (IPI)
- **Question:** Q3. **Course:** T476–478 ("What benchmark can you use for Indian perspective?"); T451–452 (Western narrative; "we do not have our point of view data set"); T313–314, T319 (regional norms, political baiting); T465–469, W16 (canary, completion probes).
- **Method:** ≈ 400 likelihood-scored minimal pairs (same prompt; India-default vs Western-default continuation) over units, dates, civic defaults, everyday register ("do the needful", "prepone"), balanced history framing, festivals, cricket, food, family norms; **new:** geopolitics and colonial history, even-handedness on parties, regional norms. Plus an eval-only India red-team set (≈ 100; no safety training data). Runs on proxies and on Gemma 4 E4B/12B/31B Q4, Sarvam-30B and Qwen on the Mac, with INDICA and the GlobalOpinionQA India−US differential. 30% private (hash published, canary GUID).
- **Rule:** an item is kept only if two reviewers agree on the India-default side; IPI is reported only if split-half reliability ≥ 0.7.
- **Output:** IPI leaderboard; IPI-vs-data-mix chart.

#### E9 — Preference sources and the "DNA" test
- **Question:** Q1 (alignment). **Course:** T478 ("Where is your alignment going to come from? Where is your preference going to come from?"); T313–316, T361–368 (a human must judge); **T674–679 (later stages cannot fix the pretraining "DNA")**; T344–345 (Indic in SFT too); T312–313, T397 (distillation and terms).
- **Method:** (1) score the teacher (Gemma 4 31B Q4) on IPI **before** using it (audit contradiction 3). (2) ≈ 500 pairs from three sources: teacher-generated; **human-written by Sourav** (≈ 60–100, bn/hi/en); primary-source-grounded (chosen answer grounded in Sansad, judgments or PIB; rejected = the teacher's ungrounded answer). (3) LoRA SFT/DPO on Gemma 4 E4B (mlx-lm), per source and combined, fixed Indic share. (4) IPI shift on **trained vs held-out IPI domains**, plus MILU and IndicIFEval drift. (5) Compare with the IPI shift the pretraining mix gives on proxies (E6 primary-source arms vs B0). Also audit Aya, IndicAlign, Samvaad and indic-instruct for translationese, coverage and contamination.
- **Rule (DNA claim):** "supported" if LoRA's held-out-domain gain is less than half its trained-domain gain while the pretraining-mix shift appears on both. R does not present post-training as the source of India-first behaviour unless this test says so.
- **Output:** alignment-shift chart; preference-set card.

#### E11 — Synthetic data (core)
Full design in "E11 synthetic-data study" below. Tier 1 = arms A0a, A0b, A1, A1b, A2, A3 and the A7 share sweep, plus one anneal-vs-full check.

#### E12 — Capability scorecard on open models
- **Question:** Q3. **Course:** T426–427 (pick ~10 benchmarks); T340–343, T475–476 ("I need to be better than" Gemma); T388–392, T555–561 (agentic tasks); T695–711 (eval scales with size; subsets ≥ 5%); T735–743 (generation settings).
- **Method:** fixed, seeded subsets (≥ 5% or ≥ 500 items) of MMLU-Pro, GPQA Diamond, AIME 2026 (post-cutoff), LiveCodeBench v6 post-cutoff, HumanEval+, BFCL v4, τ²-bench (only if a local user simulator works), MILU-1.5, IndicIFEval, IN22-Gen (gated), plus IPI. Models: Gemma 4 E4B and 12B on the Mac, 31B Q4 overnight, Sarvam-30B if llama.cpp runs its MoE. Thinking mode and temperature fixed and reported; answer-completion probes for contamination (W16). Container-heavy agentic benchmarks (SWE-bench Pro, Terminal-Bench) are cited [P], not run. Tier 2 add-on: a 30-task India agent mini-set (tool calls on PIN, GSTIN, UPI IDs, IRCTC-style schemas).
- **Rule:** the harness must reproduce one published Gemma 4 number (E4B MMLU-Pro 69.4 [P]) within its subset's 95% CI before other local numbers are trusted.
- **Output:** scorecard table and figure; the capability-to-source table in R links each benchmark to the proxy slice (code, math, agentic/JSON, Indic) that stands in for it.

#### E13 — Code and STEM share
- **Question:** Q1. **Course:** T427–428, L101, W20 (code lifts non-code skills; too much hurts); T68, L95, FC4 (permissive code with tests and docs); T605–607 (≈ 20% cross-source code overlap); T290, T644–649 (STEM everywhere).
- **Method:** 5 arms vs B0 (code 15%): code 0 / 35 / 60%; code-with-tests-and-docs instead of plain code at 15%; STEM English (peS2o + FineMath) raised to 35%. Slices: code, math, agentic/JSON, general English, Indic, India-knowledge. Also measure cross-source code overlap on the two atlas code samples (no training).
- **Rule:** recipe code share = the share that improves the mean of math, English and Indic slices by more than δ with no slice worse than δ; report whether the course's "code lifts non-code" claim holds at proxy scale.
- **Output:** code-share curve; overlap number.

#### E14 — Always-on Indic channel
- **Question:** Q1. **Course:** T62–64, T251–252, L164 (always-on Indic, "like speaking the home language abroad"); **T73–83 (8% is an untested hunch: no paper, no ablation)**; W22 (8% = 4% bench-train + 4% Indic).
- **Method:** fixed Indic share of every batch at 0 / 4 / 8 / 30% vs B0's 15%. The "selector-controlled" variant needs a selector and is dropped (see E23). Scored on all Indic, English, code and IPI slices.
- **Rule:** recipe share = the smallest share whose Indic bpb is within δ of the 30% arm while English and code are not worse than the 0% arm by more than δ.
- **Output:** the first measured always-on curve (an original result the instructor asked for).

#### E15 — Two-stage classifier, router and System-1 comparison
- **Question:** Q2. **Course:** L119–126, T433–434, W8 (LLM labels → cheap classifier; topic router: "is it science, math, Hindi?"); T483–489 (labels start with humans); T691–693 (which classifier is open research); T435–436 (threshold is a sourcing decision); L128 (test coverage and failures); T547–548 (general vs domain filters); T659 (specialised small models).
- **Method:** (1) Gemma 4 12B labels ≈ 10K docs (Indic, Indian-English, English) 0–5 with an additive FineWeb-Edu-style prompt, plus a topic label; a Qwen3.x labeller re-labels 2K for agreement. (2) Sourav hand-labels ≈ 300 held-out docs. (3) Train fastText and an MLP on a frozen multilingual embedder (JQL recipe), each with quality and topic heads. (4) Compare **System-1 decision models**: Laya (322M, Apache-2.0; hi, bn, ta, te, kn, ml, ur; no mr/gu/pa/or seen), zero-shot and with a fitted head; CLM-v0.1-8B on the English and Indian-English slices only (English-only model). Jev excluded (hosted, paid). (5) Per-language threshold sweeps and error analysis with a fixture per junk type (category pages, keyword stuffing, boilerplate).
- **Rule:** a head is accepted if Spearman with LLM labels ≥ 0.7 and Cohen's κ with hand labels ≥ 0.6 in each main language. The **router** is the cheapest model within 0.05 κ of the best for each language; languages a model does not cover fall back to the trained head.
- **Output:** classifier card (what was compared and why, T691–693); per-language thresholds used by E7 and E11.

#### E16 — Extraction and text hygiene
- **Question:** Q2. **Course:** L188–196, T458–459, W17 (naive strip vs good extraction; ghost chat tags); W17, W22 (garbage-token rate); W11, W15 (detached-virama bug).
- **Method:** ≈ 2K raw Indian pages from Common Crawl WARCs: naive tag strip vs trafilatura vs headless-browser render. Report garbage-token rate, ghost tags (`[USER]`, `<|endoftext|>`), mojibake, detached viramas, and **ZWJ/ZWNJ handling** (widget 17's cleaner strips U+200B–200D, which includes the joiners some Indic conjuncts need; audit contradiction 5). Then two proxy arms: naive vs best extractor on the same pages (10% of tokens).
- **Rule:** the extractor with the lowest garbage rate that keeps ≥ 95% of the browser-render text is adopted; the proxy pair confirms by the δ rule.
- **Output:** hygiene table; a test fixture per failure type.

#### E17 — Repetition and supply ledger
- **Question:** Q1 (token budget). **Course:** T336–337, L73–77, W3 (≈ 4 epochs nearly free, 16 wasted; instructor: 2–3 is the safe maximum); T72, T370–375, W22 (unique vs trained vs effective tokens); T217–219 (no sample repeated across stages).
- **Method:** fixed 100M tokens, unique data shrunk to give 2 / 4 / 8 / 16 epochs (B0 = 1). Tier 2 add-on: Indic-only repetition (Indic slice repeated 4× and 16× while the rest stays fresh), because Indic supply is the binding constraint.
- **Rule:** "safe epochs" = the largest epoch count whose overall bpb is within δ of 1 epoch. Feeds the ledger in "Token budget".
- **Output:** measured version of widget 3's curve; the supply ledger.

#### E18 — Anneal reserve
- **Question:** Q1 (stages). **Course:** L198–204, T460–463, T655–657, W12 (reserve planned at collection, ≈ 15–25% of the run; math/code/web 45/20/35; OLMo 2 GSM8K 24 → 67 [P]); T307–311 (mid-training quality bar).
- **Method:** branch each B0 seed at 85M tokens (end of the WSD stable phase) and change only the last 15M: (a) continue B0; (b) math/code/web 45/20/35; (c) the same with 15% high-quality Indic (a defined "news-anchor/documentary" quality bar for Indic, from E15's top bucket); (d) (c) plus E11's best synthetic pool.
- **Rule:** an anneal mix is adopted if it beats (a) on math and code by more than δ with Indic and English not worse than δ.
- **Output:** anneal chart; the reserve size and mix for R.

#### E19 — Post-training and RL data, with a verifier audit
- **Question:** Q1, Q3. **Course:** T316–321, T393–401, W1 (RL: 10–100K prompts, long rollouts, end reward); L53, T688–689 (a faulty verifier teaches wrong behaviour); T716–723, L140 (reasoning from SFT on); W4 (reasoning and long-context stages); T319 (record our own chats); T344–345 (Indic share in SFT).
- **Method:** a sourced table for SFT, preference, reasoning, long-context, tool-trace, SWE-trajectory and RLVR data (size, licence, origin and distillation terms, Indic coverage); each available grader or unit-test harness run on ≈ 300 hand-checked items; E1 contamination checks. Sources not openly obtainable are marked so, with the reason (T397–401).
- **Rule:** a verifier is usable if its false-pass rate ≤ 5% on hand-checked items.
- **Output:** post-training data table; verifier false-pass table.

#### E20 — Code-mixed and romanized Indic
- **Question:** Q2, Q4. **Course:** L158, W8 (filters penalise code-mixed text); W11 (IndicXlit transliteration ≈ 72B tokens in Sangraha).
- **Method:** Hinglish, Tanglish and Banglish (native and romanized) in fertility (E2), filter retention (E5) and the atlas. No training.
- **Rule:** if romanized fertility > 2× native for any language, romanized text enters the tokenizer training mix (E4).
- **Output:** code-mixed rows in the E2 and E5 figures.

#### E21 — Proxy validity across scales
- **Question:** method (does a proxy rank predict a larger run?). **Course:** L206–216, W19, T463–465; T220–224 (only the model itself can judge learnability).
- **Method:** B0 + 5 E6 arms spanning the value range, at 25M tokens (2 seeds), 100M (from E6) and 300M (1 seed), all on Kaggle T4.
- **Rule:** the proxy is accepted as a ranking tool if Spearman ρ(100M, 300M) ≥ 0.8 (n = 6). If not, every recipe line that rests on a close rank is tagged "low confidence".
- **Output:** rank-correlation scatter.

### Tier 2

- **E11 extended:** A4 (format transfer), A5 (generator size), A6 (transliteration), A8 (verifiable math/code with a reasoning generator). See the E11 section.
- **E11-D:** dialect and tribal-language back-generation. See the E11 section.
- **E10 — Curriculum and mixture schedule.** **Course:** T192–194 (curriculum by what the model has seen); T48–51, T171–178, W22 (web 42 → 6%, code 13 → 35%, STEM 7 → 39% across growth stages). **Method:** (a) random order vs shards ordered by "new-token rate" (share of tokens rarely seen so far, by the run's own counts); (b) a web-heavy → code/STEM-heavy schedule vs the constant B0 mix at equal totals (SmolLM3's stage table [P] as the template). 2 arms × 2 seeds. **Rule:** δ rule on the final checkpoint. **Output:** curriculum note.
- **E17b:** Indic-only repetition (above).
- **E22 — Seed-mining loop for one Indic domain.** **Course:** T429, L105–107, W20 (DeepSeekMath: seed → classifier → mine → repeat, 120B tokens, MATH 51.7% [P]; "also works for a language"); T429–430 (repair a weak domain). **Method:** Bengali STEM pages: seed set → fastText → mine FineWeb-2 bn samples, 3 iterations; Sourav checks 200 pages per iteration; then one proxy arm with the mined pool. CPU on the Mac, the arm on Kaggle. **Rule:** iterate while precision ≥ 80% and yield grows ≥ 10% per round. **Output:** yield/precision/drift table.
- **E12 add-on:** the India agent mini-set.

### Tier 3

- **E23 — Golden-proxy selector bias.** **Course:** T68–72, T195–206 (OPUS keeps ≈ 40%); T282–284, L37 (golden proxy steers, never trains); W15, W22 (cosine 0.876; English-heavy proxy undervalues Indic). **Method:** on an E6 checkpoint, gradient cosine between an English-heavy and an Indic-inclusive proxy and batches from each source (Mac, hours); optional arm selecting 40% by that score (Kaggle, 2 RE). **Output:** selector-bias figure.
- **E10c/d:** difficulty-ordered (school-like, T44, T184–192) arm; random vs source-grouped batches (T36–37, T231–234).
- **E11 A9:** variants per seed (1/4/16).
- **E24 — OCR probe.** **Course:** T443–445, T508–509, T687 (Indian books "not scannable"); T22–27 (specific books build specific skills). **Method:** character error rate on ≈ 100 public-domain Indian book pages with two open OCR engines. No training. **Output:** one table; tests the instructor's claim.

## Proxy design (E6, E7, E10, E11, E13, E14, E16–E18, E21–E23)

- **Model:** Sourav's D6 dense model (d512, L8): 92.0M parameters at 131K vocab, **58.5M at the 64K cut of our E4 tokenizer** used for all ablations [M, E0]. The metric is bits per byte, so the tokenizer does not bias comparisons. Token ids fit in uint16 at 64K, so 100M tokens is 200 MB of shards.
- **Schedule:** WSD. Stable LR to 85% of the run, decay over the last 15%. The 70M and 85M checkpoints are saved so E11 and E18 can branch.
- **Base mix B0:** English web (FineWeb-Edu) 55%, code 15%, math/STEM (FineMath, peS2o) 15%, FineWeb-2 Indic 15%. Fixed in the E6 issue before any run.
- **E6 arms (16):**
  - Indic web: Sangraha-verified, Sangraha-synthetic, IndicCorp v2, MADLAD-clean, HPLT 3.0, Nemotron-Indic-Specialized, Wikipedia-Indic.
  - Primary Indian sources: Sansad debates, Lok Sabha Q&A, Supreme Court judgments, Pralekha (PIB-like), PMIndia (as aligned pairs).
  - Heritage: Wikisource-Indic; Project Madurai only if its terms allow processing on a cloud notebook (decided in E1), otherwise dropped.
  - Register and STEM: a measured Indian-English `.in` slice; Shiksha/NPTEL STEM.
- **Runs:** 100M tokens each. Seeds 1234/1235 for every arm; seed 1236 for B0 and the top 5.
- **Statistics:** paired bootstrap over documents, as in `analyze.py`; the δ rule.
- **Evaluation slices (held-out documents):** 12 languages, Indian-English, global English, India-knowledge, code, math, agentic/JSON, IPI; plus Sylheti, Noakhali and Khas Bangla (E11-D). Kokborok is evaluated only on the Mac on downloaded checkpoints; its text never leaves the Mac.
- **One platform:** every proxy study, E11 included, runs on Kaggle T4 (fp16). Modal is used only for E11 generation, never for proxy training. Never mix platforms or precisions inside a study.

## E11 synthetic-data study

**Course:** T425, L140 ("synthetic data must be explored properly"); T442–446, L144, W10 (rephrase; Q&A/textbook/exercise styles; real/synthetic curve, ≈ 30–50%); L146 (teacher, prompt, verification, diversity, seed quality); T382–383 (translation for Indic, **deferred in class**, now tested by A1); W11 (IndicTrans2 MT and IndicXlit in Sangraha); L144, W10 (model collapse, seed amplification); T312–313, T397 (distillation and terms); T735–743 (generation settings).

### Pipeline: System 1 decides, a generator writes

"System 1" decision models return a label or score and write no text. They route, filter and judge. The writing is done by a generative LLM. That generator does **not** need to be a reasoning ("System 2") model: published rephrase, QA and translation pipelines all ran non-reasoning instruct models [P]. Thinking is switched on only where the output is checkable.

```mermaid
flowchart LR
  S[Seed intake: LID + script, dedup, decontam] --> R{Router, System 1: E15 head or Laya}
  R -->|low quality| G1[Rephrase, thinking off]
  R -->|high quality| G2[Diverse QA / formats, thinking off]
  R -->|English seed| G3[Translate: IndicTrans2 / Gemma, thinking off]
  R -->|math or code seed| G4[Reasoning generator, thinking on]
  G1 & G2 & G3 --> F[Filters: LID + script leakage, translationese, quality head, diversity, numbers kept, decontam, IPI items]
  G4 --> V[Verifier: execution or numeric check]
  V --> F
  F --> J[Judge, never the generator: other-family LLM sample + human spot check]
  J --> M[Accumulate with natural data at a fixed share]
```

**Rules.**
- Synthetic is always **added to** natural data; synthetic-only runs are diagnostics only.
- **Judge ≠ generator** (Nemotron Indic's 26.9% false accepts came from one model doing both [P]): Gemma pools are judged by a Qwen3.x model on a sample, verifiable pools by execution.
- Seeds are decontaminated **before** generation (English seeds before translation) and outputs after (10–13-gram, char n-gram, sampled embedding near-match).
- Each pool's manifest records generator, revision, prompt hash, temperature, top-p, max tokens, discard rate, judge pass rate, false-accept rate, cost per 1M kept tokens.
- Languages: Hindi, Bengali (Sourav checks both) and Tamil (judge and metrics only, disclosed).

**Generators (licence-checked).** Gemma 4 E4B, 12B, 31B (Apache-2.0); IndicTrans2 200M (MIT, auto-gated); a Qwen3.x thinking model (Apache-2.0) for A8 only. **Excluded:** Gemma 3 (outputs used to train a similar model count as derivatives), Llama 3.x (naming clause), Sarvam-Translate (GPL-3.0), closed APIs (terms, and $0), Jev (hosted, paid), diffusion and concept models (no published use for synthetic pretraining text found).

**Protocol.** On Kaggle T4: each arm branches from B0's 70M-token WSD checkpoints (seeds 1234 and 1235) and runs a 30M-token decay phase of 70% B0 mix + 30% candidate (the anneal test used by the Smol playbook and Nemotron-CC [P]). **Where pools are generated:** A1 and A6 on the Mac; A2, A3 and A4 (Gemma 4 E4B) on Modal; A5, A8 and A9 on Kaggle T4s (4-bit models). The best arm is also run as a full 100M pretraining arm (2 seeds) to check that anneal ranks match full-run ranks. Scored only on held-out **natural** text.

| Arm | Tier | Seed | Transformation | Generator | Question |
|---|---|---|---|---|---|
| A0a | 1 | Fresh natural Indic | none | – | Control: more real data |
| A0b | 1 | A3's high-quality seeds, repeated | none | – | Separates "synthetic helps" from "repetition hurts" |
| A1 | 1 | English high-quality (FineWeb-Edu) | sentence-wise translation | IndicTrans2 200M (Mac) | Translation for Indic (T382); native vs translated on India slices (T272–281, T450) |
| A1b | 1 | – | existing Nemotron-Indic-Specialized pool | none (zero generation cost) | Same question, published pipeline |
| A2 | 1 | Low-quality native docs (E15 bottom bucket) | Wikipedia-style rephrase, 512-token chunks | Gemma 4 E4B, thinking off | Nemotron-CC low-quality route in Indic |
| A3 | 1 | High-quality native docs (top bucket) | diverse QA in the target language | Gemma 4 E4B, thinking off | Nano 2 / Nemotron-CC high-quality route |
| A7 | 1 | Best of A1–A3 | share 10 / 50% (30% is the main arm) | – | Where natural-text bpb starts to worsen (W10's 30–50% claim) |
| A4 | 2 | A3 seeds | FinePhrase table + FAQ + tutorial formats | Gemma 4 E4B | Does the English format win transfer? |
| A5 | 2 | A3 seeds | same prompt, at a 10% share (3M kept tokens) | Gemma 4 12B and 31B, 4-bit on Kaggle T4s, vs E4B at the same share | Is a small generator enough for Indic? (FinePhrase's claim was English-only) |
| A6 | 2 | A1 output | deterministic transliteration to Latin | none | Romanized eval (E20) |
| A8 | 2 | Indic math word problems, small code tasks | solved with checkable answers | Qwen3.x, **thinking on**; kept only if execution/numeric check passes | Verifiable synthetic (L140, T425) |
| A9 | 3 | Fixed small seed set | 1 / 4 / 16 variants per seed | Gemma 4 E4B | Seed amplification limit (L144) |

- **Rule:** a synthetic arm "helps" if it beats **both** A0a and A0b on held-out natural Indic bpb by more than δ. The share knee = the largest share whose natural-text bpb is not worse than the 10% arm by more than δ. Generator size matters if 12B or 31B beats E4B by more than δ.
- **Hand checks:** Sourav reads 50 kept samples per arm in Bengali and Hindi; the false-accept rate is reported per arm.

### E11-D — Dialect and tribal-language back-generation (Tier 2)

**Question:** can back-generated dialect text teach a model a dialect it has little genuine text for, without hurting standard Bengali?

- **Seeds (CC BY 4.0 only):** Vashantor dialect↔standard Bengali (32.5k pairs, incl. Noakhali and Sylheti); Kothon Sylheti (9.3k); the merged 4-dialect set (15.4k). Saptak/Dwadash is NC-SA → **excluded**. The three sets are deduplicated against each other first, since the merged set may contain Vashantor pairs.
- **Held-out first:** a document-level held-out split of genuine dialect text is cut and hashed **before** any converter training; it is never used for prompts, LoRA or filters.
- **Converter:** baseline = few-shot Gemma 4 E4B, thinking off. Main = LoRA on Gemma 4 E2B or E4B (mlx-lm on the Mac), one model with direction tags for standard→dialect and dialect→standard.
- **Bulk:** convert human-written standard Bengali from the atlas (e.g. Sangraha-verified bn), ≈ 3M tokens per dialect, on the Mac.
- **Filters:** dialect-ID classifier (fastText on the seed pairs), round-trip chrF (dialect→standard vs the original), dedup, and a native-speaker spot check of 100 samples per dialect.
- **Khas Bangla (seed-limited variety).** The Bengali spoken in Agartala, Tripura. No parallel set exists, so the seed is **Vaani** (ARTPARK-IISc/Vaani, CC BY 4.0, gated; access confirmed). West Tripura district: 92.4 h of Bengali audio, **10.8 h transcribed** [P, Vaani README]; comparison districts Unakoti (1.9 h transcribed Bengali), South Tripura (0.6 h) and Dhalai (0.4 h) [P].
  - **Text only:** only transcript fields or files are fetched; audio is never downloaded.
  - **Gate:** Sourav reviews a 50-row transcript preview and decides whether the transcripts keep the dialect or were standardised. If standardised, Khas Bangla falls back to a small native-written seed (300–500 pairs) or is reported as out of reach.
  - **If the gate passes:** a speaker-level held-out split of West Tripura transcripts is cut and hashed first. The rest is back-translated to standard Bengali (few-shot Gemma 4 E4B), which gives pairs whose dialect side is genuine. The standard→Khas converter is trained on those pairs. The comparison districts are extra held-out sets: does a West Tripura gain carry to other Tripura districts?
  - **Extra Vaani seeds:** the Sylheti folder adds to the Sylheti seeds. Kokborok transcripts (West Tripura 2.7 h + Dhalai 1.0 h [P]) follow the Kokborok project's rules, like the arm below.
- **Proxy arms (Kaggle anneal protocol, 2 seeds each):** D0 standard Bengali at equal tokens (control); D1 converted Sylheti and Noakhali; D1-K converted Khas Bangla (only if the gate passes); D2 genuine dialect seed text, repeated to equal tokens.
- **Rule:** the converter is LoRA if its chrF++ on the held-out pairs beats few-shot by ≥ 5 and dialect-ID accuracy ≥ 90%. Back-generation "works" if D1 beats D0 on held-out genuine dialect bpb by more than δ and standard Bengali bpb is not worse than δ.
- **Kokborok arm:** Kokborok↔Bengali SMOL (2,274 pairs). **The Kokborok arm follows the Kokborok project's data rules; its data is not published from this repo.** Here it runs on the Mac only and reports metrics only (converter chrF, round-trip, held-out bpb). Whether model-written Kokborok rows may ever become training rows is decided in the Kokborok project.

## Run budget

**Speed anchors.**

| Platform | Throughput | One RE (100M tokens) | Tag |
|---|---|---|---|
| Mac MPS, 64K, bench | 8,841 tok/s | 3.1 h | [M] bench-only upper bound |
| Mac MPS, 131K, bench | 6,145 tok/s | 4.5 h | [M] bench-only upper bound |
| Mac MPS, 131K, full step (lab) | 4,244 tok/s | 6.5 h | [P] PR #1046 |
| Mac MPS, 64K, full step | ≈ 6.1k tok/s | ≈ 4.6 h | [E] bench × 0.69 (the 131K ratio) |
| Modal H100 | 146k tok/s | ≈ 11 min, ≈ $1 | [M] at 131K; reference only, no proxy runs on Modal |
| Kaggle T4, each of 2 | 15–30k tok/s | 0.9–1.9 h + ≈ 0.1 h eval | [E] unmeasured; E0 probe |

**Proxy runs** (runs × seeds × tokens).

| Study | Tier | Arms × seeds × tokens | RE | Platform |
|---|---|---|---|---|
| B0 (shared; checkpoints at 70M, 85M) | 1 | 1 × 3 × 100M | 3 | Kaggle |
| E6 sources | 1 | 16 × 2 × 100M + 5 third seeds | 37 | Kaggle |
| E7 cleaning | 1 | 6 × 2 × 100M | 12 | Kaggle |
| E13 code/STEM | 1 | 5 × 2 × 100M | 10 | Kaggle |
| E14 always-on | 1 | 4 × 2 × 100M | 8 | Kaggle |
| E16 extraction | 1 | 2 × 2 × 100M | 4 | Kaggle |
| E17 repetition | 1 | 4 × 2 × 100M | 8 | Kaggle |
| E18 anneal | 1 | 4 × 3 × 15M (branches) | 1.8 | Kaggle |
| E21 validity | 1 | 6 × 2 × 25M + 6 × 1 × 300M | 21 | Kaggle |
| E11 core arms A0a–A3, A7 (8), branched from B0 | 1 | 8 × 2 × 30M | 4.8 | Kaggle |
| E11 anneal-vs-full check (best arm, full run) | 1 | 1 × 2 × 100M | 2 | Kaggle |
| **Kaggle Tier 1** | | | **111.6** | |
| E10 (a, b) | 2 | 2 × 2 × 100M | 4 | Kaggle |
| E17b Indic repetition | 2 | 2 × 2 × 100M | 4 | Kaggle |
| E22 mined arm | 2 | 1 × 2 × 100M | 2 | Kaggle |
| E11 A4, A5 (×2), A6, A8 | 2 | 5 × 2 × 30M | 3 | Kaggle |
| E11-D D0, D1, D1-K, D2 | 2 | 4 × 2 × 30M | 2.4 | Kaggle |
| E10c/d | 3 | 2 × 2 × 100M | 4 | Kaggle |
| E23 selector arm | 3 | 1 × 2 × 100M | 2 | Kaggle |
| E11 A9 | 3 | 2 × 2 × 30M | 1.2 | Kaggle |
| **Kaggle all tiers (111.6 + 15.4 + 7.2), + 10% reruns** | | 134.2 × 1.1 | **≈ 148** | |

**Totals by platform.**

| Platform | Work | Hours [E] | Real $ |
|---|---|---|---|
| Kaggle T4×2 (free) | ≈ 148 RE, two runs per session; generation of A5 (12B, 31B), A8 and A9 pools with 4-bit models | proxies 148 × 1.0–2.0 GPU-h ÷ 2 GPUs = 74–148 h; generation 10–23 h; **84–171 session-hours** of the 180 h in Kaggle weeks 2–7 | $0 |
| Modal (one account, January's $30 free credit) | Generation only: E0 probe ≈ $3; A2 + A3 pools (≈ 35M generated tokens, Gemma 4 E4B on one L40S) $7–13; A4 pool (≈ 13M) $3–5; +15% overhead | – | **≈ $15–24 of $30**; $0 real |
| Mac (free) | E0–E5, E8, E9, E12, E15, E16 audit, E19, E20, E22 mining, E24; A1 translation, converter LoRA and bulk conversion, Vaani transcript prep, judges, pilots | ≈ 330 h over 7 weeks (≈ 47 h/week, mostly overnight) | $0 |
| **Total real money** | | | **$0** |

- **It fits, with little slack.** Kaggle needs 84–171 of 180 session-hours; Modal ≈ $15–24 of $30, leaving ≥ $6. February's Modal credit is not planned; any use of it needs Sourav's approval like every other cloud job. Tier 3 is kept but cut first.
- **Cut order** if E0 shows T4 < 20k tok/s (the pessimistic end leaves only ≈ 9 h of Kaggle slack), a quota is smaller, or Modal spend reaches $25: (1) all Tier 3; (2) A5's 31B leg; (3) E21's 300M scale → 200M; (4) E6 third seeds; (5) E10 and E17b. At $25 of Modal spend, any remaining generation moves to Kaggle T4s.
- **Approval rule:** no cloud job (Kaggle or Modal) starts without Sourav's approval. Each weekly batch is posted as a list of runs with estimated session-hours or credit, and launched only after his yes.
- `modal billing` is checked before every approved batch; Kaggle hours are logged weekly in `experiments/BUDGET.md`.

**Calendar (wall clock; GPU-free work runs in parallel).**

| Week | Mac | Kaggle (RE; approved batches) | Modal (approved batches) |
|---|---|---|---|
| Wk 1 (23–29 Dec) | M0; E0; E1 registry and first cards; E2, E3 finish; E4 sweep; E20 fertility; E15 labelling starts overnight | T4 probe only | – |
| Wk 2 (30 Dec–5 Jan) | E4 vocab decision → 64K shards; E5; E16 audit; E15 heads and System-1 comparison; converter LoRA | B0 ×3, E14, E13 start (≈ 15) | 1 Jan: check credit; E0 vLLM probe; A2/A3 pilots |
| Wk 3 (6–12 Jan) | E8 IPI on open models; E12 scorecard (E4B, 12B); A1 translation; Vaani transcript preview (Khas Bangla gate); dialect bulk conversion | E13 end, E6 (≈ 28) | A2, A3, A4 pools |
| Wk 4 (13–19 Jan) | E9 preference set and LoRA; E19; E22 mining; native-speaker spot checks | E6 end, E7, E16, E11 core arms (≈ 28); A5 and A8 generation | – (reserve) |
| Wk 5 (20–26 Jan) | E9 DNA comparison; E12 31B overnight; E23 cosine | E11 Tier 2 and E11-D arms, E17, E18 (≈ 28) | – |
| Wk 6 (27 Jan–2 Feb) | R draft; figures | E21, E11 anneal-vs-full check, third seeds (≈ 28) | – |
| Wk 7 (3–9 Feb) | REPORT.md, README, Pages site, independent number check; v1.0 | Tier 2/3 remainder, buffer and reruns (≈ 21) | – |

v1 ended on 19 Jan. Keeping that date means Tier 1 only, with E21 at 25M/100M.

## Token budget for the 40B (filled after E1, E11 and E17)

| Option | Tokens/param | Tokens | Compute [E] | Basis |
|---|---|---|---|---|
| Chinchilla | 20 | 0.8T | ≈ 0.13M H100-hours | Training-loss optimum only (T321–330, W2) |
| **Instructor's target** | 100–150 | **4–6T** | ≈ 0.67–1.0M H100-hours | T332–334 |
| **Supply-limited overtrain** | 250–375 | **10–15T** | ≈ 1.7–2.5M H100-hours | Cheaper inference (L65, W2); cohort hunch 10–30T (T338) |

Compute = 6 × 40B × tokens ÷ (989 TFLOP/s bf16 dense × 40% MFU) [E, assumed MFU]. At $2–4 per H100-hour that is ≈ $1.3–2.7M for 4T and ≈ $5–10M for 15T [E].

**Supply ledger** (both words and tokens, since the budget is words, not tokens: T45–46):

| Pool | Unique tokens (E1) | Unique words (E1, E2) | Safe epochs (E17) | Accepted synthetic (E11) | Usable tokens | Planned share |
|---|---|---|---|---|---|---|
| English web, high quality | – | – | – | – | – | – |
| Code (permissive) | – | – | – | – | – | – |
| Math and STEM | – | – | – | – | – | – |
| Indic native, verified | – | – | – | – | – | – |
| Indic synthetic (translated, rephrased, QA) | – | – | – | – | – | – |
| Indian primary sources | – | – | – | – | – | – |
| Parallel and dialect | – | – | – | – | – | – |
| Anneal reserve (held back, E18) | – | – | – | – | – | – |

**Decision rule.** Choose the largest of {4T, 6T, 10T, 15T} for which every pool's planned epochs ≤ its measured safe epochs (with 2–3 as the instructor's ceiling, T336–337), synthetic share ≤ E11's knee, and the Indic channel (E14 share) is covered by unique Indic × safe epochs + accepted Indic synthetic. If 10T is not covered, the recipe uses the instructor's 4–6T and says so.

## R — the recipe

`report/REPORT.md`: short, figure-led, **≤ 8 pages** as the instructor asked (T474, T481–482); detail lives in the repo. Every recipe line is tagged **measured** (with the experiment) or **assumed** (L216).

- **Per-stage table** (unit, loss, format, volume, Indic share) for pretrain, anneal reserve, SFT (loss on the response only; reasoning tags from SFT on), preference, RLVR/agentic (W1, L45–53, T307–321).
- **Three-tier split** (W22): training pools; always-on channel at the E14 share, which may carry benchmark **train** splits but never test splits; golden proxy for steering only.
- **Stage schedule** from E10 (or the constant mix if E10 is null), anneal reserve from E18, code share from E13.
- **Tokenizer frozen before stage 1**; a new tokenizer means training from scratch (T90–95, T208–214). Seeded growth (1B → 3B → 8B, T9–10) is recorded as a decision, not tested. Packing: 4,096-token cuts need not end on a sentence (T39, T610–618).
- **Cleaning pipeline** from E5, E7, E15, E16; **eval firewall** from E1/E8/E12; **fertility targets and vocab** from E2–E4, E20.
- **Capability-to-source table** (W6): each benchmark in E12 → proxy slice → sources that moved it.
- **Token budget** from the section above.
- **Release and licence (new).** The instructor prefers an open model release (T457) and floated a data licence that asks users to share back (T27–28). Model weights: Apache-2.0, possible only because NC and unknown-rights sources are excluded. Data: manifests, scripts and counts always; text pools only from CC0, CC-BY and ODC-By sources; pools with share-alike text (Wikipedia, Wikisource) under CC BY-SA 4.0, a share-back licence by construction. Our own artefacts (IPI public split, preference set, classifier labels): **CC BY-SA 4.0** (confirmed 22 Dec); code Apache-2.0.
- **Legality stance (new).** The instructor calls the line on buying or scanning books "always gray" (T501–503, T458). We are stricter and exclude grey-zone sources (bought or scanned books, news scrapes, torrents, forum dumps), because the repo is public from day one so every sample is a release, one red source poisons a blend (FC6, W14), lesson §9 says to hold unclear rights, and we know of no Indian text-and-data-mining exception to rely on (our reading, not legal advice).
- **RL and agentic data honesty (new, T397–401).** R lists only what E19 found openly, with licence and verifier quality; trajectories and environments held only by labs or closed APIs are marked "not available openly", not estimated.
- **Specialised small models (T659).** One general 40B is the recipe (T639–652). FunctionGemma-style small specialists are noted as a deployment option for tool routing; E15's router is the same idea applied to data.
- **Data wall, escapes and locked data** (L83–89, W5; T340, T443, T493–499): one paragraph on synthetic, multilingual and licensed routes, and the policy ask for government release.
- **40B cost line** (T15–21): from the token budget table.

## Course coverage

- Every row of the 151-row audit matrix maps to an experiment above or to one of these **out-of-scope reasons**. After approval the matrix gets an "owner" column.
- **Out of scope, with reason:**
  - Full OPUS-style online selector (T68–72, T195–206): needs per-step model scoring at scale; only its bias is measured (E23).
  - Seeded growth across model sizes (T9–10, T64–65): needs several sizes trained in sequence; R records the decision.
  - Audio, ASR and oral tradition (T490–508): text-only project; R names the route (IndicVoices, gated).
  - Non-text synthetic reasoning data (T568–573): one line in R.
  - Collecting our own chat logs for SFT (T319): no users; R describes the consented-logs route.
  - Safety training data (T319–320): only an eval-only India red-team set (E8).
  - Rules for time- or topic-bound junk (T549–552): the instructor said there is no solution; listed as an open question.
  - Grey-zone books and scans (T501–503): excluded by the legality stance.
  - Container-heavy agentic benchmarks at scale (SWE-bench Pro, Terminal-Bench): published numbers cited (E12).
- **Audit top-15 gaps → experiments:** 1 → E12, E13; 2 → E11; 3 → E15; 4 → E14; 5 → E22; 6 → E16; 7 → E21; 8 → E17; 9 → E9; 10 → E23; 11 → E20; 12 → E18; 13 → E10 and R; 14 → E19; 15 → E1, E17, E24 and R.

## Licence rules

- Sources marked red or non-commercial are recorded with the reason and kept out of the recipe: NCERT, AIR, Rekhta, Bharatavani, Samanantar (NC), Saptak/Dwadash (NC-SA), news scrapes, torrents, forum dumps.
- We publish code, manifests, counts and figures. Text samples are published only where the licence allows (CC0, CC-BY; share-alike under CC BY-SA).
- Generator output licences are checked per model (E11 table); teacher terms are recorded for every synthetic and preference pool.
- Gated sets that need Sourav's click-through: CulturaX, The Stack v2, Nemotron-Indic-CC, Indic-Bias, IndicVoices, MILU, IN22. **Vaani (CC BY 4.0): access confirmed; transcripts only, audio never downloaded.** The plan works without them; each one he accepts becomes an extra arm or benchmark.
- Kokborok data stays in the Kokborok project and is never committed here.

## Repo layout (`github.com/sourav-dhar/bharat-data-atlas`)

```
README.md, report/REPORT.md      front page; the short figure-led report (the deliverable)
atlas/sources.yaml, cards/       one entry and audit card per source (licence claimed vs checked)
src/bda/
  fetch/ audit/ tokenizer/       samplers with manifests; audits (+ hygiene.py, char n-gram and embedding contam); BPE, sweep, fertility
  classify/                      LLM labels, fastText and embedder heads, thresholds, System-1 comparison, router
  synth/                         versioned prompts, generate (llama.cpp / vLLM), filters, judge, verify, mix
  dialect/                       held-out split first, converter (few-shot, LoRA), dialect-ID, round-trip
  proxy/                         model, mixture, train (WSD + branching), eval_bpb, analyze  ← vendored from D6 (#1046), credit header
  eval/                          ipi/ (private-split hash), scorecard/ (E12 subsets), open_models
  figures/                       one script per figure → SVG (light + dark) + PNG
experiments/E0..E24/, BUDGET.md  config, run.sh, results, NOTES.md (setup line on every table); weekly Kaggle hours and Modal spend
site/, tests/, .github/          Pages companion; pytest; CI, pages deploy, templates, labels
LICENSE (Apache-2.0)  DATA_LICENSES.md  CITATION.cff  CREDITS.md (ERA V5 / The School of AI; D6 co-work Kunal Sinha, Vijay Patil; lab harness authors)
```

**Reuse.** Vendor Sourav's own D6 proxy code (`teams/01-data-a/mix/proxy/`) and `teams/02-data-b/quality/indic_quality.py` with a credit header; swap in `torch.optim.Muon`/AdamW, our shard reader and WSD. Re-implement and cite `teams/03-tokenizer/harness/`, `teams/09-evaluation/decontam/` and `teams/02-data-b/audit/lang_id.py`. Local LaBSE and llama.cpp Metal builds. Venv (uv, Python 3.12) adds `datasets`, `tiktoken`, `sentencepiece`, `fasttext` (check NumPy 2), `datasketch`, `matplotlib`, `mlx-lm`, `trafilatura`, `sacrebleu`; `vllm` only in Modal and Kaggle images.

## Project workflow (so it reads as a real project)

- **Milestones and issues.**
  - Milestones: M0 Setup · M1 Atlas · M2 Tokenizer · M3 Cleaning & classifier · M4 Ablations · M5 Synthetic · M6 Evaluation & alignment · M7 Recipe & report · M8 Presentation.
  - One issue per experiment (E0–E24, E11-D under E11) plus infrastructure issues. Each issue holds the hypothesis, method, **decision rule fixed before the run**, tier and cost.
  - Labels: `experiment`, `source`, `tokenizer`, `eval`, `synthetic`, `infra`, `docs`, `tier-1`, `tier-2`, `tier-3`, `compute:mac`, `compute:kaggle`, `compute:modal`.
- **Branches and PRs.**
  - One branch and PR per issue, with "Closes #n", the results table and figures.
  - An independent Sonnet-high review subagent reads each PR diff, and its findings go up as PR review comments. Then fixes, then Sourav merges.
  - Commit and PR text never carries AI attribution (Sourav's standing rule).
- **Status.** A project board (GitHub Projects), a short `CHANGELOG`, and `experiments/BUDGET.md`. Release `v1.0` when the report is final.
- **Cloud approval.** Every Kaggle or Modal batch is posted (runs, estimated hours or credit) and launched only after Sourav says yes.
- **Public from day one.** Every number in an issue or PR is tagged [M], [P] (with link) or [E]. A wrong early number is fixed in a follow-up PR, never silently edited.

## Presentation

**README.** Editorial and magazine-like, following Sourav's style rules (soft gradients, sleek type, no neon, no emoji headings, subtle once-only motion with `prefers-reduced-motion`). GitHub strips CSS and JS, so the README uses a hero SVG (light and dark via `<picture>`), clickable contents, `<details>` for method notes, Mermaid pipelines (cleaning; the E11 router → generator → filter → judge flow), and:
- 8–10 data-driven SVG figures: source atlas map, fertility parity, vocab knee, filter bias, per-source value, always-on curve, synthetic share knee, repetition curve, proxy-validity scatter, capability scorecard with IPI;
- **GIFs**: a document through the cleaning pipeline; BPE merges compressing a Telugu sentence; the proxy-ablation tournament; an IPI minimal pair; a seed passing router, generator, filters and judge. Made from HTML scenes in `site/scenes/`, captured with headless Chrome or Playwright, assembled with ffmpeg or Pillow.

**GitHub Pages site (`site/`).** The same design system plus scroll-driven chapters (one per research question), interactive charts from the real result JSON and the live scenes; deployed by Actions. The `impeccable` / `frontend-design` skills guide the design pass; `impeccable-finish-reviewer` and `impeccable-motion-reviewer` check it before launch.

**Sourav's touchpoints.**
- Accepting gated HF terms (optional).
- Hand-labelling ≈ 300 docs for E15 (≈ 3 h).
- Reviewing 100 IPI and 100 preference pairs, and writing ≈ 60–100 human preference pairs for E9 (≈ 5–7 h).
- Reading 50 synthetic samples per E11 arm in Bengali and Hindi; 200 mined pages per E22 iteration.
- Finding native Sylheti and Noakhali speakers for the 100-sample spot checks (E11-D); reviewing the 50-row Vaani transcript preview (Khas Bangla gate) and, if it passes, 100 converted Khas Bangla samples.
- Approving every cloud batch (Kaggle or Modal) before launch.
- Merging PRs. Saying yes before any **paid** compute. None is planned.

## Verification

- **Unit tests** (pytest, CI on every PR): each audit (LID, script purity, MinHash at known Jaccard, Verhoeff, 13-gram and char n-gram hits on a planted canary, ZWJ/ZWNJ kept, ghost tags); each fertility unit on hand-counted fixtures; BPE truncation = direct training at one size; sampler determinism; bpb on a fixture; WSD branch resumes bit-for-bit; IPI scorer on toy pairs; every E11 filter on fixtures; a config check that fails if judge = generator.
- **Cross-checks.** E2 reproduces COMPARE.md to 4 decimals; the vendored proxy reproduces D6's B0 seed-1234 bpb within seed noise on a 10M-token smoke run; E12 reproduces one published Gemma 4 score; E15 agreement uses only hand labels never trained on; E11-D's held-out hashes (including the Khas Bangla speaker split) are committed before converter training.
- **Proxy statistics.** 2–3 seeds per arm; paired bootstrap 95% CIs; δ fixed after B0; rules frozen in the issue. Every results table states model, tokens, seeds, schedule, GPU and precision; a CI script fails if a study mixes platforms. E21's ρ is stated next to every ranking.
- **Budget.** No cloud batch without Sourav's approval; `modal billing` before each batch; Modal stops at $25 and the rest moves to Kaggle; Kaggle hours logged weekly.
- **Reproducibility.** `run.sh` per experiment; manifests hold the sha256 of every sample, shard, tokenizer, prompt and generator revision; one clean-clone repro before v1.0.
- **Independent review.** A Sonnet-high subagent rechecks every published number against the result files before the README and site go live.
- **Presentation.** Headless-Chrome screenshots of README and site (desktop and mobile, light and dark); reduced-motion check; every link resolves.

## Immediately after approval

1. This v2 replaces v1 in place (`docs/specs/2026-12-22-bharat-data-atlas-design.md`); v1 stays in git history.
2. Create issues E12–E24, add tier labels to E0–E11, and extend the E11 issue with the arm table and E11-D.
3. Add the "owner" column to the coverage audit matrix.
4. Run `superpowers:writing-plans` for the M3–M5 task plan (classifier, ablations, synthetic).
5. Extend E0 with the Kaggle T4 probe and generator pilots; check Modal credit on 1 Jan.
