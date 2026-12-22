<!-- Research note compiled 22 Dec 2026: numbers and formulas inside the course's Session 3 widgets (read from their JavaScript). The widget files themselves are not redistributed. -->

# Widget report: ERA V5 Session 3 (all 21 widgets read)
Dir: `course:session-03/widgets/`. There is no widget_21. Nothing in the repo was modified.


## 0. Problems to know before quoting any number
1. **V4 size conflicts.** w22 and the lesson: 1,118B tokens, 33,353 shards. w4: ~1.15T, 36,294 shards, ~4.5 TB, "only ~200–209B actually trained", ×~6 ≈ 1.2T effective. w22 footer says "1,118B trained ⇄ ~1,254B effective".
2. **V5 target conflicts.** w2 and w4 say 10–30T. w3 has a "V5 · 1T" preset and "V5's 1T target". w19 speaks of a 1T run.
3. **w22 "a third of the corpus was hidden from the selector"** is wrong on its own numbers: Always-ON is 78.1/1118 = 7% (8% of batch).
4. **w11 exactness.** Code comment and footer say only Hindi, Telugu and Odia verified figures are exact, yet every row has `exact: true`. Footer calls the other verified bars illustrative. Telugu card shows "12.6B not verified" and also "11.9B synthetic".
5. **w18's 3–5× Indic-tokenizer gain is a hard-coded formula ("PROJECT-DERIVED"), not a measurement.**
6. **w6** credits the "reasoning traces → GSM8K/MATH" link with "Proof-Pile-2 → +20pp GSM8K, +13pp MATH". Proof-Pile-2 is a math corpus, not CoT traces (my background knowledge, not checked online).
7. **w14 token counts are illustrative** and clash with other widgets (FineWeb-Edu 130B there vs 1.3T elsewhere).
8. **w3** code comment says value at epoch 4 ≈0.62 and at 16 ≈0.06; the formula gives 0.585 and 0.069.
9. No widget has any Gemma 4 data (only Gemma 2 and 3, in w2).

---

## widget_1_data_lifecycle_map
**Shows:** 5 stages × 4 modalities (unit, volume, loss, datasets, SOTA practice).

| Stage | Volume | volMag (bar = volMag/13.2) | noise-tolerance % | Loss | "Collect" |
|---|---|---|---|---|---|
| Pretraining | ~1–15T tokens | 13.2 | 85 | next-token CE | scrape → filter |
| Mid-train/Anneal | ~50–800B tokens | 11.6 | 60 | same CE on upsampled HQ+synthetic mix in LR cooldown | re-weight + synthesize |
| SFT | ~100K–1M examples | 6 | 30 | CE on response tokens only | curate |
| Preference | ~50–500K pairs | 5.3 | 20 | DPO/ranking | rank |
| RL/RLVR | ~10–100K prompts | 4.7 | 8 | PG/GRPO, verifier reward + KL | build a verifier |

Noise labels: ≥70 high, ≥40 medium, ≥18 low, else near zero.

**Text** (strong / weak / SOTA):
- Pre: FineWeb 15T, DCLM-Baseline 2.6T, Nemotron-CC 6.3T / raw CC / model-based filtering (FineWeb-Edu LLM-label→classifier; Llama 3 filter trained on Llama 2 labels)
- Mid: OLMo 2 Dolmino Mix, DolminoSynthMath, MathCoder2 / same web unweighted / anneal (OLMo 2 GSM8K 24→67)
- SFT: SmolTalk2, Tülu-3 SFT, OpenHermes / unfiltered ShareGPT / small, filtered, deduped, decontaminated
- Pref: UltraFeedback, HelpSteer3, Skywork-Reward / noisy crowd votes / on-policy preferences + RM
- RL: GSM8K/MATH + graders, NuminaMath, code unit tests / unverified judge / RLVR (R1-style GRPO)
- Eval: MMLU, GSM8K, HumanEval, MILU test splits; V4 Golden Proxy 6.8M tokens

**Code:**
- Pre: The Stack v2 (dedup), StarCoder, code_tab/crlf / unlicensed gists / permissive-only + dedup (V4 added 74 GitHub repos covering 758 unseen tokens)
- Mid: OpenCodeReasoning-2, high-star repos, Ling-Coder / boilerplate / reasoning-trace upsampling
- SFT: Self-OSS-Instruct, Ling-Coder-SFT, CodeFeedback / never compiled / execution-filtered
- Pref: code preference pairs, exec-scored pairs / style-only votes / execution-grounded
- RL: CodeContests+tests, TACO, APPS / no harness / RLVR on unit tests (reward = fraction passed)
- Eval: HumanEval, MBPP, LiveCodeBench

**Audio** (labelled illustrative): large speech corpora, aligned audio-text, multilingual speech / clean read-speech, low-resource languages / spoken-instruction, transcription pairs / listener preference / WER or intelligibility reward.
**Vision** (illustrative): image-text, video-text, recaptioned / high-res curated, doc-chart images / VQA, chart-doc QA / answer preference / OCR-counting verifiers, grounded QA.
**Sources:** FineWeb, DCLM, Nemotron-CC, OLMo 2 (names only).

## widget_2_token_budget_scaling
**Shows:** log-log params vs tokens, 32 models, draggable V5 marker.

**All 32** (params | tokens | tok/param, computed | era):

| Model | Params | Tokens | tok/param | Era |
|---|---|---|---|---|
| GPT-3 | 175B | 300B | 1.7 | 2020–22 |
| Chinchilla | 70B | 1.4T | 20 | 2020–22 |
| Llama 3 8B | 8B | 15T | 1875 | 2024 |
| Qwen2.5 72B | 72B | 18T | 250 | 2024 |
| Qwen2.5 7B | 7B | 18T | 2571 | 2024 |
| DeepSeek-V2 | 236B | 8.1T | 34 | 2024 |
| Phi-3.5-mini | 3.8B | 3.4T | 895 | 2024 |
| Phi-4 | 14B | 9.8T | 700 | 2024 |
| Nemotron-4 340B | 340B | 9T | 26 | 2024 |
| Granite 3.0 8B | 8B | 12T | 1500 | 2024 |
| OLMo 2 7B | 7B | 4.05T | 579 | 2024 |
| OLMo 2 13B | 13B | 5.6T | 431 | 2024 |
| OLMo 2 32B | 32B | 6.4T | 200 | 2025–26 |
| SmolLM2 1.7B | 1.7B | 11T | 6471 | 2024 |
| Falcon 3 10B | 10B | 16T (14T inherited + 2T) | 1600 | 2024 |
| DeepSeek-V3 | 671B | 14.8T | 22 | 2025–26 |
| Qwen3 235B | 235B | 36T | 153 | 2025–26 |
| Qwen3 32B | 32B | 36T | 1125 | 2025–26 |
| Qwen3 30B-A3B | 30B | 36T | 1200 | 2025–26 |
| GLM-4.5 | 355B | 22T | 62 | 2025–26 |
| Kimi K2 | 1T | 15.5T | 16 | 2025–26 |
| Sarvam-1 | 2.5B | 4T | 1600 | Indic |
| Sarvam-30B | 30B | 16T | 533 | Indic |
| Sarvam-105B | 105B | 12T | 114 | Indic |
| Gemma 2 9B | 9B | 8T | 889 | 2024 |
| Gemma 2 27B | 27B | 13T | 481 | 2024 |
| Gemma 3 4B | 4B | 4T | 1000 | 2025–26 |
| Gemma 3 12B | 12B | 12T | 1000 | 2025–26 |
| Gemma 3 27B | 27B | 14T | 519 | 2025–26 |
| Llama 4 Scout | 109B | 40T | 367 | 2025–26 |
| Llama 4 Maverick | 400B | 22T | 55 | 2025–26 |
| Mistral Large 2 | 123B | 15T **(estimate)** | 122 | 2024 |

MoE plotted on total params. Omitted for lack of a figure: MiniMax-01, Command A, Yi-Lightning.
**Formulas:** tpp = tokens/params; Chinchilla line tokens = 20×params; guide line 2000×; sliders log10 params = v+6, log10 tokens = v+9. Verdicts: <8 under-trained; ≤40 compute-optimal; ≤300 over-trained (inference-aware); >300 deep over-train. Payoff = tpp/20; "Llama-3 point" 1900. Defaults: ours 8B/200B (25); V5 3B params/20T (≈6,667); snap buttons use 8B × 20 or × 1900.
**Sources:** tech reports/model cards (no URLs).

## widget_3_repetition_budget
**Shows:** value of repeated epochs.
**Formulas:** `margValue(n) = 1 if n≤1 else exp(-(n-1)/5.6)`; effective = Σ_{n≤floor(E)} margValue(n)·U + frac·margValue(floor(E)+1)·U; E = T/U; slider tokens_B = 10^(v/30).
**Values:** n=1:1, 2:0.836, 3:0.700, 4:0.585, 8:0.287, 10:0.200, 16:0.069, 20:0.034. Effective/repeated: E=2 92%, E=4 78%, E=10 51%, E=16 36%.
**Default:** U=100B, T=1T → 10×, effective ≈509B, last epoch 20%. Zones: ≤4 free, ≤16 diminishing, >16 wasted. Effective labels: ≥92%, ≥70%, else. Presets: V4 200B trained, V5 1T, Llama 3 15T, Qwen3 36T. Quoted result: 8.7B model, 4 epochs, ~0.5% higher val loss.
**Source:** Muennighoff et al., NeurIPS 2023, arXiv:2305.16264 (curve is fitted/illustrative).

## widget_4_frontier_token_timeline
**Shows:** log bar chart of token budgets (domain 0.2T–50T).

| Model | Year | Tokens | Flag / MoE |
|---|---|---|---|
| GPT-3 | 2020 | 0.30T | illustrative; 175B |
| Chinchilla | 2022 | 1.40T | illustrative |
| Llama 2 | 2023 | 2.0T | illustrative (back-derived; Llama 3 = 7× it) |
| Llama 3 | 2024 | 15T (>15T) | verified; 4× more code than Llama 2; ~75–100× past Chinchilla for 8B |
| Qwen2.5 | 2024 | 18T | verified |
| DeepSeek-V3 | 2024 | 14.8T | 671B total/37B active, 256 experts, ~5.5%; ~22 tok/total, ~400 tok/active |
| Llama 4 Scout | 2025 | 40T | 17B/109B, 16 experts; Llama 4 mix >30T |
| Llama 4 Maverick | 2025 | 22T | 17B/400B, 128 experts |
| Qwen3 | 2025 | 36T | 119 languages; 30T general → ~5T reasoning → hundreds of B long-context |
| V4 | 2025 | 1.15T | 36,294 shards, ~4.5TB, ~200–209B trained, ~6× → ~1.2T; 120B MoE grown 1B→3B→8B→120B over ~67 days |
| V5 target | 2026 | 10–30T (stored 20) | 300 students |

**Formulas:** bar = (log10 t − log10 0.2)/(log10 50 − log10 0.2), clamped 2–100%; multiplier = tok/1.15 (Qwen3 ≈31×).
**Sources:** Llama 3/4, Qwen2.5/3, DeepSeek-V3 reports, "Appendix A/B/D".

## widget_5_data_wall
**Shows:** token demand vs usable public-text supply (all projections, curve shapes illustrative).
**Demand (year, T):** 2020 1; 2022 6; 2023 14; 2024 40; 2025 90; 2026 160; 2028 320; 2030 600; 2032 1100.
**Supply (T):** 2020 130; 2022 180; 2024 230; 2026 270; 2028 295; 2030 310; 2032 320.
**Formulas:** log-linear interpolation y0·(y1/y0)^f; supply × product of multipliers: synthetic 1.55, Indic/multilingual 1.35, licensed 1.25; crossing = first year demand − supply×mult goes positive.
**Computed crossings:** none 2027.7; syn 2029.2; indic 2028.8; lic 2028.5; syn+indic 2030.3; syn+lic 2030.0; indic+lic 2029.5; all 2031.1.
**Cited:** ~300T effective stock (90% CI 100T–1000T), window 2026–2032 (80% CI); Epoch AI / Villalobos et al., ICML 2024, arXiv:2211.04325. Nemotron-CC 6.3T = 4.4T real + 1.9T synthetic; Sangraha 251B, 22 langs; V4 162B MT synthetic Indic.

## widget_6_benchmark_data_map
**Sources (8):** Educational web (FineWeb-Edu, DCLM); Code (The Stack v2, StarCoder); Math web+proofs (OpenWebMath, FineMath); Reasoning traces (CoT/R1); Multilingual/Indic (Sangraha, IndicCorp); Books; STEM/arXiv (pes2o, arXiv); Instruction (FLAN, IFEval-like).
**Benchmarks (6):** MMLU, ARC, HumanEval/MBPP, GSM8K/MATH, Belebele/MILU, IFEval.

**All 17 links** (w: 3 strong, 2 medium, 1 supporting; stroke = w·1.6+1):

| Source → bench | w | Delta string |
|---|---|---|
| Edu→MMLU | 3 | FineWeb-Edu → dramatically better MMLU & ARC |
| Edu→ARC | 3 | FineWeb-Edu → large ARC gains |
| Code→HumanEval/MBPP | 3 | permissive-license code is the base capability |
| Code→MMLU | 2 | +8.2% NL reasoning, +4.2% world knowledge (best-case) |
| Code→ARC | 1 | task-dependent |
| Math→GSM8K/MATH | 3 | DeepSeekMath 7B → 51.7% MATH; OpenWebMath ~20× data-efficient |
| Math→ARC | 1 | none |
| Reasoning→GSM8K/MATH | 2 | Proof-Pile-2 → +20pp GSM8K, +13pp MATH (Llemma) |
| Reasoning→ARC | 2 | none |
| Indic→Belebele/MILU | 3 | verified Indic tokens are the scarce signal |
| Indic→MMLU | 1 | none |
| Books→MMLU | 2 | none |
| Books→IFEval | 1 | none |
| STEM→GSM8K/MATH | 2 | Proof-Pile-2 arXiv 29B component |
| STEM→MMLU | 2 | feeds GPQA-style depth |
| Instruction→IFEval | 3 | verifiable-constraint following |
| Instruction→MMLU | 1 | none |

**Sources cited:** DeepSeekMath, OpenWebMath, Llemma/Proof-Pile-2, FineMath, FineWeb-Edu, "To Code or Not To Code?" (no ids).

## widget_7_quality_beats_quantity
**Shows:** raw vs filtered at three benchmarks.

| Key | Raw tok | Filtered tok | Raw score | Filtered score | Note |
|---|---|---|---|---|---|
| DCLM, MMLU 5-shot, 7B | 2.6T | 2.6T | 57.0 (approximate "raw-comparable") | 64.0 | DCLM-Pool 240T; Mistral-7B 63, Llama-3-8B 66; 6.6× less compute |
| FineWeb-Edu (illustrative scale) | 15T | 1.3T | 33.0 | 41.0 | heights illustrative; paper says "dramatically better" |
| Nemotron-CC, equal 1T, 8B | 1T | 1T | 53.4 | 59.0 | +5.6 MMLU over DCLM |

**Formula:** shown = raw + (filt − raw)·strength/100; bar ceiling 70.
**Sources:** arXiv:2406.11794, 2406.17557, 2412.02595.

## widget_8_quality_classifier
**Shows:** score threshold on toy docs (30 English, 24 Hindi, 22 Telugu), STEP_TOK = 50B.
**(score, Mtok) in order:**
- EN: (4.8,1.9)(4.6,1.4)(4.4,2.1)(4.5,1.6)(4.1,1.5)(3.9,1.8)(3.0,2.4)(2.8,1.7)(2.4,1.3)(2.2,0.4)(1.6,0.9)(1.1,0.6)(0.7,0.3)(0.4,0.8)(0.3,0.2)(4.7,0.7)(4.0,1.2)(3.6,1.1)(2.9,1.5)(2.5,3.1)(1.4,0.2)(0.5,0.5)(4.2,1.0)(4.3,1.7)(1.2,0.7)(3.8,1.3)(1.5,0.6)(4.4,0.9)(2.7,1.6)(1.0,1.2)
- HI: (4.3,2.4)(4.1,1.9)(4.0,2.2)(3.7,1.6)(3.4,1.4)(2.6,1.7)(2.1,0.5)(1.8,1.1 MT)(0.9,0.8)(0.6,0.3)(0.4,0.5)(1.3,0.2)(1.6,1.0 Hinglish)(3.9,1.8)(1.0,1.2)(4.2,1.0)(2.3,1.3)(2.7,1.7)(4.0,1.1)(1.1,0.7)(2.5,1.5)(1.0,0.6)(3.8,1.2)(3.6,1.8)
- TE: (4.2,2.6)(4.0,2.0)(3.6,1.7)(3.8,1.9)(3.3,1.5)(2.5,1.6)(2.0,0.5)(1.7,1.2)(0.8,0.8)(0.5,0.3)(0.4,0.5)(1.5,1.0)(1.0,1.2)(4.1,1.1)(3.9,2.2)(2.2,1.3)(2.6,1.7)(1.1,0.7)(1.3,0.2)(3.9,1.0)(2.4,1.5)(1.0,0.6)

**Formulas:** keep if s ≥ th; tokPct = kept/total tokens; dropped B = (1−tokPct)·50; avg = mean kept score; colour ≥3.5 green, ≥2 amber.
**At default 3.0** (kept, token %, avg, dropped B, baseline avg): EN 14/30, 56.9%, 4.16, 21.5, 2.78. HI 10/24, 55.6%, 3.90, 22.2, 2.54. TE 8/22, 51.7%, 3.85, 24.2, 2.35.
**Cited:** FineWeb-Edu (LLM scores 0–5), Llama 3 (fastText + DistilRoberta on Llama 2 labels), DCLM.

## widget_9_deduplication_effect
**Shows:** none vs per-snapshot vs global dedup.
**Data:** 16×8 = 128 blocks, seeded PRNG, dup if r<0.22, left 8 columns "older", global also drops older uniques with p=0.90. Computed on screen: raw 0%, per-snapshot 21% (27 blocks), global 58% (74 blocks). Quality bar widths raw 50, snap 88, global 50 (cosmetic).
**Published figures quoted:** FineWeb 15T from 96 CC snapshots; per-snapshot ~20T matches RefinedWeb; global ~4T, little better than no dedup, far below RefinedWeb; ~90% of older dumps removed. No arXiv id.

## widget_10_synthetic_data_amplifier
**Shows:** one Telugu seed amplified, plus real/synthetic mix curve.
**Data:** seed "విద్యుత్తు ఒక శక్తి రూపం. ..." (electricity); 4 pools (rephrase, Q&A, textbook, translate) of 3 variants each; further draws are near-dups.
**Formulas:** diversity = distinct/total (≥0.65 ok, ≥0.35 warn, else collapse). `q(x) = 60.0 + 5.6·sin(π·min(x/0.9,1)) − [x>0.55]·(x−0.55)²·34`.
**Curve values** (synthetic % → score): 0→60.00, 10→61.92, 20→63.60, 30→64.85 (default), 40→65.51, 45→65.60, 50→65.51, 55→65.26, 60→64.76, 70→62.83, 80→59.79, 90→55.84, 100→53.12. Curve is illustrative.
**Published:** 6.3T = 4.4T globally deduped real + 1.9T synthetic (~43% extension); +5.6 MMLU HQ vs DCLM at 1T, 8B; 8B on 15T (7.2T Nemotron-CC) 70.3 vs Llama 3.1 8B 65.3. Su et al., arXiv:2412.02595; Shumailov et al., Nature 2024. V4: 162B Sangraha synthetic, finephrase 2.1B, 74 synthesized repos.

## widget_11_indic_corpus_map (detail)
**Per-language Sangraha (B tokens):**

| Language | Total | Verified | Total − verified | Verified share | Status |
|---|---|---|---|---|---|
| Hindi | 34.5 | 12.6 | 21.9 | 36.5% | exact |
| Telugu | 16.3 | 3.7 | 12.6 | 22.7% | exact |
| Odia | 12.5 | 1.2 | 11.3 | 9.6% | exact |
| Bengali | 30.0 | 10.6 | 19.4 | 35.3% | illustrative per footer |
| Tamil | 17.4 | 4.0 | 13.4 | 23.0% | illustrative per footer |
| Gujarati | 17.2 | 3.6 | 13.6 | 20.9% | illustrative per footer |
| Kannada | 14.3 | 1.8 | 12.5 | 12.6% | illustrative per footer |
| Malayalam | 16.4 | 2.7 | 13.7 | 16.5% | illustrative per footer |
| Punjabi | 11.2 | 1.1 | 10.1 | 9.8% | illustrative per footer |

No Marathi, Assamese, Urdu etc. English (CulturaX, for scale) 2,847B.
**Sangraha:** 251B, 22 langs; Verified 64B (25%) / Unverified 24B (10%) / Synthetic 162B (~65%) = ~90B IndicTrans2 MT of English Wikimedia + ~72B IndicXlit transliteration; CC-BY-4.0; AI4Bharat, IndicLLMSuite, ACL 2024, arXiv:2403.06350.
**IndicCorp v2:** 20.9B, 24 langs, 2.3× v1, native web.
**MADLAD-400:** 5T noisy / 2.8T clean, 419 langs; clean chars hi 20.1B, ta 10.6B, ml 6.3B, te 5.1B, bn 4.3B; detached-virama bug in Brahmic scripts.
**CulturaX:** English 2,847B (45.1%); Hindi 16.79B (0.27%); Bengali 9.57B (0.15%); Tamil 4.38B (0.07%); Telugu/Odia/Kannada/Malayalam each <0.05%.
**FineWeb-2:** 20TB, 1,868 language-script pairs, 96 CC snapshots, 5B docs, 70% (1,320/1,868) draw >half their docs from Bible/Wikipedia; ODC-By.
Quote: English instruction recipes (ShareGPT, Self-Instruct, Evol-Instruct, UltraChat) unavailable for low/mid-resource languages (chicken-and-egg).

## widget_12_midtrain_anneal
**Anchors (OLMo 2 7B):** GSM8K 24.1→67.5; MMLU 59.8→63.7; average lift +10.6; stage 1 ~3.9T, >95% web (OLMo 2 Mix 1124); stage 2 Dolmino Mix 1124, full 843B, subsampled 50B/100B/300B; 7B averages the 50B run ×3 with checkpoint averaging. Ai2 tech report 2025.
**Defaults:** math 45 / code 20 / web 35, anneal 15%, reserve 100% → 67.5 / 63.7.
**Formulas (illustrative):**
- effG = (.78m+.30c+.10w)/(.78·.45+.30·.20+.10·.35)
- effM = (.42w+.40c+.30m)/(.42·.35+.40·.20+.30·.45)
- fracFac = 0.45+0.55(f−2)/13 if f≤15 else 1−0.012(f−15), clamped [0.40,1]
- resFac = 0.25+0.75·res/100
- gain = min(1, eff·fracFac·resFac); GSM = 24.1+43.4·gainG; MMLU = 59.8+3.9·gainM
- LR: flat, then cosine to 0 over the anneal. Warnings: reserve <40%, anneal >30%.

## widget_13_openness_spectrum
**(weights openness x, data openness y, tier)** — positions illustrative:
GPT-4 (.07,.06) closed; Gemini (.10,.07); Claude (.13,.06); Llama 4 (.74,.20) open weights; Qwen3 (.78,.24; Apache-2.0, 36T, 119 langs); DeepSeek-V3 (.80,.27; 14.8T); Mistral (.76,.18); OLMo 2+Dolma (.93,.92; ~3.9T stage 1); FineWeb (.86,.96; 15T, 96 snapshots); The Pile (.80,.88; ~825GB, 22 sub-datasets, canaries, Books3 taken down).
Released W/D/R: closed three = no/no/no; Llama 4, Qwen3, DeepSeek = yes/no/partial; Mistral = yes/no/no; OLMo = yes/yes/yes; FineWeb and Pile = partial(n/a)/yes/yes.
**V5 marker rules:** start (.90,.90); y≥.7 & x≥.6 sovereign-open; x≥.6 & y<.7 weights-only; x<.4 & y<.4 closed; else halfway.
**Sources:** Data Provenance Initiative, EU AI Act training-summary rule.

## widget_14_licensing_provenance
| Source (tier) | Claimed licence | Tok (B) | Default on | Audit result |
|---|---|---|---|---|
| Sangraha (amber) | CC-BY-4.0 | 251 | yes | holds ✓ |
| FineWeb-2 (green) | ODC-By | 300 | yes | source docs vary ✓ |
| FineWeb-Edu (green) | ODC-By | 130 | no | – |
| Stack v2 permissive (green) | MIT/Apache-2.0 | 90 | no | – |
| Wikipedia (amber) | CC-BY-SA-4.0 | 20 | no | share-alike binds ✓ |
| Public-domain books pre-1929 (green) | CC0/PD | 12 | no | – |
| Image alt-text (amber) | CC-BY-NC | 8 | no | no commercial training ✓ |
| Scraped news (red) | unknown | 40 | no | all-rights-reserved ✗ |
| "Books" torrent (red) | unknown | 30 | no | pirated ✗ |
| Forum dump no ToS (red) | unknown | 18 | no | no grant ✗ |

**Rules:** any red token → whole corpus blocked; else any amber → shippable with obligations; else clean. NC blocks commercial release; SA may force same licence. Audit: 3/7 mislabeled. Default blend 551B.
**Cited:** Data Provenance Initiative (>1,800 datasets); NYT v. OpenAI (Dec 2023); Books3 removal Aug 2023 (~196k books); EU AI Act GPAI Code 2025.

## widget_15_filter_bias (detail)
**Data:** 24 tiles with drop flags at strictness [1,2,3] (1 = dropped):
- English ×6: five [0,0,0]; sixth (cite primary sources) [0,0,1]
- Indian-English/dialect ×4: "do the needful" [1,1,1]; "two brothers" [0,1,1]; "finna" [1,1,1]; "prepone" [0,1,1]
- Indic ×14: hi [1,1,1],[0,1,1]; te [1,1,1],[1,1,1]; bn [0,1,1],[1,1,1]; ta [1,1,1],[0,1,1]; kn, ml, or [1,1,1]; gu, mr [0,1,1]; pa [1,1,1]

**Retention curves** (level 0 / 1 blocklist / 2 +perplexity / 3 +lang-ID):
- English: 100 / 100 / 100 / 83
- Indian-English: 100 / 50 / 0 / 0
- Indic: 100 / 36 / 0 / 0
- With fix (script-aware + Always-ON): Indic and Indian-English 100% at all levels.

**Formulas:** pct = round(kept/total); gap = EN − Indic; "ok" if gap ≤8. All illustrative.
**Cited:** Dodge et al., EMNLP 2021 (C4 blocklist); MADLAD-400 arXiv:2309.04662; V4: cosine 0.876, 8% Always-ON, 66.9B Indic across 10 scripts, DataSet/DATA_REPORT_V2.md.

## widget_16_contamination_heldout (detail)
**Model:** TRUE score 41%, FAKE (leaked and wall down) 88%. 32 shards; overlapping set {s6, s12, s19, s24, s30} (0-indexed {5,11,18,23,29}), so 5 flagged only if leaked. Turning leak on drops the wall; enforcing the wall removes the leak. Canary GUID `4f2a-9c1e-…`; completing it = contamination.
**V4 three-way split:** train pools D1–D4 ~1,040B (OPUS selects ~40%); Always-ON benchmark TRAIN splits 11.2B / 356 shards (finephrase, NuminaMath, flan_v2); Golden Proxy TEST/val 6.8M / 11 shards (MMLU, Math500, GSM8K, MILU, HumanEval), never trained. B2 dropped at 18.7% leakage.

## widget_17_extraction_quality
**Shows:** naive tag strip vs `clean_text()` on one synthetic HTML page (runs live).
**Passes (good):** keep `<article>` only; NFC; strip BOM; strip U+200B–200D/2060; drop U+FFFD; control chars [\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]→space; unescape entities; remove ghost tags ([USER] [SYSTEM] [ASSISTANT] <|endoftext|> <|user|> <|assistant|>); collapse whitespace.
**Computed (naive surviving):** boiler 47, entity 7, control 2, BOM 1, ZWSP 1, FFFD 1, ghost 1 = 60 junk "tokens" (really words/characters, not tokenizer tokens). Usable = cleanWords/(cleanWords+junk) ≈ 41% naive, 100% good.
**Cited V4 audit (Appendix D):** no text cleaning in pretraining path; [USER]×6, [SYSTEM]×2, <|endoftext|>×3; Dolma cleaned at document level, not character level.

## widget_18_tokenizer_fertility (detail)
**Tokenizer:** only `gpt-tokenizer@2.5.0` main.js, which re-exports **cl100k_base** (checked on the CDN). The "131K Kronecker-aware Indic tokenizer" is not loaded; it is simulated. Counts are not hard-coded, so I computed them with tiktoken cl100k_base on the widget's exact strings. Words = whitespace split.

**Sentence A** — EN "The model learns the structure of language from a very large collection of text." 15 tok, 14 words, 1.07 tok/word

| Lang | Text | Tok | Words | Tok/word | × English | sim. gain | sim. tok/word |
|---|---|---|---|---|---|---|---|
| Hindi | मॉडल पाठ के बहुत बड़े संग्रह से भाषा की संरचना सीखता है। | 56 | 12 | 4.67 | 3.73 | 3.99 | 1.17 |
| Tamil | மாதிரி மிகப் பெரிய உரைத் தொகுப்பிலிருந்து மொழியின் கட்டமைப்பைக் கற்றுக்கொள்கிறது. | 107 | 8 | 13.38 | 7.13 | 5.00 | 2.68 |
| Telugu | మోడల్ చాలా పెద్ద వచన సేకరణ నుండి భాష యొక్క నిర్మాణాన్ని నేర్చుకుంటుంది. | 123 | 10 | 12.30 | 8.20 | 5.00 | 2.46 |
| Bengali | মডেলটি পাঠ্যের একটি বিশাল সংগ্রহ থেকে ভাষার গঠন শেখে। | 66 | 9 | 7.33 | 4.40 | 4.29 | 1.71 |

**Sentence B** — EN "Good data is the most important ingredient in training a strong language model." 14 tok, 13 words, 1.08

| Lang | Text | Tok | Words | Tok/word | × English | gain | sim. |
|---|---|---|---|---|---|---|---|
| Hindi | एक मजबूत भाषा मॉडल को प्रशिक्षित करने में अच्छा डेटा सबसे महत्वपूर्ण घटक है। | 79 | 14 | 5.64 | 5.64 | 4.84 | 1.17 |
| Tamil | ஒரு வலுவான மொழி மாதிரியைப் பயிற்றுவிப்பதில் நல்ல தரவே மிக முக்கியமான கூறு. | 99 | 10 | 9.90 | 7.07 | 5.00 | 1.98 |
| Telugu | బలమైన భాషా నమూనాను శిక్షణ ఇవ్వడంలో మంచి డేటా అత్యంత ముఖ్యమైన పదార్థం. | 119 | 10 | 11.90 | 8.50 | 5.00 | 2.38 |
| Bengali | একটি শক্তিশালী ভাষা মডেল প্রশিক্ষণে ভালো ডেটাই সবচেয়ে গুরুত্বপূর্ণ উপাদান। | 97 | 10 | 9.70 | 6.93 | 5.00 | 1.94 |

**Sentence C** — EN "Many Indian languages have very little high quality text available on the internet." 14 tok, 13 words, 1.08

| Lang | Text | Tok | Words | Tok/word | × English | gain | sim. |
|---|---|---|---|---|---|---|---|
| Hindi | कई भारतीय भाषाओं के लिए इंटरनेट पर बहुत कम उच्च गुणवत्ता वाला पाठ उपलब्ध है। | 80 | 15 | 5.33 | 5.71 | 4.87 | 1.09 |
| Tamil | பல இந்திய மொழிகளுக்கு இணையத்தில் மிகக் குறைந்த உயர்தர உரையே கிடைக்கிறது. | 97 | 9 | 10.78 | 6.93 | 5.00 | 2.16 |
| Telugu | చాలా భారతీయ భాషలకు ఇంటర్నెట్‌లో చాలా తక్కువ అధిక నాణ్యత గల వచనం మాత్రమే అందుబాటులో ఉంది. | 150 | 13 | 11.54 | 10.71 | 5.00 | 2.31 |
| Bengali | অনেক ভারতীয় ভাষার জন্য ইন্টারনেটে খুব অল্প উচ্চ মানের পাঠ্য পাওয়া যায়। | 88 | 12 | 7.33 | 6.29 | 5.00 | 1.47 |

**Formulas:** ratio = tok_lang/tok_EN (sentence level); gain = 3 + min(2, max(0, (ratio−1.5)/4.5·2)); ourTokPerWord = genTokPerWord/gain; words = budget/tokPerWord; budget slider 10–500B, default 100B, default language Telugu.
**Default output** (sentence A, Telugu, 100B): generic 8.1B words vs "ours" 40.7B words.

## widget_19_cheap_proxy_experiments (detail)
All scores are simulated (method only is real).

| Recipe | Proxy | Full (1T) | Proxy GPU-h |
|---|---|---|---|
| Raw CommonCrawl (baseline) | 39.8 | 41.2 | 6 |
| Dedup + heuristic filter | 48.6 | 49.7 | 6 |
| Model-scored educational | 59.0 | 58.1 | 7 |
| Edu + 20% code | 60.3 | 61.4 | 7 |
| Edu + code + math + Indic (reserve) | 63.4 | 64.0 | 8 |

**Formulas:** FULL_RUN_GPU = 9200; naive = 5×9200 = 46,000; disciplined = 34 + 9200 = 9,234; saved 36,766; ≈5.0× cheaper; winner = max proxy (+22.8 over raw); reference line y = x.
**Cited:** DataComp-LM (Llama-3-8B-class MMLU at 6.6× less compute), DoReMi (~2.6× faster to baseline).

## widget_20_code_math_fuel
**Code tab** (base bar + lift from mixing code, 12×): NL reasoning 62 + 8.2; world knowledge 55 + 4.2; generative win-rate 50 + 6.6. The bases look like drawing baselines; the lifts are "up to", sub-3B scale.
**Math tab:** loop seed → fastText → mine CC → grow; 4 iterations, cumulative [0, 28, 62, 95, 120] B (per-iteration pacing illustrative); 7B on 120B mined math → 51.7% MATH (60.9% self-consistency). Bar width = base/78.
**Cited:** Aryabumi et al. "To Code or Not To Code?"; Petty et al., TMLR 2025 (too much code hurts syntax/morphology and factual tasks); DeepSeekMath. Note: V4 code used StarCoder only; recommends permissive code only.

## widget_22_v4_corpus_dissected (detail)
**Training mixture weights (%):**

| Pool | 1B | 3B | 8B | 120B |
|---|---|---|---|---|
| D1 Web Foundation | 42 | 22 | 9 | 6 |
| D2 Web Diverse | 30 | 28 | 18 | 12 |
| D3 Code | 13 | 25 | 33 | 35 |
| D4 STEM | 7 | 17 | 32 | 39 |
| Always-ON | 8 | 8 | 8 | 8 |

| Pool | Tokens | Shards | Share of 1,118B (computed) | Sources (physical band) | Quality |
|---|---|---|---|---|---|
| D1 | 164.1B | 4,894 | 14.7% | cc_head, reddit (band_B0) | leak 0.87%, garbage 1.36%, rep 2.04%, entropy 10.96, difficulty 0.37 |
| D2 | 627.4B | 18,710 | 56.1% | cc_tail/middle, refinedweb, cc_news, AI4Bharat, IndicCorpV2 (band_B1 minus 1,996 indic) | leak 2.48%, garbage 2.29%, rep 3.81%, difficulty 0.52 |
| D3 | 199.0B | 5,933 | 17.8% | StarCoder, code_tab, code_crlf (band_B3+) | leak 1.21%, garbage 7.98%, rep 40.25%, entropy 12.08, difficulty 0.61 |
| D4 | 49.1B | 1,464 | 4.4% | pes2o, arxiv, proof_pile_2, flan (band_B4+B5) | difficulty 0.41, 1.0× margin, entropy 10.3–11.0 |
| AON | 78.1B | 2,352 | 7.0% | see below (band_B6 + band_indic_numerals) | bypasses OPUS |
| Golden Proxy | 6.8M | 11 | never trained | MMLU, Math500, GSM8K, MILU, HumanEval, MBPP, AIME, GPQA test/val | steering only |
| B2 (dropped) | 31.3B | 934 | 2.7% of corpus | band_B2 | leak 18.7%, garbage 9.14%, rep 15.69% (7.5× D1 leakage) |

**Always-ON 8% composition:** bench_train 11.2B (356 shards) + indic_guaranteed 66.9B (1,996 shards), split 50/50 each step, so 4% of every batch each.
**D2 Indic:** 10 scripts, Devanagari 11.6B, Bengali 6.4B, Tamil 4.6B, Telugu 3.8B (rest unlisted).
**Other:** D1–D4 + AON = 1,118B, 33,353 shards (checks out). OPUS selects ~40% of candidates, "~6× effective". Golden proxy cosine 0.876 with web band. Models 120B/9B/5B/2B. No external citation.

---

## Citation index
arXiv ids present in the widgets: 2305.16264 (w3), 2211.04325 (w5), 2406.11794 and 2406.17557 (w7), 2412.02595 (w7, w10), 2403.06350 (w11), 2309.04662 (w15). The only URL is the jsDelivr tokenizer (w18). Other sources are cited by name only. I did not check any published figure against its paper.
