<!-- Research note compiled 22 Dec 2026; numbers marked as published/measured/estimate inside. Verify † items before quoting. -->

# Research report: Gemma 4 baseline, Indic and India-perspective benchmarks, agentic evals, Indic models, cultural alignment (checked 22 Dec 2026)

I changed nothing and downloaded no benchmark test sets; I read only dataset cards, papers and web pages. WebFetch saved the Gemma 4 report PDF to the session's tool-results folder. Several tables below were extracted by WebFetch's summarising model, so **recheck them against the PDF before publishing**. These are marked †. "Unverified" means I found no primary source.

## 0. Findings that change the plan

1. **There is no 40B Gemma 4.** The sizes are E2B, E4B, 12B, 26B-A4B (MoE) and 31B (dense). The 31B (30.7B parameters) is the closest and strongest, so it is the bar to beat.
2. **Google publishes no Indic-only text scores.** It also publishes no SWE-bench or BFCL scores. The best Indic numbers for Gemma 4 come from an [NVIDIA + AI4Bharat report](https://arxiv.org/html/2610.26006).
3. **Google does not disclose training tokens.** The data cutoff is January 2025.
4. **[OpenAI stopped reporting SWE-bench Verified](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)** (23 Feb 2026) because of contamination, and recommends SWE-bench Pro.
5. **I found no benchmark that directly tests an "India-first stance"** on contested questions. What exists tests India knowledge, values alignment or bias. This gap could be the project's original contribution.

## 1. Gemma 4

Sources: [31B-it model card](https://huggingface.co/google/gemma-4-31B-it), [config](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json), [tech report arXiv 2607.02770](https://arxiv.org/html/2607.02770v2).

### Sizes

| | E2B | E4B | 12B | 26B-A4B | 31B |
|---|---|---|---|---|---|
| Type | dense | dense | dense, encoder-free multimodal | MoE, 8 of 128 experts + 1 shared | dense |
| Parameters | 2.3B effective | 4.5B effective | 11.95B | 25.2B total, 3.8B active | 30.7B |
| Layers | 35 | 42 | 48 | 30 | 60 |
| Context | 128K | 128K | 256K | 256K | 256K |

- **Vocabulary:** 262,144. The tokenizer is SentencePiece with split digits and byte fallback (report †).
- **31B config:** hidden 5376, FFN 21504, 32 heads, 16 KV heads, tied embeddings, sliding window 1024 with a global layer every sixth.
- **Licence:** Apache 2.0.
- **Languages:** pretrained on 140+.

### Published scores (instruction-tuned; model card and report agree)

| Benchmark | 31B | 26B-A4B | 12B | E4B | E2B |
|---|---|---|---|---|---|
| MMLU-Pro | 85.2 | 82.6 | 77.2 | 69.4 | 60.0 |
| MMMLU (multilingual) | 88.4 | 86.3 | 83.4 | 76.6 | 67.4 |
| GPQA Diamond | 84.3 | 82.3 | 78.8 | 58.6 | 43.4 |
| AIME 2026, no tools | 89.2 | 88.3 | 77.5 | 42.5 | 37.5 |
| LiveCodeBench v6 | 80.0 | 77.1 | 72.0 | 52.0 | 44.0 |
| Codeforces Elo | 2150 | 1718 | 1659 | 940 | 633 |
| τ² (mean of 3) | 76.9 | 68.2 | 69.0 | 42.2 | 24.5 |
| HLE, no tools | 19.5 | 8.7 | 5.2 | – | – |
| HLE, with search | 26.5 | 17.2 | – | – | – |
| BigBench Extra Hard | 74.4 | 64.8 | 53.0 | 33.1 | 21.9 |
| MMMU Pro (vision) | 76.9 | 73.8 | 69.1 | 52.6 | 44.2 |
| MRCR v2, 128K | 66.4 | 44.1 | 43.4 | 25.4 | 19.1 |

Report-only extras †:

| Benchmark | 31B | 26B-A4B | 12B |
|---|---|---|---|
| Terminal-Bench Hard | 36.0 | 14.0 | 18.0 |
| IFEval | 98.9 | 98.5 | 97.2 |
| SciCode | 43.0 | 40.0 | 38.0 |
| τ² airline / retail / telecom | 75.0 / 86.4 / 69.3 | 76.0 / 85.5 / 43.0 | 75.0 / 77.6 / 54.4 |

- **Not published by Google:** Global-MMLU, MILU, Belebele, FLORES, IndicGenBench, SWE-bench, BFCL.
- **MMMLU is a weak Indic signal:** as I recall it, it covers only Hindi and Bengali among Indian languages (not rechecked).

### Third-party coding and agentic scores, 31B

| Benchmark | Score | Source | Trust |
|---|---|---|---|
| Terminal-Bench 2.0 | 39.33 ± 5.21 | [Vals AI](https://www.vals.ai/models/google_gemma-4-31b-it) † | independent |
| SWE-bench Verified (subset) | 53.92 | Vals AI † | independent, subset only |
| Terminal-Bench 2.1 | 43.4 | [benchmarklist](https://benchmarklist.com/models/google-gemma-4-31b-it/) † | aggregator, no source shown |
| SWE-rebench | 41.6 | benchmarklist † | aggregator, not confirmed on swe-rebench.com |
| τ³ banking | 15.1 | benchmarklist † (Artificial Analysis) | aggregator |
| Global-MMLU-Lite | 90.7 | benchmarklist † | unverified |
| SWE-bench Pro, BFCL v4, GAIA, BrowseComp | not found | | |

### Indic scores for Gemma 4 (the "published somewhere" answer)

**A. [NVIDIA + AI4Bharat, "Scaling Synthetic Pre-training Data and Evaluation for Indic LLMs"](https://arxiv.org/html/2610.26006), Table 6.4, zero-shot †** ([PDF](https://huggingface.co/datasets/nvidia/nemotron-indic-pretraining-report))

| Benchmark | Gemma-4-31B-it | Gemma-4-26B-it | Sarvam-105B | Sarvam-30B | Nemotron-3.5-Super-120B |
|---|---|---|---|---|---|
| MILU 1.5 | 87.63 | 85.61 | 84.35 | 74.67 | 90.09 |
| IndicQuest-v2 En / Indic | 65.43 / 61.78 | 62.63 / 57.57 | 59.26 / 51.19 | 45.81 / 36.58 | 73.87 / 66.40 |
| Indic GPQA Diamond | 84.37 | 79.80 | 72.45 | 59.71 | 88.23 |
| Indic AIME 2026 (pass@4) | 94.44 | 93.33 | 94.44 | 90.83 | 95.28 |
| Indic JEEBench P / C / M | 90.9 / 85.0 / 95.9 | 87.7 / 81.6 / 92.2 | 66.6 / 66.6 / 74.0 | 63.5 / 55.6 / 70.9 | 81.1 / 76.4 / 88.5 |
| Indic HumanEval / MBPP | 99.70 / 85.88 | 99.19 / 85.32 | 97.21 / 85.12 | 93.34 / 79.25 | 97.87 / 88.43 |
| Indic IFEval, prompt-strict | 84.96 | 83.32 | 82.90 | 45.45 | 61.14 |
| IN22-Gen En→Indic / Indic→En (chrF++) | 49.67 / 64.56 | 48.68 / 63.03 | 47.05 / 59.22 | 17.15 / 34.41 | 42.99 / 63.41 |
| IndiVibe, fluency | 80.3 | 74.4 | 80.1 | 60.6 | 49.5 |

Caveats: this is a vendor report, many benchmarks are translations, chat scores use an LLM judge, and I did not see per-language values.

**B. [L3Cube-IndicQuest v2](https://arxiv.org/html/2608.15535), judge accuracy, Gemma 4 31B †** (judge is Gemma 3 12B)

| En | Hi | As | Te | Or | Mr | Gu | Sa | Bn | Ta |
|---|---|---|---|---|---|---|---|---|---|
| 62.2 | 66.9 | 62.3 | 61.4 | 61.2 | 60.7 | 58.1 | 59.1 | 58.8 | 56.9 |

Sarvam-30B ranges from 33.2 to 48.7 on the same set. Source B disagrees with source A on Sarvam-30B and Gemma by judge and protocol, so never mix the two.

**C. MILU v1, 5-shot log-likelihood** ([NeMo Gym PR #3589](https://github.com/NVIDIA-NeMo/Gym/pull/3589) †): base gemma-4-31B scores 75.60 and base 26B-A4B scores 66.65. A reviewer noted the harness commit does not resolve.

**D. [VakyArth](https://arxiv.org/html/2609.01788v1) (Indic pragmatics):** Gemma-4-31B is reported strongest overall (MCQ 0.86).

I found no Gemma 4 scores on Belebele, FLORES-200, IndicGenBench or Global-MMLU per language. Running these yourself would be new data.

## 2. Indic and India-perspective benchmarks

Type key: **P** = perspective/values, **K** = India knowledge, **L** = language skill, **B** = bias/safety. Contamination risk is my judgement unless a source is cited.

### 2a. Directly about India's perspective, values or society

| Benchmark | Size / languages | Licence, date | Type | Notes |
|---|---|---|---|---|
| WVS map + GlobalOpinionQA India vs US, as used in [Fluent but Foreign](https://arxiv.org/html/2505.21548v3) | 94 India/US-divergent questions; 10 WVS items | licence unverified; 2025–26 | **P** | Closest thing to a "whose worldview" metric |
| [INDICA](https://huggingface.co/datasets/Sangmitra-06/INDICA) ([paper](https://arxiv.org/html/2601.15550)) | 515 questions, 1,630 region-specific answers, 5 regions, English | CC-BY-4.0, 2026 | **P/K** | Only 39.4% of questions agree across all regions; models over-pick North and Central |
| [Indic-Bias](https://huggingface.co/datasets/ai4bharat/Indic-Bias) ([paper](https://arxiv.org/html/2506.23111)) | 85 identity groups, 20,000 templates | gated, licence unverified, 2025 | **B** | Caste, religion, region, tribe |
| [IndiBias](https://github.com/sahoonihar/IndiBias) | 800 sentence pairs + 300 tuples, En/Hi | licence unverified, NAACL 2024 | **B** | Adapted from CrowS-Pairs |
| [BharatBBQ](https://huggingface.co/datasets/aditya20t/BharatBBQ) | 8 languages | MIT, 2025 | **B** | QA-style bias |
| [IndicSafe](https://huggingface.co/datasets/ppattnay/IndicSafe) | 6,000 prompts, 500 × 12 languages | CC-BY-NC-4.0, 2026 | **B** | Card read only, no data pulled |
| [Inspect India Evals](https://arxiv.org/abs/2607.25375) | framework, 6 benchmarks | Jul 2026 | B/K/L | Built on UK AISI Inspect |

Also seen but not examined: [RupeeBias](https://arxiv.org/abs/2609.31245) (economic advice bias).

### 2b. India knowledge and culture

| Benchmark | Size / languages | Licence, date | Type | Contamination and notes |
|---|---|---|---|---|
| [MILU](https://huggingface.co/datasets/ai4bharat/MILU) ([paper](https://arxiv.org/abs/2411.02538)) | 79,608 test MCQ; 10 Indic + English; 41 subjects | CC-BY-4.0, gated, Nov 2024 | K+L | **High**: public exam papers. Hindi is mostly native (115 of 14,837 translated); Punjabi is mostly translated |
| [MILU-1.5](https://huggingface.co/datasets/ai4bharat/MILU-1.5) | 76,575 test | CC-BY-4.0, Sep 2026 | K+L | 3,851 defective items removed; wrong answer keys remain (card) |
| [IndicQuest v2](https://huggingface.co/datasets/l3cube-pune/IndicQuest-v2) | 3,471 × 20 languages | CC-BY-4.0, Aug 2026 | K+L | Short answer, needs judge; curriculum facts, so medium-high |
| [SANSKRITI](https://huggingface.co/datasets/13ari/Sanskriti) ([paper](https://arxiv.org/abs/2506.15355)) | 21,853 QA, English, 28 states + 8 UTs | CC0, Jun 2025 | K | **High**: built from Wikipedia, Holidify, Times of India |
| [DOSA](https://github.com/microsoft/DOSA) | 615 social artifacts, 19 subcultures, 260 participants | licence unverified, LREC-COLING 2024 | K | Participatory collection, lower risk; artifacts, not stereotypes |
| [BhashaBench V1](https://arxiv.org/html/2510.25409) | 74,166 QA (52,494 En, 21,672 Hi): agriculture, law, finance, Ayurveda | CC-BY-4.0 (legal card), gated, Oct 2025 | K | High: exam papers; by BharatGen, so not neutral for Param models |
| [IL-TUR](https://huggingface.co/datasets/Exploration-Lab/IL-TUR) | 8 legal tasks, English + 9 Indic | CC-BY-NC-SA-4.0, gated, 2023 | K | Non-commercial |
| [IndiaFinBench](https://arxiv.org/abs/2604.19298) | SEBI/RBI QA | Apr 2026 | K | Size and licence unverified |
| [CulturalBench](https://huggingface.co/datasets/kellycyy/CulturalBench) | 1,227 Q, 45 regions | CC-BY-4.0, 2024 | K | India slice is tiny (46 items used in Fluent but Foreign) |
| [BLEnD](https://huggingface.co/datasets/uilab/BLEnD) | 52.6k QA, originally 16 regions/13 languages | CC-BY-SA-4.0, 2024, extended 2026 | K | Original India coverage is Assam only |
| [INCLUDE](https://huggingface.co/datasets/CohereLabs/include-base-44) | 22,637 MCQ, 44 languages incl. bn, hi, ml, ne, ta, te, ur | Apache-2.0, 2024 | K+L | Local exams |
| [Global-MMLU](https://huggingface.co/datasets/CohereLabs/Global-MMLU) ([paper](https://arxiv.org/abs/2412.03304)) | 42 languages incl. hi, bn, te, ne; 14,042 test each | Apache-2.0, Dec 2024 | L | **The "culturally sensitive" split is not India-specific**: it marks culture-dependent MMLU items, mostly Western (792 of 2,850 annotated) |
| [JEEBench](https://huggingface.co/datasets/daman1209arora/jeebench) | JEE Advanced STEM (about 515, from memory) | MIT, 2023 | reasoning | Old, high risk; tests STEM, not perspective |
| [IndicEval](https://arxiv.org/abs/2602.16467) | UPSC/JEE/NEET, En+Hi | Feb 2026 | K | Availability unverified |
| [ParamBench](https://arxiv.org/abs/2508.16185), [IndicParam](https://arxiv.org/abs/2512.00333) | graduate Hindi; 11 languages | 2025 | K+L | IndicParam has BharatGen authors |

### 2c. Language skill (no India worldview)

| Benchmark | Size / languages | Licence, date | Notes |
|---|---|---|---|
| [IndicGenBench](https://arxiv.org/html/2404.16816) | 5 generation tasks, 29 languages (e.g. 500 test items for CrossSum) | XorQA MIT; Flores CC-BY-SA-4.0; Apr 2024 | Human translations of public sets |
| [Belebele](https://huggingface.co/datasets/facebook/belebele) | 122 variants incl. romanized; 900 Q each (from memory) | CC-BY-SA-4.0, 2023 | Reading comprehension on FLORES passages |
| [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) | 242 variants | CC-BY-SA-4.0, gated | Translation; long public, high risk |
| [IN22-Gen](https://huggingface.co/datasets/ai4bharat/IN22-Gen) / [IN22-Conv](https://huggingface.co/datasets/ai4bharat/IN22-Conv) | 1,024 / 1,503 sentences, 22 languages | CC-BY-4.0, gated, 2023 | Translation with India-centric content |
| [IndicXTREME](https://aclanthology.org/2023.acl-long.693) | 9 NLU tasks, 105 eval sets, up to 20 languages | licence unverified, 2022–23 | IndicXNLI is machine-translated XNLI |
| [IndicQA](https://huggingface.co/datasets/ai4bharat/IndicQA) | 11 languages | CC-BY-4.0, 2024 | Extractive QA |
| [indic-mmlu-pro](https://huggingface.co/datasets/ai4bharat/indic-mmlu-pro) | 12,032 × 14 languages, native + romanized | MIT, 2026 | Translated Western content; [a different IndicMMLU-Pro](https://arxiv.org/abs/2501.15747) exists |
| [IndicIFEval](https://huggingface.co/datasets/ai4bharat/IndicIFEval) | 14 languages, about 800 per language | CC-BY-4.0, Feb 2026 | Rule-checkable, no judge needed |
| [IndiVibe](https://www.sarvam.ai/blogs/sarvam-30b-105b) | 110 prompts → 22 languages | public availability unverified | LLM-judged chat |

- **[Indic-LLM-Eval-Suite](https://ai4bharat.github.io/indic-llm-eval-suite-blog/)** (AI4Bharat + NVIDIA, Oct 2026; [collection](https://huggingface.co/collections/ai4bharat/indic-llm-eval-suite), [code](https://github.com/AI4Bharat/indic-llm-eval-suite)) bundles most of the above and is the obvious harness to reuse.
- **[Pariksha](https://arxiv.org/abs/2406.15053)** (Microsoft Research India) is an evaluation-method study: human and LLM judges agree well on pairwise choices, less on direct scoring.
- **BharatBench** appears on [Krutrim-2's card](https://huggingface.co/krutrim-ai-labs/Krutrim-2-instruct) as a 7-task suite; I found no public dataset.

## 3. Coding and agentic benchmarks for a 40B model

| Benchmark | What / size | Contamination resistance | Gemma 4 31B | Advice |
|---|---|---|---|---|
| [SWE-bench Pro](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro) ([paper](https://arxiv.org/abs/2509.16941)) | Originally 1,865 tasks; V2 (22 Sep 2026) is 642 public tasks | Better, not immune; has held-out and commercial splits | not found | **Headline** |
| [SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench) | Continuously mined GitHub tasks, CC-BY-4.0 | **Time-split** | 41.6 (unverified) | **Headline** |
| [SWE-bench-Live](https://arxiv.org/html/2505.23419v2) | 1,319 initial tasks, updating | **Time-split** | not found | Optional |
| SWE-bench Verified | 500 tasks | Contaminated | 53.9 (subset) | Report for comparability only |
| [LiveCodeBench](https://huggingface.co/datasets/livecodebench/code_generation_lite) | v5: 880 problems to Jan 2025; v6: 1,055 to Apr 2025 (secondary source) | Time-split **only if you filter by date** | 80.0 | Report full v6 and post-cutoff slice |
| [Terminal-Bench 2.0/2.1](https://www.tbench.ai) (link not fetched) | 89 terminal tasks (2.1) | Public tasks | 39.3 / 43.4 | **Headline** |
| [Terminal-Bench 4.0](https://snorkel.ai/leaderboard/terminal-bench-4-0/) | Aug 2026 | Newer | not found | Leaderboards disagree |
| τ² / [τ³](https://github.com/sierra-research/tau2-bench) (link not fetched) | Tool use with simulated user; τ³ banking has 97 tasks | Public | τ² 76.9 | **Headline** |
| [BFCL v4](https://gorilla.cs.berkeley.edu/leaderboard.html) | Function calling | Public; [Epoch rates it "Flawed"](https://epoch.ai/benchmarks/berkeley-function-calling-leaderboard/review) | not found | Secondary |
| [HLE](https://huggingface.co/datasets/cais/hle) | 2,500 expert Q, MIT, gated | Held-out questions; [Epoch: 22 of 48 audited had errors](https://epoch.ai/benchmarks/hle/review) | 19.5 / 26.5 | Knowledge, not really agentic |
| [GAIA](https://arxiv.org/abs/2311.12983) | 466 Q, 300 answers withheld | Partly held out | not found | Good with tools |
| [BrowseComp](https://arxiv.org/abs/2508.06600) / BrowseComp-Plus | 1,266 Q; Plus uses a fixed ~100K corpus (830 Q per project page) | Plus is reproducible | not found | Use Plus |
| GDPval | 220 public tasks, 44 occupations | Privately authored | GDPval-AA Elo 814 (unverified) | Expensive to grade |

- **What OpenAI reports:** [GPT-5.5](https://openai.com/index/introducing-gpt-5-5/) (Apr 2026) lists Terminal-Bench 2.0, GDPval, OSWorld-Verified and Toolathlon. GPT-6 Astra (Sep 2026) is reported by [secondary coverage](https://officechai.com/ai/gpt-6-astra-benchmarks/) with Terminal-Bench 4.0; unverified.
- **Cutoff trap:** Gemma 4's cutoff is January 2025, so most LiveCodeBench v6 problems predate it. AIME 2026 postdates it.

## 4. Indic-focused open models

| Model | Size | Vocab | Training tokens | Published scores |
|---|---|---|---|---|
| [Sarvam-30B](https://huggingface.co/sarvamai/sarvam-30b) | MoE, 2.4B active | 262,144 | 16T ([blog](https://www.sarvam.ai/blogs/sarvam-30b-105b)) | MILU 76.8; MMLU-Pro 80.0; LCB v6 70.0; GPQA 66.5; SWE-V 34.0; τ² 45.7; BrowseComp 35.5 |
| [Sarvam-105B](https://huggingface.co/sarvamai/sarvam-105b) | MoE, 10.3B active | 262,144 | 12T | MMLU-Pro 81.7; LCB v6 71.7; GPQA 78.7; SWE-V 45.0; τ² 68.3; BrowseComp 49.5 |
| [Sarvam-M](https://huggingface.co/sarvamai/sarvam-m) | 24B, post-trained Mistral Small 3.1 | unchecked | post-training only | "+20% average on Indian benchmarks" over base |
| [Krutrim-2](https://huggingface.co/krutrim-ai-labs/Krutrim-2-instruct) | 12B, Mistral-NeMo architecture | 131,072 | not found | BharatBench top-3 on 5 of 7 (self-reported) |
| [Param2-17B](https://huggingface.co/bharatgenai/Param2-17B-A2.4B-Thinking) | MoE, 2.4B active | unverified | ~22.6T ([recipe](https://recipes.vllm.ai/bharatgenai/Param2-17B-A2.4B-Thinking)) | no numbers retrieved; non-commercial licence |
| [Param-1](https://arxiv.org/abs/2507.13390) | 2.9B, from scratch, 25% Indic | unverified | unverified | not retrieved |
| [Nanda-10B](https://arxiv.org/html/2504.06011v1) † | Llama-3 8B extended | 153,856 | 65B Hindi tokens | MMLU-hi 43.0 |
| [Airavata](https://arxiv.org/abs/2401.15006) | 7B on OpenHathi | unverified | instruction tuning only | MMLU-hi 30.4 (from Nanda paper) |
| [Gnani-Evon 30B](https://arxiv.org/abs/2610.15371) | Nemotron-3-Nano adapted | 131,072 → 163,072 | not retrieved | +5.2 Indic aggregate, −1.7 English vs start |
| [CoRover BharatGPT-3B](https://huggingface.co/CoRover/BharatGPT-3B-Indic) | 3B, gated | unverified | unverified | nothing verified |

The MILU figures on model cards use different protocols from MILU-1.5 above, and Sarvam's cards compare against Gemma 3, not Gemma 4.

## 5. Measuring and reducing Western-centric views

### Measurement

- **[Fluent but Foreign](https://arxiv.org/html/2505.21548v3) †** is the key paper for this project.
  - Under default prompting, the US is closer to India on the values map than any Indic model is.
  - Sarvam-M, Krutrim-2 and Nanda lean significantly toward the US on opinions.
  - Models score 16.1 points higher on US cultural questions than Indian ones.
  - Demographic prompting and Hindi prompting help only modestly, and regional fine-tuning did not reliably help.
  - The authors propose, but do not test, native community-written corpora.
- **[GlobalOpinionQA](https://proceedings.colm.cc/paper_files/paper/2025/hash/167cc322c0aec8e91be49a323281c962-Abstract-Conference.html)** measures whose national opinion distribution a model matches.
- **[Break the Checkbox](https://arxiv.org/html/2502.08045v2):** multiple-choice tests misjudge cultural alignment, so add open-ended probes and shuffle option order.
- **[Unintended Impacts of Alignment](https://arxiv.org/abs/2402.15018):** RLHF and DPO can shift dialect performance and opinion representation, so measure before and after.

### Methods and recipes

| Approach | Method | Lesson |
|---|---|---|
| [Swallow (Japan)](https://arxiv.org/html/2404.17790) | Vocabulary extension + continued pretraining | Japanese scores rose with data up to 100B tokens |
| [SEA-LION](https://arxiv.org/abs/2504.05747) | Continued pretraining → SFT → alignment → merging | [v4](https://deepmind.google/models/gemma/gemmaverse/sea-lion-v4/) builds on Gemma 3 27B with heavy synthetic SFT and uses SEA-HELM |
| [CultureLLM](https://arxiv.org/html/2402.10946) | 50 WVS seed items + augmentation, then fine-tune | Cheap, but optimising on WVS means you cannot also evaluate on it |
| [UPDESH](https://arxiv.org/html/2509.21294) | 9.5M bottom-up synthetic instructions from Indic Wikipedia, 13 languages | Grounded native generation complements translation |
| [NVIDIA Indic pretraining](https://arxiv.org/html/2610.26006) † | ~2.83T Indic tokens over 22 languages; 10/20/30% share study at 200B tokens | Indic mean rose 45.5 → 63.1 / 64.6 / 65.6, with diminishing returns |
| [Sarvam](https://www.sarvam.ai/blogs/sarvam-30b-105b) † | Large Indic share, India-specific safety taxonomy, model spec, GRPO with rubrics | Share of Indic tokens is not disclosed |
| [Gnani-Evon](https://arxiv.org/abs/2610.15371) | RL on verifiable tasks | English answers to Indic questions rose from 8.7% to 91.7%: **reward the answer language** |
| Preference methods | [Steerable cultural preference optimisation](https://arxiv.org/abs/2606.18606), [consensus-driven PO](https://arxiv.org/abs/2605.12515), [Multilingual Alignment Prism](https://arxiv.org/abs/2406.18682) | Abstracts only; none is India-specific |

## 6. Suggested scoreboard (my recommendation)

1. **Beat Gemma 4 31B on its own table:** MMLU-Pro, MMMLU, GPQA, AIME 2026, LiveCodeBench v6 (plus post-cutoff slice), τ², HLE.
2. **Indic:** MILU-1.5, IndicQuest v2, IndicIFEval, IN22, Indic GPQA and JEEBench through Indic-LLM-Eval-Suite, using the Table 6.4 numbers as targets.
3. **Agentic:** SWE-bench Pro, SWE-rebench, Terminal-Bench 2.1, τ³; report SWE-bench Verified only for comparability.
4. **India perspective (the original part):** an "India Perspective Index" made of GlobalOpinionQA India−US differential, INDICA regional balance and Indic-Bias/BharatBBQ, plus a small private, freshly written set. No training data may come from these.

## Still open

- **Per-language and size checks:** per-language MILU for Gemma 4; BharatBBQ, ParamBench and IndiaFinBench sizes; Belebele and JEEBench counts (from memory).
- **Licences:** IndiBias, Indic-Bias, DOSA, IndicXTREME.
- **Gated datasets:** I could not open the MILU, IN22, IL-TUR or Indic-Bias data, or the Param, Airavata and Param2 cards. Someone with access must accept the terms. I requested nothing.
- **Before publishing:** recheck every † table against its PDF, especially Table 6.4 of the NVIDIA report.