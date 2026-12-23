<!-- Research note compiled 22 Dec 2026: synthetic-data recipes from Hugging Face playbooks (Smol Training Playbook, SmolLM2/3, FineWeb-Edu, Cosmopedia, FinePhrase), Nemotron-CC, Nemotron Nano 2, Nemotron Indic, WRAP, BeyondWeb, REWIRE, BhashaKritika, UPDESH; generators and System-1 decision models. Numbers marked published vs estimate; summarised fetches flagged. -->

**Synthetic data for an India-first recipe: what the primary sources say (researched 22 Dec 2026; no datasets or models downloaded)**

## 0. Read first: four corrections to the framing

1. **"JAP, Laya, CLM" are most likely Jev, Laya and CLM.** All three are "System One" decision models. They return a label or probability and write no text. This is my inference from the names; my brief pointed at LCM, JEPA and diffusion instead.
   - They can route, filter and judge. **They cannot generate synthetic data.**
   - The generator must be a generative LLM. It does not need to be a reasoning ("System 2") model.
   - [Jev](https://www.truefoundry.com/blog/typesafe-ai-jev): hosted, closed, paid. Another source reports $0.042 per M input tokens, so it breaks the $0 rule.
   - [Laya](https://huggingface.co/convaiinnovations/laya-multilingual): Apache 2.0, 322M. Its language tags include hi, bn, ta, te, kn, ml and ur, but **I saw no mr, gu, pa or or**.
   - [CLM-v0.1-8B](https://huggingface.co/Contrastive-LM/CLM-v0.1-8B): Apache 2.0, **English only**, "No generation".
2. **The Indic report's 10/20/30% is the Indic share of continued-pretraining tokens, not a synthetic share.**
3. **The Indic report does not analyse translationese.** The term appears only in its references.
4. **FinePhrase's "generator size does not matter past 1B" was measured in English only.** BeyondWeb still saw gains from 1B to 3B.

## 1. Recipe cards (all numbers published unless marked)

**Smol Training Playbook** ([space](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook))
- Ablations: 1B Llama-3.2 on 45B tokens for the main setup; data ablations on 3B at 50B and 100B tokens.
- Annealing test: checkpoint at ~7T, then 50B tokens of 40% baseline mix + 60% candidate.
- Evals: cloze scoring, 1,000 questions per benchmark. A task must be monotonic, low-noise, above random and rank-consistent. Extra seeds only "if you have enough compute".
- At small scale, a change that hurts can be ruled out; one that helps needs enough tokens. Very small models may not absorb many languages, so data ablations can mislead.

**SmolLM2** ([2502.02737](https://arxiv.org/abs/2502.02737))
- Ablations: 1.7B model, 350B tokens per web dataset. Math: anneal from 3T, 60B candidate + 40B base.
- Web mix 60/40 FineWeb-Edu/DCLM, later 40/60. Final decay adds 0.08% OpenWebMath and 0.02% AugGSM8K.
- FineMath: Llama-3.1-70B labels, classifier, keep scores 4–5, 13-gram decontamination.
- SFT synthetic: Llama-3.1-405B (MagPie-Ultra); Qwen2.5-72B with personas (constraint, rewrite, summarise).

**SmolLM3** ([blog](https://huggingface.co/blog/smollm3))

| Stage | Tokens | Web (12% multilingual) | Code | Math |
|---|---|---|---|---|
| 1 | 0–8T | 85 | 12 | 3 |
| 2 | 8–10T | 75 | 15 | 10 (includes MegaMath Qwen Q&A and synthetic rewrites) |
| 3 (decay) | 10–11.1T | 63 | 24 | 13 (plus reasoning data) |

- SFT reasoning data came from Qwen3-32B in thinking mode. [SmolTalk2](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2) holds these splits.

**FineWeb-Edu classifier** ([card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu))
- Llama3-70B scored 500k pages 0–5 (additive prompt). A regression head was fine-tuned on snowflake-arctic-embed-m.
- Threshold 3, F1 82%. An LLM jury did worse than Llama3 alone.
- The embedder is English; do not reuse it for Indic.

**Multilingual quality scoring** ([JQL 2505.22232](https://arxiv.org/abs/2505.22232), [2502.10361](https://arxiv.org/abs/2502.10361))
- JQL: Gemma-3-27B, Mistral-3.1-24B and Llama-3.3-70B labels; frozen Arctic-Embed v2 + small MLP head; 35 European languages. Indic was not tested.
- The 3B labeller was much worse than the larger ones.
- FineWeb2 model filtering (1B model, 70–119B tokens): matched baseline MMLU with 15% of tokens.

**Cosmopedia** ([blog](https://huggingface.co/blog/cosmopedia))
- Mixtral-8x7B, 30M samples, 25B tokens.
- 145 topic clusters (112 kept); 4 audiences × 3 formats; explicit instructions were needed to avoid duplicates.
- Decontamination: 10-gram match, drop if matched ratio > 0.5.

**Synthetic Data Playbook / FinePhrase** ([2604.13977](https://arxiv.org/abs/2604.13977), [prompts](https://huggingface.co/datasets/HuggingFaceFW/finephrase), [space](https://huggingface.co/spaces/HuggingFaceFW/finephrase)) — the closest thing to our ablation
- Setup: 1.2B models, 21B tokens, 50/50 synthetic/original, 12 English benchmarks.
- Generator SmolLM2-1.7B-Instruct, temperature 1.0, max 2,048 tokens, no system prompt, source FineWeb-Edu.
- Four one-paragraph prompts: FAQ, math problem, table + one QA, tutorial.
- Macro score: DCLM 13.77; Diverse QA 14.58; math +1.54, table +1.06, FAQ +0.68, tutorial +0.53 over DCLM. Final FinePhrase-Table 17.18.
- Extract Knowledge (11.81), Distill, Wikipedia and Knowledge List (~13.1) fell **below** DCLM.
- Mixed beats synthetic-only. Synthetic formats lose on HellaSwag and PIQA.
- Output diversity mattered more than format consistency. A high-quality mix-in mattered more than source quality.

**WRAP** ([2401.16380](https://arxiv.org/abs/2401.16380))
- Mistral-7B rephrases C4 in four styles (easy, Wikipedia-like, terse/hard, Q&A). Real:synthetic 1:1.
- About 3× faster pretraining and >10% better perplexity.

**Nemotron-CC** ([2412.02595](https://arxiv.org/abs/2412.02595))
- Classifiers: two arctic-embed-m heads (labels from Mixtral-8x22B and Nemotron-340B) plus DCLM fastText. Each gives 20 buckets of 5%; take the max. Buckets were grouped into 5 levels by annealing each (8B at 70% trained, 50B tokens, 34% bucket).
- Generator Mistral-NeMo-12B-Instruct, top-p 0.9, temperature 0.5.
- **Low quality** → Wikipedia-style rephrase. **High quality** → diverse QA, distill, extract knowledge, knowledge list. Medium is not used.
- Chunk limits: Wiki 512, Distill 2000, Extract 1400, QA and list 1000 tokens.
- Post-processing: drop incomplete and <50-token outputs; strip bold, quotes and "Here is…" prefixes; append QA pairs to the source segment.
- Results (8B, 1T tokens, 10-task average): low-quality base 52.5 → with rephrases 54.0 (MMLU fell 48.2 → 47.1). High-quality repeated 55.8 → half the repeats swapped for synthetic 56.7.

**Nemotron Nano 2** ([2508.14444](https://arxiv.org/abs/2508.14444)) — multilingual ablation
- 1B checkpoint + 100B tokens, 50% multilingual. Global-MMLU: FineWeb2 35.1, Common Crawl 37.0, diverse QA generated from Wikipedia 42.1, **diverse QA translated from English 47.0**. No Indic languages.
- Translator was Qwen3-30B-A3B.

**Nemotron Indic** ([2610.26006](https://arxiv.org/abs/2610.26006), [CC set](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Indic-CC-v1) gated, [Specialized set](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Indic-Specialized-v1) open)
- 2.83T tokens. It is translation only; no native generation. About 40% of the source is diverse QA.
- Top 12 languages: Gemma-4-31B translates (reasoning off, temperature 1.0, top-p 0.95), then judges 0–100 (MQM-style). Below 75 is rewritten and re-judged.
- Other 10 languages: Bodhan-MT + Gemma judge, no rewrite.
- Romanized text is transliterated from the native translation.
- Humans accepted 73.1% of auto-accepted items (**26.9% false accepts**). The same model translates and judges, which the authors flag.
- Effect (continued pretraining of Nemotron Nano, 100B tokens, 45% Indic): public baseline → +synthetic native: MILU 63.2 → 64.5, MMLU-Pro 40.2 → 41.8, ARC-C 84.2 → 87.6, GSM8K 67.7 → 75.7. One run each.
- Indic share at 200B (mean of 4 Indic benchmarks): base 45.5; 10% 63.1; 20% 64.6; 30% 65.6. English math dropped slightly.

**BeyondWeb** ([2508.10975](https://arxiv.org/abs/2508.10975))
- Ablations: 1B model, 20B tokens, 50:50.
- Rephrase 50.4; naive continuation 46.2; 2× repetition 45.5.
- Generator size (Llama 1B/3B/8B): 47.3 / 48.8 / 49.2.

**REWIRE** ([2506.04689](https://arxiv.org/abs/2506.04689))
- Llama-3.3-70B critiques and plans, then rewrites; a fastText filter keeps the top 10%. Mix about 1:1.
- +1.0 / 1.3 / 2.5 points at 1B / 3B / 7B.

**BhashaKritika** ([2511.10338](https://arxiv.org/abs/2511.10338)) — 540B tokens, 10 Indic languages
- Five methods: document-grounded, persona, math textbook from solved pairs, Wikipedia-topic retrieval, translated Cosmopedia.
- Generators: Gemma-3, Krutrim-2, Llama-3.3-70B; Sarvam-Translate for translation.
- Filters: language/script ID, length ~100–2,500 words, repetition, 5-gram KenLM perplexity (80th percentile), fastText classifier.
- English instructions usually gave fewer discards than Indic-language instructions.
- 1B results: roughly on par with web data, mixed.

**UPDESH** ([2509.21294](https://arxiv.org/abs/2509.21294)) — instruction data, not pretraining
- Reasoning set: Llama-3.1-405B translation. Generative set: Qwen3-235B grounded in Indian-culture Wikipedia pages.
- Filters: IndicLID ≥ 0.75, word repetition ≤ 0.75.

**Translationese** ([2403.13638](https://arxiv.org/abs/2403.13638); hi, gu, mr; models ≤ ~1B for most runs)
- Unfiltered translated text trails native. Small-LM perplexity filtering closes most of the gap; adding ~10% native data helps.

**Model collapse**
- [2404.01413](https://arxiv.org/abs/2404.01413): replacing real data collapses; accumulating real + synthetic does not (tiny LMs).
- [2510.05133](https://arxiv.org/abs/2510.05133): stable to 20% synthetic, faster decline beyond 30%. This is iterative fine-tuning, not pretraining.
- Shumailov 2024 is the usual citation; I did not re-read it.

## 2. Generators: fast instruct or reasoning?

| Task | What the pipelines used |
|---|---|
| Rephrase and QA | Non-reasoning instruct: SmolLM2-1.7B, Mistral-7B, NeMo-12B, Mixtral-8x7B, 7–14B models. REWIRE uses 70B with a think-then-write prompt. |
| Translation | Instruct or MT models; reasoning off (Nemotron Indic). |
| Math, code, reasoning traces | Reasoning models (Qwen3 thinking, DeepSeek-R1, QwQ) in SmolLM3 and Nemotron Nano 2. |

**Other model families**
- **Diffusion:** I found no use for synthetic pretraining text. One code-repair paper generates data with diffusion ([2508.11110](https://arxiv.org/abs/2508.11110)).
  - [DiffusionGemma 26B A4B](https://huggingface.co/google/diffusiongemma-26B-A4B-it): open, Apache 2.0, community GGUFs. MMMLU 76.3 vs 78.0 for ordinary Gemma 4 without thinking. No Indic result found; Mac runtime support unverified.
  - [LLaDA-8B](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct): MIT; no Indic claim found.
  - Mercury, Gemini Diffusion and Dream: not checked.
- **Large Concept Model:** [repo](https://github.com/facebookresearch/large_concept_model) is MIT code; no released LCM weights found. No synthetic-data use found.
- **JEPA** ([LLM-JEPA](https://arxiv.org/abs/2509.14252)): a training objective; no data-generation use found.

## 3. Local generators (32 GB Mac)

| Model | Q4 size | Licence on outputs | Indic evidence |
|---|---|---|---|
| Gemma-4-31B | 18.3 GB | Apache 2.0; no output clause seen | Best in [the Indic report](https://arxiv.org/abs/2610.26006): MILU 87.6, WMT24++ Indic chrF 50.8 |
| Gemma-4-12B | 7.1 GB | Apache 2.0 | Translation chrF++ 48.7 on the 12 main languages, **10.5 on 6 low-resource** (plain text) |
| Gemma-4-E4B | ~5 GB (estimate) | Apache 2.0 | None seen |
| Sarvam-30B | ~19.6 GB ([official GGUF](https://huggingface.co/sarvamai/sarvam-30b-gguf)) | Apache 2.0 | Card claims leading Indic results for its size; the report measured MILU 74.7, chrF 16.4. Template accepts thinking off. llama.cpp support for its MoE is unverified. |
| IndicTrans2 200M | tiny | MIT, gated (auto) | Translation only. The 1B version scored 53.8 on 12 main languages vs Gemma-4-31B's ~50; 200M not measured there |
| Qwen 3.5/3.6 | 9B, 27B fit | Apache 2.0 | Not checked for Indic generation |
| Llama 3.x | — | A distributed model trained on outputs must start its name with "Llama" | — |
| Gemma 3 | — | [Terms](https://gemma.ai/resources/terms/) count models trained on its outputs to perform similarly as "Model Derivatives" — **avoid** | — |
| Sarvam-Translate | 4B | **GPL-3.0**, Gemma-3 based — avoid | — |

## 4. Replicable at our scale (my proposal; effects are estimates, not predictions from the sources)

**Protocol**
- 92M model, 100M tokens per run. Default synthetic share 30% (30M tokens).
- Always **add to** natural data; never train synthetic-only except as a diagnostic.
- Generate each pool once and reuse it across at least 3 seeds. Define noise as the seed-to-seed spread of the control.
- Evaluate only on held-out **natural** Indic text: per-language loss, plus [MultiBLiMP](https://huggingface.co/datasets/jumelet/multiblimp) (of the Indic set it has ben, guj, hin, mar, tam, urd, san).
- Expect MILU and most multiple-choice tasks to be near random at this size (estimate).
- To stretch the budget: train one 70M base, then anneal each arm for 30M tokens with 60% candidate (18M synthetic).

**Arms, in order**

| # | Seed data | Generator and transformation | Filter | Share | Expected effect (estimate) |
|---|---|---|---|---|---|
| A0 | Filtered natural Indic | None. Two controls: (a) more fresh natural text, (b) repeated high-quality seed | Same as other arms | 30% | Baseline and noise floor; (b) separates "synthetic helps" from "repetition hurts" |
| A1 | English high-quality (FineWeb-Edu style) | IndicTrans2 200M, sentence-wise translation; or the open Nemotron Specialized set at zero generation cost | LID, length, repetition, perplexity; drop broken numbers | 30% | Likeliest knowledge gain; may hurt native-text loss |
| A2 | **Low**-quality native docs | Gemma-4-E4B, Wikipedia-style rephrase (Nemotron-CC prompt 5), 512-token chunks | LID, ≥50 tokens, strip prefixes, repetition | 30% | Cleaner text; small gain |
| A3 | **High**-quality native docs (Wikipedia, top bucket) | Gemma-4-12B or E4B, diverse QA in the target language (prompt 1) | Above + LLM grounding check | 30% | QA gain (Nano 2 precedent); weak effect on loss |
| A4 | Same seeds as A3 | Same model, FinePhrase table + FAQ + tutorial prompts translated or written for Indic | Above + repeated-opening check | 30% | Tests whether the English format win transfers |
| A5 | A3 seeds | Same prompt on E4B vs 12B vs Sarvam-30B or Gemma-31B, small pools | Identical; report discard rate and cost per 1M kept tokens | 30% | Tests "small generator is enough" for Indic |
| A6 | A1 native output | Deterministic transliteration to Latin script | Script check | 10% of the native volume | Helps romanized eval only |
| A7 | Best arm so far | Share sweep 10 / 30 / 50% | — | sweep | Finds the point where natural-text loss worsens |

Persona or topic-grounded bottom-up generation (BhashaKritika, UPDESH) comes later: it relies on the generator's own facts, so risk is highest.

**Mac cost (assumed speeds, NOT measured; run a short pilot first)**

| Generator | Assumed batched tok/s | Hours per 10M tokens | 30M pool |
|---|---|---|---|
| IndicTrans2 200M | 500 | ~6 | ~17 h |
| E4B | 100 | ~28 | ~3.5 days |
| 12B | 40 | ~69 | ~9 days |
| 31B / Sarvam-30B | 10 | ~280 | ~35 days |

- So the Mac can do A1, A6 and pilots. E4B and 12B pools probably need Kaggle T4s or Modal.
- Guess for Modal: one L40S-class GPU running 12B in vLLM, about $6–15 per 30M pool. Check the live price and speed before committing.
- Token counts in the generator's tokenizer differ from the proxy's; budget in proxy tokens.

## 5. Recommended pipeline

1. **Seed intake:** language/script ID (IndicLID ≥ 0.75), heuristics, MinHash dedup. Decontaminate the **English seed before translation** and every output after (10–13-gram against all eval sets, per language).
2. **Quality scorer (System 1):**
   - Label a few thousand Indic docs 0–5 with Gemma-4 (FineWeb-Edu prompt).
   - Train a head on a frozen multilingual embedder (JQL recipe).
   - Check it against ~200 hand-labelled docs per main language.
   - Decision models are an alternative, not yet validated on Indic. In one [benchmark](https://arxiv.org/abs/2610.00346), a fine-tuned DeBERTa had the highest accuracy when task labels existed. In [another](https://arxiv.org/abs/2612.01182) (2 English datasets), a plain single-pass option readout from a 4–12B model selected as well as the large judge.
3. **Router (System 1):** score bucket + language + content type → rephrase (low), QA or structured format (high), translate (English seed), or keep as is. Laya can be tested here; fill the mr/gu/pa/or gap some other way.
4. **Generator (generative LLM, thinking off):** Gemma-4-E4B or 12B by default; IndicTrans2 for bulk translation. A reasoning model only if a later math or code arm is added.
5. **Deterministic filters:** language, script leakage, length, repetition, numbers preserved (my addition), prefix stripping, perplexity cutoff, dedup.
6. **Judge or verifier:** preferably **not the generator**. Hand-check ~100 samples per arm and language and report the false-accept rate.
7. **Mix:** accumulate with natural data, record provenance, fix shares before training.

## 6. Open items and limits
- **Not verified:** Mac speeds, Modal cost, Sarvam-30B and DiffusionGemma in llama.cpp, and Indic quality of E4B.
- **Summarised fetches:** numbers for the Indic report, BeyondWeb, Nano 2, UPDESH, BhashaKritika (partly), REWIRE and the translationese papers came through a page summariser. Re-check any number before publishing it.
- **Class resources and transcripts:** not reviewed. A keyword search of `<local path>` for Jev, Laya, CLM and "System 1 model" timed out and I stopped it. Its first pass listed several files as matches, but those hits are unconfirmed and may be noise.
- **Saved source texts** (may be cleared on reboot), in `<local scratch>`:
  - `<local scratch>`
  - `<local scratch>`
  - `<local scratch>`
  - `<local scratch>`