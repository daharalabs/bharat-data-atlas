<!-- Research note compiled 22 Dec 2026; numbers marked as published/measured/estimate inside. Verify † items before quoting. -->

**Bottom line:** do (a), (b) and (d) on the Mac, and the judge and most evaluation there too. Run the LM ablations (e) off the Mac: free on Kaggle, or about $12–21 on a rented 4090 for the 25-run design below (both speeds are unbenchmarked estimates). I launched no jobs, spent nothing and changed no config.

Tags: **[M]** measured, **[P]** published or list price, **[C]** community or third-party claim, **[E]** my estimate.

## 0. This Mac (read today)

| Item | Value [M] |
|---|---|
| Chip | Apple M6, `Mac18,1`, 12 CPU cores, 12 GPU cores, 32 GB, 167 GB free |
| GPU memory limit | `torch.mps.recommended_max_memory()` = 26.8 GB, default wired limit |
| Installed | torch 2.15.0, transformers 5.23.0, tokenizers 0.23.3, numpy 2.4.3, `llama-bench`, `llama-cli`, ollama |
| Not installed (in `<local path>`) | mlx, mlx-lm, datasketch, fasttext, datatrove, llama-cpp-python |
| Power | **`sleep 1` on AC**, so it can sleep after 1 idle minute |

M6 memory bandwidth is up to 170 GB/s ([Apple](https://support.apple.com/en-us/148300), [Macworld](https://www.macworld.com/article/3203946/m6-macbook-pro-guide-release-date-specs.html)).

## 1. Apple Silicon throughput

### Training
I found no published M6 training numbers, and no MLX-vs-MPS result for a 50–150M text model.

| Source | Setup | MLX | PyTorch MPS | Ratio |
|---|---|---|---|---|
| Your earlier runs [M] | M6, 92M, ~131K vocab | – | 4.1–5.4k tok/s | – |
| [khooeee/training-mlx-vs-mps](https://github.com/khooeee/training-mlx-vs-mps) [C] | M5 Air, Qwen3 0.6B, micro-batch 1, fp32 | 528 tok/s | 399 | 1.32× |
| same | bf16 | 1,655 | 673 | 2.46× |

- MLX can be materially faster, mainly in bf16. That is one author, one model, hand-written loops; don't carry the ratio over to your 92M model.
- MLX uses the M5-class Neural Accelerators on macOS 26.2+ ([Apple ML Research](https://machinelearning.apple.com/research/exploring-llms-mlx-m5)). The PyTorch 2.15 MPS notes don't mention them ([HF blog](https://huggingface.co/blog/mps-pytorch-2-15)).
- Published MLX training code:
  - [mlx-examples/transformer_lm](https://github.com/ml-explore/mlx-examples/tree/main/transformer_lm) is a from-scratch toy on Penn Treebank, with no speed figures.
  - [mlx-lm](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/LORA.md) does LoRA, DoRA and full fine-tuning of existing models. Its docs don't cover training from random init.
- **Recommendation:** keep PyTorch for (e), so one codebase runs on MPS and CUDA. Use MLX only if a 30-minute benchmark shows 1.5× or better and you will run ablations locally.

### Inference
| Model on M6 | Prompt tok/s | Generation tok/s | Tag |
|---|---|---|---|
| LLaMA-2 7B Q4_0, 12-core GPU, llama.cpp | 989 | 35.7 | [M] by the community ([#4167](https://github.com/ggml-org/llama.cpp/discussions/4167)) |
| same, Q8_0 | 970 | 21.0 | same |
| Gemma 4 12B, 32 GB, MLX | ~604 | ~19 | [C] ([llmcheck](https://llmcheck.net/benchmarks), seen only in a search summary) |
| ~4B Q4 | ~1,700 | ~60 | [E], scaled from the 7B row |
| 27–31B dense Q4 | ~230 | ~8 | [E], same scaling |

[Gemma 4](https://ai.google.dev/gemma/docs/core/model_card_4) comes in E2B, E4B, 12B, 26B-A4B and 31B. Secondary sources report Apache 2.0.

## 2. Cloud prices, 22 Dec 2026 ($/GPU-hour)

| GPU | [Modal](https://modal.com/pricing) | RunPod secure / community (live API) | [Lambda](https://lambda.com/pricing) | [HF Jobs](https://huggingface.co/docs/hub/jobs-pricing) | Vast.ai [C] |
|---|---|---|---|---|---|
| T4 | 0.54 | – | – | 0.40–0.60 | – |
| L4 | 0.74 | 0.69 / 0.44 | – | 0.80 | – |
| L40S | 1.99 | 1.09 / 0.79 | – | 1.80 | – |
| RTX 4090 | – | **0.89 / 0.34** | – | – | ~0.43–0.55 |
| RTX 5090 | – | 1.39 / 0.69 | – | – | – |
| A100 80 GB | 2.69 | 2.09–2.19 / 1.19–1.39 | 3.19 | 2.50 | – |
| H100 SXM | 4.29 | 4.39 / 2.69 | 4.59–4.89 | not listed (H200 5.00) | ~1.73–3.33 |
| B200 | 7.49 | 8.99 / 5.98 | 7.69–7.99 | – | – |

- **Modal:** billed per second; the table converts to hours. CPU ($0.047/core-h) and memory are extra. Starter is $0 with **$30/month credit**, Team is $250 with $100. Region pinning costs 1.15–1.75×; non-preemptible costs 3×.
- **RunPod stock at query time:** secure 4090 MEDIUM, secure H100 SXM HIGH (including `AP-IN-1`). Community 4090 showed NONE, so don't budget on the $0.34.
- **Vast.ai:** third-party readings only ([aliteq](https://aliteq.com/vast-ai-pricing), [markaicode](https://markaicode.com/pricing/vast-ai-pricing/)).
- **Kaggle:** T4×2, about 30 h/week, sessions up to 12 h, TPU about 20 h/week [C] ([fastero](https://fastero.com/blog/kaggle-notebooks)). The quota is reported to count wall-clock session time. My quota API call returned `Unauthenticated`, so your remaining hours need checking in the Kaggle settings.
- **Colab:** the free tier is a T4 with unpublished limits; Pro is about $9.99/month [C]. I could not get compute-unit rates. I would not plan research runs on it.

## 3. Cost model

| Experiment | Where | Wall-clock | Cost |
|---|---|---|---|
| (a) BPE 32K–262K | Mac | minutes to ~40 min per training [E] | $0 |
| (b) fastText, language ID, small classifiers | Mac | minutes to 1 h [E] | $0 |
| (c) judge, 10K docs | Mac overnight | 4–29 h [E] | $0 |
| (c) judge, 50K docs | Mac with 4B, or cloud | 22–145 h locally [E] | cloud ~$4–18 [E] |
| (d) MinHash and 13-gram | Mac | ~4–8 h for ~30 GB [E] | $0 |
| (e) ablations | Kaggle, 4090, Modal credit | see below | $0–41 |
| (f) eval ≤12B | Mac | 2–19 h per model [E] | $0 |
| (f) eval ~30B | Mac on a subset, else cloud | ~12 h per 20K items [E] | cloud ~$4–9 per model [E] |

### (a) Tokenizers
- HF BPE, 10 GB, 50K vocab: 3,100 s on 1 core, 320 s on 32 cores [P] ([paper](https://arxiv.org/pdf/2511.20849)).
- Tip [E]: train once at 262K and truncate the merge list for smaller vocabularies, since greedy BPE merges are nested. Check once that this matches a direct 32K training.

### (c) LLM judge
Assumes 1,500 input tokens per doc, one request at a time: `time = 1500/prompt_rate + output/gen_rate`.

| Model | Output | s/doc | 10K | 50K |
|---|---|---|---|---|
| ~4B | 40 tok (scores only) | 0.88 + 0.67 = 1.6 | 4.3 h | 22 h |
| ~4B | 150 tok | 0.88 + 2.5 = 3.4 | 9.4 h | 47 h |
| 12B | 40 tok | 2.5 + 2.1 = 4.6 | 13 h | 64 h |
| 12B | 150 tok | 2.5 + 7.9 = 10.4 | 29 h | 145 h |

- **Cheapest design:** the 12B labels 10K docs locally, then a small classifier from (b) scores the rest. Validate the judge against 200–300 hand labels and report agreement (kappa).
- **Cloud:** one [AWS benchmark](https://awslabs.github.io/data-on-eks/docs/benchmarks/gemma-4-12b-rayserve-gpu-benchmark) suggests ~512 output tok/s for 12B on one H100 at concurrency 16 (read from a search summary). That gives about 0.3–1 h per 10K docs, or $1–4 plus load time [E].
- Parallel slots in llama.cpp should raise local throughput; I found no M-series numbers, so none is assumed.

### (d) Dedup and decontamination
- One FineWeb-style [datatrove log](https://huggingface.co/datasets/yizhilll/fineweb-edu-score-2-minhash/blob/41a9c19f556111553a0109a0a104d63683f43fa1/minhash_logs/CC-MAIN-2020-10/signatures/logs/task_00023.log) shows ~887K docs in ~3 h per task, about 82 docs/s (search summary).
- [E] 30 GB at ~3 KB/doc is 10M docs, about 34 core-hours, or ~4 h on 10 cores. Rust implementations are likely faster.
- Signatures: 10M × 112 hashes × 8 B ≈ 9 GB. Keep LSH out of core.
- 13-grams: hash the **eval** set and stream the corpus past it, ~1–3 h [E].
- Indic caveat: normalise Unicode (NFC, ZWJ/ZWNJ) first, and add a character n-gram check, since word 13-grams may under-match agglutinative languages.

### (e) Ablations

Per-run arithmetic for the 92M model:

| Hardware | tok/s | 100M | 1B | $ per 100M | $ per 1B |
|---|---|---|---|---|---|
| Mac MPS | 4.1–5.4k [M] | 5.1–6.8 h | 51–68 h | 0 | 0 |
| Modal H100 | 146k [M] | 685 s | 1.9 h | 0.98–1.23 [M] (GPU alone 685 s × $0.001192 = 0.82) | ~9–12 [E] |
| RunPod 4090 | 50–90k [E] | 0.31–0.56 h | 3.1–5.6 h | 0.27–0.50 secure | 2.75–4.95 |
| Kaggle T4, each | 15–30k [E] | 0.9–1.9 h | 9–19 h | 0 | 0 |

Suggested staged design:
1. 8 mixes × 1 seed × 100M = 0.8B.
2. Top 4, two more seeds, 100M = 0.8B.
3. Top 3 × 3 seeds × 300M = 2.7B.
4. Optional: 2 arms × 2 seeds × 1B = 4B.

| Total | Mac | Modal H100 | 4090 secure (community) | Kaggle T4×2 |
|---|---|---|---|---|
| Steps 1–3: 25 runs, 4.3B | 9–12 days nonstop | $42–53 | $12–21 ($5–8) | $0, 20–40 session-h |
| Steps 1–4: 29 runs, 8.3B | 18–23 days | $81–102 | $23–41 ($9–16) | $0, 38–77 session-h |
| For scale: 60 × 1B | ~5 months | $590–740 | $165–300 ($63–113) | not practical |

- **Cheapest path:** Kaggle, one seed on each T4. Fallback is a secure 4090. Modal's $30 covers about 24–30 runs of 100M per month, if unused.
- **Keep each study on one GPU type and precision.** T4 has no bf16, so don't mix its runs with 4090 or H100 runs.
- **Vocabulary is a cost lever [E]:** embeddings are ~67M of your 92M. A 64K vocab may give ~1.3–1.5× speed and 32K ~1.6–2×. Keep it identical across arms.
- **Error bars:** with 3 seeds the 95% t-interval is ±2.48 × SD; with 5 it is ±1.24 × SD. Share init and shuffle seeds across arms, compare paired differences, and give finalists 5 seeds if you can.
- **Metric:** proxy models this small will likely sit near chance on multiple-choice benchmarks. Judge arms on held-out loss per language and domain (bits per byte if tokenizers differ).

### (f) Benchmark evaluation
- Sizes: [MILU](https://huggingface.co/datasets/ai4bharat/MILU) has ~80K test questions over 11 languages; [SANSKRITI](https://aclanthology.org/2025.findings-acl.228/) has ~21.8K on Indian culture.
- Assume one forward pass per item at ~500 prompt tokens. A 20K subset (10M tokens) takes ~1.6 h on 4B, ~4.6 h on 12B and ~12 h on ~30B [E]. All of MILU is 4× that.
- 1,000 items per language gives about ±3.1% (95%).
- A 30B at Q4 (~18 GB) fits under the 26.8 GB limit; Q8 does not.

## 4. Gotchas

| Risk | What to do |
|---|---|
| **Sleep** (AC `sleep 1`) | Run long jobs as `caffeinate -ims <cmd>`, plugged in, lid open. Checkpoint and resume anyway. |
| **float64** | MPS lacks it; MLX allows it [on CPU only](https://ml-explore.github.io/mlx/build/html/python/data_types.html). Accumulate metrics on CPU. |
| **Silent MPS errors** | A [Skywalker Sound paper](https://arxiv.org/abs/2610.39029) found wrong reflect-pad gradients with no error or NaN (PyTorch 2.11–2.14). That op won't affect a text GPT, but copy their check: MPS vs CPU float64 gradients per layer. |
| **bf16 on Mac** | Don't assume a speedup: the same paper measured 13.4 → 15.1 TFLOP/s on M4 Max. In the MLX test above, bf16 also learned slightly less (perplexity 5.25 vs 5.18). |
| **MLX precision** | On M5 it uses reduced-precision TF32 for fp32 matmuls by default; probably M6 too [E]. Record it. |
| **MLX custom loops** | You write the loop; a missing `mx.eval` can grow memory until the machine struggles. |
| **Throttling** | A fanless M5 Air lost 13–14%. I don't know whether yours is a fanless model; log tok/s every 100 steps. |
| **Contention** | Judge, eval and training share one GPU and one memory pool. Queue them. |
| **Disk** | Keep the raw corpus to roughly 50 GB or less, stored compressed. |
| **HF Jobs** | The default timeout is 30 minutes; set it explicitly. Jobs need a credit balance. |
| **fastText** | May break under NumPy 2 (from memory, unverified). Test before relying on it. |

## Still open
1. **Calibrate before committing** (about an hour): MPS tok/s at the chosen vocab, `llama-bench` with the actual judge model, and a 10-minute run each on a T4 and a 4090. The T4 and 4090 speeds are the weakest numbers here. The 4090 run costs cents and needs your OK.
2. **Kaggle quota and Modal credit left this month:** neither was confirmed.
3. **Not found:** M6 training benchmarks, offline batch throughput for the judge models on 4090 or L40S, and Colab compute-unit prices.