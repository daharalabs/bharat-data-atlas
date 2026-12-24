# E0: throughput calibration (Apple MPS)

**Setup.** What: training throughput of the proxy model (forward, backward, AdamW step; bf16 autocast), 5 warmup steps
then 60 timed steps, one run per vocabulary. Data: random token ids. Tokenizer revision: none (only the vocabulary size
is used). Hardware: Apple M6, 32 GB, on battery power. torch 2.16.0. Date: 2026-12-22.

Run with `bash experiments/E0/run_mac.sh`; the raw results are in `results/`.

**These are bench-only upper bounds, not training rates:** random tokens, no segment masks, AdamW only (no Muon), no
data loader. Measured on battery; not compared with mains power; one run per vocabulary.

| Vocabulary | Parameters | Rows × seq len | Tokens/s | Max sampled driver memory, MPS (GiB) | Tag |
|---:|---:|---:|---:|---:|---|
| 65,536 | 58,466,816 | 16 × 1,024 | 8,841 | 10.1 | measured |
| 131,072 | 92,021,248 | 16 × 1,024 | 6,145 | 15.5 | measured |

For comparison at 131,072: the lab's earlier MPS measurement of the full training step (4,244 tok/s; `published`, lab
README, PR #1046; [README](https://github.com/theschoolofai/era-v5-lab/blob/ef53ff1e/teams/01-data-a/mix/proxy/README.md),
[PR](https://github.com/theschoolofai/era-v5-lab/pull/1046)). It trained on real shards with segment masks and Muon plus
AdamW on torch 2.15.0, so the two rates are not like for like.

## The real training step (MPS, 64K)

**Setup.** All numbers below are **measured** unless tagged: proxy LM, 58,466,816 parameters, vocabulary 65,536; B0 mix sha256 988226e72a429b08cb34c024ebd7f4b7f17cda120bcb74ac9a1d100bf2f640e7; train shard set sha256 aa44390f2025c2ea69906f778569b07367214df963e4bcc4945cf4509e2d28fc; eval shard set sha256 82537fc3c9069f8c94e51010f05720c7537d7fed9848be9c325da62694697d95; tokenizer sha256 bdb8b507e5603865a8f03a7410d28418469ad7e187f57dbf50c1d1d0598cd7d3; seed 1234; 9,994,240 tokens (610 steps of 16 x 1024), warmup 30, decay from step 518; Apple M6, 32 GB, on mains power (read when this was written); bf16 (Newton-Schulz bf16), torch 2.16.0; code 379ebce191; 2026-12-24 (UTC). What: `train.py`'s own steps of B0 (Muon on the 2D matrices, AdamW on the rest, bf16, segment masks, loader and prefetch), steps 21 to 610 of the smoke run's control. The machine was in normal desktop use; the figures are of one run (the first attempt's control, on the same training code, ran at 8,329 tok/s). It comes from `bash experiments/B0/smoke_mac.sh`, not from this experiment's `run_mac.sh`; the raw result is `results/mps_realstep_65536.json`, and `calibration.json` holds the figures a plan reads.

| Rate at 65,536 (16 × 1,024) | Tokens/s | Tag |
|---|---:|---|
| bench (random tokens, AdamW only, no loader; above) | 8,841 | measured, on battery |
| estimate before this run (bench × 0.69, the lab's ratio at 131,072) | ≈ 6,100 | estimate |
| **real step, wall time a step (loader included)** | **8,407** | measured, mains power |
| real step, median step | 8,519 | measured |

Optimizer share of the step time: 3.4%. Peak MPS driver memory sampled: 10.0 GiB. The rate by 100 steps was 8,348 in the first 100 steps and between 8,223 and 8,559 in the later blocks of 100 (the last block has 10 steps). Waiting for batches cost under 0.2% of the time.

The real step is 95% of the bench (the real step on mains power, the bench on battery), not the 69% estimated. At this rate 100M tokens would take 3.3 h on this Mac (`estimate`). **It says nothing about a T4**; the E0 probe later measured 13,883 and 12,985 tok/s on the two T4s (`measured`, 300 real steps, fp16, torch 2.11.0+cu130, 2026-12-24, `calibration.json`).
