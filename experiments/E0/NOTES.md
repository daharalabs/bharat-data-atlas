# E0: throughput calibration (Apple MPS)

**Setup.** What: training throughput of the proxy model (forward, backward, AdamW step; bf16 autocast), 5 warmup steps
then 60 timed steps, one run per vocabulary. Data: random token ids. Tokenizer revision: none (only the vocabulary size
is used). Hardware: Apple M6, 32 GB, on battery power. torch 2.16.0. Date: 2026-12-22.

Run with `bash experiments/E0/run_mac.sh`; the raw results are in `results/`.

| Vocabulary | Parameters | Rows × seq len | Tokens/s | Peak memory (GiB, MPS driver) | Tag |
|---:|---:|---:|---:|---:|---|
| 65,536 | 58,466,816 | 16 × 1,024 | 8,841 | 10.1 | measured |
| 131,072 | 92,021,248 | 16 × 1,024 | 6,145 | 15.5 | measured |

The lab's earlier run at 131,072 on the same Mac did 4,244 tokens/s, `published (lab README, PR #1046)`
([README](https://github.com/theschoolofai/era-v5-lab/blob/ef53ff1e/teams/01-data-a/mix/proxy/README.md),
[PR](https://github.com/theschoolofai/era-v5-lab/pull/1046)); it trained on real shards with segment masks and Muon plus
AdamW on torch 2.15.0, so the two rates are not like for like.
