# Dolmino mix (synthetic maths)

| Field | Value |
|---|---|
| Licence | ODC-By-1.0 |
| Gated | no |
| Origin | mixed |
| Stages | MID |
| Status | green |
| Course reference | transcript L320; widgets 1, 12 |
| Languages | en |
| Hugging Face id | allenai/dolmino-mix-1124 |
| URL | https://huggingface.co/datasets/allenai/dolmino-mix-1124 |

## Why

Ready-made mid-training mix. Check it for benchmark leakage before use.

## Audit

Setup: E1 audit (tag: measured). Data: at most 20M characters per language from `allenai/dolmino-mix-1124`, manifests in `experiments/E1/results/manifests/`. Tokenizer: none. Hardware: Apple M6, macOS. Date: not sampled.

Not sampled, en: sampling failed (CastError)
