# E2: tokenizer fertility and parity on FLORES-200

**Setup.** What: eight tokenizers, encoding only, no special tokens. Data: FLORES-200 dev+devtest, 2,009 parallel
sentences in each of 13 languages ([tarball](https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz), 411 files,
sha256 `b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6`, CC-BY-SA-4.0, NLLB Team; the text is not
committed). Tokenizer revisions: table below. Hardware: Apple M6, 32 GB (CPU only). Python 3.12, tokenizers 0.23.3,
tiktoken 0.14.0. Date: 2026-12-22.

Run with `bash experiments/E2/run.sh`. It writes `results/fertility.csv`, `results/parity.csv` and
`figures/e2_parity_{light,dark}.svg`, and fails without writing results if a published lab value does not reproduce.

## Tokenizers

| Tokenizer | Source | Revision |
|---|---|---|
| gemma-4 | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | `842da3794eaa0b77d5f08bae87a17459d91ff475` |
| sarvam-30b | [sarvamai/sarvam-30b](https://huggingface.co/sarvamai/sarvam-30b) | `071ae95e933605ca1104a6b4524a36a98488efa4` |
| qwen3.8 | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| llama-4 | [unsloth/Llama-4-Scout-17B-16E-Instruct](https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct) | `afd8e498c87bda51c7ea8ec68ea2f7c066e6340b` |
| deepseek-v4 | [deepseek-ai/DeepSeek-V4-Flash-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base) | `8855555deef230a27a21a8d6f294b7b7497759b6` |
| krutrim-2 | [krutrim-ai-labs/Krutrim-2-instruct](https://huggingface.co/krutrim-ai-labs/Krutrim-2-instruct) | `b2f4411404153b4afe4b8c721bd5ca5dc3481b89` |
| brahmic-131k | [theschoolofai/BrahmicTokenizer-131K](https://huggingface.co/theschoolofai/BrahmicTokenizer-131K) | `93df154cbc9dbf038a222c010d9b43906a8a72c3` |
| o200k | `tiktoken` encoding `o200k_base` | `tiktoken-0.14.0` |

- Only `tokenizer.json` is downloaded. None of the Hugging Face repositories was gated on 2026-12-22.
- `llama-4` comes from the Unsloth mirror, because Meta's repository is gated. On 2026-12-22 the two `tokenizer.json`
  files had the same sha256: `observed (one-off check, not in run.sh)`.
- `sarvam-30b` and `qwen3.8` are pinned to the commits the lab measured. The newer Sarvam-30B file (`c4565384`) gives
  the same token totals in all 13 languages: `observed (one-off check, not in run.sh)`.

## Reference check

**Passed: 48 of 48 values within 5e-5** (brahmic-131k, o200k, gemma-4 and sarvam-30b in 12 languages). The values are
`published` in the [lab's comparison table](https://github.com/theschoolofai/era-v5-lab/blob/3af7741b/teams/03-tokenizer/COMPARE.md)
and copied to `reference.json`. The lab measured `google/gemma-4-E4B`; the `google/gemma-4-31B-it` used here gives the
same values.

Outside the automatic check, the same table also reproduces to four decimals for Qwen3.8 and DeepSeek-V4, and the
`krutrim-2` row here equals its Sarvam-m row in all 12 languages: `observed (one-off check, not in run.sh)`.

## Fertility (tokens per whitespace word, lower is better)

Total tokens over total words. Urdu has no published lab value.

| Tokenizer | en | hi | bn | mr | te | ta | gu | ur | kn | or | ml | pa | as | Tag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemma-4 | 1.2366 | 1.3857 | 1.6764 | 1.9986 | 2.8299 | 2.3649 | 2.4006 | 1.4898 | 3.2606 | 4.8339 | 3.3266 | 2.8237 | 2.8158 | measured |
| sarvam-30b | 1.2368 | 1.3857 | 1.6765 | 1.9986 | 2.3186 | 2.3649 | 1.9340 | 1.4898 | 2.5618 | 1.9659 | 2.9350 | 1.6313 | 2.8159 | measured |
| qwen3.8 | 1.2530 | 2.1566 | 3.0695 | 3.3347 | 4.6199 | 4.2182 | 4.0362 | 1.9627 | 5.3352 | 5.4188 | 5.5795 | 4.0662 | 4.2060 | measured |
| llama-4 | 1.2311 | 1.7320 | 2.8329 | 2.7115 | 4.5088 | 6.0003 | 3.2392 | 1.8359 | 4.1631 | 11.5636 | 4.9771 | 3.2790 | 4.5877 | measured |
| deepseek-v4 | 1.2306 | 2.9477 | 2.7854 | 4.2720 | 5.9688 | 4.9161 | 4.9805 | 2.3061 | 6.2065 | 7.6055 | 7.9431 | 4.6761 | 3.7633 | measured |
| krutrim-2 | 1.2672 | 1.9405 | 2.9155 | 3.1445 | 3.7030 | 3.5911 | 3.6214 | 1.7606 | 3.8345 | 18.1782 | 4.7443 | 3.1976 | 4.7235 | measured |
| brahmic-131k | 1.2352 | 1.6429 | 2.3295 | 2.5723 | 3.0292 | 3.1166 | 2.2748 | 7.3703 | 3.2734 | 4.1287 | 3.4738 | 2.5955 | 2.7535 | measured |
| o200k | 1.2229 | 1.6432 | 2.3330 | 2.5741 | 3.0486 | 3.1496 | 2.2901 | 1.6012 | 3.3039 | 6.7948 | 3.4955 | 2.7187 | 2.7624 | measured |

## Parity (tokens per sentence relative to English, lower is better)

The sentences are parallel, so this is the token cost of saying the same thing. Each tokenizer is compared with its own
English, which is 26.1 to 27.0 tokens per sentence across the eight.

| Tokenizer | hi | bn | mr | te | ta | gu | ur | kn | or | ml | pa | as | Tag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemma-4 | 1.31 | 1.21 | 1.40 | 1.78 | 1.47 | 1.86 | 1.53 | 1.94 | 3.51 | 1.84 | 2.69 | 2.01 | measured |
| sarvam-30b | 1.31 | 1.21 | 1.40 | 1.46 | 1.47 | 1.49 | 1.53 | 1.52 | 1.43 | 1.62 | 1.55 | 2.01 | measured |
| qwen3.8 | 2.02 | 2.19 | 2.30 | 2.87 | 2.59 | 3.08 | 1.98 | 3.13 | 3.89 | 3.05 | 3.82 | 2.97 | measured |
| llama-4 | 1.65 | 2.05 | 1.91 | 2.85 | 3.74 | 2.52 | 1.89 | 2.49 | 8.45 | 2.76 | 3.14 | 3.29 | measured |
| deepseek-v4 | 2.81 | 2.02 | 3.01 | 3.77 | 3.07 | 3.87 | 2.37 | 3.71 | 5.56 | 4.41 | 4.47 | 2.70 | measured |
| krutrim-2 | 1.80 | 2.05 | 2.15 | 2.27 | 2.18 | 2.73 | 1.76 | 2.23 | 12.90 | 2.56 | 2.97 | 3.29 | measured |
| brahmic-131k | 1.56 | 1.68 | 1.80 | 1.91 | 1.94 | 1.76 | 7.56 | 1.95 | 3.01 | 1.92 | 2.47 | 1.97 | measured |
| o200k | 1.58 | 1.70 | 1.82 | 1.94 | 1.98 | 1.79 | 1.66 | 1.99 | 5.00 | 1.95 | 2.62 | 2.00 | measured |

![Tokens per FLORES sentence relative to English](../../figures/e2_parity_light.svg)

## Findings

1. **Only Bengali gets within 1.25× of English**, and only with gemma-4 and sarvam-30b (1.21). In the other eleven
   Indian languages every tokenizer needs at least 1.31× the tokens of English.
2. **sarvam-30b is the cheapest in 11 of 12 Indian languages** (1.21× to 1.62×), counting ties with gemma-4 (within
   0.001 in Hindi, Bengali, Marathi, Tamil and Urdu). The exception is Assamese: 2.01×, against 1.97× for brahmic-131k.
3. **A tokenizer can do well on most scripts and fail on one.** brahmic-131k needs 7.56× English for Urdu (o200k:
   1.66×). For Odia, krutrim-2 needs 12.90× and llama-4 8.45×, against 1.43× for sarvam-30b.

## Notes

- **FLORES is not all NFC.** NFC changes 1,438 of the 2,009 Assamese sentences, for example. Word counts are the same
  either way. Tokenizers get the text as published, as in the lab. Giving them NFC text instead would change a
  language's token total by less than 1%, except for krutrim-2: Bengali −5.2%, Assamese −3.6% and Punjabi −1.0%.
  All figures in this point: `observed (one-off check, not in run.sh)`.
- **tokenizers 1.0.** The seven Hugging Face tokenizers give the same totals with tokenizers 1.0.0:
  `observed (one-off check, not in run.sh)`. The package is pinned below 1.0 because `transformers` 5.27.1, which
  `mlx-lm` needs, requires a version below 0.24.
- FLORES measures translated news and encyclopaedia sentences, not code, chat or web text.

## Not covered

- **Faithful-unit fertility** (tokens per letter, mark and number run, or per other symbol) is implemented (`faithful`
  in `src/bda/tokenizer/units.py`) but not reported: the tables above count whitespace words only.
