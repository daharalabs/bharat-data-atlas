# Bharat Data Atlas

A measured data recipe for an India-first 40B model. The project does not train a 40B: it audits India-relevant data
sources, measures tokenizers directly, ranks sources and cleaning choices with small proxy models, and writes the
recipe from that evidence. Work is at an early stage; see the [design spec](docs/specs/2026-12-22-bharat-data-atlas-design.md),
[origins and credits](CREDITS.md) and the [data licence policy](DATA_LICENSES.md). Code is Apache-2.0.

## Reproduce

Python 3.12, from a clone:

```bash
uv venv --python 3.12
uv pip install -e '.[dev]'
.venv/bin/pytest -q -m "not net and not slow"
```

There is no lockfile, so a new install can resolve newer packages; the versions behind the committed results are in
[experiments/ENVIRONMENT.md](experiments/ENVIRONMENT.md). The runs were made on an Apple M6 with 32 GB.

| Run | What it does | Needs |
|---|---|---|
| `bash experiments/E0/run_mac.sh` | proxy-model throughput | Apple MPS and `caffeinate` (macOS); random data |
| `bash experiments/E1/run.sh` | source audits, cards, atlas map | network (Hugging Face, FLORES); about 15 GB of download |
| `bash experiments/E2/run.sh` | fertility and parity on FLORES-200 | network (FLORES, tokenizers) |
| `bash experiments/E3/run.sh` | fertility by domain | network; xLAM terms accepted, `HF_TOKEN` set |
| `bash experiments/E4/run.sh` | tokenizer training and vocabulary sweep | E2 and E3 run first; network; xLAM terms and `HF_TOKEN`; about 25 GB of memory and of free disk |

E4 also reads about 19 GB of code files: see the header of `experiments/E4/run.sh` for reading them on Modal (install
`modal` separately) or locally with `--read-code-here`. The scripts write into `experiments/`, so a run replaces the
committed results with yours.
