#!/usr/bin/env bash
# E4 corpus: draw the tokenizer training samples and build a corpus for every alpha.
# Needs E3's documents under data/E3 (experiments/E3/run.sh), FLORES under data/flores200 (experiments/E2/run.sh)
# and about 12 GB of free disk. xLAM is gated: accept its terms on Hugging Face and have HF_TOKEN set.
# The code files are about 19 GB of reading. On a slow or metered connection, fetch them with gather_code_modal.py first.
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/bin/python}
"$PYTHON" -m bda.tokenizer.corpus "$@"
