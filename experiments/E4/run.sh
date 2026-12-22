#!/usr/bin/env bash
# E4 corpus: draw the tokenizer training samples and build a corpus for every alpha.
# Needs E3's documents under data/E3 (experiments/E3/run.sh), FLORES under data/flores200 (experiments/E2/run.sh)
# and about 25 GB of free disk: 7.3 GB of pools and, where APFS clones are not available, three full corpora of about
# 5 GB each. xLAM is gated: accept its terms on Hugging Face and have HF_TOKEN set.
# WARNING: the code files are about 19 GB of download. Fetch them with gather_code_modal.py first, or pass
# --read-code-here to read them on this machine; without either, the run stops before reading any.
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/bin/python}
"$PYTHON" -m bda.tokenizer.corpus "$@"
