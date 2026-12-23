#!/usr/bin/env bash
# E3: fertility by domain. Fails if a published lab code/math row does not reproduce.
# xLAM is gated: accept its terms on Hugging Face and have HF_TOKEN set (or be logged in).
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/bin/python}
"$PYTHON" -m bda.tokenizer.e3 --check-reference
