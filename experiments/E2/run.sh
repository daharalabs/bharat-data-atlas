#!/usr/bin/env bash
# E2: tokenizer fertility and parity on FLORES-200. Fails if a published lab row does not reproduce.
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/bin/python}
"$PYTHON" -m bda.tokenizer.e2 --check-reference
"$PYTHON" -m bda.figures.fertility_parity
