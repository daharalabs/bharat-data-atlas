#!/usr/bin/env bash
# E1: sample and audit every green or amber source with a sample block, then rewrite the cards and the atlas map.
# Resumable: finished (source, language) pairs under data/E1 are not redone. Extra arguments go to bda.audit.run.
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/bin/python}
[ -f data/flores200/flores200_dataset.tar.gz ] || "$PYTHON" -c "from pathlib import Path; from bda.tokenizer.flores import fetch_flores; fetch_flores(Path('data/flores200'))"
# builds the index, or rebuilds it while a benchmark is missing from it
"$PYTHON" -m bda.audit.contam --if-incomplete
"$PYTHON" -m bda.audit.run "$@"
"$PYTHON" -m bda.atlas.cards --registry atlas/sources.yaml --out atlas/cards
"$PYTHON" -m bda.figures.atlas_map
"$PYTHON" -m bda.audit.run --tables
