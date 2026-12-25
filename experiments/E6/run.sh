#!/usr/bin/env bash
# E6's results from the gathered runs: the comparison with B0 (compare.csv), then the labels, the top five, the words
# delivered and the curves (bda.proxy.e6), then the figure. Needs data/runs/E6/<arm>/s<seed> with B0's three under
# data/runs/E6/B0/, every run with its curve points (B0's copied from the pilot's output, BATCH_REQUEST.md), and
# results/pools.json (experiments/E6/run_pools.sh).
#
#     bash experiments/E6/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/bin/python}
RUNS=data/runs/E6
RESULTS=experiments/E6/results

"$PYTHON" -m bda.proxy.analyze --runs-dir "$RUNS" --baseline B0 --delta experiments/B0/results/delta.json \
    --out "$RESULTS/compare.csv"
"$PYTHON" -m bda.proxy.e6 --runs-dir "$RUNS" --results "$RESULTS"
"$PYTHON" -m bda.figures.source_value --compare "$RESULTS/compare.csv" --labels "$RESULTS/labels.csv" --out figures
