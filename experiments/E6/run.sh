#!/usr/bin/env bash
# E6's results from the gathered runs: the comparison with B0 (compare.csv), then the comparison with the dilution
# control, the labels, the top five, the words delivered and the curves (bda.proxy.e6), then the two figures: the
# heatmap against the control, the curves against B0. Needs runs of the control arm of every seed an arm ran, and
# data/runs/E6/<arm>/s<seed> with B0's three under
# data/runs/E6/B0/, every run with its curve points (B0's copied from the pilot's output, BATCH_REQUEST.md), and
# results/pools.json (experiments/E6/run_pools.sh). A missing curve point stops nothing: the script makes everything,
# then lists it and exits non-zero.
#
#     bash experiments/E6/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/bin/python}
RUNS=${RUNS:-data/runs/E6}
RESULTS=${RESULTS:-experiments/E6/results}
FIGURES=${FIGURES:-figures}
DELTA=${DELTA:-experiments/B0/results/delta.json}
ARMS=${ARMS:-experiments/E6/arms.yaml}

"$PYTHON" -m bda.proxy.analyze --runs-dir "$RUNS" --baseline B0 --delta "$DELTA" --pools "$RESULTS/pools.json" \
    --out "$RESULTS/compare.csv"
"$PYTHON" -m bda.proxy.e6 --runs-dir "$RUNS" --results "$RESULTS" --delta "$DELTA" --arms "$ARMS"
"$PYTHON" -m bda.figures.source_value --compare "$RESULTS/compare_control.csv" --against control \
    --labels "$RESULTS/labels.csv" --out "$FIGURES"
"$PYTHON" -m bda.figures.source_curves --curves "$RESULTS/curves.csv" --labels "$RESULTS/labels.csv" --out "$FIGURES"
# last, so that everything above is there: non-zero, with the list, if a curve point is missing
"$PYTHON" -m bda.proxy.e6 --check-curves --results "$RESULTS"
