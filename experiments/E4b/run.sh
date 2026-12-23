#!/usr/bin/env bash
# E4b: one BPE per script, combined under each setting's merge budgets, measured as E4 and decided by the rule of #26.
# Needs E4's alpha 0.3 corpus, pools and tokenizers (experiments/E4/run.sh), E3's documents, FLORES and about 15 GB of
# free disk under data/E4b. The budgets and the depths are read from results/allocation.csv; "allocate" rewrites it
# from settings.yaml and E4's tokenizer. Run nothing else heavy beside the trainings.
# MEMCHECK=1 first trains the Latin bucket, the largest, on 40% of its pieces, to read its peak memory before the full
# trainings (the number NOTES extrapolates from); it writes only under data/E4b/tok/_memcheck.
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/bin/python}
AWAKE=$(command -v caffeinate >/dev/null && echo "caffeinate -ims" || true)
# macOS's time prints the peak memory of every step
TIMER=$([[ $(uname) == Darwin ]] && echo "/usr/bin/time -l" || true)
export RAYON_NUM_THREADS=4
run() {
  echo "== $*"
  $AWAKE $TIMER "$PYTHON" -m bda.tokenizer.e4b "$@"
}
run split
run allocate
if [[ "${MEMCHECK:-}" == 1 ]]; then
  run train --only Latin --fraction 0.4
fi
# one process per bucket, so that each training's time and memory is its own
for bucket in Latin Devanagari Bengali Gurmukhi Gujarati Oriya Tamil Telugu Kannada Malayalam Arabic other common; do
  run train --only "$bucket"
done
run combine
run measure
run decide
