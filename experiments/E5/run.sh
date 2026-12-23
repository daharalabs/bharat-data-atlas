#!/usr/bin/env bash
# E5: draw the slices, score them with every filter and variant, run the ZWJ/ZWNJ check, copy the aggregate results
# into results/ and draw the figure. Needs the `filters` extra, E1's samples (experiments/E1) and E4b's proxy tokenizer
# (experiments/E4b/run.sh). Downloads: under 10 GB of Pralekha, FineWeb-2 test and FineWeb at the revisions in
# slices.yaml, and the FineWeb-Edu classifier (about 440 MB). The draw resumes: a finished group of slices is kept.
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/bin/python}
AWAKE=$(command -v caffeinate >/dev/null && echo "caffeinate -ims" || true)
# macOS's time prints the peak memory of every step
TIMER=$([[ $(uname) == Darwin ]] && echo "/usr/bin/time -l" || true)
run() {
  echo "== $*"
  $AWAKE $TIMER "$PYTHON" -m "$@"
}
RESULTS=experiments/E5/results
run bda.filters.e5 draw --config experiments/E5/slices.yaml --out data/E5
run bda.filters.e5 score --config experiments/E5/slices.yaml --slices data/E5/slices --out data/E5/results
mkdir -p "$RESULTS/manifests"
for name in retention.csv retention_half_b.csv failed_rules.csv decision.json thresholds.json stopwords.json \
  edu_input.json setup.json; do
  cp "data/E5/results/$name" "$RESULTS/$name"
done
cp data/E5/slices/manifests/*.json "$RESULTS/manifests/"
run bda.filters.zw --slices data/E5/slices --out "$RESULTS/zw.csv"
run bda.filters.notes_numbers --slices data/E5/slices --e1 data/E1/samples --out "$RESULTS/notes_numbers.json"
run bda.figures.filter_bias --retention "$RESULTS/retention.csv" --out figures
