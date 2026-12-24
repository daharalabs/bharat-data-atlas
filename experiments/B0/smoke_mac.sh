#!/usr/bin/env bash
# The Mac smoke run: B0 seed 1234, 10M tokens, on MPS in bf16, under data/runs/smoke (never in B0's own runs folder:
# δ takes one run a seed). Scores the untrained model, trains an uninterrupted control, scores it, then resumes a copy of
# the control's step-500 checkpoint and logs (MPS drifts between separate runs, so the two compared share their state),
# judges the four checks and writes results/smoke_mac.json, results/resume_check.json and E0's real-step throughput.
# About 40 min on an M6; needs the shards of run_pools.sh and mains power.
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/bin/python}
RUNS=data/runs/smoke
STOP=500  # a rolling checkpoint of the control (--save-every, 500 by default)
AWAKE=$(command -v caffeinate >/dev/null && echo "caffeinate -ims" || true)

if [[ -e $RUNS ]]; then
  echo "$RUNS exists: move it away to run the smoke again (a control has to be uninterrupted)" >&2
  exit 2
fi
on_mains() {
  if pmset -g batt | grep -q "Battery Power"; then echo "smoke: on battery power, stopping" >&2; exit 3; fi
}
run() { on_mains; df -h . | tail -1; date; $AWAKE "$PYTHON" -m "$@"; }
train() {
  run bda.proxy.train --mix experiments/B0/mix.yaml --shards data/B0/shards --eval-shards data/B0/shards \
    --seed 1234 --tokens 10000000 --device mps --precision bf16 "$@"
}
score() { run bda.proxy.eval_bpb --eval-shards data/B0/shards --device mps "$@"; }

score --step 0 --seed 1234 --out $RUNS/step0
train --out $RUNS/control
score --run $RUNS/control
mkdir $RUNS/resumed
cp $RUNS/control/{ckpt_$STOP.pt,metrics.jsonl,composition.jsonl} $RUNS/resumed/
train --out $RUNS/resumed --resume
run bda.proxy.smoke --runs $RUNS --stop-after $STOP --out experiments/B0/results --e0 experiments/E0/results
