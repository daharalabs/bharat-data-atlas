#!/usr/bin/env bash
# E0: training throughput of the proxy model on Apple MPS. Extra arguments go to bda.proxy.bench (e.g. --rows 8).
set -euo pipefail
cd "$(dirname "$0")/../.."
for vocab in 65536 131072; do
  caffeinate -ims .venv/bin/python -m bda.proxy.bench --device mps --vocab "$vocab" --steps 60 \
    --out "experiments/E0/results/mps_${vocab}.json" "$@"
done
