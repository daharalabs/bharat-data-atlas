#!/usr/bin/env bash
# B0's train pools and held-out eval slices as shards under data/B0, and their summary in results/pools.json. Needs
# E4's pools (experiments/E4/run.sh), E3's documents (experiments/E3/run.sh), E5's slices (experiments/E5/run.sh), the
# proxy tokenizer (experiments/E4b/run.sh) and the network: a peS2o sample (about 40M characters), the FineWeb-2 test
# split of the 12 languages and six English Wikipedia files (about 2.5 GB together, kept under data/B0/hf), all pinned
# in pools.yaml. The shards take about 230 MB.
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/bin/python}
AWAKE=$(command -v caffeinate >/dev/null && echo "caffeinate -ims" || true)
# macOS's time prints the peak memory
TIMER=$([[ $(uname) == Darwin ]] && echo "/usr/bin/time -l" || true)
df -h .
$AWAKE $TIMER "$PYTHON" -m bda.proxy.pools --config experiments/B0/pools.yaml --out data/B0 "$@"
du -sh data/B0
