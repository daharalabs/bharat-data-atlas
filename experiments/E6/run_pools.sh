#!/usr/bin/env bash
# E6's arm pools under data/E6, the arms' mixes (experiments/E6/arms/) and their summary (results/pools.json). Needs
# B0's shards (experiments/B0/run_pools.sh), E5's slices (experiments/E5/run.sh), the proxy tokenizer
# (experiments/E4b/run.sh) and the network: a new sample of each arm's source (about 13 GB streamed, estimate, most of
# it FineWeb files for the Indian-English arm; the control arm's FineWeb-2 draw is 0.55 GB, measured). Samples and
# shards take about 2 GB (estimate). The control arm also reads B0's train shards and E5's slices, to leave them out. Arms already sampled are
# read from data/E6/samples, so a run that stopped goes on without downloading them again.
#
#     caffeinate -ims bash experiments/E6/run_pools.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/bin/python}
MIN_FREE_GIB=15

guard() { # stop below 15 GiB free on the volume of data/
    df -h data/
    free_kib=$(df -Pk data/ | awk 'NR == 2 {print $4}')
    if ((free_kib < MIN_FREE_GIB * 1024 * 1024)); then
        echo "less than $MIN_FREE_GIB GiB free: stop" >&2
        exit 1
    fi
}

arms=$("$PYTHON" -m bda.proxy.arm_pools --list)
for arm in $arms; do
    guard
    "$PYTHON" -m bda.proxy.arm_pools --arm "$arm"
done
guard
"$PYTHON" -m bda.proxy.arm_pools --summary
# no arm mix may draw a pack below the supply margin
for mix in experiments/E6/arms/E6-*.yaml; do
    echo "== $mix"
    "$PYTHON" -m bda.proxy.capacity --margin 1.1 --mix "$mix" --pools experiments/E6/results/pools.json --tokens 99991552
done
"$PYTHON" -m bda.proxy.arm_pools --check
"$PYTHON" -m bda.proxy.arm_pools --scripts # a pack that is not in its language's script shows here
du -sh data/E6
