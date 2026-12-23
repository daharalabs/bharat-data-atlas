#!/usr/bin/env bash
# E4: draw the tokenizer training samples, build a corpus for every alpha, train 327,680 tokens once per alpha,
# measure every vocabulary size cut from it and apply the decision rule.
# Needs E3's documents under data/E3 (experiments/E3/run.sh), FLORES under data/flores200 (experiments/E2/run.sh)
# and about 25 GB of free disk: 7.3 GB of pools and, where APFS clones are not available, three full corpora of about
# 5 GB each. xLAM is gated: accept its terms on Hugging Face and have HF_TOKEN set.
# Training on 3e9 characters needs about 25 GB of memory, so run nothing else heavy beside it.
# WARNING: the code files are about 19 GB of download. Fetch them with gather_code_modal.py first, or pass
# --read-code-here to read them on this machine; without either, the run stops before reading any.
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/bin/python}
AWAKE=$(command -v caffeinate >/dev/null && echo "caffeinate -ims" || true)
"$PYTHON" -m bda.tokenizer.corpus "$@"
for alpha in 0.3 0.5 0.7; do
  RAYON_NUM_THREADS=4 $AWAKE "$PYTHON" -m bda.tokenizer.e4 train --corpus "data/E4/alpha$alpha" \
    --out "data/E4/tok/alpha$alpha/tokenizer_327680.json"
done
$AWAKE "$PYTHON" -m bda.tokenizer.e4 sweep
"$PYTHON" -m bda.tokenizer.e4 decide
"$PYTHON" -m bda.tokenizer.e4 checks
