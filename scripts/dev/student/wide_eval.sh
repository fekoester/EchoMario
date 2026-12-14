#!/bin/bash
# Less noisy test of students alone: 16 start delays (0, 5, .., 75 idle steps) on every level, held-out (16 levels:
# 256 runs) and training (48 levels: 768 runs), instead of 2 / 1. Results: <weights>.wide.closed.json.
#   scripts/dev/student/wide_eval.sh WEIGHTS.npz [WEIGHTS2.npz ...]
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
S=$(seq -s, 0 5 75)
for w in "$@"; do
  [ -f "${w%.npz}.wide.closed.json" ] && { echo "$w: done before"; continue; }
  echo "== $w"
  .venv/bin/python -W ignore scripts/smw_transformer_eval.py "$w" --fold 0 --workers ${WORKERS:-14} --starts $S \
    --train-starts $S --tag wide | grep -E "^(test|train):"
done
