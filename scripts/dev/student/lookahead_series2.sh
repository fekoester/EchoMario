#!/bin/bash
# Second lookahead series (fold 0, model r4): after k10 h120 (4 s, all buttons) was best in the first series,
# test (a) the 'stuck' selection (try all buttons, most ground gained, once Mario has not progressed for 1 s),
# (b) an 8 s horizon, (c) the fixed-button control at k10 h120.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
M=runs/smw/dagger_tf_f0/models/r4_fold0.npz
run() { tag=$1; shift; [ -f runs/smw/lookahead/$tag.summary.json ] && return
  .venv/bin/python -W ignore scripts/smw_lookahead.py $M --workers 6 --tag $tag "$@"; }
run r4_k10_h120_stuck --k 10 --horizon 120 --select stuck
run hop_k10_h120 --policy hop --k 10 --horizon 120
run r4_k10_h240 --k 10 --horizon 240
echo "SERIES2 DONE"
