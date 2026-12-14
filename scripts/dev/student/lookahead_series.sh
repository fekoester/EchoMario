#!/bin/bash
# Overnight series for smw_lookahead.py (fold 0, model 4 of the transformer DAgger run). Skips finished configs.
cd "$(dirname "$0")/../../.." || exit 1
W=${W:-5}
M=runs/smw/dagger_tf_f0/models/r4_fold0.npz
run() {  # tag policy k horizon
  [ -f runs/smw/lookahead/$1.summary.json ] && return
  PYTHONPATH=scripts env -u HSA_OVERRIDE_GFX_VERSION .venv/bin/python -W ignore scripts/smw_lookahead.py $M \
    --policy $2 --k $3 --horizon $4 --workers $W --tag $1
}
run r4_alone student 0 32
run r4_k3_h32 student 3 32
run hop_k3_h32 hop 3 32
run r4_k3_h64 student 3 64
run hop_k3_h64 hop 3 64
run r4_k10_h64 student 10 64
run hop_k10_h64 hop 10 64
run r4_k3_h120 student 3 120
run r4_k10_h120 student 10 120
echo SERIES DONE
