#!/bin/bash
# Risk sweep for the independent ensemble owm1 + owm2 + owm3 (2026-12-08). The fine-tune ensemble at risk 4 cut the
# chosen plans' real death from 51% to 30% but was too timid (progress 0.210 vs 0.265). train_seeds.sh plays only the
# setting its offline check likes best; this plays milder settings next to it (audited held-out plays, cap 27), then
# compares all with owm1.
#   scripts/dev/wm/ens_risk_sweep.sh [RISKS="1 2"]
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/obj_f0/models
W=$M/owm1.npz,$M/owm2.npz,$M/owm3.npz
RISKS=${1:-1 2}
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "waiting for owm3 and the offline ensemble check (train_seeds.sh) ..."
until grep -qa "best independent ensemble offline\|no model" runs/smw/obj_f0/train_seeds.log; do sleep 60; done
grep -qa "no model" runs/smw/obj_f0/train_seeds.log && { log "owm3 missing"; exit 1; }
log "$(grep -a 'best independent ensemble offline' runs/smw/obj_f0/train_seeds.log)"
PIDS=()
LOGS=()
for r in $RISKS; do
  T=ens3_r$r
  log "play $T: owm1 + owm2 + owm3, risk $r, gain cap 27"
  $GPU scripts/smw_wm_play.py "$W" --obj --workers 8 --plans 128 --cem 0 --mutations 8 --parts test --audit \
    --risk "$r" --gain-cap 27 --tag "$T" > runs/smw/obj_f0/$T.log 2>&1 &
  PIDS+=($!)
  LOGS+=(runs/smw/obj_f0/$T.log)
done
tail -F "${LOGS[@]}" &
TAIL=$!
wait "${PIDS[@]}"
log "waiting for the ens_seeds play of train_seeds.sh ..."
until grep -qa "SEEDS DONE" runs/smw/obj_f0/train_seeds.log; do sleep 60; done
kill $TAIL
log "results (held-out, 32 episodes, chosen plans audited in the real game):"
for t in ens_seeds $(for r in $RISKS; do echo ens3_r$r; done); do
  echo "  $t: $(grep -aE '^test:' runs/smw/obj_f0/$t.log) | $(grep -a '^chosen plans' runs/smw/obj_f0/$t.log)"
done
echo "  ens4 (fine-tunes, risk 4): prog 0.210, chosen plans real death 0.303, real gain 6.2"
echo "  owm1: prog 0.253 0.265 0.276, chosen plans real death 0.507, real gain 9.7"
.venv/bin/python scripts/dev/wm/compare_plays.py owm1=owm1.std,owm1.audit,owm1.p3 ens_seeds=owm1.ens_seeds \
  $(for r in $RISKS; do echo "ens3_r$r=owm1.ens3_r$r"; done) ens4=owm1.ens4
log "RISK SWEEP DONE"
