#!/bin/bash
# Morning of 2026-12-07, after night3.sh: retrain the final models earlyoom killed (wmall_s0, wmall_s1; trainer fixed),
# then wide play tests (256 held-out runs): wmall_s2 alone / with student prior 15, the 3-model ensemble alone / prior 15.
# One job at a time (GPU and host memory).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
F=runs/smw/wm_f0/final
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "waiting for night3 ..."
until grep -q "NIGHT3 DONE" runs/smw/wm_night3.log; do sleep 30; done
for seed in 0 1; do
  tag=wmall_s$seed
  [ -f $F/$tag.npz ] && continue
  log "training $tag"
  $GPU scripts/smw_wm_train.py --data runs/smw/wm_f0 --extra runs/smw/wm_f0/op1 runs/smw/wm_f0/op2 \
    runs/smw/wm_f0/mut/train --out $F --tag $tag --seed $seed $(cat runs/smw/wm_f0/final_flags.txt) > $F/$tag.log 2>&1
  echo "$tag $(tr '\r' '\n' < $F/$tag.log | grep -aE '^   test:' | tail -1 | cut -c1-250)"
done
WM=$F/wmall_s2.npz scripts/dev/wm/wide_prior.sh 0 15
WM=$F/wmall_s0.npz,$F/wmall_s1.npz,$F/wmall_s2.npz TAG=_ens3 scripts/dev/wm/wide_prior.sh 15 0
log "NIGHT4 DONE"
