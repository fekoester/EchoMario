#!/bin/bash
# Faster training check (2026-12-09): osp2's settings (sparse, seed 1, 5M frames, 2 epochs) but compiled and with
# batch 2048 (profile: ~81 us per sample vs ~105 at batch 512) and lr 6e-4 (sqrt scaling of 3e-4 at 512).
# Compare the wall time and the held-out accuracy with osp2 (B@8 0.132, B@30 0.278, 42 min).
#   scripts/dev/wm/fast_train.sh
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/obj_f0/models
T=osp2b
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "training $T: sparse, seed 1, 5M frames, 2 epochs, batch 2048, lr 6e-4, compiled"
t0=$(date +%s)
$GPU scripts/smw_obj_train.py --data runs/smw/obj_f0 --out $M --tag $T --arch sparse --seed 1 --epochs 2 \
  --batch 2048 --lr 6e-4 --compile --max-frames 5000000 --probe-every 0.5 --probe-plans 16000 2>&1 | tee $M/$T.log
[ -f $M/$T.npz ] || { log "$T: no model"; exit 1; }
log "$T trained in $(( ($(date +%s) - t0) / 60 )) min"
.venv/bin/python scripts/dev/wm/plot_curve.py $M/${T}_curve.jsonl
$GPU scripts/smw_obj_train.py --eval $M/$T.npz --test-plans 10000000 2>&1 | tee $M/${T}_eval.log | grep -aE "^   test"
for m in osp2 $T; do
  echo "  $m: $(grep -a '^   test' $M/${m}_eval.log | tail -1 | sed 's/^   test: //')"
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/planner_check.py $M/$m.npz 2>&1 | grep -a "plans |"
done
log "FAST TRAIN DONE"
