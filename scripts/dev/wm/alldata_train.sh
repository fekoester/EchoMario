#!/bin/bash
# One sparse model on all recorded training data (2026-12-09). The drift check (arch_diag.py) showed that the models
# with more data / epochs (owm1, osp1: 9M frames, 3 epochs) drift ~25% less over imagined rollouts than the 5M / 2
# epoch ones, and osp1 used about half of the ~16M recorded transitions. The training set no longer fits the GPU, so
# it stays in host memory (--train-on-cpu). Same settings as osp1 (seed 0, 3 epochs, batch 512) apart from the data,
# compiled. Then the held-out evaluation, the planner check and the drift check next to osp1.
#   scripts/dev/wm/alldata_train.sh
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/obj_f0/models
T=${1:-ospA}
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "training $T: sparse, seed 0, all data, 3 epochs, batch 512, compiled, data in host memory"
t0=$(date +%s)
( while sleep 120; pgrep -f "[-]-tag $T" > /dev/null; do
    [ $M/${T}_curve.jsonl -nt $M/${T}_curve.png ] && .venv/bin/python scripts/dev/wm/plot_curve.py $M/${T}_curve.jsonl > /dev/null 2>&1
  done ) &
$GPU scripts/smw_obj_train.py --data runs/smw/obj_f0 --out $M --tag $T --arch sparse --seed 0 --epochs 3 \
  --batch 512 --compile --train-on-cpu --probe-every 0.25 --probe-plans 16000 2>&1 | tee $M/$T.log
[ -f $M/$T.npz ] || { log "$T: no model"; exit 1; }
log "$T trained in $(( ($(date +%s) - t0) / 60 )) min"
.venv/bin/python scripts/dev/wm/plot_curve.py $M/${T}_curve.jsonl
$GPU scripts/smw_obj_train.py --eval $M/$T.npz --test-plans 10000000 2>&1 | tee $M/${T}_eval.log | grep -aE "^   test"
for m in osp1 $T; do
  echo "  $m: $(grep -a '^   test' $M/${m}_eval.log | tail -1 | sed 's/^   test: //')"
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/planner_check.py $M/$m.npz 2>&1 | grep -a "plans |"
done
PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/arch_diag.py $M/osp1.npz $M/$T.npz 2>&1 | grep -v Warning | \
  tee runs/smw/obj_f0/arch_diag_$T.log
log "ALLDATA DONE"
