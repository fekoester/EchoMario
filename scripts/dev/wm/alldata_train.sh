#!/bin/bash
# One sparse model on all recorded training data (2026-12-09). The drift check (arch_diag.py) showed that the models
# with more data / epochs (owm1, osp1: 9M frames, 3 epochs) drift ~25% less over imagined rollouts than the 5M / 2
# epoch ones, and osp1 used about half of the ~16M recorded transitions. With the compact frame storage the whole
# training set fits the GPU (measured: ~0.6 KB per transition + ~1.3 GB -> ~11.7 GB of 16; host RAM ~4 GB; the first
# try in host memory took 20 GB RSS and filled the swap). Probes on a 20-file held-out subset log Brier and the drift
# (Mario / sprites after 8 and 30 imagined decisions) every quarter epoch. Same settings as osp1 (seed 0, 3 epochs,
# batch 512) apart from the data, compiled; extra training args (e.g. loss weights) after the tag.
# Then the full held-out evaluation, the planner check and the drift check next to osp1.
#   scripts/dev/wm/alldata_train.sh [tag] [extra args]
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/obj_f0/models
T=${1:-ospA}
shift
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "training $T: sparse, seed ${SEED:-0}, all data, 3 epochs, batch 512, compiled; extra: $*"
t0=$(date +%s)
( while sleep 120; pgrep -f "[-]-tag $T" > /dev/null; do
    [ $M/${T}_curve.jsonl -nt $M/${T}_curve.png ] && .venv/bin/python scripts/dev/wm/plot_curve.py $M/${T}_curve.jsonl > /dev/null 2>&1
  done ) &
$GPU scripts/smw_obj_train.py --data runs/smw/obj_f0 --out $M --tag $T --arch sparse --seed ${SEED:-0} --epochs 3 \
  --batch 512 --compile --test-files 20 --probe-every 0.25 --probe-plans 8000 "$@" 2>&1 | tee $M/$T.log
[ -f $M/$T.npz ] || { log "$T: no model"; exit 1; }
log "$T trained in $(( ($(date +%s) - t0) / 60 )) min"
.venv/bin/python scripts/dev/wm/plot_curve.py $M/${T}_curve.jsonl
$GPU scripts/smw_obj_train.py --eval $M/$T.npz --test-plans 10000000 2>&1 | tee $M/${T}_eval.log | grep -aE "^   test"
for m in ospA $T; do
  echo "  $m: $(grep -a '^   test' $M/${m}_eval.log | tail -1 | sed 's/^   test: //')"
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/planner_check.py $M/$m.npz 2>&1 | grep -a "plans |"
done
PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/arch_diag.py $M/osp1.npz $M/ospA.npz $M/$T.npz --files 30 2>&1 | grep -v Warning | \
  tee runs/smw/obj_f0/arch_diag_$T.log
log "ALLDATA DONE"
