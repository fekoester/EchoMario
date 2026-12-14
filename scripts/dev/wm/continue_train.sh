#!/bin/bash
# Continue a finished all-data model for more epochs (2026-12-09, Felix: "if it reaches 3 epochs do 1-2 epochs more,
# see if it still improves"): waits for alldata_train.sh (ALLDATA DONE), then trains from its final weights with a
# gentle second one-cycle schedule (peak lr 1e-4 instead of 3e-4), same data / loss weights, drift probes every
# quarter epoch, then the same evaluation (held-out, planner check, drift next to the first model and osp1).
#   scripts/dev/wm/continue_train.sh [from-tag] [new-tag] [epochs]
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
M=runs/smw/obj_f0/models
F=${1:-ospA}; T=${2:-ospA2}; E=${3:-2}
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "waiting for $F (ALLDATA DONE) ..."
until grep -qa "ALLDATA DONE\|no model" runs/smw/obj_f0/alldata_train.log; do sleep 30; done
grep -qa "no model" runs/smw/obj_f0/alldata_train.log && { log "$F missing"; exit 1; }
log "continuing $F -> $T: $E more epochs, one-cycle peak lr 1e-4, w10"
t0=$(date +%s)
$GPU scripts/smw_obj_train.py --data runs/smw/obj_f0 --out $M --tag $T --init $M/$F.npz --seed 0 --epochs $E \
  --batch 512 --lr 1e-4 --compile --test-files 20 --probe-every 0.25 --probe-plans 8000 --w-move 10 --w-mcont 10 \
  2>&1 | tee $M/$T.log
[ -f $M/$T.npz ] || { log "$T: no model"; exit 1; }
log "$T trained in $(( ($(date +%s) - t0) / 60 )) min"
.venv/bin/python scripts/dev/wm/plot_curve.py $M/${T}_curve.jsonl
$GPU scripts/smw_obj_train.py --eval $M/$T.npz --test-plans 10000000 2>&1 | tee $M/${T}_eval.log | grep -aE "^   test"
for m in $F $T; do
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/planner_check.py $M/$m.npz 2>&1 | grep -a "plans |"
done
PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/arch_diag.py $M/osp1.npz $M/$F.npz $M/$T.npz --files 30 2>&1 | \
  grep -v Warning | tee runs/smw/obj_f0/arch_diag_$T.log
log "CONTINUE DONE"
