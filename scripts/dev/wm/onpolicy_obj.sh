#!/bin/bash
# On-policy data for the object world model (2026-12-08). The audit showed the planner picks the plans the model is
# most wrong about (chosen plans: predicted P(dead) 0.02, real 0.51). So the planner (owm1, 128 plans, no CEM) plays
# TRAINING levels and records, every 2nd decision, its chosen plan + 7 sticky plans with all objects (as the collector
# does): plain levels from teacher-run starts, and mutated levels (new situations). Then owm1 is fine-tuned on old +
# on-policy data (owm1_P), scored on all held-out plans, audited (chosen plans played out in the real game) and played
# 3 times on the held-out levels; owm1 gets a 3rd play run for a fair comparison.
#   scripts/dev/wm/onpolicy_obj.sh [UNTIL=06:00] [WORKERS=5]
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
UNTIL=${1:-06:00}
W=${2:-5}
M=runs/smw/obj_f0/models
D=runs/smw/obj_op1
mkdir -p $D/plain $D/mut
log() { echo "$(date '+%a %H:%M:%S') $*"; }

log "1) on-policy recording with owm1 until $UNTIL ($W emulators each: plain + mutated training levels)"
$GPU scripts/smw_wm_play.py $M/owm1.npz --obj --workers $W --plans 128 --cem 0 --mutations 8 --record $D/plain \
  --until $UNTIL > $D/plain.log 2>&1 &
P1=$!
$GPU scripts/smw_wm_play.py $M/owm1.npz --obj --workers $W --plans 128 --cem 0 --mutations 8 --record $D/mut \
  --mutate --until $UNTIL > $D/mut.log 2>&1 &
P2=$!
tail -F $D/plain.log $D/mut.log &
TAIL=$!
wait $P1 $P2
kill $TAIL
log "recorded: plain $(ls $D/plain/*.npz | wc -l) files, mutated $(ls $D/mut/*.npz | wc -l) files ($(du -sh $D | cut -f1))"
grep -ah "^chosen plans" $D/plain.log $D/mut.log

log "2) fine-tune owm1 on old + on-policy data -> owm1_P"
$GPU scripts/smw_obj_train.py --data runs/smw/obj_f0 --out $M --init $M/owm1.npz --extra $D/plain,$D/mut \
  --max-frames 7000000 --batch 512 --epochs 2 --lr 1e-4 --probe-every 0.25 --probe-plans 16000 --tag owm1_P 2>&1 | \
  tee $M/owm1_P.log
.venv/bin/python scripts/dev/wm/plot_curve.py $M/owm1_P_curve.jsonl
$GPU scripts/smw_obj_train.py --eval $M/owm1_P.npz --test-plans 10000000 2>&1 | tee $M/owm1_P_eval.log | grep -aE "^   test"

log "3) audit + play: owm1_P (audit, p2, p3) and owm1 (3rd run)"
PLAY="--obj --workers 8 --plans 128 --cem 0 --mutations 8 --parts test"
$GPU scripts/smw_wm_play.py $M/owm1_P.npz $PLAY --audit --tag audit > runs/smw/obj_f0/owm1_P_audit.log 2>&1 &
A=$!
$GPU scripts/smw_wm_play.py $M/owm1.npz $PLAY --tag p3 > runs/smw/obj_f0/owm1_p3.log 2>&1
wait $A
$GPU scripts/smw_wm_play.py $M/owm1_P.npz $PLAY --tag p2 > runs/smw/obj_f0/owm1_P_p2.log 2>&1 &
A=$!
$GPU scripts/smw_wm_play.py $M/owm1_P.npz $PLAY --tag p3 > runs/smw/obj_f0/owm1_P_p3.log 2>&1
wait $A
.venv/bin/python scripts/dev/wm/audit_report.py $M/owm1.audit.play.json $M/owm1_P.audit.play.json
.venv/bin/python scripts/dev/wm/compare_plays.py owm1=owm1.std,owm1.audit,owm1.p3 owm1_P=owm1_P.audit,owm1_P.p2,owm1_P.p3
log "ON-POLICY DONE"
