#!/bin/bash
# Unknown territory + stochastic choice + several attempts with learning (2026-12-13, Felix): the world-model player
# (ospFR + MPC) on fold 0's 16 held-out levels x starts 0 / 20.
#
# Phase A, planner rules (one play each, 128 candidates as the normal plays):
#   A0 greedy (as before) | A1 unknown territory (rare object / tile near the imagined Mario = likely death)
#   A2 safe softmax (only plans with P(dead) <= lowest + 0.1, sampled ~ exp(value / 4)) | A3 = A1 + A2
# Phase B, attempts with learning, rule A1 (phase A, 12-13/14: A0 0.324, A1 0.346 with 7 fewer deaths, A2 0.244,
#   A3 0.170: the safe softmax stalls; the candidates are random, so the attempts differ anyway). Arm L: attempt r plays every episode and records it (chosen plan + 7
#   sticky plans every 2nd decision, real outcomes); then the model is fine-tuned on 80 base files + ALL its own
#   recordings so far (1 epoch, --rollout 1, lr 1e-4), and what it met >= 300 frames counts as known (no hazard).
#   Arm C (control): the same fine-tunes on the base files only, no recordings, the known set stays.
#   4 attempts per arm (3 fine-tunes); attempt 1 of both arms = the same model and rule.
# The player never sees teacher data of the held-out levels, only its own attempts (L).
#   scripts/dev/wm/attempts.sh   -> runs/smw/attempts/attempts.log
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
R=${R:-runs/smw/attempts}  # replication: R=runs/smw/attempts_s1 SEED=1 SKIP_A=1 scripts/dev/wm/attempts.sh
SEED=${SEED:-0}
ROUNDS=${ROUNDS:-4}  # attempts per arm; more later: ROUNDS=8 ARMS=L SKIP_A=1 (existing plays / fine-tunes are kept)
ARMS=${ARMS:-L C}
M=$R/models
mkdir -p $M
BASE=runs/smw/obj_f0/models/ospFR.npz
log() { echo "$(date '+%a %H:%M:%S') $*"; }
UNK="--unk-p 0.5 --unk-tile 0.2"
SAFE="--safe 0.1 --temp 4"
play() {  # $1 weights, $2 tag, rest: planner options
  local w=$1 t=$2; shift 2
  local out=${w%.npz}.$t.play.json
  [ -f "$out" ] && { log "$t exists"; return; }
  log "play $t ($*)"
  $GPU scripts/smw_wm_play.py "$w" --obj --workers 15 --plans 128 --cem 0 --mutations 8 --parts test --gain-cap 27 \
    --compile --wide-terrain --tag "$t" "$@" > $R/$t.log 2>&1 || log "$t FAILED: $(grep -a Error $R/$t.log | tail -1)"
  python3 - "$out" "$t" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"  {sys.argv[2]}: progress {sum(x['progress'] for x in d) / len(d):.3f}, goals {sum(x['goal'] for x in d)}/{len(d)}, "
      f"died {sum(x['died'] for x in d)}/{len(d)}", flush=True)
PY
}
finetune() {  # $1 init, $2 tag, $3 extra dirs (comma-separated, may be empty)
  [ -f $M/$2.npz ] && { log "$2 exists"; return; }
  log "fine-tune $2 from $(basename $1), extra: ${3:-none}"
  $GPU scripts/smw_obj_train.py --data runs/smw/obj_misc --out $M --tag $2 --init $1 --arch sparse --seed $SEED \
    --epochs 1 --lr 1e-4 --rollout 1 --max-files 80 --test-files 20 --test-plans 2000 --batch 512 --compile \
    --log-every 500 --w-move 10 --w-mcont 10 --prev-act --frame-input --misc-data ${3:+--extra $3} > $M/$2.log 2>&1 \
    || { log "$2 FAILED: $(grep -a Error $M/$2.log | tail -1)"; exit 1; }
  grep -a "^train:\|   test:" $M/$2.log | tail -2 | cut -c1-300 | sed 's/^/  /'
}
cp -n $BASE $M/ospFR.npz
if [ -z "$SKIP_A" ]; then
log "phase A: planner rules"
play $M/ospFR.npz A0
play $M/ospFR.npz A1 $UNK
play $M/ospFR.npz A2 $SAFE
play $M/ospFR.npz A3 $UNK $SAFE
fi
log "phase B: attempts with learning (L) and control (C)"
for arm in $ARMS; do
  w=$M/ospFR.npz
  own=""
  for r in $(seq 1 $ROUNDS); do
    if [ $arm = L ]; then
      play $w ${arm}$r $UNK --unk-own "$own" --record-test $R/own/r$r
      own=${own:+$own,}$R/own/r$r
    else
      play $w ${arm}$r $UNK
    fi
    [ $r = $ROUNDS ] && break
    finetune $w ${arm}ft$r "$([ $arm = L ] && echo $own)"
    w=$M/${arm}ft$r.npz
  done
done
log "summary"
for t in A0 A1 A2 A3 $(for a in L C; do seq -f "$a%g" 1 $ROUNDS; done); do
  f=$(ls $M/*.$t.play.json 2>/dev/null | head -1)
  [ -n "$f" ] && python3 -c "
import json; d=json.load(open('$f'))
print(f\"$t progress {sum(x['progress'] for x in d)/len(d):.3f} goals {sum(x['goal'] for x in d)}/{len(d)} died {sum(x['died'] for x in d)}/{len(d)}\")"
done
log "ATTEMPTS DONE"
