#!/bin/bash
# 2026-12-10: rollout training at full scale (quick runs: drift @30 -40%, death-spot AUC 0.60 -> 0.68).
# 1) ospFR = ospF fine-tuned 1 epoch with --rollout 1 (lr 1e-4); 2 held-out plays saving death spots; death audit of
#    ospF and ospFR on ospF's and ospFR's deaths. 2) ospR = ospF's recipe + --rollout 1 from scratch (3 epochs), plays.
cd "$(dirname "$0")/../../.." || exit 1
log() { echo "$(date '+%a %H:%M:%S') $*"; }
M=runs/smw/obj_f0/models
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
audit() {  # $1 deaths folder, $2... models
  local d=$1; shift
  PYTHONPATH=scripts:src .venv/bin/python scripts/dev/wm/death_real.py runs/smw/obj_f0/$d --workers 12 | tail -1
  for w in "$@"; do
    log "death audit $w on $d"
    PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/death_model.py $M/$w.npz runs/smw/obj_f0/$d 2>&1 | \
      grep -aE "spots|cause|^ +(12|10|8|6|4|3|2|1) |before"
  done
}
plays() {  # $1 model, $2 deaths folder, $3.. tags
  local w=$1 d=$2; shift 2
  DEATHS=runs/smw/obj_f0/$d scripts/dev/wm/death_play.sh $M/$w.npz "$@"
  for t in "$@"; do log "play $t: $(tail -1 runs/smw/obj_f0/$t.log)"; done
  python3 - "$w" "$@" <<'PY'
import json, sys
w = sys.argv[1]
for t in sys.argv[2:]:
    d = json.load(open(f'runs/smw/obj_f0/models/{w}.{t}.play.json'))
    print(f"  {t}: progress {sum(x['progress'] for x in d) / len(d):.3f}, goals {sum(x['goal'] for x in d)}/32, "
          f"died {sum(x['died'] for x in d)}/32")
PY
}
scripts/dev/wm/frame_train.sh ospFR --init $M/ospF.npz --rollout 1 --epochs 1 --lr 1e-4 || exit 1
plays ospFR deaths_fr spFR_d1 spFR_d2
audit deaths ospF ospFR
audit deaths_fr ospF ospFR
log "OSPFR DONE"
scripts/dev/wm/frame_train.sh ospR --rollout 1 || exit 1
plays ospR deaths_r spR_d1 spR_d2
audit deaths ospR
audit deaths_r ospF ospR
log "CHAIN ROLL DONE"
