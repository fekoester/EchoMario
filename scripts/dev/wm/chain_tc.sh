#!/bin/bash
# 2026-12-10: tile classes (the measured game behaviour of every Map16 tile as model input; killer spot LE8 = unseen
# tile 0x029 imagined as ground). ospFRc = ospFR + --tile-class, fine-tuned 1 epoch with --rollout 1; control ospFR2 =
# the same fine-tuning without tile classes. Each: 2 held-out plays saving death spots, death audit, killer spots.
cd "$(dirname "$0")/../../.." || exit 1
log() { echo "$(date '+%a %H:%M:%S') $*"; }
M=runs/smw/obj_f0/models
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
one() {  # $1 tag, $2 deaths folder, $3 play tag prefix, $4.. extra training args
  local T=$1 D=$2 P=$3; shift 3
  scripts/dev/wm/frame_train.sh $T --init $M/ospFR.npz --rollout 1 --epochs 1 --lr 1e-4 "$@" || return 1
  DEATHS=runs/smw/obj_f0/$D scripts/dev/wm/death_play.sh $M/$T.npz ${P}_d1 ${P}_d2
  python3 - "$T" ${P}_d1 ${P}_d2 <<'PY'
import json, sys
w = sys.argv[1]
for t in sys.argv[2:]:
    d = json.load(open(f'runs/smw/obj_f0/models/{w}.{t}.play.json'))
    print(f"  {w} {t}: progress {sum(x['progress'] for x in d) / len(d):.3f}, goals {sum(x['goal'] for x in d)}/32, "
          f"died {sum(x['died'] for x in d)}/32")
PY
  PYTHONPATH=scripts:src .venv/bin/python scripts/dev/wm/death_real.py runs/smw/obj_f0/$D --workers 12 | tail -1
  for d in deaths_fr $D; do
    log "death audit $T on $d"
    PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/death_model.py $M/$T.npz runs/smw/obj_f0/$d 2>&1 | \
      grep -aE "spots|cause|^ +(12|10|8|6|4|3|2|1) |before"
  done
  log "killer spots of ospFR seen by $T"
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/spot_model.py $M/$T.npz runs/smw/obj_f0/deaths_fr 2>&1 | \
    grep -aE "^(LE8|Bridges1|ChocolateIsland2|L5A|L49)"
}
one ospFRc deaths_frc spFRc --tile-class --tile-drop 0.1
log "OSPFRC DONE"
one ospFR2 deaths_fr2 spFR2
log "CHAIN TC DONE"
