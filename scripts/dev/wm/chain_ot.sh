#!/bin/bash
# 2026-12-10: full-scale ospOT (ospF + --own-motion --type-drop 0.1), then 2 held-out plays saving death spots, then
# the death-spot audit of ospOT on its own and on ospF's deaths.
cd "$(dirname "$0")/../../.." || exit 1
log() { echo "$(date '+%a %H:%M:%S') $*"; }
scripts/dev/wm/frame_train.sh ospOT --own-motion --type-drop 0.1 || exit 1
DEATHS=runs/smw/obj_f0/deaths_ot scripts/dev/wm/death_play.sh runs/smw/obj_f0/models/ospOT.npz spOT_d1 spOT_d2
for t in spOT_d1 spOT_d2; do tail -2 runs/smw/obj_f0/$t.log; done
PYTHONPATH=scripts:src .venv/bin/python scripts/dev/wm/death_real.py runs/smw/obj_f0/deaths_ot --workers 12 | tail -1
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
for d in deaths deaths_ot; do for w in ospF ospOT; do
  log "death audit $w on $d"
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/death_model.py runs/smw/obj_f0/models/$w.npz runs/smw/obj_f0/$d \
    2>&1 | grep -aE "spots|cause|^ +(12|10|8|6|4|3|2|1) |before"
done; done
log "CHAIN OT DONE"
