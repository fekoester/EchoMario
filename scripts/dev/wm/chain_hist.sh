#!/bin/bash
# 2026-12-11: history model. ospH = ospF's recipe (obj_misc, w10, previous button, frame counter) + --hist 8 (the last
# 8 decisions of every sprite slot and of Mario as input) + --rollout 1, from scratch, 3 epochs; compare with ospR (same
# without history). Then drift (arch_diag with history), 2 held-out plays saving death spots, death audit, killer spots.
cd "$(dirname "$0")/../../.." || exit 1
log() { echo "$(date '+%a %H:%M:%S') $*"; }
M=runs/smw/obj_f0/models
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
scripts/dev/wm/frame_train.sh ospH --hist 8 --rollout 1 || exit 1
log "drift with history: ospR vs ospH"
PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/arch_diag.py $M/ospR.npz $M/ospH.npz --data runs/smw/obj_misc/test \
  --files 40 --misc --hist 8 2>&1 | grep -aE "one step|mv_|sp_|dead_|k= ?(1|4|8|16|30) (mario |mario_med|spr |spr_med)"
DEATHS=runs/smw/obj_f0/deaths_h scripts/dev/wm/death_play.sh $M/ospH.npz spH_d1 spH_d2
python3 - <<'PY'
import json
for t in ('spH_d1', 'spH_d2'):
    d = json.load(open(f'runs/smw/obj_f0/models/ospH.{t}.play.json'))
    print(f"  ospH {t}: progress {sum(x['progress'] for x in d) / len(d):.3f}, goals {sum(x['goal'] for x in d)}/32, "
          f"died {sum(x['died'] for x in d)}/32")
PY
PYTHONPATH=scripts:src .venv/bin/python scripts/dev/wm/death_real.py runs/smw/obj_f0/deaths_h --workers 14 | tail -1
for d in deaths_fr deaths_h; do
  log "death audit ospH on $d"
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/death_model.py $M/ospH.npz runs/smw/obj_f0/$d 2>&1 | \
    grep -aE "spots|cause|^ +(12|10|8|6|4|3|2|1) |before"
done
PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/spot_model.py $M/ospH.npz runs/smw/obj_f0/deaths_fr 2>&1 | \
  grep -aE "^(LE8|Bridges1|ChocolateIsland2|L5A|L49|L16|L0F)"
log "CHAIN HIST DONE"
