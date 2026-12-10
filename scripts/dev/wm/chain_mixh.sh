#!/bin/bash
# 2026-12-11 morning: ospHr = ospH fine-tuned 1 epoch (--rollout 1, lr 1e-4) on runs/smw/obj_mix (every randomized-sprite
# recording of collect_rand.sh + obj_misc training files up to obj_misc's size; held-out = obj_misc/test). Waits for
# the ospH evaluation (after_hist.sh: EXTRA PLAYS DONE) and the collection. Then 2 plays (snapshots), death audit,
# and the play-state benchmark (snap_real + snap_model) of all models on every snapshot saved so far.
cd "$(dirname "$0")/../../.." || exit 1
log() { echo "$(date '+%a %H:%M:%S') $*"; }
# (waited for the ospH evaluation and the collection; the pgrep wait matched the launching shell's own command line,
#  so it is gone: start this when both are done)
log "building runs/smw/obj_mix"
python3 - <<'PY'
import os, random
from pathlib import Path
mix = Path('runs/smw/obj_mix')
for part in ('train', 'test'):
    (mix / part).mkdir(parents=True, exist_ok=True)
    for f in (mix / part).glob('*.npz'):
        f.unlink()
rand = sorted(Path('runs/smw/obj_rand/train').glob('*.npz'))
misc = sorted(Path('runs/smw/obj_misc/train').glob('*.npz'))
budget = sum(f.stat().st_size for f in misc) - sum(f.stat().st_size for f in rand)
random.Random(0).shuffle(misc)
take, size = [], 0
for f in misc:
    if size + f.stat().st_size > budget:
        break
    take.append(f)
    size += f.stat().st_size
for f in rand + take:
    os.symlink(f.resolve(), mix / 'train' / f.name)
for f in sorted(Path('runs/smw/obj_misc/test').glob('*.npz')):
    os.symlink(f.resolve(), mix / 'test' / f.name)
print(f'obj_mix: {len(rand)} randomized + {len(take)} of {len(misc)} obj_misc training files', flush=True)
PY
M=runs/smw/obj_f0/models
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
T=ospHr
log "training $T"
PYTHONPATH=scripts $GPU scripts/smw_obj_train.py --data runs/smw/obj_mix --out $M --tag $T --arch sparse --seed 0 \
  --epochs 1 --batch 512 --compile --test-files 20 --probe-every 0.5 --probe-plans 8000 --w-move 10 --w-mcont 10 \
  --prev-act --frame-input --hist 8 --init $M/ospH.npz --rollout 1 --lr 1e-4 2>&1 | tee $M/$T.log | \
  tr '\r' '\n' | grep -aE --line-buffered "^   PROBE|train:|saved|Error|Traceback"
[ -f $M/$T.npz ] || { log "$T: no model"; exit 1; }
DEATHS=runs/smw/obj_f0/deaths_hr scripts/dev/wm/death_play.sh $M/$T.npz spHr_d1 spHr_d2
python3 - <<'PY'
import json
for t in ('spHr_d1', 'spHr_d2'):
    d = json.load(open(f'runs/smw/obj_f0/models/ospHr.{t}.play.json'))
    print(f"  ospHr {t}: progress {sum(x['progress'] for x in d) / len(d):.3f}, goals {sum(x['goal'] for x in d)}/32, "
          f"died {sum(x['died'] for x in d)}/32")
PY
for d in deaths_hr; do
  PYTHONPATH=scripts:src .venv/bin/python scripts/dev/wm/death_real.py runs/smw/obj_f0/$d --workers 12 | tail -1
done
for d in deaths_fr deaths_hr; do
  log "death audit $T on $d"
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/death_model.py $M/$T.npz runs/smw/obj_f0/$d 2>&1 | \
    grep -aE "spots|^ +(12|8|4) |before"
done
log "play-state benchmark"
PYTHONPATH=scripts:src:scripts/dev/wm .venv/bin/python scripts/dev/wm/snap_real.py runs/smw/obj_f0/snaps --workers 12 | tail -1
PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/snap_model.py runs/smw/obj_f0/snaps $M/ospF.npz $M/ospFR.npz \
  $M/ospR.npz $M/ospH.npz $M/ospHr.npz 2>&1 | grep -v Warning | tail -8
log "CHAIN MIXH DONE"
