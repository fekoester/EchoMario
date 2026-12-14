#!/bin/bash
# 2026-12-11: fine-tune on the randomized-sprite data. Waits until chain_tp.sh (ospFRx) and collect_rand.sh are done,
# builds runs/smw/obj_mix (links: every obj_rand training file + obj_misc training files up to obj_misc's size, so it
# fits the GPU like obj_misc; held-out = obj_misc/test), fine-tunes ospFRx 1 epoch with --rollout 1 -> ospFRxr,
# 2 plays saving death spots, death audit on ospFR's and its own deaths, killer spots.
cd "$(dirname "$0")/../../.." || exit 1
log() { echo "$(date '+%a %H:%M:%S') $*"; }
until grep -q "CHAIN TP DONE" runs/smw/obj_f0/chain_tp.log 2>/dev/null && ! pgrep -f "smw_wm_collect" >/dev/null; do
  sleep 60
done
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
GPU="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python -W ignore"
T=ospFRxr
log "training $T"
PYTHONPATH=scripts $GPU scripts/smw_obj_train.py --data runs/smw/obj_mix --out $M --tag $T --arch sparse --seed 0 \
  --epochs 1 --batch 512 --compile --test-files 20 --probe-every 0.5 --probe-plans 8000 --w-move 10 --w-mcont 10 \
  --prev-act --frame-input --init $M/ospFRx.npz --rollout 1 --lr 1e-4 2>&1 | tee $M/$T.log | \
  tr '\r' '\n' | grep -aE --line-buffered "^   PROBE|train:|added|tile ids|sprite types|saved|Error|Traceback"
[ -f $M/$T.npz ] || { log "$T: no model"; exit 1; }
DEATHS=runs/smw/obj_f0/deaths_frxr scripts/dev/wm/death_play.sh $M/$T.npz spFRxr_d1 spFRxr_d2
python3 - <<'PY'
import json
for t in ('spFRxr_d1', 'spFRxr_d2'):
    d = json.load(open(f'runs/smw/obj_f0/models/ospFRxr.{t}.play.json'))
    print(f"  ospFRxr {t}: progress {sum(x['progress'] for x in d) / len(d):.3f}, goals {sum(x['goal'] for x in d)}/32, "
          f"died {sum(x['died'] for x in d)}/32")
PY
PYTHONPATH=scripts:src .venv/bin/python scripts/dev/wm/death_real.py runs/smw/obj_f0/deaths_frxr --workers 14 | tail -1
for d in deaths_fr deaths_frxr; do
  log "death audit $T on $d"
  PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/death_model.py $M/$T.npz runs/smw/obj_f0/$d 2>&1 | \
    grep -aE "spots|cause|^ +(12|10|8|6|4|3|2|1) |before"
done
PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/spot_model.py $M/$T.npz runs/smw/obj_f0/deaths_fr 2>&1 | \
  grep -aE "^(LE8|Bridges1|ChocolateIsland2|L5A|L49|L16|L0F)"
log "CHAIN RAND DONE"
