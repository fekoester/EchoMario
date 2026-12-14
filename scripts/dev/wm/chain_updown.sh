#!/bin/bash
# 2026-12-11: pipes and doors. After collect_updown.sh: runs/smw/obj_umix = every obj_updown recording + obj_misc
# training files up to obj_misc's size (held-out = obj_misc/test); ospFRu = ospFR fine-tuned 1 epoch (--rollout 1,
# lr 1e-4) on it (control: ospFR2, the same fine-tuning on obj_misc only). Then exit_check.py, 2 plays, per-level.
cd "$(dirname "$0")/../../.." || exit 1
log() { echo "$(date '+%a %H:%M:%S') $*"; }
until grep -q "STOPPED" runs/smw/obj_updown_collect.log 2>/dev/null; do sleep 60; done
python3 - <<'PY'
import os, random
from pathlib import Path
mix = Path('runs/smw/obj_umix')
for part in ('train', 'test'):
    (mix / part).mkdir(parents=True, exist_ok=True)
    for f in (mix / part).glob('*.npz'):
        f.unlink()
ud = sorted(Path('runs/smw/obj_updown/train').glob('*.npz'))
misc = sorted(Path('runs/smw/obj_misc/train').glob('*.npz'))
budget = sum(f.stat().st_size for f in misc) - sum(f.stat().st_size for f in ud)
random.Random(0).shuffle(misc)
take, size = [], 0
for f in misc:
    if size + f.stat().st_size > budget:
        break
    take.append(f)
    size += f.stat().st_size
for f in ud + take:
    os.symlink(f.resolve(), mix / 'train' / f.name)
for f in sorted(Path('runs/smw/obj_misc/test').glob('*.npz')):
    os.symlink(f.resolve(), mix / 'test' / f.name)
print(f'obj_umix: {len(ud)} up/down recordings + {len(take)} of {len(misc)} obj_misc training files', flush=True)
PY
M=runs/smw/obj_f0/models
GPU="env -u HSA_OVERRIDE_GFX_VERSION PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/rocm/bin/python -W ignore"
T=ospFRu
log "training $T"
PYTHONPATH=scripts $GPU scripts/smw_obj_train.py --data runs/smw/obj_umix --out $M --tag $T --arch sparse --seed 0 \
  --epochs 1 --batch 512 --compile --test-files 20 --probe-every 0.5 --probe-plans 8000 --w-move 10 --w-mcont 10 \
  --prev-act --frame-input --init $M/ospFR.npz --rollout 1 --lr 1e-4 2>&1 | tee $M/$T.log | \
  tr '\r' '\n' | grep -aE --line-buffered "^   PROBE|train:|saved|Error|Traceback"
[ -f $M/$T.npz ] || { log "$T: no model"; exit 1; }
log "exit check"
PYTHONPATH=scripts:scripts/dev/wm $GPU scripts/dev/wm/exit_check.py ospFR ospFR2 ospFRu 2>&1 | grep -v Warning | tail -4
DEATHS=runs/smw/obj_f0/deaths_fru scripts/dev/wm/death_play.sh $M/$T.npz spFRu_d1 spFRu_d2
python3 - <<'PY'
import json
for t in ('spFRu_d1', 'spFRu_d2'):
    d = json.load(open(f'runs/smw/obj_f0/models/ospFRu.{t}.play.json'))
    g = sum(x['goal'] for x in d); di = sum(x['died'] for x in d)
    print(f"  ospFRu {t}: progress {sum(x['progress'] for x in d) / 32:.3f}, goals {g}, died {di}, stalled {32 - g - di}, "
          f"rooms {sum(x.get('rooms', 0) for x in d)}; L54 " +
          ' '.join(f"{x['progress']:.2f}" for x in d if x['level'] == 'L54'))
PY
log "CHAIN UPDOWN DONE"
