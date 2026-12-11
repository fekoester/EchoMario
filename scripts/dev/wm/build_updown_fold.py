#!/usr/bin/env python
"""Up/down data for the fold-k recipe "A + up/down plans" (2026-12-11). Links the obj_updown recordings (branch plans
with up/down held: pipes, doors, vines) of levels NOT in fold k into runs/smw/obj_updown_f<k>, and prints the number
of object frames recipe A trained on for fold k (fold 0: all of obj_misc/train; folds 1-3: the trainer's
--max-files 355 pick with seed 0), so that the up/down model gets the same amount of data
(smw_obj_train.py --extra runs/smw/obj_updown_f<k> --max-frames <printed>): the up/down plans replace part of it.

    python3 scripts/dev/wm/build_updown_fold.py 1
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np


def frames(f: Path) -> int:
    with np.load(f) as z:
        return int(z['obj_mario'].shape[0])


def main() -> None:
    k = int(sys.argv[1])
    m = np.load('runs/smw/astar_v4_dev/student/meta.npz')
    fold = {str(lv): int(f) for lv, f in zip(m['levels'], m['fold'])}
    out = Path(f'runs/smw/obj_updown_f{k}')
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob('*.npz'):
        f.unlink()
    n = 0
    for f in sorted(Path('runs/smw/obj_updown/train').glob('*.npz')):
        if f.stat().st_size and fold[f.name.split('~')[0]] != k:
            os.symlink(f.resolve(), out / f.name)
            n += 1
    if k == 0:
        files = sorted(Path('runs/smw/obj_misc/train').glob('*.npz'))
    else:
        files = sorted(Path(f'runs/smw/obj_fold{k}/train').glob('*.npz'))
        files = sorted(np.random.default_rng(0).choice(files, 355, replace=False).tolist())
    budget = sum(frames(Path(f)) for f in files if Path(f).stat().st_size)
    ud = sum(frames(f) for f in out.glob('*.npz'))
    print(f'obj_updown_f{k}: {n} up/down recordings ({ud} frames); recipe A trained on {budget} frames', file=sys.stderr)
    print(budget)


if __name__ == '__main__':
    main()
