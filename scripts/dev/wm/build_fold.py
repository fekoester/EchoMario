#!/usr/bin/env python
"""Training set for a model of fold k (2026-12-11; more held-out levels than fold 0's 16). Links every object
recording (obj_misc train / test, obj_misc_t = extra recordings of fold 0's levels) into runs/smw/obj_fold<k>:
train = levels NOT in fold k, test = levels in fold k (the trainer's held-out probes). Level = file name before '~'.

    python3 scripts/dev/wm/build_fold.py 1
"""
from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

SOURCES = ('runs/smw/obj_misc/train', 'runs/smw/obj_misc/test', 'runs/smw/obj_misc_t/test')


def main() -> None:
    k = int(sys.argv[1])
    m = np.load('runs/smw/astar_v4_dev/student/meta.npz')
    fold = {str(lv): int(f) for lv, f in zip(m['levels'], m['fold'])}
    out = Path(f'runs/smw/obj_fold{k}')
    n = Counter()
    for part in ('train', 'test'):
        (out / part).mkdir(parents=True, exist_ok=True)
        for f in (out / part).glob('*.npz'):
            f.unlink()
    for src in SOURCES:
        for f in sorted(Path(src).glob('*.npz')):
            if not f.stat().st_size:
                continue
            lv = f.name.split('~')[0]
            part = 'test' if fold[lv] == k else 'train'
            os.symlink(f.resolve(), out / part / f.name)
            n[part] += 1
    lv_tr = {f.name.split('~')[0] for f in (out / 'train').glob('*.npz')}
    print(f'obj_fold{k}: {n["train"]} training files ({len(lv_tr)} levels), {n["test"]} held-out files', flush=True)


if __name__ == '__main__':
    main()
