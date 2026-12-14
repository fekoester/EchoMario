#!/usr/bin/env python
"""Which sprite types matter at the death spots, and how well does the training data cover them? (2026-12-10)
1) Sprites within 64 px of Mario at the last saved decision of every death spot (all --save-deaths folders), per type.
2) Each type's share of the sprite frames in the training recordings (obj_misc + obj_f0 train) and on which training
   / held-out levels it occurs (level name before '~' in the file name).

    PYTHONPATH=scripts:src .venv/bin/python scripts/dev/wm/rare_sprites.py
"""
from __future__ import annotations

import glob
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def scan(pattern: str):
    cnt, levels = Counter(), defaultdict(Counter)
    for f in sorted(glob.glob(pattern)):
        z = np.load(f)
        if 'obj_sprites' not in z.files:
            continue
        s = z['obj_sprites']
        t = s[..., 1][s[..., 0] > 0]
        u, n = np.unique(t, return_counts=True)
        lv = Path(f).name.split('~')[0]
        for a, b in zip(u.tolist(), n.tolist()):
            cnt[a] += b
            levels[a][lv] += b
    return cnt, levels


def main() -> None:
    near, spots = Counter(), defaultdict(set)
    for d in ('deaths', 'deaths_fr', 'deaths_r', 'deaths_frt'):
        for f in sorted(Path('runs/smw/obj_f0', d).glob('*.pkl')):
            if f.name.startswith('spots_'):
                continue
            ring = pickle.load(open(f, 'rb'))['ring']
            sp = np.asarray(ring[-1]['objs']['sprites'], int)
            m = (sp[:, 0] > 0) & (np.abs(sp[:, 3]) < 64) & (np.abs(sp[:, 4]) < 64)
            for t in set(sp[m, 1].tolist()):
                near[t] += 1
                spots[t].add(f.stem.split('_')[0])
    tr, tr_lv = Counter(), defaultdict(Counter)
    for pat in ('runs/smw/obj_misc/train/*.npz', 'runs/smw/obj_f0/train/*.npz'):
        c, lv = scan(pat)
        tr.update(c)
        for k, v in lv.items():
            tr_lv[k].update(v)
    te, te_lv = scan('runs/smw/obj_misc/test/*.npz')
    T, E = sum(tr.values()), sum(te.values())
    print(f'training sprite frames {T}, held-out {E}; death spots with each type within 64 px of Mario at the end:')
    print(f'  {"type":5s} {"deaths":>6s} {"train share":>11s} {"held-out":>9s}  training levels (frames)  | death levels')
    for t, n in near.most_common(25):
        lv = ', '.join(f'{k} {v}' for k, v in tr_lv[t].most_common(4))
        print(f'  0x{t:02X} {n:6d} {tr[t] / T:11.4%} {te[t] / E:9.2%}  {lv or "NONE":40s} | {", ".join(sorted(spots[t]))}')


if __name__ == '__main__':
    main()
