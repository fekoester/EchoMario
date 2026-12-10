#!/usr/bin/env python
"""Untrained tile embeddings (2026-12-10): a tile id that never (or almost never) occurs in the training maps keeps its
random initial embedding, and the model may read it as ground. Found at LE8 (killer spot of every run): its line-like
"staircase" and lower "platform" are tile 0x029, never in the training maps; real Mario falls through, the model
imagines landing on it. In SMW a tile's behaviour follows its number range (0x020-0x02F: air 0x025, coins ...), so
here every row of a tile id seen < --min times in the training maps is replaced by the mean of the well-seen rows of
its 16-id range (or of its 256-id page). No training.

    .venv/bin/python scripts/dev/wm/fix_unseen_tiles.py runs/smw/obj_f0/models/ospFR.npz runs/smw/obj_f0/models/ospFRt.npz
"""
from __future__ import annotations

import argparse
import glob
from collections import Counter

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dst')
    p.add_argument('--maps', default='runs/smw/obj_misc/wide/train/*.npy,runs/smw/obj_f0/wide/train/*.npy')
    p.add_argument('--min', type=int, default=200)
    a = p.parse_args()
    cnt: Counter = Counter()
    for pat in a.maps.split(','):
        for f in sorted(glob.glob(pat)):
            u, n = np.unique(np.load(f), return_counts=True)
            cnt.update(dict(zip(u.tolist(), n.tolist())))
    z = dict(np.load(a.src))
    emb = z['w:tile.weight'].copy()
    seen = np.array([cnt.get(i, 0) >= a.min for i in range(len(emb))])
    fixed = []
    for i in np.where(~seen)[0]:
        grp = [j for j in range(i & ~0xF, min((i & ~0xF) + 16, len(emb))) if seen[j]]
        if not grp:
            grp = [j for j in range(i & ~0xFF, min((i & ~0xFF) + 256, len(emb))) if seen[j]]
        if grp:
            emb[i] = emb[grp].mean(0)
            fixed.append(i)
    z['w:tile.weight'] = emb
    np.savez(a.dst, **z)
    print(f'{len(emb)} tile ids, {seen.sum()} seen >= {a.min} times; {len(fixed)} rows replaced by their range mean '
          f'(e.g. {", ".join(hex(i) for i in fixed[:12])}) -> {a.dst}')
    for t in (0x29, 0xA3, 0xA9, 0xA0, 0x26, 0x1AF):
        print(f'  0x{t:03X}: seen {cnt.get(t, 0)} times, {"replaced" if t in fixed else "kept"}')


if __name__ == '__main__':
    main()
