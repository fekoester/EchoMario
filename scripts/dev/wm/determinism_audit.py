#!/usr/bin/env python
"""Is Mario's movement determined by what the model sees? (2026-12-10) Groups recorded transitions whose input is
exactly equal - Mario's 24 state numbers, the button, the previous button, the terrain around him (rows feet-4 ..
feet+3, columns -3 .. +4, from the stitched wide map) - with no sprite / extended sprite within 6 tiles; if the
outcome (Mario's movement over the decision, his next state) still differs inside a group, something the model
does not see decides it (sub-pixels, RNG, hidden timers, ...). Reports how often and in which situations.

    PYTHONPATH=scripts .venv/bin/python scripts/dev/wm/determinism_audit.py --files 120
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from smw_obj_model import WIDE_C0, WIDE_COLS, WIDE_R0, WIDE_ROWS

FLAGS = ['small', 'big', 'cape', 'fire', 'ground', 'air', 'duck', 'climb', 'swim', 'spin', 'carry', 'yoshi', 'star',
         'invuln', 'face_r', 'pmeter', 'dying', 'anim', 'goal', 'net']


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='runs/smw/obj_f0/train')
    p.add_argument('--files', type=int, default=120)
    a = p.parse_args()
    files = sorted(f for f in Path(a.data).glob('*.npz') if f.stat().st_size)
    files = sorted(np.random.default_rng(0).choice(files, min(a.files, len(files)), replace=False).tolist())
    groups = defaultdict(list)  # key -> list of (dx, dy, next-state signature, flags)
    n_tr = 0
    for f in files:
        z = np.load(f)
        if 'obj_tgt' not in z.files:
            continue
        cache = f.parent.parent / 'wide' / f.parent.name / (f.stem + '.npy')
        if not cache.exists():
            continue
        wide = np.load(cache)
        mar, spr, ext = z['obj_mario'], z['obj_sprites'], z['obj_extended']
        tgt, st, act = z['obj_tgt'], z['status'], z['actions'].astype(int)
        dx, dy = z['dx'].astype(int), z['dy'].astype(int)
        root = z['frame_obj'][z['ctx'][:, -1]]
        ok_b = root >= 0
        uniq, inv = np.unique(root[ok_b], return_inverse=True)
        if len(uniq) != len(wide):
            continue
        rid = np.full(len(root), -1)
        rid[ok_b] = inv
        for k in range(1, 30):
            ok = ok_b & (tgt[:, k - 1] >= 0) & (tgt[:, k] >= 0) & (st[:, :k].max(1) == 0)
            b = np.where(ok)[0]
            cur, nxt = tgt[b, k - 1], tgt[b, k]
            s_cur, s_nxt = spr[cur], spr[nxt]
            near = ((s_cur[..., 0] > 0) & (np.abs(s_cur[..., 3]) < 96) & (np.abs(s_cur[..., 4]) < 96)).any(1)
            near |= ((s_nxt[..., 0] > 0) & (np.abs(s_nxt[..., 3]) < 96) & (np.abs(s_nxt[..., 4]) < 96)).any(1)
            e = ext[cur]
            near |= ((e[..., 0] > 0) & (np.abs(e[..., 1]) < 96) & (np.abs(e[..., 2]) < 96)).any(1)
            b, cur, nxt = b[~near], cur[~near], nxt[~near]
            sub = mar[root[b], 2:4].astype(np.float32) * 16
            dc = np.floor((sub[:, 0] + dx[b, k - 1]) / 16).astype(int)
            dr = np.floor((sub[:, 1] + dy[b, k - 1]) / 16).astype(int)
            r0, c0 = WIDE_R0 + dr - 4, WIDE_C0 + dc - 3
            inside = (r0 >= 0) & (r0 + 8 <= WIDE_ROWS) & (c0 >= 0) & (c0 + 8 <= WIDE_COLS)
            for j in np.where(inside)[0]:
                patch = wide[rid[b[j]], r0[j]:r0[j] + 8, c0[j]:c0[j] + 8]
                if (patch == 0x201).any():
                    continue
                key = (mar[cur[j]].tobytes(), act[b[j], k], act[b[j], k - 1], patch.tobytes())
                groups[key].append((dx[b[j], k] - dx[b[j], k - 1], dy[b[j], k] - dy[b[j], k - 1],
                                    mar[nxt[j]].tobytes(), mar[cur[j]].astype(np.float32)))
                n_tr += 1
    multi = [v for v in groups.values() if len(v) >= 2]
    n_multi = sum(len(v) for v in multi)
    print(f'{len(files)} files: {n_tr} transitions without sprites near Mario, {len(groups)} distinct inputs, '
          f'{len(multi)} inputs seen 2+ times ({n_multi} transitions)')
    diff_mv, diff_state, spread = 0, 0, []
    by_flag = defaultdict(lambda: [0, 0])
    for v in multi:
        mv = np.array([(x[0], x[1]) for x in v])
        d = (mv.max(0) - mv.min(0)).sum()
        spread.append(d)
        diff_mv += d > 0
        diff_state += len({x[2] for x in v}) > 1
        fl = v[0][3]
        for i, name in enumerate(FLAGS):
            if fl[i + 4] > 0.5:
                by_flag[name][0] += d > 0
                by_flag[name][1] += 1
    spread = np.array(spread)
    print(f'inputs with different outcomes: movement {diff_mv / len(multi):.1%}, next state {diff_state / len(multi):.1%}'
          f' | movement spread inside a group (px, x + y): mean {spread.mean():.2f}, 90% {np.percentile(spread, 90):.0f}, '
          f'max {spread.max():.0f}; > 2 px in {(spread > 2).mean():.1%}, > 8 px in {(spread > 8).mean():.1%}')
    print('by Mario state (groups with different movement / groups):')
    for name, (dd, n) in sorted(by_flag.items(), key=lambda t: -t[1][1]):
        print(f'  {name:7s} {dd / n:6.1%} of {n}')


if __name__ == '__main__':
    main()
