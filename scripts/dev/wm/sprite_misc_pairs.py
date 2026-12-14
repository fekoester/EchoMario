#!/usr/bin/env python
"""Do the extra RAM fields decide a sprite's movement? (2026-12-10) A test that does not depend on group sizes: inside
each group of sprite steps with exactly equal recorded input (as sprite_determinism.py), pairs of steps are compared;
P(movement differs > 2 px | the extra field is equal) vs P(... | it differs). If the field carries the missing
information, the first is much smaller; for a random field (control) both are equal. Fields: the frame counter $14,
each of the 22 sprite tables (smw_objects.SPR_MISC), all tables together, everything, and a random byte.

    PYTHONPATH=scripts .venv/bin/python scripts/dev/wm/sprite_misc_pairs.py --files 120
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from smw_obj_model import WIDE_C0, WIDE_COLS, WIDE_R0, WIDE_ROWS
from smw_objects import SPR_MISC


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='runs/smw/obj_misc/train')
    p.add_argument('--files', type=int, default=120)
    p.add_argument('--pairs', type=int, default=60, help='pairs sampled per group')
    a = p.parse_args()
    files = sorted(f for f in Path(a.data).glob('*.npz') if f.stat().st_size)
    files = sorted(np.random.default_rng(0).choice(files, min(a.files, len(files)), replace=False).tolist())
    groups = defaultdict(list)  # base key -> [(mv (2,), frame, tables (22,), rand)]
    rng = np.random.default_rng(1)
    for f in files:
        z = np.load(f)
        cache = f.parent.parent / 'wide' / f.parent.name / (f.stem + '.npy')
        if 'obj_sprites_misc' not in z.files or not cache.exists():
            continue
        wide = np.load(cache)
        mar, spr, smisc, gmisc = z['obj_mario'], z['obj_sprites'], z['obj_sprites_misc'], z['obj_misc']
        tgt, st = z['obj_tgt'], z['status']
        dx, dy = z['dx'].astype(int), z['dy'].astype(int)
        root = z['frame_obj'][z['ctx'][:, -1]]
        ok_b = root >= 0
        uniq, inv = np.unique(root[ok_b], return_inverse=True)
        if len(uniq) != len(wide):
            continue
        rid = np.full(len(root), -1)
        rid[ok_b] = inv
        for k in range(1, 30, 2):
            ok = ok_b & (tgt[:, k - 1] >= 0) & (tgt[:, k] >= 0) & (st[:, :k].max(1) == 0)
            b = np.where(ok)[0]
            cur, nxt = tgt[b, k - 1], tgt[b, k]
            s0, s1 = spr[cur].astype(int), spr[nxt].astype(int)
            mmx, mmy = dx[b, k] - dx[b, k - 1], dy[b, k] - dy[b, k - 1]
            sub = mar[root[b], 2:4].astype(np.float32) * 16
            m_in = np.mod(sub + np.stack([dx[b, k - 1], dy[b, k - 1]], -1), 16)
            dc = np.floor((sub[:, 0] + dx[b, k - 1]) / 16).astype(int)
            dr = np.floor((sub[:, 1] + dy[b, k - 1]) / 16).astype(int)
            for i in range(12):
                pres = (s0[:, i, 0] > 0) & (s1[:, i, 0] > 0) & (s0[:, i, 1] == s1[:, i, 1])
                far = (np.abs(s0[:, i, 3]) > 80) | (np.abs(s0[:, i, 4]) > 80)
                others = np.zeros(len(b), bool)
                for j in range(12):
                    if j != i:
                        others |= (s0[:, j, 0] > 0) & (np.abs(s0[:, j, 3] - s0[:, i, 3]) < 48) & \
                            (np.abs(s0[:, j, 4] - s0[:, i, 4]) < 48)
                for q in np.where(pres & far & ~others)[0]:
                    sx, sy = s0[q, i, 3], s0[q, i, 4]
                    cx = int(np.floor((m_in[q, 0] + sx) / 16))
                    cy = int(np.floor((m_in[q, 1] + sy - 16) / 16))
                    r0, c0 = WIDE_R0 + dr[q] + cy - 2, WIDE_C0 + dc[q] + cx - 2
                    if not (0 <= r0 and r0 + 4 <= WIDE_ROWS and 0 <= c0 and c0 + 4 <= WIDE_COLS):
                        continue
                    patch = wide[rid[b[q]], r0:r0 + 4, c0:c0 + 4]
                    if (patch == 0x201).any():
                        continue
                    row = s0[q, i]
                    key = (row[1], row[2], row[15], row[5], row[6], row[7] & 1, row[14], row[16], row[17], row[18],
                           (m_in[q, 0] + sx) % 16, (m_in[q, 1] + sy) % 16, patch.tobytes())
                    mv = (s1[q, i, 3] - sx + mmx[q], s1[q, i, 4] - sy + mmy[q])
                    groups[key].append((mv, int(gmisc[cur[q], 3]), smisc[cur[q], i].copy(), int(rng.integers(256)),
                                        row[1]))
    fields = {'frame counter $14': lambda x: x[1], 'random byte (control)': lambda x: x[3],
              'all 22 sprite tables': lambda x: x[2].tobytes(), 'tables + frame': lambda x: (x[2].tobytes(), x[1])}
    for t, addr in enumerate(SPR_MISC):
        fields[f"table ${addr:04X}"] = (lambda j: lambda x: int(x[2][j]))(t)
    tally = {name: [0, 0, 0, 0] for name in fields}  # same: differ, n; different: differ, n
    n_groups = 0
    for v in groups.values():
        if len(v) < 2:
            continue
        n_groups += 1
        n = len(v)
        ia = rng.integers(n, size=a.pairs)
        ib = rng.integers(n, size=a.pairs)
        keep = ia != ib
        for x, y in zip(ia[keep], ib[keep]):
            p1, p2 = v[x], v[y]
            differ = abs(p1[0][0] - p2[0][0]) + abs(p1[0][1] - p2[0][1]) > 2
            for name, fn in fields.items():
                same = fn(p1) == fn(p2)
                t = tally[name]
                if same:
                    t[0] += differ
                    t[1] += 1
                else:
                    t[2] += differ
                    t[3] += 1
    print(f'{len(files)} files, {n_groups} groups of equal recorded sprite input with 2+ steps')
    print(f'  {"field":24s} P(differ | field equal)   P(differ | field differs)   pairs equal / differing')
    rows = []
    for name, (d1, n1, d2, n2) in tally.items():
        rows.append((name, d1 / max(n1, 1), d2 / max(n2, 1), n1, n2))
    for name, p1, p2, n1, n2 in sorted(rows, key=lambda r: r[1] - r[2]):
        print(f'  {name:24s} {p1:10.1%}               {p2:10.1%}               {n1:8d} / {n2:8d}')


if __name__ == '__main__':
    main()
