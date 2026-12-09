#!/usr/bin/env python
"""Is a sprite's movement determined by what the model sees of it? (2026-12-10) Groups recorded sprite steps whose
input is exactly equal - type, status, state byte, speeds, facing, blocked bits, the three timers, the tile patch
around the sprite (4 x 4 from the stitched wide map) and its in-tile position - for sprites far from Mario (> 5 tiles,
no interaction), no other sprite within 3 tiles. If the sprite's own movement (relative to the level) or next
speed / status still differs inside a group, the game decides it with something not recorded (misc sprite tables,
sub-pixels, RNG). Per sprite type: how often.

    PYTHONPATH=scripts .venv/bin/python scripts/dev/wm/sprite_determinism.py --files 120
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from smw_obj_model import WIDE_C0, WIDE_COLS, WIDE_R0, WIDE_ROWS


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='runs/smw/obj_f0/train')
    p.add_argument('--files', type=int, default=120)
    p.add_argument('--misc', default='', help='comma-separated extra inputs in the key (recordings with the extra RAM '
                   'fields): spr = all sprites_misc tables, or table indices (e.g. 6,11), frame = frame counter $14 & 0xFF, '
                   'all = spr + frame')
    a = p.parse_args()
    use = set(a.misc.split(',')) if a.misc else set()
    tables = list(range(22)) if use & {'spr', 'all'} else [int(x) for x in use if x.isdigit()]
    frame = bool(use & {'frame', 'all'})
    rand = 'rand' in use  # control: a random 0..255 value in the key (splits groups like the frame counter does)
    rng = np.random.default_rng(1)
    files = sorted(f for f in Path(a.data).glob('*.npz') if f.stat().st_size)
    files = sorted(np.random.default_rng(0).choice(files, min(a.files, len(files)), replace=False).tolist())
    groups = defaultdict(list)
    n = 0
    for f in files:
        z = np.load(f)
        cache = f.parent.parent / 'wide' / f.parent.name / (f.stem + '.npy')
        if 'obj_tgt' not in z.files or not cache.exists():
            continue
        wide = np.load(cache)
        mar, spr = z['obj_mario'], z['obj_sprites']
        if (tables or frame) and 'obj_sprites_misc' not in z.files:
            continue
        smisc = z['obj_sprites_misc'] if tables else None
        gmisc = z['obj_misc'] if frame else None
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
            mmx = dx[b, k] - dx[b, k - 1]
            mmy = dy[b, k] - dy[b, k - 1]
            sub = mar[root[b], 2:4].astype(np.float32) * 16
            m_in = np.mod(sub + np.stack([dx[b, k - 1], dy[b, k - 1]], -1), 16)  # Mario's in-tile position now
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
                    cx = int(np.floor((m_in[q, 0] + sx) / 16))  # sprite centre column, relative to Mario's tile
                    cy = int(np.floor((m_in[q, 1] + sy - 16) / 16))
                    r0, c0 = WIDE_R0 + dr[q] + cy - 2, WIDE_C0 + dc[q] + cx - 2
                    if not (0 <= r0 and r0 + 4 <= WIDE_ROWS and 0 <= c0 and c0 + 4 <= WIDE_COLS):
                        continue
                    patch = wide[rid[b[q]], r0:r0 + 4, c0:c0 + 4]
                    if (patch == 0x201).any():
                        continue
                    row = s0[q, i]
                    key = (row[1], row[2], row[15], row[5], row[6], row[7] & 1, row[14], row[16], row[17], row[18],
                           (m_in[q, 0] + sx) % 16, (m_in[q, 1] + sy) % 16, patch.tobytes(),
                           smisc[cur[q], i, tables].tobytes() if tables else b'',
                           int(gmisc[cur[q], 3]) if frame else 0, int(rng.integers(256)) if rand else 0)
                    # own movement relative to the level = change of the relative position + Mario's movement
                    mv = (s1[q, i, 3] - sx + mmx[q], s1[q, i, 4] - sy + mmy[q])
                    groups[key].append((mv, (s1[q, i, 2], s1[q, i, 5], s1[q, i, 6], s1[q, i, 15])))
                    n += 1
    multi = {k: v for k, v in groups.items() if len(v) >= 2}
    print(f'{len(files)} files: {n} sprite steps far from Mario, {len(groups)} distinct inputs, {len(multi)} seen 2+ '
          f'times ({sum(len(v) for v in multi.values())} steps)')
    per_type = defaultdict(lambda: [0, 0, 0, []])
    for key, v in multi.items():
        mv = np.array([x[0] for x in v])
        d = (mv.max(0) - mv.min(0)).sum()
        t = per_type[key[0]]
        t[0] += 1
        t[1] += d > 2
        t[2] += len({x[1] for x in v}) > 1
        t[3].append(d)
    tot = np.concatenate([np.array(t[3]) for t in per_type.values()])
    print(f'all types: movement differs by > 2 px in {(tot > 2).mean():.1%} of groups, > 8 px in {(tot > 8).mean():.1%}; '
          f'mean spread {tot.mean():.2f} px')
    print('per sprite type (groups; movement > 2 px apart; next status / speed / state differ; mean spread px):')
    for typ, (g, d2, ds, sp) in sorted(per_type.items(), key=lambda t: -t[1][0])[:25]:
        print(f'  type 0x{typ:02X}: {g:6d} groups | moves differ {d2 / g:6.1%} | next state differs {ds / g:6.1%} | '
              f'spread {np.mean(sp):5.2f}')


if __name__ == '__main__':
    main()
