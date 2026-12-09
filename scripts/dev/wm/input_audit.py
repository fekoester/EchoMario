#!/usr/bin/env python
"""Is information the object world model needs missing from its input? (2026-12-09, Felix: go over the whole pipeline)
Checks on the recorded held-out data (numpy only, no model):

  1 previous button: SMW starts a jump only on a fresh press of B (or A). The model sees only this decision's button,
    not whether B was already held in the previous decision. Among decisions on the ground with B held: how often
    Mario leaves the ground, split by whether the previous decision also held B.
  2 terrain window: the model's terrain is the 22 x 28 window at the plan's start (Mario's feet on row 12, column 6),
    shifted with Mario; tiles that were outside it are unknown. After k decisions: share of alive plans where the
    tiles around Mario (2 left .. 5 right, 3 up .. 2 down) contain unknown cells.
  3 despawns: sprites vanish when they leave the camera area, and the camera is not in the input (it lags Mario).
    For sprites that vanish while in normal status (not killed): where they were relative to Mario before vanishing.
  4 timers: sprite timers enter only as "> 0"; how many distinct values they really take.

    .venv/bin/python scripts/dev/wm/input_audit.py --files 40
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROWS, COLS, FEET_ROW, MARIO_COL = 22, 28, 12, 6
JUMP = {3, 4, 5, 7}  # jump, right_jump, right_run_jump, left_jump (B held)
KS = (4, 8, 12, 16, 20, 30)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='runs/smw/obj_f0/test')
    p.add_argument('--files', type=int, default=40)
    a = p.parse_args()
    files = sorted(Path(a.data).glob('*.npz'))
    files = sorted(np.random.default_rng(0).choice(files, min(a.files, len(files)), replace=False).tolist())
    jump = {True: [0, 0], False: [0, 0]}  # prev B held -> [left ground, n]
    unk = {k: [0, 0] for k in KS}
    far = {k: [] for k in KS}
    desp_x, desp_y = [], []
    timers = [set(), set(), set()]
    for f in files:
        z = np.load(f)
        if 'obj_tgt' not in z.files:
            continue
        act, st, tgt = z['actions'].astype(int), z['status'], z['obj_tgt']
        mar, spr = z['obj_mario'].astype(np.float32), z['obj_sprites']
        root = z['frame_obj'][z['ctx'][:, -1]]
        dx, dy = z['dx'].astype(int), z['dy'].astype(int)
        nb = len(act)
        # 1 previous button
        for k in range(1, 30):
            ok = (tgt[:, k - 1] >= 0) & (tgt[:, k] >= 0) & (st[:, k - 1] == 0)
            cur, nxt = tgt[ok, k - 1], tgt[ok, k]
            on_ground = mar[cur, 8] > 0.5
            b_now = np.isin(act[ok, k], list(JUMP))
            b_prev = np.isin(act[ok, k - 1], list(JUMP))
            left = mar[nxt, 9] > 0.5  # in the air after the decision
            for prev in (True, False):
                m = on_ground & b_now & (b_prev == prev)
                jump[prev][0] += int(left[m].sum())
                jump[prev][1] += int(m.sum())
        # 2 terrain window: Mario's tile offset from the start after k decisions (real movement)
        ok_r = root >= 0
        sub = np.zeros((nb, 2))
        sub[ok_r] = mar[root[ok_r], 2:4] * 16
        for k in KS:
            alive = ok_r & (st[:, :k].max(1) == 0) if k > 1 else ok_r
            dc = np.floor((sub[:, 0] + dx[:, k - 1]) / 16).astype(int)
            dr = np.floor((sub[:, 1] + dy[:, k - 1]) / 16).astype(int)
            # neighbourhood rows FEET_ROW-3 .. FEET_ROW+2, cols MARIO_COL-2 .. MARIO_COL+5 of the shifted view
            r_lo, r_hi = FEET_ROW - 3 + dr, FEET_ROW + 2 + dr
            c_lo, c_hi = MARIO_COL - 2 + dc, MARIO_COL + 5 + dc
            bad = (r_lo < 0) | (r_hi >= ROWS) | (c_lo < 0) | (c_hi >= COLS)
            unk[k][0] += int((bad & alive).sum())
            unk[k][1] += int(alive.sum())
            far[k].append(np.abs(dc[alive]))
        # 3 despawns: present in normal status (8) at frame t, absent at the next decision, same slot
        for k in range(1, 30):
            ok = (tgt[:, k - 1] >= 0) & (tgt[:, k] >= 0) & (st[:, k] == 0)
            s0, s1 = spr[tgt[ok, k - 1]], spr[tgt[ok, k]]
            m = (s0[..., 0] > 0) & (s0[..., 2] == 8) & (s1[..., 0] == 0)
            desp_x.append(s0[..., 3][m])
            desp_y.append(s0[..., 4][m])
        pres = spr[..., 0] > 0
        for j in range(3):
            timers[j].update(np.unique(spr[..., 16 + j][pres]).tolist())
    print(f'{len(files)} held-out files\n')
    print('1 previous button: on the ground, B held this decision -> Mario in the air afterwards')
    for prev in (False, True):
        n_left, n = jump[prev]
        print(f'  previous decision {"also held B" if prev else "without B  "}: {n_left / max(n, 1):6.1%} of {n}')
    print('\n2 terrain window: alive plans whose tiles around Mario include cells outside the start window')
    for k in KS:
        b, n = unk[k]
        d = np.concatenate(far[k])
        print(f'  after {k:2d} decisions: {b / max(n, 1):6.1%} of {n:6d} plans | Mario moved |dx| median {np.median(d):4.0f}, '
              f'90% {np.percentile(d, 90):4.0f} tiles')
    x, y = np.concatenate(desp_x), np.concatenate(desp_y)
    print(f'\n3 despawns in normal status: {len(x)} | x relative to Mario: 5/25/50/75/95% '
          f'{np.percentile(x, [5, 25, 50, 75, 95]).round().astype(int).tolist()} px | y: '
          f'{np.percentile(y, [5, 25, 50, 75, 95]).round().astype(int).tolist()} px')
    print(f'  share within 8 tiles (128 px) of Mario horizontally: {(np.abs(x) < 128).mean():.1%}')
    print('\n4 sprite timers (input: only "> 0"): distinct values '
          + ', '.join(f'timer{j}: {len(timers[j])}' for j in range(3)))


if __name__ == '__main__':
    main()
