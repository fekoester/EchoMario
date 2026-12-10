#!/usr/bin/env python
"""Does the terrain change under Mario at the death spots? (2026-12-10) The planner imagines every plan on ONE snapshot
of the wide tile map (read from RAM at the decision). If the level's terrain moves (an interactive layer 2 that
scrolls, rises or sinks; blocks that crumble), the snapshot is stale within a few decisions. From the saved state 12
decisions before each death, the saved chosen plan is replayed in the real game; after every decision the wide map
is read again and compared, in level coordinates, with the snapshot (cells inside both maps): share of changed cells,
and of changed cells that switch between air and non-air.

    PYTHONPATH=scripts:src:scripts/dev/wm .venv/bin/python scripts/dev/wm/terrain_change.py runs/smw/obj_f0/deaths_fr
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from death_real import CFG, mario_xy
from smw_obj_model import WIDE_C0, WIDE_R0
from smw_objects import extract

from echomario.envs.smw_env import SMWEnv, grid_kwargs

AIR = 0x25


def origin(env) -> tuple[int, int]:
    """Level tile (row, col) of the wide map's cell (0, 0)."""
    x, y = mario_xy(env)
    return (int(y) + 24) // 16 - WIDE_R0, (int(x) + 8) // 16 - WIDE_C0


def main() -> None:
    d_dir = Path(sys.argv[1])
    off = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    cfg = json.loads(open(CFG).read())['config']
    per_level = defaultdict(list)
    for f in sorted(d_dir.glob('*.pkl')):
        if f.name.startswith('spots_'):
            continue
        d = pickle.load(open(f, 'rb'))
        ring = d['ring']
        if len(ring) < off:
            continue
        env = SMWEnv(d['level'], max_steps=d['max_steps'], **grid_kwargs(cfg))
        env.reset()
        env.set_render(False)
        env.through_exits = False
        env.set_sim_state(ring[-off]['sim'])
        w0, (r0, c0) = extract(env, wide=True)['tiles_wide'], origin(env)
        ch, ch_air = [], []
        for e in ring[-off:]:  # the decisions that were really played, button held 4 steps each
            for _ in range(4):
                env.emulate(int(e['plan'][0]))
                _o, _r, _te, _tr, info = env._after_step(compute_obs=False)
                if info['died']:
                    break
            if info['died']:
                break
            w, (r, c) = extract(env, wide=True)['tiles_wide'], origin(env)
            dr, dc = r - r0, c - c0  # cell (i, j) of w = cell (i + dr, j + dc) of w0
            i0, i1 = max(0, -dr), min(w.shape[0], w0.shape[0] - dr)
            j0, j1 = max(0, -dc), min(w.shape[1], w0.shape[1] - dc)
            a, b = w[i0:i1, j0:j1], w0[i0 + dr:i1 + dr, j0 + dc:j1 + dc]
            ok = (a != 0x200) & (b != 0x200)
            ch.append(((a != b) & ok).sum() / max(ok.sum(), 1))
            ch_air.append((((a == AIR) != (b == AIR)) & ok).sum() / max(ok.sum(), 1))
        env.close()
        per_level[d['level']].append((np.max(ch) if ch else 0, np.max(ch_air) if ch_air else 0))
        print(f'{f.stem:34s} cells changed (max over {len(ch)} decisions): {max(ch, default=0):6.1%}, air <-> solid '
              f'{max(ch_air, default=0):6.1%}', flush=True)
    print('\nper level (mean over spots): cells changed / air <-> non-air')
    for lv, v in sorted(per_level.items()):
        v = np.array(v)
        print(f'  {lv:17s} {v[:, 0].mean():6.1%} / {v[:, 1].mean():6.1%}')


if __name__ == '__main__':
    main()
