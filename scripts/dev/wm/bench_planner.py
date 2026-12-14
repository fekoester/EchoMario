#!/usr/bin/env python
"""Speed of the object-WM planner's imagination (ObjPlanner.value: 128 plans x 30 decisions per episode) on recorded
held-out states, for several batch sizes (episodes planned together) and ensemble sizes; optional torch profiler
table of the top GPU ops. Used to find and check speedups of the play loop.

    PYTHONPATH=scripts ~/venvs/rocm/bin/python scripts/dev/wm/bench_planner.py --models 1,3 --episodes 1,4,8
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import rocm_fast  # noqa: F401  (before torch)
import torch
from smw_wm_play import PLAN, ObjPlanner

M = 'runs/smw/obj_f0/models'
ENS = [f'{M}/owm1.npz', f'{M}/owm2.npz', f'{M}/owm3.npz']


def states(n: int) -> list[dict]:
    f = sorted(Path('runs/smw/obj_f0/test').glob('*.npz'))[3]
    z = np.load(f)
    roots = np.unique(z['frame_obj'][z['ctx'][:, -1]])
    roots = roots[roots >= 0][:: max(1, len(roots) // n)][:n]
    return [{'mario': z['obj_mario'][i], 'sprites': z['obj_sprites'][i], 'extended': z['obj_extended'][i],
             'cluster': z['obj_cluster'][i], 'bounce': z['obj_bounce'][i], 'tiles': z['obj_tiles'][i]} for i in roots]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--models', default='1,3')
    p.add_argument('--episodes', default='1,4,8')
    p.add_argument('--reps', type=int, default=3)
    p.add_argument('--profile', action='store_true')
    a = p.parse_args()
    objs = states(max(map(int, a.episodes.split(','))))
    for nm in map(int, a.models.split(',')):
        pl = ObjPlanner(','.join(ENS[:nm]), 'cuda', 128, 0, 32, 20.0, 5.0, n_mut=8, risk=1.0, gain_cap=27)
        for g in map(int, a.episodes.split(',')):
            ctx = pl.batch(objs[:g])
            prev = torch.zeros(g, PLAN, dtype=torch.long, device='cuda')
            pl.gen.manual_seed(0)
            pl.plan(ctx, prev)  # warm-up
            torch.cuda.synchronize()
            ts = []
            for _ in range(a.reps):
                pl.gen.manual_seed(0)
                t = time.time()
                best, pd, gain = pl.plan(ctx, prev)
                torch.cuda.synchronize()
                ts.append(time.time() - t)
            ms = 1000 * min(ts)
            print(f'{nm} models, {g:2d} episodes: {ms:7.0f} ms per round, {ms / g:6.0f} ms per episode-decision | '
                  f'pd {pd[0].item():.4f} gain {gain[0].item():.2f}', flush=True)
            if a.profile and g == max(map(int, a.episodes.split(','))):
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA]) as prof:
                    pl.plan(ctx, prev)
                    torch.cuda.synchronize()
                print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=25))


if __name__ == '__main__':
    main()
