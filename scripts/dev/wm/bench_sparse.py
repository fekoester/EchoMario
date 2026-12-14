#!/usr/bin/env python
"""Where does the time of one imagined rollout (30 decisions x 128 plans per episode) go? For a world model (slot or
sparse architecture): wall time per round vs GPU kernel time (sum of kernel durations from the profiler) for several
episode batch sizes, kernel launches per step, and GPU->CPU syncs. Wall >> kernel time = launch / Python overhead.

    PYTHONPATH=scripts:scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/bench_sparse.py runs/smw/obj_f0/models/osp2.npz
"""
from __future__ import annotations

import argparse
import time
from functools import partial

import rocm_fast  # noqa: F401  (before torch)
import torch
from bench_planner import states
from smw_obj_model import ObjectWorldModel
from smw_wm_play import PLAN, ObjPlanner, obj_step


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights', nargs='?', default='')
    p.add_argument('--arch', default='sparse', help='random weights of this architecture when no weights are given')
    p.add_argument('--episodes', default='1,4,8,16,32')
    p.add_argument('--compile', action='store_true')
    p.add_argument('--split', action='store_true', help='sparse: split_attention instead of SDPA over the concatenation')
    p.add_argument('--top', type=int, default=0, help='list the top kernels (largest batch)')
    a = p.parse_args()
    gs = list(map(int, a.episodes.split(',')))
    objs = states(max(gs))
    w = a.weights or 'runs/smw/obj_f0/models/owm1.npz'
    pl = ObjPlanner(w, 'cuda', 128, 0, 32, 20.0, 5.0, n_mut=8, compile=a.compile)
    if not a.weights:
        m = ObjectWorldModel(arch=a.arch).cuda().eval()
        pl.omodels = [m]
        pl.step_fn = {id(m): torch.compile(partial(obj_step, m), dynamic=False) if a.compile else partial(obj_step, m)}
    model = pl.omodels[0]
    for blk in getattr(model, 'blocks', []):
        blk.split = a.split
    arch = getattr(model, 'arch', 'slots')
    print(f'{w if a.weights else "random " + a.arch}: arch {arch}, compile {a.compile}', flush=True)
    for g in gs:
        ctx = pl.batch(objs[:g])
        plans = torch.randint(0, 10, (g, 128, PLAN), device='cuda', generator=torch.Generator('cuda').manual_seed(0))
        for _ in range(2):
            pl.imagine(model, ctx, plans)
        torch.cuda.synchronize()
        ts = []
        for _ in range(3):
            t = time.perf_counter()
            pl.imagine(model, ctx, plans)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA,
                                                torch.profiler.ProfilerActivity.CPU]) as prof:
            pl.imagine(model, ctx, plans)
            torch.cuda.synchronize()
        ev = prof.key_averages()
        gpu = [e for e in ev if e.device_type.name == 'CUDA']  # kernels only (ops would count their time again)
        kern = sum(e.self_device_time_total for e in gpu) / 1e3  # ms
        n_kern = sum(e.count for e in gpu)
        if a.top and g == gs[-1]:
            for e in sorted(gpu, key=lambda e: -e.self_device_time_total)[:a.top]:
                print(f'      {e.self_device_time_total / 1e3:7.1f} ms {e.count:5d}x  {e.key[:90]}')
        syncs = sum(e.count for e in ev if e.key in ('aten::item', 'aten::_local_scalar_dense'))
        wall = 1e3 * min(ts)
        print(f'  {g:3d} episodes ({g * 128:5d} plans): {wall:7.0f} ms per round, GPU kernels {kern:7.0f} ms '
              f'({kern / wall:4.0%} busy) | {wall / g:6.1f} ms per episode-decision | {n_kern / PLAN:5.0f} kernels and '
              f'{syncs / PLAN:3.1f} syncs per step', flush=True)


if __name__ == '__main__':
    main()
