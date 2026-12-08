#!/usr/bin/env python
"""Statistical check of the planner's own imagination code (ObjPlanner.imagine, as in play) on recorded held-out
branch points (8 plans each, real outcomes): Brier@30 of P(dead), and the real death / gain of the plan the value picks.
For checking speed changes that alter the numbers like fp16 noise (flash attention, torch.compile): they must not change
these statistics. Also reports the planning speed.

    PYTHONPATH=scripts ~/venvs/rocm/bin/python scripts/dev/wm/planner_check.py runs/smw/obj_f0/models/owm1.npz --compile
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import rocm_fast  # noqa: F401  (before torch)
import torch
from obj_gain_check import DEATH_COST, N_PLANS, PLAN, load_plans
from smw_wm_play import ObjPlanner


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights')
    p.add_argument('--data', default='runs/smw/obj_f0/test')
    p.add_argument('--files', type=int, default=24)
    p.add_argument('--compile', action='store_true')
    p.add_argument('--fp32', action='store_true', help='reference path: fp32 weights + autocast, no Triton kernel')
    p.add_argument('--chunk', type=int, default=16, help='branch points planned together (episodes per GPU round)')
    a = p.parse_args()
    files = sorted(Path(a.data).glob('*.npz'))
    rng = np.random.default_rng(0)
    files = sorted(rng.choice(files, min(a.files, len(files)), replace=False).tolist())
    data = load_plans(files)
    pl = ObjPlanner(a.weights, 'cuda', 128, 0, 32, DEATH_COST, 5.0, n_mut=8, compile=a.compile, half=not a.fp32)
    model = pl.omodels[0]
    pds, gains, t_plan, n_rounds = [], [], 0.0, 0
    t0 = time.time()
    for d in data:
        n_g = len(d['act']) // N_PLANS
        for c in range(0, n_g, a.chunk):
            r = np.arange(c, min(n_g, c + a.chunk))
            objs = [{'mario': d['mario'][i * N_PLANS], 'sprites': d['spr'][i * N_PLANS],
                     'extended': d['ext'][i * N_PLANS], 'cluster': d['clu'][i * N_PLANS],
                     'bounce': d['bnc'][i * N_PLANS], 'tiles': d['tiles'][i * N_PLANS]} for i in r]
            plans = torch.tensor(np.stack([d['act'][i * N_PLANS:(i + 1) * N_PLANS] for i in r]).astype(np.int64),
                                 device='cuda')
            torch.cuda.synchronize()
            t = time.time()
            pd, _, gain = pl.imagine(model, pl.batch(objs), plans)
            torch.cuda.synchronize()
            if n_rounds >= 3:  # after warm-up / compiling
                t_plan += time.time() - t
            n_rounds += 1
            pds.append(pd.cpu().numpy().ravel())
            gains.append(gain.cpu().numpy().ravel())
    pd, gain = np.concatenate(pds), np.concatenate(gains)
    st = np.concatenate([d['st'][:len(d['act']) // N_PLANS * N_PLANS] for d in data])
    dead = (st == 1).any(1)
    dead_at = np.where(dead, (st == 1).argmax(1), PLAN)
    rg_all = np.concatenate([d['gain'][:len(d['act']) // N_PLANS * N_PLANS] for d in data]) / 16
    rg = np.array([rg_all[i, :max(1, dead_at[i])].max() for i in range(len(st))])
    val = ((1 - pd) * gain - DEATH_COST * pd).reshape(-1, N_PLANS)
    b = val.argmax(1)
    i = np.arange(len(b))
    print(f"{Path(a.weights).stem} {'compiled' if a.compile else 'eager'}{' fp32' if a.fp32 else ''}: {len(pd)} plans | Brier@30 "
          f"{((pd - dead) ** 2).mean():.4f} | P(dead) mean {pd.mean():.3f} (real {dead.mean():.3f}) | value-picked plan "
          f"dies {dead.reshape(-1, N_PLANS)[i, b].mean():.3f}, real gain {rg.reshape(-1, N_PLANS)[i, b].mean():.2f} | "
          f"{1000 * t_plan / max(1, n_rounds - 3):.0f} ms per round of {a.chunk} branch points, total "
          f"{time.time() - t0:.0f} s", flush=True)


if __name__ == '__main__':
    main()
