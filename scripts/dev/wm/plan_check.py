#!/usr/bin/env python
"""Diagnosis of the world-model player (CPU, .venv): play a few episodes with the planner of smw_wm_play.py; at each
decision also play the chosen plan (and one random sticky plan) in a copy of the real game and compare the model's
prediction (P(dead by decision 30), ground gained) with what really happens.

    PYTHONPATH=scripts .venv/bin/python scripts/dev/wm/plan_check.py runs/smw/wm_f0/models/wm1.npz Bridges1 YoshiIsland2
"""
import json
import sys
import time

import numpy as np
import torch
from smw_wm_collect import PLAN, pack
from smw_wm_play import Planner
from smw_world_model import CTX

from echomario.envs.smw_env import SMWEnv, grid_kwargs

torch.set_num_threads(8)
cfg = json.load(open('runs/smw/astar_v4_dev/results.json'))['config']
CEM = int(__import__('os').environ.get('CEM', '1'))
pl = Planner(sys.argv[1], 'cpu', 256, CEM, 32, 20.0, 5.0, n_mut=16 if CEM else 0)


def outcome(env, plan):
    s, through = env.get_sim_state(), env.through_exits
    env.through_exits = False
    max0, st = env.track.max_x, 0
    for k in range(PLAN):
        for _ in range(4):
            env.emulate(int(plan[k]))
            _o, _r, te, tr, info = env._after_step(compute_obs=False)
            if info['died']:
                st = 1
                break
            if info['reached_goal'] or info['exit']:
                st = 2
                break
        if st:
            break
    gain = env.track.max_x - max0
    env.set_sim_state(s)
    env.through_exits = through
    return st, gain / 16


rows = []
for level in sys.argv[2:]:
    env = SMWEnv(level, max_steps=3600, **grid_kwargs(cfg))
    env.through_exits = True
    obs, info = env.reset()
    env.set_render(False)
    toks, prev, t = [], torch.zeros(1, PLAN, dtype=torch.long), 0
    done = False
    while not done:
        tok = pl.encode([pack(np.asarray(obs, np.float32))])
        toks.append(tok[0])
        c = toks[-CTX:]
        ctx = torch.stack([c[0]] * (CTX - len(c)) + c)[None]
        best = pl.plan(ctx, prev)[0]
        rnd = pl.sticky(1, 1)[0]
        with torch.inference_mode(), torch.autocast('cpu', enabled=False):
            stl, mot = pl.model.heads(pl.model(ctx, torch.stack([best[0], rnd[0]])[None]))
        pdead = stl.float().softmax(-1)[0, :, -1, 1].numpy()
        pgain = mot.float()[0, :, -1, 0].numpy()
        tb, gb = outcome(env, best[0].numpy())
        tr_, gr = outcome(env, rnd[0].numpy())
        rows.append((level, t, pdead[0], tb == 1, pgain[0], gb, pdead[1], tr_ == 1, pgain[1], gr))
        prev = best
        a = int(best[0, 0])
        for _ in range(4):
            obs, _r, te, trn, info = env.step(a)
            t += 1
            if te or trn:
                done = True
                break
    env.close()
    print(f"{level}: progress {info['progress']:.2f} died {info['died']} after {t} steps", flush=True)
r = np.array([x[2:] for x in rows], float)
print(f'{len(r)} decisions')
print(f'chosen plans: predicted P(dead) {r[:, 0].mean():.3f}, really dead {r[:, 1].mean():.3f}; predicted gain {r[:, 2].mean():.1f}, real {r[:, 3].mean():.1f} tiles')
print(f'random plans: predicted P(dead) {r[:, 4].mean():.3f}, really dead {r[:, 5].mean():.3f}; predicted gain {r[:, 6].mean():.1f}, real {r[:, 7].mean():.1f} tiles')
print('last 12 decisions of each episode (level, step, chosen: P(dead) dead gain_pred gain_real):')
for lv in sys.argv[2:]:
    for x in [x for x in rows if x[0] == lv][-12:]:
        print(f'  {x[0]:14s} {x[1]:4d}  {x[2]:.2f} {int(x[3])}  {x[4]:5.1f} {x[5]:5.1f}')
