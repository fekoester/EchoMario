#!/usr/bin/env python
"""What the world-model planner thinks while it plays (2026-12-12; stage 1 of think_video.py). Plays one level like
smw_wm_play.py --obj (same candidates: shifted best + 8 mutations + every button held + sticky random plans, 128 in
all, no CEM, death cost 20, gain cap 27, --wide-terrain) with one emulator process, and keeps per decision: the
chosen plan, its value / P(dead) / imagined ground, the value of all 128 candidates, and the imagined 30-decision
future of the chosen plan and the next best --alts candidates (Mario's movement, P(dead) per decision, the imagined
sprites of the chosen plan). Output: a pickle read by think_video.py (no ROM data in it).

    PYTHONPATH=scripts:scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/think_record.py \\
        runs/smw/obj_f0/models/ospF.npz --level LE8 --noop 0 --out runs/smw/videos/think/LE8_0_model.pkl
"""
from __future__ import annotations

import argparse
import os
import pickle
import secrets
import subprocess
import time
from collections import deque
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import rocm_fast  # noqa: F401  (before torch)
import torch
from smw_obj_model import step_state
from smw_wm_play import N_ACT, PLAN, ObjPlanner


@torch.inference_mode()
def imagine_batch(model, ctx: dict, plans: torch.Tensor) -> dict:
    """ctx: one episode's state (batch 1), plans (n, PLAN) -> per plan and decision: Mario's movement (px), P(dead) in
    that decision, and the imagined sprites (relative to imagined Mario)."""
    n = len(plans)
    s = {k: v.expand(n, *v.shape[1:]).clone() for k, v in ctx.items()}
    tiles0 = s.pop('tiles0') if 'tiles0' in s else s['tiles']
    sub0 = s['mario'][:, 2:4] * 16
    move = torch.zeros(n, 2, device=plans.device)
    alive = torch.ones(n, device=plans.device)
    mv, pdead, spr = [], [], []
    for k in range(PLAN):
        o = model(s, plans[:, k])
        o = {kk: v.float() for kk, v in o.items() if kk != 'overflow'}
        pr = o['status'].softmax(-1)
        pdead.append(alive * pr[:, 1])
        alive = alive * pr[:, 0]
        s, move = step_state(s, o, sub0, move, tiles0, plans[:, k])
        mv.append(move.clone())
        spr.append(s['spr'][0, :, [0, 1, 3, 4]].clone())  # chosen plan only: present, type, x, y
    return {'move': torch.stack(mv, 1).cpu().numpy().astype(np.float32),
            'pdead': torch.stack(pdead, 1).cpu().numpy().astype(np.float32),
            'spr': torch.stack(spr).cpu().numpy().astype(np.int16)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights')
    p.add_argument('--level', required=True)
    p.add_argument('--noop', type=int, default=0)
    p.add_argument('--out', required=True)
    p.add_argument('--alts', type=int, default=3)
    p.add_argument('--plans', type=int, default=128)
    p.add_argument('--max-steps', type=int, default=3600)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    a = p.parse_args()
    dev = 'cuda'
    pl = ObjPlanner(a.weights, dev, a.plans, 0, 32, 20.0, 5.0, seed=a.seed, n_mut=8, risk=1.0, gain_cap=27.0)
    model = pl.omodels[0]
    key = secrets.token_bytes(16)
    lis = Listener(('127.0.0.1', 0), authkey=key)
    env = dict(os.environ, PYTHONPATH='scripts', OMP_NUM_THREADS='1')
    env.pop('HSA_OVERRIDE_GFX_VERSION', None)
    proc = subprocess.Popen(['.venv/bin/python', '-W', 'ignore', 'scripts/smw_wm_env_server.py', str(lis.address[1]),
                             key.hex(), str(Path(a.base) / 'results.json')], env=env)
    conn = lis.accept()
    conn.send({'level': a.level, 'noop': a.noop, 'part': 'test', 'max_steps': a.max_steps, 'objects': True,
               'wide': True})
    prev = torch.zeros(1, PLAN, dtype=torch.long, device=dev)
    ohist: deque = deque(maxlen=16)
    decs, t0 = [], time.time()
    while True:
        kind, *msg = conn.recv()
        if kind == 'init':
            continue
        if kind == 'end':
            summary = msg[0]
            break
        objs = msg[3]
        ctx = pl.batch([objs], [list(ohist)])
        ohist.append(objs)
        ctx = {**ctx, 'prev': prev[:, 0]}
        shifted = torch.cat([prev[:, 1:], prev[:, -1:]], 1)[:, None]
        const = torch.arange(N_ACT, device=dev)[None, :, None].expand(1, N_ACT, PLAN)
        cand = torch.cat([shifted, pl.mutate(shifted.expand(1, pl.n_mut, PLAN)), const,
                          pl.sticky(1, pl.n_plans - 1 - pl.n_mut - N_ACT)], 1)
        val, pd, gain = (x[0] for x in pl.value(ctx, cand))
        order = val.argsort(descending=True)
        b = int(order[0])
        alts = [int(i) for i in order[1:] if not torch.equal(cand[0, i], cand[0, b])][:a.alts]
        idx = [b] + alts
        im = imagine_batch(model, ctx, cand[0, idx])
        prev = cand[:, b]
        decs.append({'plan': cand[0, b].cpu().numpy().astype(np.uint8), 'button': int(cand[0, b, 0]),
                     'val': val.cpu().numpy().astype(np.float32), 'pd': pd.cpu().numpy().astype(np.float32),
                     'gain': gain.cpu().numpy().astype(np.float32), 'idx': idx,
                     'alt_plans': cand[0, alts].cpu().numpy().astype(np.uint8),
                     'move': im['move'], 'pdead': im['pdead'], 'spr': im['spr'],
                     'mario0': np.asarray(objs['mario'], np.float32)})
        conn.send(cand[0, b].tolist())
        if len(decs) % 50 == 0:
            print(f'{a.level} decision {len(decs)}: {time.time() - t0:.0f} s, chosen P(dead) {float(pd[b]):.2f} '
                  f'ground {float(gain[b]):.1f}', flush=True)
    conn.send(None)
    proc.wait()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'wb') as fh:
        pickle.dump({'agent': 'model', 'weights': a.weights, 'level': a.level, 'noop': a.noop,
                     'max_steps': a.max_steps, 'summary': summary, 'decisions': decs}, fh)
    print(f"{a.level} noop {a.noop}: progress {summary['progress']:.2f} goal {int(summary['goal'])} died "
          f"{int(summary['died'])}, {len(decs)} decisions in {time.time() - t0:.0f} s -> {out}", flush=True)


if __name__ == '__main__':
    main()
