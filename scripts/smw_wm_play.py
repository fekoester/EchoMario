#!/usr/bin/env python
"""Plays SMW with the learned world model (smw_world_model.py) as the only "simulator": at every decision it scores
a few hundred candidate plans of 30 buttons inside the model and plays the first button of the best one (model
predictive control). No emulator save / load: a standalone player.

Candidates per decision: sticky random plans (as in the training data), every button held for 4 s, and the previous
decision's best plan shifted by one decision plus mutations of it; then --cem rounds keep the best --elite plans and
mutate them (each decision re-drawn with probability 0.2). Value of a plan: (1 - P(dead)) * ground gained - 20 tiles *
P(dead) + 5 tiles * P(goal / door), all predicted for decision 30 (4 s).

Runs as one process on the GPU (~/venvs/rocm) with --workers emulator processes (smw_wm_env_server.py, .venv); every
round all running episodes send their newest frame, the frames are encoded once (tokens cached per episode), and all
episodes are planned in one batch.

Protocol as smw_transformer_eval.py (held-out levels from --starts, training levels from --train-starts, through doors
and pipes, 3600 steps). Results: <weights stem>.<tag>.play.json.

    PYTHONPATH=scripts ~/venvs/rocm/bin/python scripts/smw_wm_play.py runs/smw/wm_f0/models/wm.npz --workers 15
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import time
import warnings
from collections import deque
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch
from smw_world_model import CTX, PLAN, WorldModel

warnings.filterwarnings('ignore', message='.*attention on Current AMD GPU is still experimental.*')
N_ACT, MOVE = 10, 8


class Planner:
    def __init__(self, path: str, dev: str, n_plans: int, cem: int, elite: int, death_cost: float, goal_bonus: float,
                 seed: int = 0, n_mut: int = 16):
        z = np.load(path, allow_pickle=True)
        kw = json.loads(str(z['kw']))
        self.model = WorldModel(**kw).to(dev).eval()
        self.model.load_state_dict({n[2:]: torch.from_numpy(z[n]) for n in z.files if n.startswith('w:')})
        self.lut = np.zeros(1 << 13, np.uint8)  # cell bit pattern -> code (patterns never seen in training -> empty)
        self.lut[z['book']] = np.arange(len(z['book']))
        self.known = np.zeros(1 << 13, bool)
        self.known[z['book']] = True
        self.dev, self.n_plans, self.cem, self.elite, self.n_mut = dev, n_plans, cem, elite, n_mut
        self.death_cost, self.goal_bonus = death_cost, goal_bonus
        self.gen = torch.Generator(dev).manual_seed(seed)
        self.unknown_cells = 0
        self.scale = torch.tensor([48.0, 64.0], device=dev)

    def rand(self, *shape):
        return torch.rand(shape, device=self.dev, generator=self.gen)

    def randint(self, n, *shape):
        return torch.randint(n, shape, device=self.dev, generator=self.gen)

    def sticky(self, g: int, n: int) -> torch.Tensor:
        p = self.randint(MOVE, g, n, PLAN)
        p[..., 0] = torch.where(self.rand(g, n) < 0.15, self.randint(N_ACT, g, n), p[..., 0])
        keep = self.rand(g, n, PLAN) < 0.7
        for k in range(1, PLAN):
            p[..., k] = torch.where(keep[..., k], p[..., k - 1], p[..., k])
        return p

    def mutate(self, plans: torch.Tensor, p: float = 0.2) -> torch.Tensor:
        return torch.where(self.rand(*plans.shape) < p, self.randint(MOVE, *plans.shape), plans)

    @torch.inference_mode()
    def encode(self, frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> torch.Tensor:
        """Packed frames -> tokens (n, d); the batch is padded to a multiple of 16 (fixed conv shapes)."""
        pat = np.stack([f[0] for f in frames])
        self.unknown_cells += int((~self.known[pat]).sum())
        n = len(frames)
        size = -(-n // 16) * 16
        idx = np.r_[np.arange(n), np.full(size - n, n - 1)]
        code = torch.from_numpy(self.lut[pat][idx].astype(np.int64)).to(self.dev)
        vel = torch.from_numpy(np.stack([f[1] for f in frames])[idx]).to(self.dev).float() / self.scale
        sc = torch.from_numpy(np.stack([f[2] for f in frames])[idx]).to(self.dev).float()
        with torch.autocast('cuda', dtype=torch.float16):
            return self.model.enc(code, vel, sc)[:n]

    @torch.inference_mode()
    def value(self, ctx: torch.Tensor, plans: torch.Tensor) -> torch.Tensor:
        with torch.autocast('cuda', dtype=torch.float16):
            st, mot = self.model.heads(self.model(ctx, plans)[..., -1:, :])
        pr = st.float().softmax(-1)[..., 0, :]
        gain = mot.float()[..., 0, 0]
        return (1 - pr[..., 1]) * gain - self.death_cost * pr[..., 1] + self.goal_bonus * pr[..., 2]

    @torch.inference_mode()
    def plan(self, ctx: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        """ctx (G, CTX, d) tokens, prev (G, PLAN) previous best plans -> best plans (G, PLAN)."""
        g = len(ctx)
        shifted = torch.cat([prev[:, 1:], prev[:, -1:]], 1)[:, None]
        const = torch.arange(N_ACT, device=self.dev)[None, :, None].expand(g, N_ACT, PLAN)
        n_mut = self.n_mut
        cand = torch.cat([shifted, self.mutate(shifted.expand(g, n_mut, PLAN)), const,
                          self.sticky(g, self.n_plans - 1 - n_mut - N_ACT)], 1)
        val = self.value(ctx, cand)
        for _ in range(self.cem):
            top = val.topk(self.elite, 1).indices
            elites = torch.gather(cand, 1, top[..., None].expand(-1, -1, PLAN))
            pick = self.randint(self.elite, g, self.n_plans - self.elite)
            new = self.mutate(torch.gather(elites, 1, pick[..., None].expand(-1, -1, PLAN)))
            cand = torch.cat([elites, new], 1)
            val = torch.cat([torch.gather(val, 1, top), self.value(ctx, new)], 1)
        return torch.gather(cand, 1, val.argmax(1)[:, None, None].expand(-1, 1, PLAN))[:, 0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights')
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--workers', type=int, default=15)
    p.add_argument('--starts', default='0,20')
    p.add_argument('--train-starts', default='0')
    p.add_argument('--parts', default='test,train')
    p.add_argument('--plans', type=int, default=256)
    p.add_argument('--cem', type=int, default=1)
    p.add_argument('--elite', type=int, default=32)
    p.add_argument('--mutations', type=int, default=16, help='mutated copies of the shifted previous best plan')
    p.add_argument('--death-cost', type=float, default=20.0)
    p.add_argument('--goal-bonus', type=float, default=5.0)
    p.add_argument('--max-steps', type=int, default=3600)
    p.add_argument('--tag', default='play')
    p.add_argument('--env-python', default='.venv/bin/python')
    a = p.parse_args()
    dev = 'cuda'
    planner = Planner(a.weights, dev, a.plans, a.cem, a.elite, a.death_cost, a.goal_bonus, n_mut=a.mutations)
    m = np.load(Path(a.base) / 'student' / 'meta.npz')
    jobs = []
    fold_of = {str(lv): int(f) for lv, f in zip(m['levels'], m['fold'])}  # meta lists one row per sample
    for lv, f in sorted(fold_of.items()):
        part = 'test' if f == a.fold else 'train'
        if part in a.parts.split(','):
            for n in (a.starts if part == 'test' else a.train_starts).split(','):
                jobs.append({'level': str(lv), 'noop': int(n), 'part': part, 'max_steps': a.max_steps})
    jobs.sort(key=lambda j: j['part'] != 'test')
    key = secrets.token_bytes(16)
    listener = Listener(('127.0.0.1', 0), authkey=key)
    env = dict(os.environ, PYTHONPATH='scripts', OMP_NUM_THREADS='1')
    procs = [subprocess.Popen([a.env_python, '-W', 'ignore', 'scripts/smw_wm_env_server.py',
                               str(listener.address[1]), key.hex(), str(Path(a.base) / 'results.json')], env=env)
             for _ in range(min(a.workers, len(jobs)))]
    pipes = [listener.accept() for _ in procs]
    print(f'{len(jobs)} episodes on {len(pipes)} emulator processes; {a.plans} plans x {1 + a.cem} rounds per '
          f'decision', flush=True)
    queue = deque(jobs)
    state: dict[int, dict] = {}
    rows = []
    t0 = time.time()
    decisions, rounds = 0, 0
    for i, c in enumerate(pipes):
        c.send(queue.popleft())
        state[i] = {'tokens': deque(maxlen=CTX), 'prev': torch.zeros(PLAN, dtype=torch.long, device=dev)}
    t_gpu = 0.0
    while state:
        frames, ids = [], []
        for i in list(state):
            kind, msg = pipes[i].recv()
            while kind == 'end':
                rows.append({**msg, 'policy': 'wm'})
                print(time.strftime('%H:%M:%S ') + f"{len(rows):4d}/{len(jobs)} {msg['part']:5s} {msg['level']:18s} "
                      f"prog {msg['progress']:.2f} goal {int(msg['goal'])} died {int(msg['died'])} | {msg['steps']} "
                      f"steps, {msg['seconds']} s", flush=True)
                if queue:
                    pipes[i].send(queue.popleft())
                    state[i] = {'tokens': deque(maxlen=CTX), 'prev': torch.zeros(PLAN, dtype=torch.long, device=dev)}
                    kind, msg = pipes[i].recv()
                else:
                    pipes[i].send(None)
                    del state[i]
                    break
            if kind == 'obs':
                frames.append(msg)
                ids.append(i)
        if not ids:
            break
        tg = time.time()
        tok = planner.encode(frames)
        ctx = []
        for j, i in enumerate(ids):
            q = state[i]['tokens']
            q.append(tok[j])
            ctx.append(torch.stack([q[0]] * (CTX - len(q)) + list(q)))
        best = planner.plan(torch.stack(ctx), torch.stack([state[i]['prev'] for i in ids]))
        acts = best[:, 0].tolist()
        t_gpu += time.time() - tg
        for j, i in enumerate(ids):
            state[i]['prev'] = best[j]
            pipes[i].send(acts[j])
        decisions += len(ids)
        rounds += 1
    for pr in procs:
        pr.wait()
    el = time.time() - t0
    out = Path(a.weights).with_suffix(f'.{a.tag}.play.json')
    out.write_text(json.dumps(rows, indent=1))
    for part in a.parts.split(','):
        r = [x for x in rows if x['part'] == part]
        if r:
            print(f"{part}: wm prog {np.mean([x['progress'] for x in r]):.3f} goal {np.mean([x['goal'] for x in r]):.3f}"
                  f" died {np.mean([x['died'] for x in r]):.3f} (n {len(r)})", flush=True)
    print(f'{decisions} decisions in {el:.0f} s ({decisions / el:.0f}/s, {rounds} rounds, GPU {t_gpu:.0f} s); '
          f'{planner.unknown_cells} cells with an unknown pattern -> {out}', flush=True)


if __name__ == '__main__':
    main()
