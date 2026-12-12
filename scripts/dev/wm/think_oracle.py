#!/usr/bin/env python
"""What the oracle thinks while it plays (2026-12-12; stage 1 of think_video.py for the oracle). The oracle is the same
model-predictive control as the world-model planner with the REAL game as its model (oracle_mpc.py: shifted best + 8
mutations + every button held + sticky random plans, 24 candidates, each played in a copy of the emulator). Keeps per
decision the chosen plan, every candidate's real outcome (dies / ground / value) and the real 30-decision future of
the chosen plan and the next best --alts candidates (Mario's movement in pixels, death per decision), in the format
of think_record.py. CPU, .venv.

    PYTHONPATH=scripts:scripts/dev/wm:src .venv/bin/python scripts/dev/wm/think_oracle.py --level LE8 --noop 0 \\
        --out runs/smw/videos/think/LE8_0_oracle.pkl
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from death_real import mario_xy  # noqa: E402
from smw_wm_collect import PLAN, sticky_plan  # noqa: E402

from echomario.envs.smw_env import SMWEnv, grid_kwargs  # noqa: E402

warnings.filterwarnings('ignore')
DECIDE, N_ACT, MOVE = 4, 10, 8


def rollout(env: SMWEnv, plan: np.ndarray, path: bool = False):
    """Plays a plan from here in the real game (state restored) -> status (0 alive / 1 dead / 2 goal or exit), ground
    (tiles), and with path=True Mario's movement (px) and death after each decision."""
    state, max0, xy0 = env.get_sim_state(), env.track.max_x, mario_xy(env)
    status, mv, dead = 0, [], []
    env.through_exits = False
    for _k in range(PLAN):
        for _ in range(DECIDE):
            env.emulate(int(plan[_k]))
            _o, _r, _te, _tr, info = env._after_step(compute_obs=False)
            if info['died']:
                status = 1
                break
            if info['reached_goal'] or info['exit'] or info['left_level']:
                status = 2
                break
        if path:
            mv.append(mario_xy(env) - xy0)
            dead.append(float(status == 1))
        if status:
            break
    gain = (env.track.max_x - max0) / 16
    env.set_sim_state(state)
    env.through_exits = True
    if not path:
        return status, gain
    while len(mv) < PLAN:  # after a death / goal the path stops where it ended
        mv.append(mv[-1] if mv else np.zeros(2))
        dead.append(0.0)
    return status, gain, np.asarray(mv, np.float32), np.asarray(dead, np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--level', required=True)
    p.add_argument('--noop', type=int, default=0)
    p.add_argument('--out', required=True)
    p.add_argument('--plans', type=int, default=24)
    p.add_argument('--mutations', type=int, default=8)
    p.add_argument('--alts', type=int, default=3)
    p.add_argument('--max-steps', type=int, default=3600)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    a = p.parse_args()
    cfg = json.loads((Path(a.base) / 'results.json').read_text())['config']
    rng = np.random.default_rng(a.seed)
    env = SMWEnv(a.level, max_steps=a.max_steps, **grid_kwargs(cfg))
    env.through_exits = True
    _obs, info = env.reset()
    env.set_render(False)
    for _ in range(a.noop):
        _obs, *_ = env.step(0)
    prev = np.zeros(PLAN, np.uint8)
    done, steps, decs, t0 = False, 0, [], time.time()
    while not done:
        shifted = np.r_[prev[1:], prev[-1:]]
        cand = [shifted]
        for _ in range(a.mutations):
            cand.append(np.where(rng.random(PLAN) < 0.2, rng.integers(MOVE, size=PLAN), shifted).astype(np.uint8))
        cand += [np.full(PLAN, k, np.uint8) for k in range(N_ACT)]
        while len(cand) < a.plans:
            cand.append(sticky_plan(rng))
        res = [rollout(env, c) for c in cand]
        st = np.array([r[0] for r in res])
        gain = np.array([r[1] for r in res], np.float32)
        val = ((st != 1) * gain - 20.0 * (st == 1) + 5.0 * (st == 2)).astype(np.float32)
        order = np.argsort(-val, kind='stable')
        b = int(order[0])
        alts = [int(i) for i in order[1:] if not np.array_equal(cand[i], cand[b])][:a.alts]
        idx = [b] + alts
        paths = [rollout(env, cand[i], path=True) for i in idx]
        decs.append({'plan': cand[b].copy(), 'button': int(cand[b][0]), 'val': val,
                     'pd': (st == 1).astype(np.float32), 'gain': gain, 'idx': idx,
                     'alt_plans': np.stack([cand[i] for i in alts]) if alts else np.zeros((0, PLAN), np.uint8),
                     'move': np.stack([q[2] for q in paths]), 'pdead': np.stack([q[3] for q in paths])})
        prev = cand[b]
        for _ in range(DECIDE):
            _obs, _r, te, tr, info = env.step(int(prev[0]))
            steps += 1
            if te or tr:
                done = True
                break
        if len(decs) % 50 == 0:
            print(f'{a.level} decision {len(decs)}: {time.time() - t0:.0f} s', flush=True)
    env.close()
    summary = {'level': a.level, 'noop': a.noop, 'progress': float(info['progress']), 'goal': bool(info['reached_goal']),
               'died': bool(info['died']), 'steps': steps}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'wb') as fh:
        pickle.dump({'agent': 'oracle', 'level': a.level, 'noop': a.noop, 'max_steps': a.max_steps,
                     'summary': summary, 'decisions': decs}, fh)
    print(f"{a.level} noop {a.noop}: oracle progress {summary['progress']:.2f} goal {int(summary['goal'])} died "
          f"{int(summary['died'])}, {len(decs)} decisions in {time.time() - t0:.0f} s -> {out}", flush=True)


if __name__ == '__main__':
    main()
