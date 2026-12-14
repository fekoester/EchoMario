#!/usr/bin/env python
"""How is a killer spot passed in the real game? (2026-12-10) From a saved state (smw_wm_play.py --save-deaths),
plans that first wait (button 0) w decisions, then play a sticky random plan of 30 decisions, are played in the real
game (horizon w + 30): the best real ground gained and how many plans survive, per waiting time. Shows whether the
way past needs a timing (waiting for a platform / enemy) longer than the planner's 30-decision horizon.

    PYTHONPATH=scripts:src:scripts/dev/wm .venv/bin/python scripts/dev/wm/spot_search.py runs/smw/obj_f0/deaths_fr/LE8_0_spFR_d1.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle

import numpy as np
from death_real import CFG, DECIDE
from smw_wm_collect import sticky_plan

from echomario.envs.smw_env import SMWEnv, grid_kwargs


def run(env, plan) -> tuple[int, float, int]:
    st0, max0 = env.get_sim_state(), env.track.max_x
    status, k_end = 0, len(plan)
    for k, b in enumerate(plan):
        for _ in range(DECIDE):
            env.emulate(int(b))
            _o, _r, _te, _tr, info = env._after_step(compute_obs=False)
            if info['died']:
                status = 1
            elif info['reached_goal'] or info['exit'] or info['left_level']:
                status = 2
            if status:
                break
        if status:
            k_end = k
            break
    gain = (env.track.max_x - max0) / 16
    env.set_sim_state(st0)
    return status, gain, k_end


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('spot')
    p.add_argument('--off', type=int, default=12)
    p.add_argument('--n', type=int, default=48)
    a = p.parse_args()
    cfg = json.loads(open(CFG).read())['config']
    d = pickle.load(open(a.spot, 'rb'))
    env = SMWEnv(d['level'], max_steps=d['max_steps'], **grid_kwargs(cfg))
    env.reset()
    env.set_render(False)
    env.through_exits = False
    env.set_sim_state(d['ring'][-a.off]['sim'])
    rng = np.random.default_rng(0)
    print(f"{a.spot}: {a.off} decisions before the death, {a.n} plans per waiting time")
    for w in (0, 2, 4, 8, 12, 16, 24, 32, 40):
        res = np.array([run(env, np.concatenate([np.zeros(w, np.uint8), sticky_plan(rng)])) for _ in range(a.n)])
        alive = res[:, 0] != 1
        print(f'  wait {w:2d}: survive {alive.mean():4.0%}, best gain {res[:, 1].max():5.1f} tiles (alive: '
              f'{res[alive, 1].max() if alive.any() else float("nan"):5.1f}), goal {int((res[:, 0] == 2).sum())}', flush=True)


if __name__ == '__main__':
    main()
