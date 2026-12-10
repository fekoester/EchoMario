#!/usr/bin/env python
"""Death-spot audit, stage 1: the real game (2026-12-10). For every death saved by smw_wm_play.py --save-deaths
(the emulator state, objects and chosen plan of the last 12 decisions) and every offset of 12, 10, 8, 6, 4, 3, 2, 1 decisions
before the death: 128 candidate plans built like the planner's (the chosen plan, 8 mutations of it, the 10 buttons
held, sticky random plans) are played in the real game from the saved state -> per plan: died (and at which
decision), goal, ground gained (tiles). The chosen plan is also played with the objects extracted after every
decision (its real trajectory, to compare with the imagined one). Stage 2: death_model.py (the model's view of the
same plans, GPU). Output: <deaths>/real/<name>.pkl. Runs in the emulator venv:

    PYTHONPATH=scripts:src .venv/bin/python scripts/dev/wm/death_real.py runs/smw/obj_f0/deaths --workers 12
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from smw_objects import extract  # noqa: E402
from smw_wm_collect import MOVE, N_ACT, PLAN, sticky_plan  # noqa: E402

from echomario.envs.smw_env import SMWEnv, grid_kwargs  # noqa: E402

warnings.filterwarnings('ignore')
DECIDE = 4
OFFSETS = (12, 10, 8, 6, 4, 3, 2, 1)
N_CAND, N_MUT = 128, 8
CFG = 'runs/smw/astar_v4_dev/results.json'


def candidates(chosen: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mut = np.repeat(chosen[None], N_MUT, 0)
    re = rng.random(mut.shape) < 0.2  # as Planner.mutate: each decision re-drawn with p 0.2
    mut[re] = rng.integers(MOVE, size=int(re.sum()))
    const = np.repeat(np.arange(N_ACT, dtype=np.uint8)[:, None], PLAN, 1)
    rest = np.stack([sticky_plan(rng) for _ in range(N_CAND - 1 - N_MUT - N_ACT)])
    return np.concatenate([chosen[None], mut, const, rest]).astype(np.uint8)


def mario_xy(env: SMWEnv) -> np.ndarray:
    """Mario's position in the level (pixels): RAM $94-95 (x), $96-97 (y)."""
    w = env._wram()
    return np.array([int(w[0x94]) | int(w[0x95]) << 8, int(w[0x96]) | int(w[0x97]) << 8], np.int32)


def play(env: SMWEnv, plan: np.ndarray, objects: bool = False):
    """Plays a plan from the current state (restored afterwards) -> status (0 alive, 1 dead, 2 goal / exit), decision
    of the end (PLAN if alive), ground gained (tiles), objects after each decision (objects=True)."""
    state, max0, status, k_end, objs = env.get_sim_state(), env.track.max_x, 0, PLAN, []
    for k in range(PLAN):
        for _ in range(DECIDE):
            env.emulate(int(plan[k]))
            _o, _r, _te, _tr, info = env._after_step(compute_obs=False)
            if info['died']:
                status = 1
            elif info['reached_goal'] or info['exit'] or info['left_level']:
                status = 2
            if status:
                break
        if objects:
            o = extract(env)
            objs.append({'mario': o['mario'], 'sprites': o['sprites'], 'xy': mario_xy(env)})
        if status:
            k_end = k
            break
    gain = (env.track.max_x - max0) / 16
    env.set_sim_state(state)
    return status, k_end, gain, objs


def one(args) -> tuple[str, int, dict] | None:
    path, off, cfg = args
    d = pickle.load(open(path, 'rb'))
    ring = d['ring']
    if off > len(ring):
        return None
    e = ring[-off]
    env = SMWEnv(d['level'], max_steps=d['max_steps'], **grid_kwargs(cfg))
    env.reset()
    env.set_render(False)
    env.through_exits = False
    env.set_sim_state(e['sim'])
    rng = np.random.default_rng(zlib.crc32(f'{Path(path).stem}/{off}'.encode()))
    cand = candidates(np.asarray(e['plan'], np.uint8), rng)
    res = np.array([play(env, p)[:3] for p in cand], np.float32)  # (N_CAND, 3) status, k_end, gain
    xy0 = mario_xy(env)
    _st, _k, _g, traj = play(env, cand[0], objects=True)
    env.close()
    return Path(path).stem, off, {'cand': cand, 'status': res[:, 0].astype(int), 'k_end': res[:, 1].astype(int),
                                  'gain': res[:, 2], 'traj': traj, 'xy0': xy0}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('deaths')
    p.add_argument('--workers', type=int, default=12)
    a = p.parse_args()
    cfg = json.loads(open(CFG).read())['config']
    files = sorted(Path(a.deaths).glob('*.pkl'))
    out = Path(a.deaths) / 'real'
    out.mkdir(exist_ok=True)
    jobs = [(str(f), off, cfg) for f in files if not (out / f.name).exists() for off in OFFSETS]
    print(f'{len(files)} death spots, {len(jobs)} (spot, offset) jobs on {a.workers} workers', flush=True)
    res: dict[str, dict] = {}
    with Pool(a.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(one, jobs), 1):
            if r is None:
                continue
            name, off, v = r
            res.setdefault(name, {})[off] = v
            if n % 12 == 0 or n == len(jobs):
                print(f'  {n}/{len(jobs)} jobs', flush=True)
    for name, v in res.items():
        with open(out / f'{name}.pkl', 'wb') as fh:
            pickle.dump(v, fh)
    for name in sorted(res):
        v = res[name]
        print(f'  {name:32s} ' + '  '.join(
            f'-{o}: {(v[o]["status"] != 1).mean():4.0%} survive (chosen {"dies" if v[o]["status"][0] == 1 else "ok"})'
            for o in sorted(v, reverse=True)))


if __name__ == '__main__':
    main()
