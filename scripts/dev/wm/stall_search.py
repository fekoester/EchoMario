#!/usr/bin/env python
"""Which kinds of plans get past the stall spots? (2026-12-11) Two thirds of the states where plays stall have no
plan among the planner's 128 candidates (sticky random plans of 30 decisions + the 10 buttons held) that gets past
(play-state benchmark). From those states (the last two snapshots of stalled episodes whose best candidate gained
< 2 tiles), plan families are played in the real game, 32 plans each:
  sticky30   the planner's own kind (reference)
  sticky60   the same, 60 decisions
  left       1-12 decisions left / left_jump, then sticky (60)
  updown     up or down held 1-8 decisions, then sticky (60)
  timed      run right t decisions, run-jump held h, run right, repeated (t, h random): jump timing / height
  jumpy      sticky with a jump button 50% of the time (60)
Per family: share of states where some surviving plan gains > 5 tiles, and the median best gain.

    PYTHONPATH=scripts:src:scripts/dev/wm .venv/bin/python scripts/dev/wm/stall_search.py --workers 12
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import zlib  # noqa: E402
from collections import defaultdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from death_real import CFG, DECIDE  # noqa: E402
from smw_wm_collect import sticky_plan  # noqa: E402

from echomario.envs.smw_env import SMWEnv, grid_kwargs  # noqa: E402

IDLE, RIGHT, RUN, JUMP, RJUMP, RRJUMP, LEFT, LJUMP, UP, DOWN = range(10)
N = 32


def sticky(rng, n):
    p = sticky_plan(rng)
    while len(p) < n:
        p = np.concatenate([p, sticky_plan(rng)])
    return p[:n]


def family(name: str, rng) -> np.ndarray:
    if name == 'sticky30':
        return sticky(rng, 30)
    if name == 'sticky60':
        return sticky(rng, 60)
    if name == 'left':
        k = int(rng.integers(1, 13))
        return np.concatenate([rng.choice([LEFT, LJUMP], size=k), sticky(rng, 60 - k)])
    if name == 'updown':
        k = int(rng.integers(1, 9))
        return np.concatenate([np.full(k, rng.choice([UP, DOWN])), sticky(rng, 60 - k)])
    if name == 'timed':
        out = []
        while len(out) < 60:
            out += [RUN] * int(rng.integers(0, 6)) + [RRJUMP] * int(rng.integers(1, 6))
        return np.array(out[:60])
    if name == 'jumpy':
        p = sticky(rng, 60)
        m = rng.random(60) < 0.5
        p[m] = rng.choice([JUMP, RJUMP, RRJUMP, LJUMP], size=int(m.sum()))
        return p
    raise ValueError(name)


FAMILIES = ('sticky30', 'sticky60', 'left', 'updown', 'timed', 'jumpy')


def run(env, plan) -> tuple[bool, float]:
    st0, max0, dead = env.get_sim_state(), env.track.max_x, False
    for b in plan:
        for _ in range(DECIDE):
            env.emulate(int(b))
            _o, _r, _te, _tr, info = env._after_step(compute_obs=False)
            if info['died']:
                dead = True
                break
            if info['reached_goal'] or info['exit'] or info['left_level']:
                break
        if dead:
            break
    gain = (env.track.max_x - max0) / 16
    env.set_sim_state(st0)
    return dead, gain


def one(args):
    path, i, cfg = args
    d = pickle.load(open(path, 'rb'))
    sn = d['snaps'][i]
    env = SMWEnv(d['level'], max_steps=d['max_steps'], **grid_kwargs(cfg))
    env.reset()
    env.set_render(False)
    env.through_exits = False
    env.set_sim_state(sn['sim'])
    rng = np.random.default_rng(zlib.crc32(f'{Path(path).stem}/{i}'.encode()))
    out = {}
    for f in FAMILIES:
        res = [run(env, family(f, rng)) for _ in range(N)]
        alive = [g for dd, g in res if not dd]
        out[f] = max(alive) if alive else 0.0
    env.close()
    return d['level'], out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--snaps', default='runs/smw/obj_f0/snaps')
    p.add_argument('--workers', type=int, default=12)
    a = p.parse_args()
    cfg = json.loads(open(CFG).read())['config']
    plays = {}
    for f in glob.glob('runs/smw/obj_f0/models/*.play.json'):
        tag = Path(f).name[:-len('.play.json')].split('.', 1)[1]
        for x in json.load(open(f)):
            plays[(x['level'], x['noop'], tag)] = x
    jobs = []
    for rf in sorted((Path(a.snaps) / 'real').glob('*.pkl')):
        lv, noop, tag = rf.stem.split('_', 2)[0], int(rf.stem.split('_')[1]), rf.stem.split('_', 2)[2]
        ep = plays.get((lv, noop, tag))
        if ep is None or ep['goal'] or ep['died']:
            continue
        real = pickle.load(open(rf, 'rb'))
        for i in sorted(real)[-2:]:
            r = real[i]
            best = r['gain'][r['status'] != 1].max() if (r['status'] != 1).any() else 0
            if best < 2:
                jobs.append((str(Path(a.snaps) / rf.name), i, cfg))
    print(f'{len(jobs)} planner-limited stall states, {len(FAMILIES)} families x {N} plans', flush=True)
    by = defaultdict(lambda: defaultdict(list))
    with Pool(a.workers) as pool:
        for lv, out in pool.imap_unordered(one, jobs):
            for f, g in out.items():
                by[f]['all'].append(g)
                by[f][lv].append(g)
    levels = sorted({k for f in by for k in by[f] if k != 'all'})
    print(f'  {"family":9s} {"> 5 tiles":>9s} {"median":>7s} | per level: share of states with a surviving plan > 5 tiles')
    for f in FAMILIES:
        g = np.array(by[f]['all'])
        print(f'  {f:9s} {np.mean(g > 5):9.0%} {np.median(g):7.1f} | ' +
              ', '.join(f'{lv} {np.mean(np.array(by[f][lv]) > 5):.0%}' for lv in levels))


if __name__ == '__main__':
    main()
