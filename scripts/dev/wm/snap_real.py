#!/usr/bin/env python
"""Play-state benchmark, stage 1: the real game (2026-12-11). Offline metrics have not predicted play, and play scores
are noisy (+-0.03 per two runs). This scores a model where play is decided: in states that real plays reach
(smw_wm_play.py --save-snaps: every 25th decision of every episode, with 8 decisions of history). From each snapshot
128 candidate plans (the 10 buttons held, sticky random plans) are played in the real game: died (and when), goal,
ground gained. Stage 2: snap_model.py (each model's pick among the same plans). Runs in the emulator venv:

    PYTHONPATH=scripts:src:scripts/dev/wm .venv/bin/python scripts/dev/wm/snap_real.py runs/smw/obj_f0/snaps --workers 14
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
from death_real import CFG, play  # noqa: E402
from smw_wm_collect import N_ACT, PLAN, sticky_plan  # noqa: E402

from echomario.envs.smw_env import SMWEnv, grid_kwargs  # noqa: E402

warnings.filterwarnings('ignore')
N_CAND = 128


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
    const = np.repeat(np.arange(N_ACT, dtype=np.uint8)[:, None], PLAN, 1)
    cand = np.concatenate([const, np.stack([sticky_plan(rng) for _ in range(N_CAND - N_ACT)])]).astype(np.uint8)
    res = np.array([play(env, p)[:3] for p in cand], np.float32)
    env.close()
    return Path(path).stem, i, {'cand': cand, 'status': res[:, 0].astype(int), 'k_end': res[:, 1].astype(int),
                                'gain': res[:, 2]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('snaps')
    p.add_argument('--workers', type=int, default=14)
    a = p.parse_args()
    cfg = json.loads(open(CFG).read())['config']
    out = Path(a.snaps) / 'real'
    out.mkdir(exist_ok=True)
    files = [f for f in sorted(Path(a.snaps).glob('*.pkl')) if not (out / f.name).exists()]
    jobs = [(str(f), i, cfg) for f in files for i in range(len(pickle.load(open(f, 'rb'))['snaps']))]
    print(f'{len(files)} episodes, {len(jobs)} snapshots on {a.workers} workers', flush=True)
    res: dict[str, dict] = {}
    need: dict[str, int] = {}
    for f, _i, _c in jobs:
        need[Path(f).stem] = need.get(Path(f).stem, 0) + 1
    with Pool(a.workers) as pool:
        for n, (name, i, v) in enumerate(pool.imap_unordered(one, jobs), 1):
            res.setdefault(name, {})[i] = v
            if len(res[name]) == need[name]:  # an episode is complete: save it now (an interruption keeps it)
                with open(out / f'{name}.pkl', 'wb') as fh:
                    pickle.dump(res[name], fh)
            if n % 50 == 0 or n == len(jobs):
                print(f'  {n}/{len(jobs)}', flush=True)
    st = np.array([s for v in res.values() for r in v.values() for s in [(r['status'] == 1).mean()]])
    if len(st):
        print(f'{len(st)} snapshots: on average {st.mean():.0%} of the candidates die; {np.mean(st == 1):.0%} of the '
              f'snapshots are lost (all die), {np.mean(st == 0):.0%} are safe (none dies)')


if __name__ == '__main__':
    main()
