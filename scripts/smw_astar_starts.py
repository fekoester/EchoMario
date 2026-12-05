#!/usr/bin/env python
"""More A* teacher data from many start points (and off-path states) on the training levels of a fold.

Each job replays one of the A* teacher's own runs (--base data, iteration 0) to a random step, plays a few random
buttons (0-8 decisions, each held 4 steps: Mario is pushed off the teacher's path, as in DART noise injection, so
the teacher has to recover), then the A* teacher drives and labels ``--decisions`` decisions. Jobs whose random
buttons kill Mario are dropped.

Output, readable by smw_transformer_train.py (--data <out>/data): <out>/data/iter30_<level>~st<n>.npz (level,
scores, labels, sample_pos) and the observation stream <out>/streams/<key>/<same name>.npz (sparse, one row per
step: the 120 steps before the teacher takes over, so the student's 4 s context is complete, then every step).

Runs until --until (local time HH:MM, next occurrence) or a file <out>/STOP; resumes numbering.

    PYTHONPATH=scripts .venv/bin/python scripts/smw_astar_starts.py --fold 0 --workers 5 --until 09:30
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from collections import deque  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402
from smw_imitation import make_teacher  # noqa: E402

from echomario.envs.smw_env import SMWEnv, grid_kwargs  # noqa: E402

CONTEXT = 120  # steps of history kept before the teacher's first decision
DECIDE = 4


def job(arg):
    src, t, n_rand, n_dec, seed, cfg, data_dir, stream_dir, name = arg
    z = np.load(src)
    level = str(z['level'])
    rng = np.random.default_rng(seed)
    env = SMWEnv(level, max_steps=10 ** 7, **grid_kwargs(cfg))
    env.through_exits = bool(z['through_exits'])
    obs, info = env.reset()
    env.set_render(False)
    for _ in range(int(z['noop'])):
        obs, *_ = env.step(0)
    rows = deque(maxlen=CONTEXT)
    t0 = time.perf_counter()
    for a in z['actions'][:t]:
        rows.append(obs)
        obs, _r, te, tr, info = env.step(int(a))
        if te or tr:
            env.close()
            return None
    for _ in range(n_rand):
        a = int(rng.integers(0, 8))
        for _ in range(DECIDE):
            rows.append(obs)
            obs, _r, te, tr, info = env.step(a)
            if te or tr:
                env.close()
                return None
    rows = list(rows)
    env.track.since_progress = 0
    planner = make_teacher('astar', seed)
    scores, labels, pos = [], [], []
    for _ in range(n_dec):
        s = planner.scores(env)
        a = planner.choose(s)
        scores.append(s.astype(np.float32))
        labels.append(a)
        pos.append(len(rows))
        for _ in range(DECIDE):
            rows.append(obs)
            room = env.room
            obs, _r, te, tr, info = env.step(a)
            if env.room != room:
                planner.new_room()
            if te or tr:
                break
        if te or tr:
            break
    env.close()
    if not labels:
        return None
    sparse.save_npz(stream_dir / f'{name}.npz', sparse.csr_matrix(np.asarray(rows, np.float32)))
    np.savez_compressed(data_dir / f'{name}.npz', level=level, scores=np.asarray(scores), labels=np.asarray(labels),
                        sample_pos=np.asarray(pos, np.int64), start_step=t, random_decisions=n_rand,
                        source=Path(src).name)
    return {'name': name, 'level': level, 'start': t, 'random': n_rand, 'labels': len(labels),
            'died': bool(info['died']), 'minutes': round((time.perf_counter() - t0) / 60, 1)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--out', default='runs/smw/astar_starts')
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--decisions', type=int, default=40, help='teacher decisions per job (4 steps each)')
    p.add_argument('--until', default='09:30', help='stop handing out jobs at this local time (HH:MM)')
    a = p.parse_args()
    base, out = Path(a.base), Path(a.out)
    cfg = json.loads((base / 'results.json').read_text())['config']
    kw = grid_kwargs(cfg)
    key = '{obs}_{rows}x{cols}_{rows_above}_{cols_behind}'.format(**kw)
    data_dir, stream_dir = out / 'data', out / 'streams' / key
    data_dir.mkdir(parents=True, exist_ok=True)
    stream_dir.mkdir(parents=True, exist_ok=True)
    m = np.load(base / 'student' / 'meta.npz')
    fold_of = {str(lv): int(f) for lv, f in zip(m['levels'], m['fold'])}
    srcs = []
    for f in sorted((base / 'data').glob('iter0_*.npz')):
        z = np.load(f)
        if fold_of[str(z['level'])] != a.fold and len(z['prefix']) == 0 and int(z['mutate']) < 0 \
                and not float(np.nan_to_num(z['end_fraction'])) and len(z['actions']) > 8:
            srcs.append((str(f), len(z['actions']), str(z['level'])))
    now = dt.datetime.now()
    hh, mm = map(int, a.until.split(':'))
    stop_at = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if stop_at <= now:
        stop_at += dt.timedelta(days=1)
    n0 = len(list(data_dir.glob('iter30_*.npz')))
    print(f'{len(srcs)} teacher runs on training levels as sources; {n0} jobs already done; until {stop_at:%a %H:%M}',
          flush=True)
    rng = np.random.default_rng(int(time.time()))

    run_id = int(time.time()) % 10 ** 6

    def make_job(i: int):
        src, n, level = srcs[int(rng.integers(len(srcs)))]
        t = int(rng.integers(0, n - 8)) // DECIDE * DECIDE
        n_rand = 0 if rng.random() < 0.2 else int(rng.integers(1, 9))
        return (src, t, n_rand, a.decisions, int(rng.integers(1 << 30)), cfg, data_dir, stream_dir,
                f'iter30_{level}~st{run_id}_{i}')

    done, labels, dropped, i, t0 = 0, 0, 0, 0, time.time()
    with mp.get_context('fork').Pool(a.workers, maxtasksperchild=8) as pool:
        pending = []
        while True:
            go = dt.datetime.now() < stop_at and not (out / 'STOP').exists()
            while go and len(pending) < 2 * a.workers:
                i += 1
                pending.append(pool.apply_async(job, (make_job(i),)))
            if not pending:
                break
            ready = [x for x in pending if x.ready()]
            if not ready:
                time.sleep(2)
                continue
            for x in ready:
                pending.remove(x)
                r = x.get()
                if r is None:
                    dropped += 1
                    continue
                done += 1
                labels += r['labels']
                print(time.strftime('%a %H:%M ') + f"{done:4d} {r['level']:18s} from step {r['start']:4d} + "
                      f"{r['random']} random | {r['labels']:2d} labels, died {int(r['died'])} | {r['minutes']} min | "
                      f"total {labels} labels, {labels / max(1e-9, (time.time() - t0) / 3600):.0f}/h, {dropped} "
                      f"dropped", flush=True)
    print('STOPPED', flush=True)


if __name__ == '__main__':
    main()
