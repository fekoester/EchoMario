#!/usr/bin/env python
"""Expert iteration: the student + lookahead player (smw_lookahead.py) labels the states it reaches itself.

The lookahead needs the emulator's save / load, so it cannot be part of the final player. Here it is a teacher: it
plays the training levels of a fold, and every decision becomes a training sample (the button it played and a score
per button), in the format of the A* teacher data, so smw_transformer_train.py can train the next student on it.
Much cheaper than A* (1-8 short rollouts per decision), and the states are the ones the student itself reaches.

Scores per button (pixels, as A*'s; smw_transformer_train.py turns them into q targets, 1 = best, 0 = 32 px worse):
  played button 0; a tried button that survives: its ground gained minus the played one's (full search only);
  a tried button that dies: -1000 - (steps it lost) (counts as deadly); an untried button: -16 (unknown: q 0.5);
  up / down untried: -2000 (as in the A* data).
With probability --noise a decision plays a random one of the student's top 3 instead (the label stays the
lookahead's choice), so the data also covers states slightly off the student's path.

Output: <out>/data/iter<--iter>_<level>~ei<run>_<n>.npz and <out>/streams/<key>/<same name>.npz.
Runs until --until (HH:MM) or a file <out>/STOP.

    PYTHONPATH=scripts .venv/bin/python scripts/smw_expert_iter.py runs/smw/dagger_tf_f0/models/r4_fold0.npz \
        --fold 0 --workers 8 --until 10:25
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402
from smw_lookahead import DECIDE, choose  # noqa: E402
from smw_transformer import OBS, TransformerPolicy  # noqa: E402

from echomario.envs.smw_env import ALL_ACTION_NAMES, SMWEnv, grid_kwargs  # noqa: E402

UNKNOWN, DEAD, NA = -16.0, -1000.0, -2000.0
UPDOWN = [ALL_ACTION_NAMES.index(n) for n in ('up', 'down') if n in ALL_ACTION_NAMES]


def scores_from(record: dict, played: int, horizon: int) -> np.ndarray:
    s = np.full(len(ALL_ACTION_NAMES), UNKNOWN)
    s[UPDOWN] = NA
    g0 = record[played][2]
    for a, (out, alive, gain) in record.items():
        s[a] = (gain - g0) if out >= 1 else DEAD - (horizon - alive)
    if record[played][0] >= 1:
        s[played] = 0.0
    s[played] = max(s[played], s.max())  # the played button is the best (doomed: the one that lived longest)
    return s.astype(np.float32)


def job(arg):
    wpath, level, noop, cfg, k, horizon, stuck, noise, max_steps, seed, data_dir, stream_dir, name, it = arg
    rng = np.random.default_rng(seed)
    z = np.load(wpath, allow_pickle=True)
    pol = TransformerPolicy({n[2:]: z[n] for n in z.files if n.startswith('w:')}, json.loads(str(z['kw'])))
    env = SMWEnv(level, max_steps=max_steps, **grid_kwargs(cfg))
    env.through_exits = True
    obs, info = env.reset()
    env.set_render(False)
    for _ in range(noop):
        obs, *_ = env.step(0)
    env.track.steps = env.track.since_progress = 0
    pol.reset()
    stats = {'rollouts': 0, 'override': 0, 'all_dead': 0, 'decisions': 0}
    rows, scores, labels, pos = [], [], [], []
    t0, step, a, noisy = time.perf_counter(), 0, 0, 0
    while True:
        obs = np.asarray(obs[:OBS], np.float32)
        pol.observe(obs)
        if step % DECIDE == 0:
            record: dict = {}
            a = choose(env, pol, obs, k, horizon, stats, 'stuck', stuck, record)
            scores.append(scores_from(record, a, horizon))
            labels.append(a)
            pos.append(len(rows))
            stats['decisions'] += 1
            if rng.random() < noise:
                a = int(rng.choice(np.argsort(-pol.values(obs))[:3]))
                noisy += 1
        rows.append(obs)
        obs, _r, te, tr, info = env.step(a)
        step += 1
        if te or tr:
            break
    env.close()
    sparse.save_npz(stream_dir / f'{name}.npz', sparse.csr_matrix(np.asarray(rows, np.float32)))
    np.savez_compressed(data_dir / f'{name}.npz', level=level, scores=np.asarray(scores), labels=np.asarray(labels),
                        sample_pos=np.asarray(pos, np.int64), noop=noop, source=Path(wpath).name,
                        progress=float(info['progress']), goal=bool(info['reached_goal']), died=bool(info['died']))
    return {'name': name, 'level': level, 'labels': len(labels), 'progress': float(info['progress']),
            'goal': bool(info['reached_goal']), 'died': bool(info['died']), 'noisy': noisy,
            'rollouts': stats['rollouts'] / max(1, stats['decisions']),
            'minutes': round((time.perf_counter() - t0) / 60, 1)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights')
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--out', default='runs/smw/expert_f0')
    p.add_argument('--iter', type=int, default=40, help='file prefix iterN_ (for smw_transformer_train.py --iters)')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--stuck', type=int, default=15)
    p.add_argument('--noise', type=float, default=0.05)
    p.add_argument('--max-steps', type=int, default=3600)
    p.add_argument('--until', default='10:25')
    a = p.parse_args()
    base, out = Path(a.base), Path(a.out)
    cfg = json.loads((base / 'results.json').read_text())['config']
    kw = grid_kwargs(cfg)
    key = '{obs}_{rows}x{cols}_{rows_above}_{cols_behind}'.format(**kw)
    data_dir, stream_dir = out / 'data', out / 'streams' / key
    data_dir.mkdir(parents=True, exist_ok=True)
    stream_dir.mkdir(parents=True, exist_ok=True)
    m = np.load(base / 'student' / 'meta.npz')
    levels = sorted({str(lv) for lv, f in zip(m['levels'], m['fold']) if int(f) != a.fold})
    now = dt.datetime.now()
    hh, mm = map(int, a.until.split(':'))
    stop_at = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if stop_at <= now:
        stop_at += dt.timedelta(days=1)
    print(f'{len(levels)} training levels; student {a.weights}; k {a.k} horizon {a.horizon} stuck {a.stuck} noise '
          f'{a.noise}; until {stop_at:%a %H:%M}', flush=True)
    rng = np.random.default_rng(int(time.time()))
    run_id = int(time.time()) % 10 ** 6
    order: list[str] = []

    def make_job(i: int):
        if not order:  # every level once per pass, shuffled
            order.extend(rng.permutation(levels).tolist())
        level = order.pop()
        return (a.weights, level, int(rng.integers(0, 41)), cfg, a.k, a.horizon, a.stuck, a.noise, a.max_steps,
                int(rng.integers(1 << 30)), data_dir, stream_dir, f'iter{a.iter}_{level}~ei{run_id}_{i}', a.iter)

    done, labels, i, t0 = 0, 0, 0, time.time()
    with mp.get_context('fork').Pool(a.workers, maxtasksperchild=4) as pool:
        pending = []
        while True:
            go = dt.datetime.now() < stop_at and not (out / 'STOP').exists()
            while go and len(pending) < a.workers + 2:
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
                done += 1
                labels += r['labels']
                print(time.strftime('%a %H:%M ') + f"{done:4d} {r['level']:18s} prog {r['progress']:.2f} goal "
                      f"{int(r['goal'])} died {int(r['died'])} | {r['labels']:4d} labels, {r['noisy']} noisy, "
                      f"{r['rollouts']:.2f} rollouts/decision | {r['minutes']} min | total {labels} labels, "
                      f"{labels / max(1e-9, (time.time() - t0) / 3600):.0f}/h", flush=True)
    print('STOPPED', flush=True)


if __name__ == '__main__':
    main()
