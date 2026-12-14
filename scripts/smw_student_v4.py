#!/usr/bin/env python
"""
Students trained on the A* teacher's runs (10 buttons, through doors / pipes), level-wise 4-fold test.

    # 1. arrays: observation stacks for the CNN, 3000-neuron reservoir features, q targets, folds
    PYTHONPATH=scripts .venv/bin/python scripts/smw_student_v4.py prep --data runs/smw/astar_v4/data
    # 2. ridge readout on the reservoir (alpha by inner level folds), offline metrics
    PYTHONPATH=scripts .venv/bin/python scripts/smw_student_v4.py ridge --data runs/smw/astar_v4/data
    # 3. CNN on the GPU (other venv): ~/venvs/rocm/bin/python scripts/smw_cnn_train.py --data runs/smw/astar_v4/data
    # 4. every policy plays its held-out levels alone (through doors, 3600 steps, start delays 0 and 20)
    PYTHONPATH=scripts .venv/bin/python scripts/smw_student_v4.py closed --data runs/smw/astar_v4/data --workers 14

Everything goes to <data>/../student/. Folds: the 64 levels in 4 groups (all runs of a level in one group).
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from smw_imitation import job, play  # noqa: E402
from smw_readout_lab import attach_streams, load_episodes, replay_features  # noqa: E402

from echomario.envs.smw_env import ALL_ACTION_NAMES, SMWEnv  # noqa: E402
from echomario.imitation import make_targets  # noqa: E402

N_ACT = len(ALL_ACTION_NAMES)
Q_CLIP = 32.0
HIST = (0, 4, 8)


def folds_of(levels: list[str], k: int = 4) -> dict[str, int]:
    uniq = sorted(set(levels))
    order = np.random.default_rng(0).permutation(len(uniq))
    return {lv: int(i % k) for i, lv in zip(order, uniq)}


def prep(data: Path, workers: int) -> None:
    out = data.parent / 'student'
    out.mkdir(exist_ok=True)
    cfg = json.loads((data.parent / 'results.json').read_text())['config']
    eps = load_episodes(data)
    attach_streams(eps, cfg, data.parent / 'streams', workers)
    S = np.concatenate([e['scores'] for e in eps]).astype(np.float64)
    labels = np.concatenate([e['labels'] for e in eps])
    Y = np.stack([make_targets(s, int(a), 'q', Q_CLIP) for s, a in zip(S, labels)]).astype(np.float32)
    levels = np.concatenate([np.full(len(e['labels']), str(e['level'])) for e in eps])
    run = np.concatenate([np.full(len(e['labels']), i) for i, e in enumerate(eps)])
    X = np.concatenate([np.stack([e['stream'][np.maximum(e['sample_pos'] - h, 0)].toarray() for h in HIST], 1)
                        for e in eps]).astype(np.float16)
    fold = folds_of(levels.tolist())
    np.save(out / 'X.npy', X)
    np.savez(out / 'meta.npz', Y=Y, S=S.astype(np.float32), labels=labels, levels=levels, run=run,
             fold=np.array([fold[lv] for lv in levels]), deadly=S <= -1000)
    print(f'{len(Y)} decisions, {len(eps)} runs, {len(fold)} levels; X {X.shape} -> {out}', flush=True)
    print('computing reservoir features (3000 neurons, batch replay) ...', flush=True)
    F = np.concatenate(replay_features(eps, cfg, 'reservoir')).astype(np.float32)
    np.save(out / 'F_res3000.npy', F)
    print(f'F {F.shape}', flush=True)


def ridge(F: np.ndarray, Y: np.ndarray, alpha: float, w: np.ndarray | None = None) -> np.ndarray:
    w = np.ones(len(F)) if w is None else w
    Fw = F.astype(np.float64) * w[:, None]
    G = Fw.T @ F / w.sum()
    B = Fw.T @ Y / w.sum()
    r = alpha * np.trace(G) / G.shape[0]
    G[np.diag_indices_from(G)] += r
    G[-1, -1] -= r  # bias column not regularized
    return np.linalg.solve(G, B).astype(np.float32)


def offline(pred: np.ndarray, Y: np.ndarray, deadly: np.ndarray, labels: np.ndarray) -> dict:
    """quality: mean q target of the chosen button (1 = as good as the best); deadly: share of choices the
    teacher found deadly; agree: same button as the teacher."""
    a = pred.argmax(1)
    i = np.arange(len(a))
    return {'quality': round(float(Y[i, a].mean()), 4), 'deadly': round(float(deadly[i, a].mean()), 4),
            'agree': round(float((a == labels).mean()), 4)}


def fit_ridge(data: Path) -> None:
    out = data.parent / 'student'
    m = np.load(out / 'meta.npz')
    Y, fold, deadly, labels = m['Y'], m['fold'], m['deadly'], m['labels']
    F = np.load(out / 'F_res3000.npy')
    alphas = (0.01, 0.1, 1.0, 10.0, 100.0)
    res = {}
    for k in range(4):
        tr, te = fold != k, fold == k
        inner = [f for f in range(4) if f != k]
        score = {}
        for al in alphas:  # alpha by inner level folds (the held-out fold stays unseen)
            q = [offline(F[fold == v] @ ridge(F[tr & (fold != v)], Y[tr & (fold != v)], al), Y[fold == v],
                         deadly[fold == v], labels[fold == v])['quality'] for v in inner]
            score[al] = float(np.mean(q))
        al = max(score, key=score.get)
        W = ridge(F[tr], Y[tr], al)
        np.save(out / f'ridge_res3000_fold{k}.npy', W)
        const = int(np.argmax(Y[tr].mean(0)))
        res[k] = {'alpha': al, 'inner_quality': score, 'test': offline(F[te] @ W, Y[te], deadly[te], labels[te]),
                  'train': offline(F[tr] @ W, Y[tr], deadly[tr], labels[tr]),
                  'constant': {'button': ALL_ACTION_NAMES[const],
                               **offline(np.tile(np.eye(N_ACT)[const], (te.sum(), 1)), Y[te], deadly[te], labels[te])}}
        print(f"fold {k}: alpha {al}  test {res[k]['test']}  train {res[k]['train']}  constant {res[k]['constant']}",
              flush=True)
    (out / 'ridge_res3000.json').write_text(json.dumps(res, indent=1))


def bunny_hop(arg) -> dict:
    level, noop, max_steps = arg
    run, run_jump = ALL_ACTION_NAMES.index('right_run'), ALL_ACTION_NAMES.index('right_run_jump')
    env = SMWEnv(level, max_steps=max_steps)
    env.through_exits = True
    env.reset()
    env.set_render(False)
    for _ in range(noop):
        env.step(0)
    env.track.steps = env.track.since_progress = 0
    step = 0
    while True:
        _, _, te, tr, info = env.step(run_jump if step % 14 < 12 else run)
        step += 1
        if te or tr:
            break
    env.close()
    return {'level': level, 'progress': float(info['progress']), 'goal': bool(info['reached_goal']),
            'died': bool(info['died']), 'noop': noop, 'rooms': env.room}


def _play(a):
    name, fold, j = a
    r = play(j)
    return {'policy': name, 'fold': fold, 'level': r['level'], 'noop': r['noop'], 'progress': r['progress'],
            'goal': r['reached_goal'], 'died': r['died'], 'rooms': r.get('rooms', 0), 'seconds': r['seconds']}


def _hop(a):
    fold, arg = a
    return {'policy': 'bunny_hop', 'fold': fold, **bunny_hop(arg)}


def closed(data: Path, workers: int, starts: list[int], max_steps: int, policies: list[str], folds: list[int],
           on_train: bool = False) -> None:
    """on_train: play the fold's training levels instead (can the student play what it has seen?)."""
    out = data.parent / 'student'
    cfg = json.loads((data.parent / 'results.json').read_text())['config']
    m = np.load(out / 'meta.npz')
    levels, fold, Y = m['levels'], m['fold'], m['Y']
    fold_of = {str(lv): int(f) for lv, f in zip(levels, fold)}
    jobs, hops = [], []
    for k in folds:
        test = sorted(lv for lv, f in fold_of.items() if (f == k) != on_train)
        pols = {}
        if 'ridge' in policies:
            pols['ridge'] = ('reservoir', np.load(out / f'ridge_res3000_fold{k}.npy'))
        if 'constant' in policies:
            Wc = np.zeros((cfg['reservoir']['size'] + 1, N_ACT), np.float32)
            Wc[-1, int(np.argmax(Y[fold != k].mean(0)))] = 1.0
            pols['constant'] = ('reservoir', Wc)
        if 'cnn' in policies and (out / f'cnn_fold{k}.npz').exists():
            from smw_cnn import CNNPolicy  # noqa: PLC0415
            z = np.load(out / f'cnn_fold{k}.npz', allow_pickle=True)
            kw = json.loads(str(z['kw']))
            pols['cnn'] = ('input', CNNPolicy({n[2:]: z[n] for n in z.files if n.startswith('w:')}, kw))
        for lv in test:
            for n in starts:
                for name, (mode, w) in pols.items():
                    jobs.append((name, k, job(lv, cfg, mode, w, max_steps=max_steps, noop=n, through_exits=True)))
                if 'bunny_hop' in policies:
                    hops.append((k, (lv, n, max_steps)))
    print(f'{len(jobs)} student episodes + {len(hops)} bunny-hop episodes on {workers} workers', flush=True)
    rows = []
    path = out / f"closed_{'train_' if on_train else ''}{'_'.join(policies)}_f{''.join(map(str, folds))}.json"
    with mp.get_context('fork').Pool(workers, maxtasksperchild=2) as pool:
        for r in pool.imap_unordered(_hop, hops):
            rows.append(r)
        for i, r in enumerate(pool.imap_unordered(_play, jobs, chunksize=1)):
            rows.append(r)
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                path.write_text(json.dumps(rows, indent=1))
                print(f'  {i + 1}/{len(jobs)} episodes  ' + summary(rows), flush=True)
    path.write_text(json.dumps(rows, indent=1))
    print(summary(rows, full=True), flush=True)


def summary(rows: list[dict], full: bool = False) -> str:
    by = {}
    for r in rows:
        by.setdefault(r['policy'], []).append(r)
    parts = [f"{p} prog {np.mean([r['progress'] for r in rs]):.3f} goal {np.mean([r['goal'] for r in rs]):.2f} "
             f"died {np.mean([r['died'] for r in rs]):.2f} (n {len(rs)})" for p, rs in sorted(by.items())]
    return ('\n'.join(parts) if full else ' | '.join(parts))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=('prep', 'ridge', 'closed'))
    p.add_argument('--data', default='runs/smw/astar_v4/data')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--starts', default='0,20')
    p.add_argument('--max-steps', type=int, default=3600)
    p.add_argument('--policies', default='ridge,cnn,constant,bunny_hop')
    p.add_argument('--folds', default='0,1,2,3')
    p.add_argument('--on-train', action='store_true', help="play each fold's training levels (seen in training)")
    a = p.parse_args()
    data = Path(a.data)
    if a.cmd == 'prep':
        prep(data, a.workers)
    elif a.cmd == 'ridge':
        fit_ridge(data)
    else:
        closed(data, a.workers, [int(s) for s in a.starts.split(',')], a.max_steps, a.policies.split(','),
               [int(f) for f in a.folds.split(',')], a.on_train)


if __name__ == '__main__':
    main()
