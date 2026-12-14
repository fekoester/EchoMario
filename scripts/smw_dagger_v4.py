#!/usr/bin/env python
"""
DAgger with the A* teacher for the v4 students (reservoir + ridge, CNN), one level fold held out.

Pure behaviour cloning failed (docs/real_mario.md, "Students on A* data"): even a CNN that copies the teacher's
training labels almost perfectly leaves the teacher's path within 200 steps on its own training levels and
never comes back, because it has never seen the states that follow its own small mistakes. DAgger fixes the
data instead of the model: the student drives, the A* teacher labels every decision it reaches (scores for all
10 buttons), and the next student is fitted on everything so far.

Round r (1..R), starting from the offline students of smw_student_v4.py / smw_cnn_train.py (round 0):
  1. collect: on every training level (all folds but --fold) one student drives with the teacher labelling,
     the driver alternating between ridge and CNN by level (and swapped every round); after a student death
     the episode rewinds 2 s and the teacher drives past the danger (--rescues times), so labels also come
     from later parts of the level; through doors / pipes, 3600 steps, random start delay 0..--delay-max,
  2. fit: ridge on the reservoir features of the teacher data + all DAgger data (alpha of the offline fold),
     CNN on the GPU on the same decisions (other venv, subprocess),
  3. test: both students play alone the held-out levels (start delays 0 and 20) and their training levels.

Everything goes to --out; a stopped run resumes (finished episodes, features and models are on disk).

    PYTHONPATH=scripts .venv/bin/python scripts/smw_dagger_v4.py --base runs/smw/astar_v4_dev --fold 0 \
        --out runs/smw/dagger_v4_f0 --rounds 3 --workers 8
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from smw_cnn import CNNPolicy  # noqa: E402
from smw_imitation import job, play  # noqa: E402
from smw_readout_lab import attach_streams, load_episodes, replay_features  # noqa: E402
from smw_student_v4 import HIST, Q_CLIP, _play, offline, ridge, summary  # noqa: E402

from echomario.imitation import make_targets  # noqa: E402

ROCM_PY = os.path.expanduser('~/venvs/rocm/bin/python')


def load_cnn(path: Path) -> CNNPolicy:
    z = np.load(path, allow_pickle=True)
    return CNNPolicy({n[2:]: z[n] for n in z.files if n.startswith('w:')}, json.loads(str(z['kw'])))


def _collect(a):
    name, j = a
    t0 = time.time()
    ep = play(j)
    rec = ep.pop('record')
    rec['through_exits'] = True
    for k in ('feats', 'targets', 'labels', 'tried'):
        ep.pop(k, None)
    ep['driver'] = name
    ep['minutes'] = round((time.time() - t0) / 60, 1)
    return ep, rec


def arrays(eps: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """q targets, deadly mask, teacher labels, level per decision."""
    S = np.concatenate([e['scores'] for e in eps]).astype(np.float64)
    labels = np.concatenate([e['labels'] for e in eps])
    Y = np.stack([make_targets(s, int(a), 'q', Q_CLIP) for s, a in zip(S, labels)]).astype(np.float32)
    levels = np.concatenate([np.full(len(e['labels']), str(e['level'])) for e in eps])
    return Y, S <= -1000, labels, levels


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--base', default='runs/smw/astar_v4_dev', help='teacher data (data/, student/, results.json)')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--out', default='runs/smw/dagger_v4_f0')
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--eval-workers', type=int, default=8)
    p.add_argument('--rescues', type=int, default=3)
    p.add_argument('--delay-max', type=int, default=40)
    p.add_argument('--starts', default='0,20')
    p.add_argument('--cnn-epochs', type=int, default=30)
    p.add_argument('--cnn-args', default='', help="extra smw_cnn_train.py options, e.g. '--dropout 0 --wd 0 --last'")
    p.add_argument('--drivers', default='ridge,cnn', help='students that drive in the collection, alternating by level')
    args = p.parse_args()
    base, out, k = Path(args.base), Path(args.out), args.fold
    (out / 'data').mkdir(parents=True, exist_ok=True)
    cfg = json.loads((base / 'results.json').read_text())['config']
    (out / 'results.json').write_text(json.dumps({'config': cfg}))  # for tools that read <data>/../results.json
    m = np.load(base / 'student' / 'meta.npz')
    fold_of = {str(lv): int(f) for lv, f in zip(m['levels'], m['fold'])}
    train_lv = sorted(lv for lv, f in fold_of.items() if f != k)
    test_lv = sorted(lv for lv, f in fold_of.items() if f == k)
    alpha = json.loads((base / 'student' / 'ridge_res3000.json').read_text())[str(k)]['alpha']
    tr0 = m['fold'] != k
    F0, Y0 = np.load(base / 'student' / 'F_res3000.npy', mmap_mode='r'), m['Y']
    starts = [int(s) for s in args.starts.split(',')]
    hist_path = out / 'history.json'
    history = json.loads(hist_path.read_text()) if hist_path.exists() else []
    t_start = time.time()
    print(f'fold {k}: {len(train_lv)} training levels, test {test_lv}; ridge alpha {alpha}', flush=True)

    def models(r: int):
        if r == 0:
            return np.load(base / 'student' / f'ridge_res3000_fold{k}.npy'), load_cnn(base / 'student' / f'cnn_fold{k}.npz')
        return np.load(out / f'ridge_r{r}.npy'), load_cnn(out / f'student_r{r}' / f'cnn_fold{k}.npz')

    def evaluate(r: int) -> dict:
        W, cnn = models(r)
        jobs = []
        for lv in test_lv:
            for n in starts:
                jobs.append(('ridge', 'test', job(lv, cfg, 'reservoir', W, max_steps=3600, noop=n, through_exits=True)))
                jobs.append(('cnn', 'test', job(lv, cfg, 'input', cnn, max_steps=3600, noop=n, through_exits=True)))
        for lv in train_lv:
            jobs.append(('ridge', 'train', job(lv, cfg, 'reservoir', W, max_steps=3600, noop=0, through_exits=True)))
            jobs.append(('cnn', 'train', job(lv, cfg, 'input', cnn, max_steps=3600, noop=0, through_exits=True)))
        with mp.get_context('fork').Pool(args.eval_workers, maxtasksperchild=4) as pool:
            rows = pool.map(_play, [(name, part, j) for name, part, j in jobs], chunksize=1)
        for row, (_, part, _) in zip(rows, jobs):
            row['part'] = part
            row['fold'] = k
        res = {}
        for part in ('test', 'train'):
            rs = [x for x in rows if x['part'] == part]
            print(f'  round {r} {part}: ' + summary(rs), flush=True)
            res[part] = {pol: {'progress': round(float(np.mean([x['progress'] for x in rs if x['policy'] == pol])), 3),
                               'goal': round(float(np.mean([x['goal'] for x in rs if x['policy'] == pol])), 3),
                               'died': round(float(np.mean([x['died'] for x in rs if x['policy'] == pol])), 3),
                               'n': sum(x['policy'] == pol for x in rs)} for pol in ('ridge', 'cnn')}
        (out / f'closed_r{r}.json').write_text(json.dumps(rows, indent=1))
        return res

    done = {h['round'] for h in history}
    if 0 not in done:
        print('round 0 (offline students): closed-loop test ...', flush=True)
        history.append({'round': 0, 'labels_dagger': 0, 'closed': evaluate(0), 'minutes': round((time.time() - t_start) / 60)})
        hist_path.write_text(json.dumps(history, indent=1))
    rng = np.random.default_rng(1000 + k)
    for r in range(1, args.rounds + 1):
        noops = rng.integers(0, args.delay_max + 1, len(train_lv))  # drawn every round, also when resuming
        if r in done:
            continue
        # 1. collect with the students of round r-1
        W, cnn = models(r - 1)
        jobs = []
        for i, (lv, n) in enumerate(zip(train_lv, noops)):
            drivers = args.drivers.split(',')
            name = drivers[(i + r) % len(drivers)]
            if any((out / 'data').glob(f'iter{r}_{lv}~*.npz')):  # done (by any driver)
                continue
            mode, w = ('reservoir', W) if name == 'ridge' else ('input', cnn)
            jobs.append((name, job(lv, cfg, mode, w, label=True, teacher='astar', rescue=args.rescues, record=True,
                                   through_exits=True, max_steps=3600, noop=int(n), seed=1000 * r + i)))
        print(f'round {r}: collecting {len(jobs)} episodes on {args.workers} workers (A* labels every decision) ...',
              flush=True)
        log_path = out / f'collect_r{r}.jsonl'
        with mp.get_context('fork').Pool(args.workers, maxtasksperchild=1) as pool:
            for i, (ep, rec) in enumerate(pool.imap_unordered(_collect, jobs, chunksize=1)):
                np.savez_compressed(out / 'data' / f"iter{r}_{ep['level']}~{ep['driver']}.npz", **rec)
                with open(log_path, 'a') as fh:
                    fh.write(json.dumps(ep) + '\n')
                print(f"  round {r} collect {i + 1}/{len(jobs)} {ep['level']:18s} {ep['driver']:5s} prog {ep['progress']:.2f} "
                      f"furthest {ep['furthest']:.2f} rescues {ep['rescues']} labels {len(rec['labels'])} "
                      f"agree {ep['agreement']:.2f} goal {int(ep['reached_goal'])} rooms {ep['rooms']} "
                      f"{ep['minutes']} min | {(time.time() - t_start) / 60:.0f} min", flush=True)
        # 2. fit on the teacher data + DAgger data of rounds 1..r
        eps = [e for e in load_episodes(out / 'data') if e['iter'] <= r]
        attach_streams(eps, cfg, out / 'streams', args.workers)
        Fd = []
        for rr in range(1, r + 1):
            fpath = out / f'F_r{rr}.npy'
            er = [e for e in eps if e['iter'] == rr]
            if not fpath.exists():
                print(f'  reservoir features of round {rr} ({len(er)} episodes) ...', flush=True)
                np.save(fpath, np.concatenate(replay_features(er, cfg, 'reservoir')).astype(np.float32))
            Fd.append(np.load(fpath))
        eps = [e for rr in range(1, r + 1) for e in eps if e['iter'] == rr]  # same order as Fd
        Fd = np.concatenate(Fd)
        Yd, deadly_d, labels_d, levels_d = arrays(eps)
        assert len(Fd) == len(Yd)
        W = ridge(np.concatenate([F0[tr0], Fd]), np.concatenate([Y0[tr0], Yd]), alpha)
        np.save(out / f'ridge_r{r}.npy', W)
        te0 = ~tr0
        off_ridge = {'test_teacher_data': offline(np.asarray(F0[te0]) @ W, Y0[te0], m['deadly'][te0], m['labels'][te0]),
                     'dagger_data_fit': offline(Fd @ W, Yd, deadly_d, labels_d)}
        print(f'  ridge round {r}: {off_ridge}', flush=True)
        sdir = out / f'student_r{r}'
        sdir.mkdir(exist_ok=True)
        Xd = np.concatenate([np.stack([e['stream'][np.maximum(e['sample_pos'] - h, 0)].toarray() for h in HIST], 1)
                             for e in eps]).astype(np.float16)
        X0 = np.load(base / 'student' / 'X.npy', mmap_mode='r')
        np.save(sdir / 'X.npy', np.concatenate([X0, Xd]))
        np.savez(sdir / 'meta.npz', Y=np.concatenate([Y0, Yd]), labels=np.concatenate([m['labels'], labels_d]),
                 levels=np.concatenate([m['levels'], levels_d]), deadly=np.concatenate([m['deadly'], deadly_d]),
                 fold=np.concatenate([m['fold'], [fold_of[lv] for lv in levels_d]]))
        del Xd
        print(f'  CNN round {r}: training on the GPU ({len(Y0) + len(Yd)} decisions) ...', flush=True)
        env = {kk: v for kk, v in os.environ.items() if kk != 'HSA_OVERRIDE_GFX_VERSION'}
        with open(sdir / 'cnn.log', 'w') as fh:
            subprocess.run([ROCM_PY, 'scripts/smw_cnn_train.py', '--student', str(sdir), '--folds', str(k),
                            '--epochs', str(args.cnn_epochs), *args.cnn_args.split()], check=True, env=env, stdout=fh, stderr=subprocess.STDOUT)
        (sdir / 'X.npy').unlink()  # 1-2 GB, rebuilt from the replay logs when needed
        cnn_res = json.loads((sdir / 'cnn.json').read_text())['folds'][str(k)]
        print(f"  CNN round {r}: best epoch {cnn_res['best_epoch']} test {cnn_res['test']}", flush=True)
        # 3. closed-loop test
        coll = [json.loads(x) for x in log_path.read_text().splitlines()]
        rec = {'round': r, 'labels_dagger': int(len(Yd)), 'ridge_offline': off_ridge,
               'cnn_offline': {'test_teacher_data': cnn_res['test'], 'best_epoch': cnn_res['best_epoch']},
               'collect': {d: {'episodes': sum(c['driver'] == d for c in coll),
                               'progress': round(float(np.mean([c['progress'] for c in coll if c['driver'] == d])), 3),
                               'furthest': round(float(np.mean([c['furthest'] for c in coll if c['driver'] == d])), 3),
                               'agreement': round(float(np.mean([c['agreement'] for c in coll if c['driver'] == d])), 3)}
                           for d in sorted({c['driver'] for c in coll})},
               'closed': evaluate(r), 'minutes': round((time.time() - t_start) / 60)}
        history.append(rec)
        hist_path.write_text(json.dumps(history, indent=1))
        print(f"round {r} done: {json.dumps(rec['closed'])} | {rec['minutes']} min", flush=True)


if __name__ == '__main__':
    main()
