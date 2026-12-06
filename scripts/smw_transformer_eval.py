#!/usr/bin/env python
"""Closed-loop test of a trained transformer student (smw_transformer_train.py): it plays alone the held-out
levels of its fold (start delays 0 and 20) and its training levels (start 0), through doors / pipes, 3600 steps;
same protocol as smw_dagger_v4.py.

    PYTHONPATH=scripts .venv/bin/python scripts/smw_transformer_eval.py runs/smw/transformer_f0/tf_fold0.npz \
        --fold 0 --workers 8"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from smw_imitation import job  # noqa: E402
from smw_student_v4 import _play, summary  # noqa: E402
from smw_transformer import TransformerPolicy  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--starts', default='0,20', help='start delays (idle steps) on the held-out levels')
    p.add_argument('--train-starts', default='0', help='start delays on the training levels')
    p.add_argument('--tag', default='', help='results go to <weights>.<tag>.closed.json (default <weights>.closed.json)')
    p.add_argument('--parts', default='test,train')
    a = p.parse_args()
    base, k = Path(a.base), a.fold
    cfg = json.loads((base / 'results.json').read_text())['config']
    m = np.load(base / 'student' / 'meta.npz')
    fold_of = {str(lv): int(f) for lv, f in zip(m['levels'], m['fold'])}
    z = np.load(a.weights, allow_pickle=True)
    pol = TransformerPolicy({n[2:]: z[n] for n in z.files if n.startswith('w:')}, json.loads(str(z['kw'])))
    jobs = []
    parts = a.parts.split(',')
    for lv in sorted(fold_of):
        part = 'test' if fold_of[lv] == k else 'train'
        if part not in parts:
            continue
        for n in (int(s) for s in (a.starts if part == 'test' else a.train_starts).split(',')):
            jobs.append((part, job(lv, cfg, 'input', pol, max_steps=3600, noop=n, through_exits=True)))
    print(f'{len(jobs)} episodes on {a.workers} workers', flush=True)
    rows = []
    with mp.get_context('fork').Pool(a.workers, maxtasksperchild=4) as pool:
        for row, (part, _) in zip(pool.imap(_play, [('transformer', k, j) for _, j in jobs], chunksize=1), jobs):
            row['part'] = part
            rows.append(row)
            if len(rows) % 16 == 0:
                print(f'  {len(rows)}/{len(jobs)}', flush=True)
    path = Path(a.weights).with_suffix(f'.{a.tag}.closed.json' if a.tag else '.closed.json')
    path.write_text(json.dumps(rows, indent=1))
    for part in parts:
        print(f'{part}: ' + summary([r for r in rows if r['part'] == part]), flush=True)


if __name__ == '__main__':
    main()
