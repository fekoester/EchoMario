#!/usr/bin/env python
"""
DAgger with the A* teacher for the transformer student (4 s context, smw_transformer.py), one level fold held out.
Built to run unattended for days and to resume after any stop.

Round r = 1, 2, ...:
  1. model r-1 exists? Otherwise train it on the GPU (smw_transformer_train.py, other venv, from scratch) on the
     teacher data (--base) + every DAgger episode in <out>/data so far, then test it alone (smw_transformer_eval.py:
     held-out levels from start delays 0 and 20, training levels from 0) and append to <out>/history.json,
  2. collect round r: the transformer of round r-1 drives on every training level --per-level times (random start
     delay 0..--delay-max), the A* teacher labels every decision, rescues after deaths and stalls (as
     smw_dagger_v4.py). Episodes go to <out>/data/iter{10+r}_{level}~tf{i}.npz.

Model 0 is trained on the teacher data plus earlier DAgger episodes copied in with --seed (episodes on held-out
levels are skipped; they would not be used anyway).

    PYTHONPATH=scripts .venv/bin/python scripts/smw_dagger_tf.py --fold 0 --out runs/smw/dagger_tf_f0 \
        --seed runs/smw/dagger_v4_f0_cap/data runs/smw/dagger_v4_f1/data --rounds 100 --workers 15
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from smw_dagger_v4 import _collect  # noqa: E402
from smw_imitation import job  # noqa: E402
from smw_readout_lab import attach_streams, load_episodes  # noqa: E402
from smw_transformer import TransformerPolicy  # noqa: E402

ROCM_PY = os.path.expanduser('~/venvs/rocm/bin/python')
KEY = 'v2_22x28_12_6'


def log(msg: str) -> None:
    print(time.strftime('%a %H:%M  ') + msg, flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--base', default='runs/smw/astar_v4_dev', help='teacher data (data/, streams/, student/meta.npz)')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--out', default='runs/smw/dagger_tf_f0')
    p.add_argument('--seed', nargs='*', default=[], help='earlier DAgger data folders to start from')
    p.add_argument('--rounds', type=int, default=100)
    p.add_argument('--workers', type=int, default=15)
    p.add_argument('--per-level', type=int, default=2, help='collection episodes per training level and round')
    p.add_argument('--rescues', type=int, default=3)
    p.add_argument('--delay-max', type=int, default=40)
    p.add_argument('--epochs', type=int, default=18, help='training epochs per model (fixed, so the fit does not drop '
                   'as the data grows; the GPU is idle during collection anyway)')
    p.add_argument('--budget', type=int, default=0, help='training samples per model instead of --epochs (0: off)')
    args = p.parse_args()
    base, out, k = Path(args.base), Path(args.out), args.fold
    for sub in ('data', 'models', f'streams/{KEY}'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    cfg = json.loads((base / 'results.json').read_text())['config']
    (out / 'results.json').write_text(json.dumps({'config': cfg}))
    m = np.load(base / 'student' / 'meta.npz')
    fold_of = {str(lv): int(f) for lv, f in zip(m['levels'], m['fold'])}
    train_lv = sorted(lv for lv, f in fold_of.items() if f != k)

    if not (out / 'seeded').exists():  # copy earlier DAgger episodes (and their observation streams, if built)
        n = 0
        for i, d in enumerate(map(Path, args.seed)):
            for f in sorted(d.glob('iter*_*.npz')):
                if fold_of[str(np.load(f)['level'])] == k:
                    continue
                stem = f'{f.stem}@s{i}'
                shutil.copy(f, out / 'data' / f'{stem}.npz')
                s = d.parent / 'streams' / KEY / f.name
                if s.exists():
                    shutil.copy(s, out / 'streams' / KEY / f'{stem}.npz')
                n += 1
        (out / 'seeded').write_text(str(n))
        log(f'seeded {n} earlier DAgger episodes')

    hist_path = out / 'history.json'
    history = json.loads(hist_path.read_text()) if hist_path.exists() else []
    env = {kk: v for kk, v in os.environ.items() if kk != 'HSA_OVERRIDE_GFX_VERSION'}
    env['PYTHONPATH'] = 'scripts'

    def model_path(r: int) -> Path:
        return out / 'models' / f'r{r}_fold{k}.npz'

    def ensure_model(r: int) -> TransformerPolicy:
        """Train + test the model of round r (data of rounds <= r) unless done."""
        if not any(h['round'] == r for h in history):
            if not model_path(r).exists():
                eps = load_episodes(out / 'data')
                log(f'model {r}: observation streams for {len(eps)} DAgger episodes ...')
                attach_streams(eps, cfg, out / 'streams', args.workers)
                del eps
                log(f'model {r}: training on the GPU (log {out}/models/r{r}.log) ...')
                with open(out / 'models' / f'r{r}.log', 'w') as fh:
                    subprocess.run([ROCM_PY, 'scripts/smw_transformer_train.py', '--data', str(base / 'data'),
                                    str(out / 'data'), '--iters', 'all', '--fold', str(k), '--out', str(out / 'models'),
                                    '--tag', f'r{r}', '--epochs', str(args.epochs), '--budget', str(args.budget)],
                                   check=True, env=env, stdout=fh, stderr=subprocess.STDOUT)
            tr = json.loads((out / 'models' / f'r{r}.json').read_text())
            log(f"model {r}: {tr['decisions']['train']} training decisions, val {tr['curve'][-1]['val']['quality']}, "
                f"held-out teacher runs {tr['heldout']['quality']}; playing alone ...")
            subprocess.run([str(Path('.venv/bin/python')), 'scripts/smw_transformer_eval.py', str(model_path(r)),
                            '--fold', str(k), '--workers', str(args.workers)], check=True, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            rows = json.loads(model_path(r).with_suffix('.closed.json').read_text())
            rec = {'round': r, 'time': time.strftime('%Y-%m-%d %H:%M'), 'decisions': tr['decisions'],
                   'val': tr['curve'][-1]['val'], 'heldout_offline': tr['heldout'], 'train_fit': tr['train'],
                   'epochs': len(tr['curve'])}
            for part in ('test', 'train'):
                rs = [x for x in rows if x['part'] == part]
                rec[part] = {'progress': round(float(np.mean([x['progress'] for x in rs])), 3),
                             'goal': round(float(np.mean([x['goal'] for x in rs])), 3),
                             'died': round(float(np.mean([x['died'] for x in rs])), 3), 'n': len(rs)}
            history.append(rec)
            hist_path.write_text(json.dumps(history, indent=1))
            log(f"MODEL {r}: held-out levels prog {rec['test']['progress']} goal {rec['test']['goal']} died "
                f"{rec['test']['died']} | training levels prog {rec['train']['progress']} goal {rec['train']['goal']} "
                f"died {rec['train']['died']}")
            print_table(history)
        z = np.load(model_path(r), allow_pickle=True)
        return TransformerPolicy({n[2:]: z[n] for n in z.files if n.startswith('w:')}, json.loads(str(z['kw'])))

    rng = np.random.default_rng(2000 + k)
    t_start = time.time()
    for r in range(1, args.rounds + 1):
        noops = rng.integers(0, args.delay_max + 1, (len(train_lv), args.per_level))  # same draws when resuming
        pol = ensure_model(r - 1)
        it = 10 + r
        jobs = []
        for i, lv in enumerate(train_lv):
            for j in range(args.per_level):
                if (out / 'data' / f'iter{it}_{lv}~tf{j}.npz').exists():
                    continue
                jobs.append((f'tf{j}', job(lv, cfg, 'input', pol, label=True, teacher='astar', rescue=args.rescues,
                                           record=True, through_exits=True, max_steps=3600, noop=int(noops[i, j]),
                                           seed=10000 * r + 10 * i + j)))
        if jobs:
            log(f'round {r}: collecting {len(jobs)} episodes with model {r - 1} driving, {args.workers} workers ...')
            with mp.get_context('fork').Pool(args.workers, maxtasksperchild=1) as pool:
                for c, (ep, rec) in enumerate(pool.imap_unordered(_collect, jobs, chunksize=1)):
                    np.savez_compressed(out / 'data' / f"iter{it}_{ep['level']}~{ep['driver']}.npz", **rec)
                    with open(out / f'collect_r{r}.jsonl', 'a') as fh:
                        fh.write(json.dumps(ep) + '\n')
                    log(f"  round {r} collect {c + 1}/{len(jobs)} {ep['level']:18s} prog {ep['progress']:.2f} rescues "
                        f"{ep['rescues']} labels {len(rec['labels'])} agree {ep['agreement']:.2f} goal "
                        f"{int(ep['reached_goal'])} {ep['minutes']} min | total {(time.time() - t_start) / 3600:.1f} h")
    ensure_model(args.rounds)


def print_table(history: list[dict]) -> None:
    print('  model | DAgger decisions | val q | held-out q | PLAY held-out prog goal died | training levels prog goal died',
          flush=True)
    for h in history:
        print(f"  {h['round']:5d} | {h['decisions']['train']:16d} | {h['val']['quality']:.3f} | "
              f"{h['heldout_offline']['quality']:10.3f} | {h['test']['progress']:20.3f} {h['test']['goal']:4.2f} "
              f"{h['test']['died']:4.2f} | {h['train']['progress']:20.3f} {h['train']['goal']:4.2f} {h['train']['died']:4.2f}",
              flush=True)


if __name__ == '__main__':
    main()
