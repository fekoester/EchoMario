#!/usr/bin/env python
"""Play-state benchmark, stage 2: the models (2026-12-11). For every snapshot done by snap_real.py, each model scores
the same 128 candidate plans exactly as the planner does (ObjPlanner.value: wide terrain, previous button unknown,
frame counter, history from the snapshot), and its pick (best value) is judged by the real game. Real value of a
plan = ground gained - 20 if it dies (+ 5 for a goal / exit), the planner's own trade-off. Per model, over the
snapshots where the choice matters (some but not all candidates die, or gains differ):
  dies     the pick really dies
  value    its real value; regret = best real value - pick's real value
  quality  (pick - mean) / (best - mean) of the real values: 1 = always the best plan, 0 = random
  AUC      the model's P(dead) ranks dying above surviving plans (0.5 = blind)
Many snapshots (~1000 from 4 plays) give a much less noisy number than play, in the states that play reaches.

    PYTHONPATH=scripts:scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/snap_model.py runs/smw/obj_f0/snaps \
        runs/smw/obj_f0/models/ospF.npz runs/smw/obj_f0/models/ospH.npz
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import rocm_fast  # noqa: F401  (before torch)
import torch
from death_model import _Unpickler, auc
from smw_wm_play import ObjPlanner


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('snaps')
    p.add_argument('weights', nargs='+')
    a = p.parse_args()
    items = []
    for rf in sorted((Path(a.snaps) / 'real').glob('*.pkl')):
        real = pickle.load(open(rf, 'rb'))
        d = _Unpickler(open(Path(a.snaps) / rf.name, 'rb')).load()
        for i, r in real.items():
            items.append((d['snaps'][i], r))
    print(f'{len(items)} snapshots')
    print(f'  {"model":14s} {"dies":>6s} {"value":>7s} {"regret":>7s} {"quality":>8s} {"AUC":>6s}   (best possible: '
          f'dies {np.mean([(r["status"] == 1).min() for _, r in items]):.0%}, value '
          f'{np.mean([(np.where(r["status"] == 1, r["gain"] - 20, r["gain"] + 5 * (r["status"] == 2))).max() for _, r in items]):.2f})')
    for w in a.weights:
        pl = ObjPlanner(w, 'cuda', 128, 0, 32, 20.0, 5.0, n_mut=8, risk=1.0, gain_cap=27.0)
        dies, val, reg, qual, aucs = [], [], [], [], []
        with torch.inference_mode():
            for sn, r in items:
                ctx = pl.batch([sn['objs']], [sn['hist']])
                ctx['prev'] = torch.tensor([10], device='cuda')
                cand = torch.from_numpy(r['cand'].astype(np.int64)).cuda()[None]
                v, pd, _g = (x[0].cpu().numpy() for x in pl.value(ctx, cand))
                dead = r['status'] == 1
                rv = np.where(dead, r['gain'] - 20, r['gain'] + 5 * (r['status'] == 2))
                if rv.max() - rv.mean() < 1e-6:
                    continue  # nothing to choose
                k = int(v.argmax())
                dies.append(dead[k])
                val.append(rv[k])
                reg.append(rv.max() - rv[k])
                qual.append((rv[k] - rv.mean()) / (rv.max() - rv.mean()))
                if dead.any() and (~dead).any():
                    aucs.append(auc(pd[dead], pd[~dead]))
        n = len(dies)
        se = np.std(qual) / np.sqrt(max(n, 1))
        print(f'  {Path(w).stem:14s} {np.mean(dies):6.1%} {np.mean(val):7.2f} {np.mean(reg):7.2f} {np.mean(qual):8.3f} '
              f'{np.mean(aucs):6.3f}   ({n} snapshots with a choice; quality se {se:.3f})', flush=True)
        del pl
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
