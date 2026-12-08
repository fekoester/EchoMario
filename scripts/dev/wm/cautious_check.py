#!/usr/bin/env python
"""Offline check of the cautious planner value (smw_wm_play.py ObjPlanner: ensemble disagreement + gain cap) on the
recorded held-out plans (branch points of 8 plans with real outcomes): for every ensemble / risk / cap, which plan the
value picks at each branch point, and how often it really dies and how far it really gets. Only 8 candidates (the
planner has 128), so a weak but quick and noise-free check for choosing settings before play tests.

    PYTHONPATH=scripts ~/venvs/rocm/bin/python scripts/dev/wm/cautious_check.py runs/smw/obj_f0/models/owm1.npz \
        runs/smw/obj_f0/models/owm1_R.npz runs/smw/obj_f0/models/owm1_P.npz --files 24
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from obj_gain_check import DEATH_COST, N_PLANS, PLAN, imagine, load_plans
from smw_obj_model import ObjectWorldModel


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights', nargs='+')
    p.add_argument('--data', default='runs/smw/obj_f0/test')
    p.add_argument('--files', type=int, default=24)
    p.add_argument('--risks', default='0,0.5,1,2,4')
    p.add_argument('--caps', default='0,27,20')
    p.add_argument('--dev', default='cuda')
    p.add_argument('--out', default='')
    a = p.parse_args()
    files = sorted(Path(a.data).glob('*.npz'))
    rng = np.random.default_rng(0)
    files = sorted(rng.choice(files, min(a.files, len(files)), replace=False).tolist())
    data = load_plans(files)
    print(f'{len(files)} files, {sum(len(d["act"]) for d in data)} plans', flush=True)
    pd, gain = {}, {}
    for w in a.weights:
        t = time.time()
        z = np.load(w)
        model = ObjectWorldModel(**json.loads(str(z['kw']))).to(a.dev).eval()
        model.load_state_dict({k[2:]: torch.from_numpy(z[k]) for k in z.files if k.startswith('w:')})
        out = [imagine(model, d, a.dev) for d in data]
        name = Path(w).stem
        pd[name], gain[name] = np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
        print(f'  imagined with {name} ({time.time() - t:.0f} s)', flush=True)
    st = np.concatenate([d['st'] for d in data])
    dead = (st == 1).any(1)
    dead_at = np.where(dead, (st == 1).argmax(1), PLAN)
    real_gain = np.concatenate([d['gain'] for d in data]) / 16
    rg = np.array([real_gain[i, :max(1, dead_at[i])].max() for i in range(len(st))])
    d8, g8 = dead.reshape(-1, N_PLANS), rg.reshape(-1, N_PLANS)
    i8 = np.arange(len(d8))
    ov = np.where(d8, -DEATH_COST, g8)
    print(f'reference: random plan dies {d8.mean():.3f} gain {g8.mean():.1f}; best real plan dies '
          f'{d8[i8, ov.argmax(1)].mean():.3f} gain {g8[i8, ov.argmax(1)].mean():.1f}')
    names = list(pd)
    ens = [[n] for n in names] + [list(c) for r in range(2, len(names) + 1) for c in itertools.combinations(names, r)]
    rows = []
    print(f'{"models":45s} risk  cap | picked: dies  gain  value(real) | predicted P(dead) / gain of picked')
    for e in ens:
        pds, gs = np.stack([pd[n] for n in e]), np.stack([gain[n] for n in e])
        for risk in (map(float, a.risks.split(',')) if len(e) > 1 else [0.0]):
            for cap in map(float, a.caps.split(',')):
                pv = np.clip(pds.mean(0) + risk * pds.std(0), 0, 1) if len(e) > 1 else pds[0]
                gv = gs.mean(0) - risk * gs.std(0) if len(e) > 1 else gs[0]
                if cap > 0:
                    gv = np.minimum(gv, cap)
                b = ((1 - pv) * gv - DEATH_COST * pv).reshape(-1, N_PLANS).argmax(1)
                r = {'models': '+'.join(e), 'risk': risk, 'cap': cap, 'dies': float(d8[i8, b].mean()),
                     'gain': float(g8[i8, b].mean()), 'value': float(ov[i8, b].mean()),
                     'pred_pd': float(pds.mean(0).reshape(-1, N_PLANS)[i8, b].mean()),
                     'pred_gain': float(gs.mean(0).reshape(-1, N_PLANS)[i8, b].mean())}
                rows.append(r)
                print(f"{r['models']:45s} {risk:4.1f} {cap:4.0f} | {r['dies']:.3f} {r['gain']:5.1f} {r['value']:6.2f} | "
                      f"{r['pred_pd']:.3f} / {r['pred_gain']:5.1f}", flush=True)
    best = max(rows, key=lambda r: r['value'])
    print(f"best by real value: {best['models']} risk {best['risk']} cap {best['cap']}: dies {best['dies']:.3f} "
          f"gain {best['gain']:.1f}")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
