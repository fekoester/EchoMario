#!/usr/bin/env python
"""A stall state in detail (2026-12-11): from a play snapshot (--save-snaps, snap_real.py done), each model's pick
among the 128 candidates and the best real plan, imagined decision by decision (stage 'model', GPU venv); then both
replayed in the real game and drawn like spot_real.py (stage 'real', emulator venv).

    PYTHONPATH=scripts:scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/stall_spot.py model SNAP.pkl IDX OUT.pkl W1 [W2]
    PYTHONPATH=scripts:src:scripts/dev/wm .venv/bin/python scripts/dev/wm/stall_spot.py real SNAP.pkl IDX OUT.pkl
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path


def model_stage(snap: Path, idx: int, out: Path, weights: list[str]) -> None:
    import numpy as np
    import rocm_fast  # noqa: F401
    import torch
    from death_model import _Unpickler, imagine_traj
    from smw_wm_play import ObjPlanner
    sn = _Unpickler(open(snap, 'rb')).load()['snaps'][idx]
    r = pickle.load(open(snap.parent / 'real' / snap.name, 'rb'))[idx]
    dead = r['status'] == 1
    rv = np.where(dead, r['gain'] - 20, r['gain'])
    res = {'best': int(rv.argmax()), 'objs': {k: sn['objs'][k] for k in ('mario', 'sprites', 'tiles_wide')}, 'models': {}}
    for w in weights:
        pl = ObjPlanner(w, 'cuda', 128, 0, 32, 20.0, 5.0, n_mut=8, risk=1.0, gain_cap=27.0)
        ctx = pl.batch([sn['objs']], [sn['hist']])
        ctx['prev'] = torch.tensor([10], device='cuda')
        cand = torch.from_numpy(r['cand'].astype(np.int64)).cuda()[None]
        v, pd, g = (x[0].cpu().numpy() for x in pl.value(ctx, cand))
        k = int(v.argmax())
        name = Path(w).stem
        res['models'][name] = {'pick': k, 'pd': pd, 'gain': g,
                               'imag_pick': imagine_traj(pl.omodels[0], ctx, cand[0, k], 30),
                               'imag_best': imagine_traj(pl.omodels[0], ctx, cand[0, res['best']], 30)}
        print(f"{name}: pick #{k} imagined gain {g[k]:.1f} P(dead) {pd[k]:.2f} -> real {'DIES' if dead[k] else 'lives'} "
              f"gain {r['gain'][k]:.1f} | best real #{res['best']} gain {r['gain'][res['best']]:.1f}: model imagines "
              f"{g[res['best']]:.1f} P(dead) {pd[res['best']]:.2f}, ranks it {int((v > v[res['best']]).sum()) + 1} of 128")
        res['models'][name]['cand'] = r['cand']
    pickle.dump(res, open(out, 'wb'))


def real_stage(snap: Path, idx: int, out: Path) -> None:
    import json

    import numpy as np
    from death_real import CFG
    from spot_real import draw, paths, replay, sprite_pts
    d = pickle.load(open(snap, 'rb'))
    sn = d['snaps'][idx]
    res = pickle.load(open(out, 'rb'))
    cfg = json.loads(open(CFG).read())['config']
    for name, m in res['models'].items():
        plans = {'pick': m['cand'][m['pick']], 'surv': m['cand'][res['best']]}
        rp = replay(d['level'], d['max_steps'], sn['sim'], plans, cfg)
        show = {}
        for k, imag in (('pick', m['imag_pick']), ('surv', m['imag_best'])):
            rpath, ipath = paths(res['objs']['mario'], rp['xy0'], rp[k], imag)
            show[k] = {'rp': rpath, 'ip': ipath, 'status': rp[k]['status'], 'gain': rp[k]['gain'],
                       'pd': float(m['pd'][m['pick'] if k == 'pick' else res['best']]),
                       'spr_real': sprite_pts(rpath, [t['sprites'] for t in rp[k]['traj']]),
                       'spr_imag': sprite_pts(ipath, [s['spr'] for s in imag])}
        png = out.with_name(f'{snap.stem}_{idx}_{name}.png')
        draw(png, f"{snap.stem} snapshot {idx} (decision {sn['d']}): {name}'s pick (red) vs best real plan (green)",
             np.asarray(res['objs']['tiles_wide']), np.asarray(res['objs']['sprites'], float), res['objs']['mario'], show)
        print(png)


if __name__ == '__main__':
    stage, snap, idx, out = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    if stage == 'model':
        model_stage(snap, idx, out, sys.argv[5:])
    else:
        real_stage(snap, idx, out)
