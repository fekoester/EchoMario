#!/usr/bin/env python
"""Killer spots, stage A: the model's side (2026-12-10). For every death spot of a folder (smw_wm_play.py
--save-deaths, death_real.py done) and offsets 12 / 8 decisions before the death: the planner's pick among the 128
candidates (best value, as in play) and the best real survivor (survives 30 decisions, most real ground; ties: the one
the model finds safest), each imagined decision by decision: Mario's movement, the sprites, P(dead) per decision, the
imagined ground. Output <deaths>/spots_<model>.pkl, read by spot_real.py (stage B: replays both plans in the real
game, compares, draws).

    PYTHONPATH=scripts:scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/spot_model.py \
        runs/smw/obj_f0/models/ospFR.npz runs/smw/obj_f0/deaths_fr
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import rocm_fast  # noqa: F401  (before torch)
import torch
from death_model import _Unpickler, imagine_traj
from smw_wm_play import ObjPlanner


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights')
    p.add_argument('deaths')
    p.add_argument('--offsets', default='12,8')
    a = p.parse_args()
    offs = [int(x) for x in a.offsets.split(',')]
    pl = ObjPlanner(a.weights, 'cuda', 128, 0, 32, 20.0, 5.0, n_mut=8, risk=1.0, gain_cap=27.0)
    model = pl.omodels[0]
    out = {}
    for rf in sorted((Path(a.deaths) / 'real').glob('*.pkl')):
        if rf.stem.endswith('_traj'):
            continue
        real = pickle.load(open(rf, 'rb'))
        d = _Unpickler(open(Path(a.deaths) / rf.name, 'rb')).load()
        ring = d['ring']
        for off in offs:
            if off not in real:
                continue
            r, e = real[off], ring[-off]
            prev = int(ring[-off - 1]['plan'][0]) if off < len(ring) else 0
            ctx = pl.batch([e['objs']], [[r['objs'] for r in ring[max(0, len(ring) - off - 16):len(ring) - off]]])
            ctx['prev'] = torch.tensor([prev], device='cuda')
            cand = torch.from_numpy(r['cand'].astype(np.int64)).cuda()[None]
            val, pd, gain = (x[0].cpu().numpy() for x in pl.value(ctx, cand))
            surv = r['status'] != 1
            pick = int(val.argmax())
            best = int(np.lexsort((pd, -r['gain'], ~surv))[0]) if surv.any() else -1
            plans = {'pick': pick, **({'surv': best} if best >= 0 else {})}
            ims = {k: imagine_traj(model, ctx, cand[0, i], 30) for k, i in plans.items()}
            out[(rf.stem, off)] = {'level': d['level'], 'progress': d['progress'], 'idx': plans, 'pd': pd, 'gain': gain,
                                   'val': val, 'imag': ims, 'objs': {k: e['objs'][k] for k in ('mario', 'sprites',
                                                                                                'tiles_wide')}}
            print(f'{rf.stem:34s} -{off:2d}: survivors {surv.mean():4.0%} | pick #{pick:3d} model P(dead) {pd[pick]:.2f} '
                  f'gain {gain[pick]:5.1f} real {"DIES" if not surv[pick] else "ok  "} {r["gain"][pick]:5.1f} | '
                  + (f'best survivor #{best:3d} model P(dead) {pd[best]:.2f} gain {gain[best]:5.1f} real gain '
                     f'{r["gain"][best]:5.1f}, model ranks it {int((val > val[best]).sum()) + 1}' if best >= 0 else
                     'no survivor'), flush=True)
    dst = Path(a.deaths) / f'spots_{Path(a.weights).stem}.pkl'
    with open(dst, 'wb') as fh:
        pickle.dump(out, fh)
    print(f'-> {dst}')


if __name__ == '__main__':
    main()
