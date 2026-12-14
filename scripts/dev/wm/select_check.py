#!/usr/bin/env python
"""Which plan-selection rule picks plans that really survive AND get far? (2026-12-10) ospFR imagines better than ospF
(drift -30%, death-spot AUC 0.60 -> 0.68) but plays the same: the plan with the best value is still mostly a fatal
one the model misjudges (optimizer's curse). Selection rules scored offline on two sets where the real outcome of
every candidate is known:
  A  death spots (death_real.py): 128 candidates per spot, 12 and 8 decisions before an ospF / ospFR death, only
     spots where some candidate survives; a cautious rule looks good here by construction, so also:
  B  ordinary held-out situations: the recorded branch points of runs/smw/obj_misc/test, 8 plans each (sticky
     random + the teacher's); real death by decision 30 and real ground gained (furthest x, tiles).
Per rule: picked plan really dies (%), its real ground gained, and for B also the real "progress value" gain if it
survives, minus a death (how the planner should trade). Rules see each model's P(dead by 30) and imagined ground
(furthest x, capped at 27 tiles), the planner's quantities.

    PYTHONPATH=scripts:scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/select_check.py \
        runs/smw/obj_f0/models/ospF.npz runs/smw/obj_f0/models/ospFR.npz
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import rocm_fast  # noqa: F401  (before torch)
import torch
from death_model import _Unpickler
from smw_obj_model import shift_tiles, step_state
from smw_obj_train import PLAN, load
from smw_wm_play import ObjPlanner

N_PLANS, CAP = 8, 27.0


def rules(pd: np.ndarray, gain: np.ndarray) -> dict[str, np.ndarray]:
    """pd, gain: (models, n, candidates) -> {rule: picked index (n,)}."""
    g = np.minimum(gain, CAP)
    m_pd, m_g, s_pd, s_g = pd.mean(0), g.mean(0), pd.std(0), g.std(0)
    out = {}
    for i in range(len(pd)):
        out[f'm{i} dc20 (now)'] = ((1 - pd[i]) * g[i] - 20 * pd[i]).argmax(1)
        out[f'm{i} dc60'] = ((1 - pd[i]) * g[i] - 60 * pd[i]).argmax(1)
        for t in (0.1, 0.3):
            ok = pd[i] < t
            v = np.where(ok, g[i], -1e3 - pd[i])  # most ground among plans with P(dead) < t, else the safest
            out[f'm{i} pd<{t} max gain'] = v.argmax(1)
        out[f'm{i} safest'] = (pd[i] - 1e-3 * g[i]).argmin(1)
    if len(pd) > 1:
        out['ens mean dc20'] = ((1 - m_pd) * m_g - 20 * m_pd).argmax(1)
        for r in (1.0, 2.0):
            p = np.clip(m_pd + r * s_pd, 0, 1)
            out[f'ens risk {r:g} dc20'] = ((1 - p) * (m_g - r * s_g) - 20 * p).argmax(1)
        p = pd.max(0)
        out['ens max pd dc20'] = ((1 - p) * g.min(0) - 20 * p).argmax(1)
    return out


@torch.no_grad()
def set_a(planners: list[ObjPlanner], deaths: list[Path], offs=(12, 8)):
    pds, gains, real_d, real_g, tags = [], [], [], [], []
    for dd in deaths:
        for rf in sorted((dd / 'real').glob('*.pkl')):
            real = pickle.load(open(rf, 'rb'))
            ring = _Unpickler(open(dd / rf.name, 'rb')).load()['ring']
            for off in offs:
                if off not in real or not (real[off]['status'] != 1).any():
                    continue
                e, r = ring[-off], real[off]
                prev = int(ring[-off - 1]['plan'][0]) if off < len(ring) else 0
                cand = torch.from_numpy(r['cand'].astype(np.int64)).cuda()[None]
                pp, gg = [], []
                for pl in planners:
                    ctx = pl.batch([e['objs']], [[r['objs'] for r in ring[max(0, len(ring) - off - 16):len(ring) - off]]])
                    ctx['prev'] = torch.tensor([prev], device='cuda')
                    _v, pd, gain = pl.value(ctx, cand)
                    pp.append(pd[0].cpu().numpy())
                    gg.append(gain[0].cpu().numpy())
                pds.append(pp)
                gains.append(gg)
                real_d.append(r['status'] == 1)
                real_g.append(r['gain'])
                tags.append(off)
    return (np.array(pds).transpose(1, 0, 2), np.array(gains).transpose(1, 0, 2), np.array(real_d), np.array(real_g),
            np.array(tags))


@torch.no_grad()
def set_b(models, files: list[Path], n_groups: int):
    g = load(files, 'cuda', 8, True, True, False)
    pl, tr = g['plans'], g['tr']
    n_grp = len(pl['act']) // N_PLANS
    gsel = torch.randperm(n_grp, generator=torch.Generator().manual_seed(0))[:n_groups].sort().values.cuda()
    ix_all = (gsel[:, None] * N_PLANS + torch.arange(N_PLANS, device='cuda')).reshape(-1)
    plan_tr = torch.full((len(pl['act']), PLAN + 1), -1, dtype=torch.long, device='cuda')
    plan_tr[tr['plan'], tr['k']] = torch.arange(len(tr['cur']), device='cuda')
    pds, gains = [[] for _ in models], [[] for _ in models]
    real_d, real_g = [], []
    for c in range(0, len(ix_all), 1024):
        ix = ix_all[c:c + 1024]
        rf, tiles0 = pl['root_f'][ix], g['tiles'][pl['root_t'][ix]].long()
        z0 = torch.zeros(len(ix), dtype=torch.long, device='cuda')
        s0 = {'mario': g['mario'][rf].float(), 'spr': g['spr'][rf].long(), 'ext': g['ext'][rf].long(),
              'clu': g['clu'][rf].long(), 'bnc': g['bnc'][rf].long(), 'tiles': shift_tiles(tiles0, z0, z0),
              'prev': torch.full((len(ix),), 10, dtype=torch.long, device='cuda'), 'frame': g['frame'][rf].long()}
        for mi, m in enumerate(models):
            s = {k: v.clone() for k, v in s0.items()}
            sub0 = s['mario'][:, 2:4] * 16
            move = torch.zeros(len(ix), 2, device='cuda')
            alive = torch.ones(len(ix), device='cuda')
            dead_by = torch.zeros(len(ix), device='cuda')
            best_x = torch.zeros(len(ix), device='cuda')
            for k in range(PLAN):
                with torch.autocast('cuda', dtype=torch.float16):
                    o = m(s, pl['act'][ix, k])
                o = {kk: v.float() for kk, v in o.items() if kk != 'overflow'}
                pr = o['status'].softmax(-1)
                dead_by = dead_by + alive * pr[:, 1]
                alive = alive * pr[:, 0]
                s, move = step_state(s, o, sub0, move, tiles0, pl['act'][ix, k])
                best_x = torch.maximum(best_x, move[:, 0] / 16)
            pds[mi].append(dead_by.cpu().numpy())
            gains[mi].append(best_x.cpu().numpy())
        st = pl['st'][ix]
        real_d.append((st == 1).any(1).cpu().numpy())
        # real furthest x over the plan (tiles): Mario's real movement after each recorded decision
        j = plan_tr[ix, :PLAN]
        mv = tr['move'][j.clamp(min=0)].float()[..., 0] + 16 * tr['mmove'][j.clamp(min=0)].float()[..., 0]
        mv = torch.where(j >= 0, mv, torch.full_like(mv, -1e9))
        real_g.append((mv.max(1).values.clamp(min=0) / 16).cpu().numpy())
    pd = np.stack([np.concatenate(v) for v in pds]).reshape(len(models), -1, N_PLANS)
    gain = np.stack([np.concatenate(v) for v in gains]).reshape(len(models), -1, N_PLANS)
    return pd, gain, np.concatenate(real_d).reshape(-1, N_PLANS), np.concatenate(real_g).reshape(-1, N_PLANS)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights', nargs='+')
    p.add_argument('--deaths', default='runs/smw/obj_f0/deaths,runs/smw/obj_f0/deaths_fr')
    p.add_argument('--data', default='runs/smw/obj_misc/test')
    p.add_argument('--files', type=int, default=20)
    p.add_argument('--groups', type=int, default=4000)
    a = p.parse_args()
    names = [Path(w).stem for w in a.weights]
    print('models: ' + ', '.join(f'm{i} = {n}' for i, n in enumerate(names)))
    planners = [ObjPlanner(w, 'cuda', 128, 0, 32, 20.0, 5.0, n_mut=8, risk=1.0, gain_cap=CAP) for w in a.weights]
    pd, gain, rd, rg, off = set_a(planners, [Path(d) for d in a.deaths.split(',')])
    ra = rules(pd, gain)
    files = sorted(f for f in Path(a.data).glob('*.npz') if f.stat().st_size)
    files = sorted(np.random.default_rng(1).choice(files, min(a.files, len(files)), replace=False).tolist())
    models = [pl.omodels[0].float() for pl in planners]
    for m in models:
        m.fast = False
    pdb, gainb, rdb, rgb = set_b(models, files, a.groups)
    rb = rules(pdb, gainb)
    n12, n8 = (off == 12).sum(), (off == 8).sum()
    print(f'A: {n12} / {n8} avoidable death spots 12 / 8 decisions before (128 candidates); B: {len(rdb)} recorded '
          f'held-out branch points (8 plans; random plan dies {rdb.mean():.0%}, best possible {rdb.min(1).mean():.0%})')
    print(f'  {"rule":22s} | A: dies @12  @8  gain | B: dies  gain  gain-if-alive  value (gain alive - 20 dead)')
    for name in ra:
        ia, ib = ra[name], rb[name]
        da, ga = rd[np.arange(len(ia)), ia], rg[np.arange(len(ia)), ia]
        db, gb = rdb[np.arange(len(ib)), ib], rgb[np.arange(len(ib)), ib]
        val = np.where(db, -20.0, gb).mean()
        print(f'  {name:22s} |    {da[off == 12].mean():4.0%} {da[off == 8].mean():4.0%} {ga.mean():5.1f} | '
              f'{db.mean():5.0%} {gb.mean():5.1f} {np.where(db, 0, gb).mean():8.1f}      {val:6.2f}')
    print('  (oracle B: value', f'{np.where(rdb, -20.0, rgb).max(1).mean():.2f})')


if __name__ == '__main__':
    main()
