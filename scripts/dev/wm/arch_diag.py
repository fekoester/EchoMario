#!/usr/bin/env python
"""Where do two world models differ (2026-12-09: why does the sparse model play worse than the slot model)?
On held-out test files, for each model:

  one step (real state in, one decision):
    Mario move error split by on ground / in the air and x / y; death recall and precision (status dead);
    sprite move error (slots present before and after) split by near Mario (< 3 tiles) / far, touching terrain
    (blocked bits) / free, x / y; sprite speed error; spawns (empty slot -> present): recall and false-spawn rate;
    despawns (present -> empty): recall.
  rollout (the model's own predictions fed back, as in planning): after k = 1, 4, 8, 16, 30 decisions, Mario's
    position error and the position error of sprites present in both the imagined and the real state, and the
    share of real sprites the imagination lost / extra sprites it invented.

    PYTHONPATH=scripts ~/venvs/rocm/bin/python scripts/dev/wm/arch_diag.py runs/smw/obj_f0/models/owm1.npz \
        runs/smw/obj_f0/models/osp1.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rocm_fast  # noqa: F401  (before torch)
import smw_obj_model
import torch
from smw_obj_model import ObjectWorldModel, shift_tiles, step_state
from smw_obj_train import PLAN, hist_state, load, state

KS = (1, 4, 8, 16, 30)


def unk(model, prev):
    """Test data (10 buttons, loaded with 'unknown' = 10) -> the model's 'unknown' (19-button models: 19)."""
    n = getattr(model, 'n_act', 10)
    return prev if n == 10 else torch.where(prev == 10, torch.full_like(prev, n), prev)


def load_model(path: str) -> ObjectWorldModel:
    z = np.load(path)
    m = ObjectWorldModel(**json.loads(str(z['kw']))).cuda().eval()
    m.load_state_dict({k[2:]: torch.from_numpy(z[k]) for k in z.files if k.startswith('w:')})
    return m


@torch.no_grad()
def onestep(model, g, n=60000, seed=0):
    idx = torch.randperm(len(g['tr']['cur']), generator=torch.Generator().manual_seed(seed))[:n].cuda()
    acc = {k: [] for k in ('mv_ground', 'mv_air', 'mv_x', 'mv_y', 'sp_near', 'sp_far', 'sp_blocked', 'sp_free',
                           'sp_x', 'sp_y', 'sp_vel', 'dead_p', 'dead_t', 'spawn_hit', 'spawn_false', 'despawn_hit')}
    for c in range(0, len(idx), 2048):
        i = idx[c:c + 2048]
        t = {k: v[i] for k, v in g['tr'].items()}
        s = state(g, t['cur'], t['root'], t['sub0'], t['move'], unk(model, t['prev']), t.get('hist'))
        with torch.autocast('cuda', dtype=torch.float16):
            o = model(s, t['act'].long())
        o = {k: v.float() for k, v in o.items()}
        e = (o['mmove'] - t['mmove'].float()).abs() * 16  # px
        ground = s['mario'][:, 8] > 0.5  # on ground (index 4 is small Mario)
        acc['mv_ground'].append(e[ground].sum(-1))
        acc['mv_air'].append(e[~ground].sum(-1))
        acc['mv_x'].append(e[:, 0])
        acc['mv_y'].append(e[:, 1])
        acc['dead_p'].append(o['status'].argmax(-1) == 1)
        acc['dead_t'].append(t['st'] == 1)
        ns, cs = g['spr'][t['nxt']].long(), s['spr']
        pb, pa = cs[..., 0] > 0, ns[..., 0] > 0
        both = pb & pa
        es = (o['spr_dpos'] * 16 - (ns[..., 3:5] - cs[..., 3:5]).float()).abs()  # (B, 12, 2) px
        near = (cs[..., 3:5].abs() < 48).all(-1)
        blocked = cs[..., 14] != 0
        for name, m in (('sp_near', both & near), ('sp_far', both & ~near), ('sp_blocked', both & blocked),
                        ('sp_free', both & ~blocked)):
            acc[name].append(es.sum(-1)[m])
        acc['sp_x'].append(es[..., 0][both])
        acc['sp_y'].append(es[..., 1][both])
        acc['sp_vel'].append(((o['spr_vel'] * torch.tensor([48., 64.], device='cuda') - ns[..., 5:7].float()).abs()
                              .sum(-1))[both])
        pp = o['spr_present'] > 0
        acc['spawn_hit'].append(pp[~pb & pa].float())
        acc['spawn_false'].append(pp[~pb & ~pa].float())
        acc['despawn_hit'].append((~pp)[pb & ~pa].float())
    r = {k: torch.cat(v).float() for k, v in acc.items()}
    dp, dt = r.pop('dead_p').bool(), r.pop('dead_t').bool()
    out = {k: float(v.mean()) for k, v in r.items()}
    out['dead_recall'] = float(dp[dt].float().mean())
    out['dead_prec'] = float(dt[dp].float().mean()) if dp.any() else float('nan')
    return out


@torch.no_grad()
def rollout(model, g, n_plans=4000, seed=0):
    pl, tr = g['plans'], g['tr']
    n_pl = len(pl['act'])
    plan_tr = torch.full((n_pl, PLAN + 1), -1, dtype=torch.long, device='cuda')
    plan_tr[tr['plan'], tr['k']] = torch.arange(len(tr['cur']), device='cuda')
    sel = torch.randperm(n_pl, generator=torch.Generator().manual_seed(seed))[:n_plans].cuda()
    res = {k: {'mario': [], 'mx': [], 'my': [], 'spr': [], 'lost': [], 'extra': []} for k in KS}
    for c in range(0, len(sel), 1024):
        ix = sel[c:c + 1024]
        tiles0 = g['tiles'][pl['root_t'][ix]].long()
        rf = pl['root_f'][ix]
        s = {'mario': g['mario'][rf].float(), 'spr': g['spr'][rf].long(), 'ext': g['ext'][rf].long(),
             'clu': g['clu'][rf].long(), 'bnc': g['bnc'][rf].long(), 'tiles': shift_tiles(tiles0, z0 := torch.zeros(len(ix), dtype=torch.long, device='cuda'), z0),  # the start window (also from a wide map)
             'prev': torch.full((len(ix),), getattr(model, 'n_act', 10), dtype=torch.long, device='cuda'),
             **({'frame': g['frame'][rf].long()} if 'frame' in g else {}),
             **({'smisc': g['smisc'][rf].long()} if 'smisc' in g else {}),
             **({'lflags': g['lflags'][rf].float()} if 'lflags' in g else {}),
             **(hist_state(g, pl['hist'][ix]) if 'hist' in pl else {})}
        sub0 = s['mario'][:, 2:4] * 16
        move = torch.zeros(len(ix), 2, device='cuda')
        for k in range(PLAN):
            with torch.autocast('cuda', dtype=torch.float16):
                o = model(s, pl['act'][ix, k])
            o = {kk: v.float() for kk, v in o.items()}
            s, move = step_state(s, o, sub0, move, tiles0, pl['act'][ix, k])
            if k + 1 in KS:
                j = plan_tr[ix, k]  # transition k of the plan: its 'nxt' is the real state after decision k
                ok = j >= 0  # the real plan still running (alive, recorded)
                j = j.clamp(min=0)
                t = {kk: v[j] for kk, v in tr.items()}
                real_move = t['move'].float() + 16 * t['mmove'].float()
                res[k + 1]['mario'].append((move - real_move).abs().sum(-1)[ok])
                res[k + 1]['mx'].append((move - real_move)[:, 0].abs()[ok])
                res[k + 1]['my'].append((move - real_move)[:, 1].abs()[ok])
                ns = g['spr'][t['nxt']].long()
                pi, pr = s['spr'][..., 0] > 0, ns[..., 0] > 0
                both = pi & pr & ok[:, None]
                res[k + 1]['spr'].append((s['spr'][..., 3:5] - ns[..., 3:5]).abs().sum(-1).float()[both])
                res[k + 1]['lost'].append((~pi)[pr & ok[:, None]].float())
                res[k + 1]['extra'].append((~pr)[pi & ok[:, None]].float())
    out = {}
    for k, d in res.items():
        out[k] = {n: float(torch.cat(v).mean()) for n, v in d.items()}
        for n in ('mario', 'spr'):  # heavy tails? median and 90th percentile
            x = torch.cat(d[n]).float()
            out[k][n + '_med'], out[k][n + '_p90'] = float(x.median()), float(x.quantile(0.9))
        out[k]['mario_le8'] = float((torch.cat(d['mario']) <= 8).float().mean())  # share within half a tile
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights', nargs='+')
    p.add_argument('--data', default='runs/smw/obj_f0/test')
    p.add_argument('--files', type=int, default=60)
    p.add_argument('--misc', action='store_true', help='data with the extra RAM fields (models with --frame-input / '
                   '--spr-misc)')
    p.add_argument('--lflags', action='store_true', help='load the level flags (models with --level-flags)')
    p.add_argument('--hist', type=int, default=0, help='load N decisions of history (models with --hist)')
    p.add_argument('--wide', action='store_true', help='rollouts on the stitched wide terrain maps (--wide-terrain)')
    p.add_argument('--no-snap', action='store_true', help='rollouts: Mario\'s in-tile position as the model predicts '
                   'it (before 2026-12-09) instead of from his summed movement (smw_obj_model.SNAP_SUB)')
    a = p.parse_args()
    smw_obj_model.SNAP_SUB = not a.no_snap
    files = sorted(Path(a.data).glob('*.npz'))
    files = sorted(np.random.default_rng(0).choice(files, min(a.files, len(files)), replace=False).tolist())
    g = load(files, 'cuda', 8, a.wide, a.misc, a.lflags, hist=a.hist)
    print(f"{len(files)} test files, {len(g['tr']['cur'])} transitions, {len(g['plans']['act'])} plans", flush=True)
    one, roll = {}, {}
    for w in a.weights:
        name = Path(w).stem
        m = load_model(w)
        one[name], roll[name] = onestep(m, g), rollout(m, g)
        del m
        torch.cuda.empty_cache()
    names = list(one)
    print('\none step (px unless noted)' + ''.join(f'{n:>10}' for n in names))
    for k in one[names[0]]:
        print(f'  {k:24}' + ''.join(f'{one[n][k]:10.3f}' for n in names))
    print('\nrollout: error after k imagined decisions (px; lost / extra = share of sprites)')
    for k in KS:
        for q in ('mario', 'mario_med', 'mario_p90', 'mario_le8', 'mx', 'my', 'spr', 'spr_med', 'spr_p90', 'lost',
                  'extra'):
            print(f'  k={k:2d} {q:19}' + ''.join(f'{roll[n][k][q]:10.3f}' for n in names))
    print(flush=True)


if __name__ == '__main__':
    main()
