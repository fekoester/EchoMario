#!/usr/bin/env python
"""Death-spot audit, stage 2: the model's view (2026-12-10). For every death spot and offset done by death_real.py:
the same 128 candidate plans are imagined from the saved objects (exactly the planner's ObjPlanner.value: wide
terrain, previous button, frame counter) and compared with the real game:
  avoidable      share of spots where some candidate survives its 30 decisions in reality
  model's pick   real outcome of the plan with the best model value among the same candidates
  best real      real outcome of the best real plan (survives, most ground)
  P(dead)        the model's P(dead) for the plans that really die vs those that survive, and the AUC (how well it
                 orders them; 0.5 = blind)
  chosen plan    the plan the planner really chose at that decision: model P(dead) vs real
Then the chosen plan imagined decision by decision vs its real trajectory: Mario's error and the error of the sprite
nearest to Mario, per decision, and the death cause in reality (a sprite within 32 px at the death: enemy; else
pit / other).

    PYTHONPATH=scripts:scripts/dev/wm ~/venvs/rocm/bin/python scripts/dev/wm/death_model.py runs/smw/obj_f0/models/ospF.npz \
        runs/smw/obj_f0/deaths
"""
from __future__ import annotations

import argparse
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import rocm_fast  # noqa: F401  (before torch)
import torch
from smw_obj_model import step_state
from smw_wm_play import ObjPlanner


class _Stub:
    """Stands in for the emulator-side classes inside a saved state (echomario is not importable in the GPU venv)."""

    def __init__(self, *a, **k):
        pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return _Stub if module.startswith('echomario') else super().find_class(module, name)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(a random dying plan has a higher P(dead) than a random surviving one); nan if one side is empty."""
    if not len(pos) or not len(neg):
        return float('nan')
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


@torch.inference_mode()
def imagine_traj(model, ctx: dict, plan: torch.Tensor, n: int) -> list[dict]:
    s = {k: v.clone() for k, v in ctx.items()}
    tiles0 = s.pop('tiles0') if 'tiles0' in s else s['tiles']
    sub0 = s['mario'][:, 2:4] * 16
    move = torch.zeros(1, 2, device='cuda')
    alive = torch.ones(1, device='cuda')
    out = []
    for k in range(n):
        o = model(s, plan[k:k + 1])
        o = {kk: v.float() for kk, v in o.items() if kk != 'overflow'}
        pr = o['status'].softmax(-1)[0]
        dead_now = float(alive * pr[1])
        alive = alive * pr[0]
        s, move = step_state(s, o, sub0, move, tiles0, plan[k:k + 1])
        out.append({'move': move[0].cpu().numpy().copy(), 'spr': s['spr'][0].cpu().numpy().copy(), 'p_dead': dead_now})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights')
    p.add_argument('deaths')
    a = p.parse_args()
    pl = ObjPlanner(a.weights, 'cuda', 128, 0, 32, 20.0, 5.0, n_mut=8, risk=1.0, gain_cap=27.0)
    model = pl.omodels[0]
    rows = []
    traj_err = defaultdict(lambda: defaultdict(list))  # offset -> decision -> [(mario err, nearest sprite err)]
    causes = {}
    for rf in sorted((Path(a.deaths) / 'real').glob('*.pkl')):
        real = pickle.load(open(rf, 'rb'))
        d = _Unpickler(open(Path(a.deaths) / rf.name, 'rb')).load()
        ring = d['ring']
        for off, r in sorted(real.items(), reverse=True):
            e = ring[-off]
            prev = int(ring[-off - 1]['plan'][0]) if off < len(ring) else 0
            ctx = pl.batch([e['objs']], [[r['objs'] for r in ring[max(0, len(ring) - off - 16):len(ring) - off]]])
            ctx['prev'] = torch.tensor([prev], device='cuda')
            cand = torch.from_numpy(r['cand'].astype(np.int64)).cuda()[None]
            val, pd, gain = pl.value(ctx, cand)
            val, pd, gain = val[0].cpu().numpy(), pd[0].cpu().numpy(), gain[0].cpu().numpy()
            dies = r['status'] == 1
            surv = ~dies
            pick = int(val.argmax())
            best_real = int(np.argmax(np.where(surv, r['gain'], -1e9))) if surv.any() else -1
            rows.append({'spot': rf.stem, 'off': off, 'avoidable': surv.any(), 'surv_share': surv.mean(),
                         'pick_dies': dies[pick], 'pick_gain': r['gain'][pick], 'pick_pd': pd[pick],
                         'best_gain': r['gain'][best_real] if best_real >= 0 else np.nan,
                         'best_pd': pd[best_real] if best_real >= 0 else np.nan,
                         'best_rank': int((val > val[best_real]).sum()) if best_real >= 0 else -1,
                         'pd_dies': pd[dies].mean() if dies.any() else np.nan,
                         'pd_surv': pd[surv].mean() if surv.any() else np.nan, 'auc': auc(pd[dies], pd[surv]),
                         'chosen_pd': pd[0], 'chosen_dies': dies[0], 'chosen_k': r['k_end'][0]})
            tr = r['traj']
            im = imagine_traj(model, ctx, cand[0, 0], len(tr))
            xy0 = r['xy0'].astype(np.float32)
            for k, (ti, ii) in enumerate(zip(tr, im)):
                real_move = ti['xy'].astype(np.float32) - xy0
                m_err = np.abs(ii['move'] - real_move).sum()
                rs, isp = ti['sprites'].astype(np.float32), ii['spr'].astype(np.float32)
                both = (rs[:, 0] > 0) & (isp[:, 0] > 0)
                if both.any():  # the sprite nearest to Mario in reality: its position error relative to Mario
                    dist = np.abs(rs[:, 3:5]).sum(1) + 1e6 * ~both
                    j = int(dist.argmin())
                    s_err = np.abs(isp[j, 3:5] - rs[j, 3:5]).sum()
                else:
                    s_err = np.nan
                traj_err[off][k].append((m_err, s_err, ii['p_dead']))
            if off == 1:
                last = tr[-1]['sprites'].astype(np.float32)
                near = (last[:, 0] > 0) & (np.abs(last[:, 3]) < 32) & (np.abs(last[:, 4]) < 40)
                causes[rf.stem] = 'enemy' if near.any() else 'pit / other'
    df = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    print(f'{Path(a.weights).stem}: {len(set(df["spot"]))} death spots\n')
    print('real cause at the death:', ', '.join(f'{c} {sum(v == c for v in causes.values())}'
                                                for c in ('enemy', 'pit / other')))
    print(f'\n{"before":>6s} {"avoid":>6s} {"surv":>5s} | {"pick dies":>9s} {"pick gain":>9s} | {"best gain":>9s} '
          f'{"best P(d)":>9s} {"rank":>5s} | {"P(d) dies":>9s} {"P(d) surv":>9s} {"AUC":>5s} | chosen P(d) / dies')
    for off in sorted(set(df['off']), reverse=True):
        x = df['off'] == off
        av = x & df['avoidable']
        print(f'{off:6d} {df["avoidable"][x].mean():6.0%} {df["surv_share"][x].mean():5.0%} | '
              f'{df["pick_dies"][av].mean():9.0%} {df["pick_gain"][av].mean():9.1f} | {np.nanmean(df["best_gain"][av]):9.1f} '
              f'{np.nanmean(df["best_pd"][av]):9.2f} {np.median(df["best_rank"][av]):5.0f} | '
              f'{np.nanmean(df["pd_dies"][x]):9.2f} {np.nanmean(df["pd_surv"][x]):9.2f} {np.nanmean(df["auc"][x]):5.2f} | '
              f'{df["chosen_pd"][x].mean():.2f} / {df["chosen_dies"][x].mean():.0%}')
    print('\n(avoid: share of spots where a candidate survives; surv: share of candidates that survive; pick / best / '
          'rank over avoidable spots: rank = candidates the model values above the best real plan)')
    print('\nchosen plan imagined vs real, per decision after the offset (mean over spots): Mario error px / nearest '
          'sprite error px / imagined P(dead) in that decision')
    for off in (12, 8, 4):
        if off in traj_err:
            print(f'  -{off:2d}: ' + '  '.join(
                f'k{k + 1}: {np.nanmean([v[0] for v in vs]):.0f}/{np.nanmean([v[1] for v in vs]):.0f}/'
                f'{np.mean([v[2] for v in vs]):.2f}' for k, vs in sorted(traj_err[off].items())[:12]))
    print('\nper spot (avoidable at -12/-8/-4, model pick dies at -12/-8/-4, cause):')
    for spot in sorted(set(df['spot'])):
        x = df['spot'] == spot
        av = {o: (bool(df['avoidable'][x & (df['off'] == o)][0]), bool(df['pick_dies'][x & (df['off'] == o)][0]))
              for o in (12, 8, 4) if (x & (df['off'] == o)).any()}
        print(f'  {spot:34s} ' + ' '.join(f'-{o}: {"avoid" if v[0] else "lost "} {"pick dies" if v[1] else "pick ok  "}'
                                          for o, v in av.items()) + f'  {causes.get(spot, "?")}')


if __name__ == '__main__':
    main()
