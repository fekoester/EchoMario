#!/usr/bin/env python
"""Why does a world model with a better held-out Brier play worse? Checks what the planner's value is made of on the
recorded held-out plans: predicted ground gained in 30 decisions (the planner's best_x) vs the real gain, predicted
P(dead) vs real death, and how the value (1 - pd) * gain - 20 * pd ranks the 8 plans of a branch point (picked plan's
real death and real gain). Several object world models side by side, on the same plans.

    PYTHONPATH=scripts ~/venvs/rocm/bin/python scripts/dev/wm/obj_gain_check.py runs/smw/obj_f0/models/owm1.npz \
        runs/smw/obj_f0/models/owm1_R.npz --files 20
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from smw_obj_model import ObjectWorldModel, step_state

PLAN, N_PLANS, DEATH_COST = 30, 8, 20.0


def load_plans(files: list[Path]) -> list[dict]:
    out = []
    for f in files:
        z = np.load(f)
        if 'obj_tgt' not in z.files:
            continue
        root = z['frame_obj'][z['ctx'][:, -1]]
        ok = root >= 0
        # whole groups of 8 plans only (a branch point)
        grp = np.arange(len(root)) // N_PLANS
        good = np.array([ok[grp == g].all() for g in range(grp.max() + 1)])
        ok = ok & good[grp] & (np.bincount(grp)[grp] == N_PLANS)
        r = root[ok]
        out.append({'level': str(z['level']), 'mario': z['obj_mario'][r], 'spr': z['obj_sprites'][r],
                    'ext': z['obj_extended'][r], 'clu': z['obj_cluster'][r], 'bnc': z['obj_bounce'][r],
                    'tiles': z['obj_tiles'][r], 'act': z['actions'][ok], 'st': z['status'][ok],
                    'gain': z['gain'][ok], 'dx': z['dx'][ok]})
    return out


@torch.no_grad()
def imagine(model, d: dict, dev: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> P(dead by 30), predicted gain (furthest x, tiles), predicted x after each decision (n, 30)."""
    pds, gains, xs = [], [], []
    for c in range(0, len(d['act']), 1024):
        sl = slice(c, c + 1024)
        s = {'mario': torch.tensor(d['mario'][sl], dtype=torch.float32, device=dev)}
        for k in ('spr', 'ext', 'clu', 'bnc', 'tiles'):
            s[k] = torch.tensor(d[k][sl].astype(np.int64), device=dev)
        tiles0, sub0 = s['tiles'], s['mario'][:, 2:4] * 16
        n = len(tiles0)
        move = torch.zeros(n, 2, device=dev)
        alive, dead_by, best_x = torch.ones(n, device=dev), torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        act = torch.tensor(d['act'][sl].astype(np.int64), device=dev)
        xk = []
        for k in range(PLAN):
            with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
                o = model(s, act[:, k])
            o = {kk: v.float() for kk, v in o.items()}
            pr = o['status'].softmax(-1)
            dead_by = dead_by + alive * pr[:, 1]
            alive = alive * pr[:, 0]
            s, move = step_state(s, o, sub0, move, tiles0)
            best_x = torch.maximum(best_x, move[:, 0] / 16)
            xk.append(move[:, 0] / 16)
        pds.append(dead_by.cpu().numpy())
        gains.append(best_x.cpu().numpy())
        xs.append(torch.stack(xk, 1).cpu().numpy())
    return np.concatenate(pds), np.concatenate(gains), np.concatenate(xs)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights', nargs='+')
    p.add_argument('--data', default='runs/smw/obj_f0/test')
    p.add_argument('--files', type=int, default=20)
    p.add_argument('--dev', default='cuda')
    p.add_argument('--out', default='')
    a = p.parse_args()
    files = sorted(Path(a.data).glob('*.npz'))
    rng = np.random.default_rng(0)
    files = sorted(rng.choice(files, min(a.files, len(files)), replace=False).tolist())
    data = load_plans(files)
    print(f'{len(files)} files, {sum(len(d["act"]) for d in data)} plans '
          f'({len({d["level"] for d in data})} levels)', flush=True)
    res = {}
    for w in a.weights:
        z = np.load(w)
        model = ObjectWorldModel(**json.loads(str(z['kw']))).to(a.dev).eval()
        model.load_state_dict({k[2:]: torch.from_numpy(z[k]) for k in z.files if k.startswith('w:')})
        pd, gain, xs = map(np.concatenate, zip(*[imagine(model, d, a.dev) for d in data]))
        res[Path(w).stem] = (pd, gain, xs)
    st = np.concatenate([d['st'] for d in data])
    dead = (st == 1).any(1)
    dead_at = np.where(dead, (st == 1).argmax(1), PLAN)
    real_gain = np.concatenate([d['gain'] for d in data]) / 16  # pixels -> tiles
    real_dx = np.concatenate([d['dx'] for d in data]) / 16
    # the real gain over the plan: furthest x before death (the recorded 'gain' is cumulative progress per decision)
    rg = np.array([real_gain[i, :max(1, dead_at[i])].max() for i in range(len(st))])
    alive = ~dead
    print(f'real: dies {dead.mean():.3f}; gain (tiles, furthest x) all {rg.mean():.1f}, survivors {rg[alive].mean():.1f};'
          f' x after 30 decisions (survivors) {real_dx[alive, -1].mean():.1f}')
    rows = {}
    for name, (pd, gain, xs) in res.items():
        err_sv = gain[alive] - rg[alive]
        x_err = xs[alive, -1] - real_dx[alive, -1]
        val = (1 - pd) * gain - DEATH_COST * pd
        v8, d8, g8 = val.reshape(-1, N_PLANS), dead.reshape(-1, N_PLANS), rg.reshape(-1, N_PLANS)
        b = v8.argmax(1)
        i = np.arange(len(b))
        pick_dead, pick_gain = d8[i, b].mean(), g8[i, b].mean()
        bp = pd.reshape(-1, N_PLANS).argmin(1)  # safest by P(dead) alone (the trainer's 'picked plan')
        # only plans that look fast: does the model think fast plans are safe?
        fast = gain > np.percentile(gain, 75)
        rows[name] = {'pred_gain_all': float(gain.mean()), 'pred_gain_surv': float(gain[alive].mean()),
                      'gain_bias_surv': float(err_sv.mean()), 'gain_abs_err_surv': float(np.abs(err_sv).mean()),
                      'x30_bias_surv': float(x_err.mean()), 'corr_gain': float(np.corrcoef(gain, rg)[0, 1]),
                      'pd_mean': float(pd.mean()), 'brier30': float(((pd - dead) ** 2).mean()),
                      'value_pick_dies': float(pick_dead), 'value_pick_gain': float(pick_gain),
                      'pd_pick_dies': float(d8[i, bp].mean()),
                      'fast_quarter_pred_pd': float(pd[fast].mean()), 'fast_quarter_real_dead': float(dead[fast].mean())}
        r = rows[name]
        print(f"{name:14s} predicted gain {r['pred_gain_all']:5.1f} (survivors {r['pred_gain_surv']:5.1f}, bias "
              f"{r['gain_bias_surv']:+5.1f}, |err| {r['gain_abs_err_surv']:4.1f}, corr {r['corr_gain']:.2f}) | x@30 bias "
              f"{r['x30_bias_surv']:+5.1f} | P(dead) mean {r['pd_mean']:.3f} (real {dead.mean():.3f}) Brier@30 "
              f"{r['brier30']:.3f} | value-picked plan: dies {r['value_pick_dies']:.3f}, real gain "
              f"{r['value_pick_gain']:.1f}; P(dead)-picked dies {r['pd_pick_dies']:.3f} | fastest quarter: P(dead) "
              f"{r['fast_quarter_pred_pd']:.3f} vs real {r['fast_quarter_real_dead']:.3f}", flush=True)
    d8, g8 = dead.reshape(-1, N_PLANS), rg.reshape(-1, N_PLANS)
    ov = np.where(d8, -DEATH_COST, g8)
    print(f'reference: random plan dies {d8.mean():.3f} gain {g8.mean():.1f}; best real value plan dies '
          f'{d8[np.arange(len(ov)), ov.argmax(1)].mean():.3f} gain {g8[np.arange(len(ov)), ov.argmax(1)].mean():.1f}')
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
