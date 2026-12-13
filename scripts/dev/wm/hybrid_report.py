#!/usr/bin/env python
"""Report of the hybrid diagnosis (scripts/dev/wm/hybrid_play.sh, 2026-12-13).

1. Closed loop: progress / goals / deaths per mode (M model, O oracle, H1 real death, H2 real ground, H3 model shortlist
   + real pick, H4 real near rare things), paired per episode against M; how much of the M -> O gap each mode closes.
2. Per decision, on the logs of the M episodes (the states the model-driven player really reaches; every candidate's
   model and real outcome is known):
   - the chosen plan: model vs real P(dead) and ground; regret (best real value - real value of the pick);
   - optimizer's curse vs number of candidates: random subsets of 4 / 8 / 16 / 32, the model's best -> real outcome;
   - novel (a rare object / tile near Mario) vs familiar decisions;
   - selection rules offline: greedy, softmax at temperatures T (expected real value under the sampling
     probabilities), "safe" softmax (only plans with model P(dead) <= the lowest + 0.1).
   Value = (1 - P(dead)) * ground - 20 * P(dead) + 5 * P(goal); model ground capped at 27 tiles (as the planner).

    python3 scripts/dev/wm/hybrid_report.py [--tag hy1] [--log runs/smw/hybrid/log]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DC, GB, CAP = 20.0, 5.0, 27.0


def value(pd, pg, g):
    return (1 - pd) * g - DC * pd + GB * pg


def load_logs(log: Path, tag: str, mode: str) -> list[dict]:
    out = []
    for f in sorted(log.glob(f'{mode}_*_{tag}_*.npz')):
        z = np.load(f)
        d = {k: z[k] for k in z.files if k != 'meta'}
        d['meta'] = json.loads(str(z['meta']))
        st = d['real'][..., 0].astype(np.int64)
        d['r_dead'] = (st == 1).astype(np.float64)
        d['v_r'] = value(d['r_dead'], (st == 2).astype(np.float64), d['real'][..., 1].astype(np.float64))
        d['v_m'] = value(d['m_pd'].astype(np.float64), d['m_pg'].astype(np.float64),
                         np.minimum(d['m_gain'].astype(np.float64), CAP))
        out.append(d)
    return out


def closed_loop(rows: list[dict], modes: list[str]) -> None:
    by = defaultdict(dict)
    for r in rows:
        by[r['mode']][(r['level'], r['noop'])] = r
    m0, o0 = by.get('M', {}), by.get('O', {})
    keys_mo = sorted(set(m0) & set(o0))
    gap = np.mean([o0[k]['progress'] - m0[k]['progress'] for k in keys_mo]) if keys_mo else float('nan')
    print(f'1. closed loop (fold 0 held-out, 32 candidates per decision; gap O - M = {gap:+.3f} on {len(keys_mo)} pairs)')
    print(f'{"mode":4s} {"n":>3s} {"progress":>8s} {"goals":>5s} {"died":>5s} | {"vs M":>6s} {"se":>5s} {"better":>6s} '
          f'{"worse":>5s} | {"share of gap":>12s}')
    for m in modes:
        e = by.get(m, {})
        if not e:
            continue
        r = list(e.values())
        keys = sorted(set(e) & set(m0))
        d = np.array([e[k]['progress'] - m0[k]['progress'] for k in keys]) if keys else np.zeros(0)
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan')
        share = d.mean() / gap if len(d) and gap == gap and abs(gap) > 1e-9 else float('nan')
        print(f'{m:4s} {len(r):3d} {np.mean([x["progress"] for x in r]):8.3f} {np.mean([x["goal"] for x in r]):5.2f} '
              f'{np.mean([x["died"] for x in r]):5.2f} | {d.mean() if len(d) else float("nan"):+6.3f} {se:5.3f} '
              f'{int((d > 0.005).sum()):6d} {int((d < -0.005).sum()):5d} | {share:12.0%}')


def per_decision(ep: list[dict], rng) -> None:
    v_r = [d['v_r'] for d in ep]
    n_dec = sum(len(x) for x in v_r)
    ch = [d['chosen'].astype(np.int64) for d in ep]
    pick = lambda arr, c: np.concatenate([a[np.arange(len(a)), cc] for a, cc in zip(arr, c)])  # noqa: E731
    best_r = np.concatenate([x.max(1) for x in v_r])
    got = pick(v_r, ch)
    dead = pick([d['r_dead'] for d in ep], ch)
    any_surv = np.concatenate([(d['r_dead'] < 1).any(1) for d in ep])
    m_pd = pick([d['m_pd'].astype(np.float64) for d in ep], ch)
    m_g = pick([d['m_gain'].astype(np.float64) for d in ep], ch)
    r_g = pick([d['real'][..., 1].astype(np.float64) for d in ep], ch)
    nov = np.concatenate([d['novel'] for d in ep])
    print(f'\n2. per decision, M episodes ({len(ep)} episodes, {n_dec} decisions; novel = rare thing near Mario: '
          f'{nov.mean():.0%} of decisions)')
    print(f'   chosen plan: model P(dead) {m_pd.mean():.3f} vs real {dead.mean():.3f}; model ground {m_g.mean():.1f} vs '
          f'real {r_g.mean():.1f} tiles; a real survivor existed in {any_surv.mean():.0%}')
    print(f'   real value: picked {got.mean():.2f}, best of the 32 {best_r.mean():.2f}, mean candidate '
          f'{np.concatenate([x.mean(1) for x in v_r]).mean():.2f}; regret {(best_r - got).mean():.2f}')
    for name, m in (('novel', nov), ('familiar', ~nov)):
        if m.any():
            print(f'   {name:8s}: n {int(m.sum()):5d} | picked dies {dead[m].mean():.0%} (model said {m_pd[m].mean():.2f}), '
                  f'survivor existed {any_surv[m].mean():.0%} | regret {(best_r - got)[m].mean():.2f} | '
                  f'share of all regret {(best_r - got)[m].sum() / max(1e-9, (best_r - got).sum()):.0%}')
    # danger ranking within a decision: AUC of the model's P(dead), dying vs surviving candidates of the same state
    aucs, nv = [], []
    for d in ep:
        for t in range(len(d['chosen'])):
            y, x = d['r_dead'][t], d['m_pd'][t].astype(np.float64)
            if 0 < y.sum() < len(y):
                pos, neg = x[y == 1], x[y == 0]
                aucs.append(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))
                nv.append(d['novel'][t])
    aucs, nv = np.asarray(aucs), np.asarray(nv, bool)
    print(f'   danger ranking within a decision (AUC, dying vs surviving candidates of the same state; {len(aucs)} '
          f'decisions with both): all {aucs.mean():.3f}, novel {aucs[nv].mean():.3f}, familiar {aucs[~nv].mean():.3f}')
    # optimizer's curse vs number of candidates
    print('   curse vs candidates (random subsets, model picks the best; real outcome of the pick):')
    print(f'     {"k":>3s} {"model P(dead)":>13s} {"real dead":>9s} {"model ground":>12s} {"real ground":>11s} '
          f'{"real value":>10s} {"oracle value":>12s}')
    for k in (1, 2, 4, 8, 16, 32):
        rows = []
        for d in ep:
            n, c = d['v_m'].shape
            sub = np.argsort(rng.random((n, c)), 1)[:, :k]
            vm = np.take_along_axis(d['v_m'], sub, 1)
            b = sub[np.arange(n), vm.argmax(1)]
            i = np.arange(n)
            vr_sub = np.take_along_axis(d['v_r'], sub, 1).max(1)
            rows.append(np.stack([d['m_pd'][i, b], d['r_dead'][i, b], np.minimum(d['m_gain'][i, b], CAP),
                                  d['real'][i, b, 1], d['v_r'][i, b], vr_sub], 1).astype(np.float64))
        r = np.concatenate(rows).mean(0)
        print(f'     {k:3d} {r[0]:13.3f} {r[1]:9.3f} {r[2]:12.1f} {r[3]:11.1f} {r[4]:10.2f} {r[5]:12.2f}')
    # selection rules offline
    print('   selection rules (expected real value / real P(dead) of the pick, per decision):')

    def rule(probs_fn, name):
        vs, ds = [], []
        for d in ep:
            p = probs_fn(d)
            vs.append((p * d['v_r']).sum(1))
            ds.append((p * d['r_dead']).sum(1))
        print(f'     {name:34s} value {np.concatenate(vs).mean():6.2f}  dies {np.concatenate(ds).mean():.3f}')

    def onehot(idx, shape):
        p = np.zeros(shape)
        p[np.arange(shape[0]), idx] = 1
        return p

    def softmax(x, t):
        z = (x - x.max(1, keepdims=True)) / t
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)
    rule(lambda d: onehot(d['v_m'].argmax(1), d['v_m'].shape), 'greedy (today)')
    for t in (1, 2, 4, 8):
        rule(lambda d, t=t: softmax(d['v_m'], t), f'softmax T={t}')
    def safe_greedy(d):
        pdm = d['m_pd'].astype(np.float64)
        return onehot(np.where(pdm <= pdm.min(1, keepdims=True) + 0.1, d['v_m'], -1e9).argmax(1), pdm.shape)
    rule(safe_greedy, 'safe greedy (P(d) <= min + 0.1)')
    for t in (2, 4, 8):
        def safe(d, t=t):
            pdm = d['m_pd'].astype(np.float64)
            ok = pdm <= pdm.min(1, keepdims=True) + 0.1
            return softmax(np.where(ok, d['v_m'], -1e9), t)
        rule(safe, f'safe softmax T={t} (P(d) <= min + 0.1)')
    for pen in (0.3, 0.6):
        def pess(d, pen=pen):  # decision-level novelty: P(dead) pulled toward 1 for every plan
            pdm = d['m_pd'].astype(np.float64)
            u = d['novel'][:, None] * pen
            v = value(pdm + u * (1 - pdm), d['m_pg'].astype(np.float64), np.minimum(d['m_gain'].astype(np.float64), CAP))
            return onehot(v.argmax(1), v.shape)
        rule(pess, f'novel -> P(d) + {pen:.1f} (1 - P(d))')
    rule(lambda d: onehot(d['v_r'].argmax(1), d['v_r'].shape), 'oracle (real best)')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='hy1')
    ap.add_argument('--log', default='runs/smw/hybrid/log')
    ap.add_argument('--play', default='')
    ap.add_argument('--modes', default='M,O,H1,H2,H3,H4')
    a = ap.parse_args()
    play = Path(a.play or f'runs/smw/obj_f0/models/ospFR.{a.tag}.play.json')
    modes = a.modes.split(',')
    closed_loop(json.loads(play.read_text()), modes)
    ep = load_logs(Path(a.log), a.tag, 'M')
    if ep:
        per_decision(ep, np.random.default_rng(0))


if __name__ == '__main__':
    main()
