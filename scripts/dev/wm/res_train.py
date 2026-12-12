#!/usr/bin/env python
"""Reservoir imaginator (2026-12-13): ospF's pipeline with the transformer replaced by a fixed random reservoir and a
linear readout (smw_obj_model arch 'reservoir'), trained by ridge regression in one pass over the same recordings
(runs/smw/obj_misc, ospF's train / val split by the same seed). The planner and the offline evaluation load it like
any object world model (ObjectWorldModel(**kw) + 'w:readout').

One pass, file chunk by file chunk (small host memory next to other jobs): every transition (state, button -> the
real next decision) gives the features phi (reservoir state, input, 1) and the targets in the readout's layout
(status one-hot, Mario's move and next state, per sprite slot present / type / status one-hot, own move, speeds,
facing; per small slot present / type one-hot / move; empty slots: 0); phi'phi, phi'Y, sums and squares are summed in
float64 on the GPU, for the training and the validation files, and saved (<tag>_sums.pt: --solve-only re-solves
without the pass). Then the centred Gram matrix (raw feature scale: the features are codes in -1..1 and 0/1 flags) is
eigendecomposed once in float64, and per output group the ridge penalty with the lowest validation error is taken
from a grid. (First run: standardised features gave rare features (a tile or object type in a few frames) huge raw
weights; validation predictions exploded and the selection then over-regularised Mario's move to R^2 0.03.)

    env -u HSA_OVERRIDE_GFX_VERSION PYTHONPATH=scripts:scripts/dev/wm ~/venvs/rocm/bin/python \\
        scripts/dev/wm/res_train.py --tag resF
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from smw_obj_model import MARIO_DIM, N_BOUNCE, N_CLU, N_EXT, N_SPR, RES_OUT, ObjectWorldModel
from smw_obj_train import load, state

GROUPS = {'status': (0, 3), 'mmove': (3, 5), 'mario': (5, 5 + MARIO_DIM)}
_o = 5 + MARIO_DIM
for name, lo, hi in (('spr_present', 0, 1), ('spr_type', 1, 257), ('spr_status', 257, 273), ('spr_own', 273, 275),
                     ('spr_vel', 275, 277), ('spr_facing', 277, 278)):
    GROUPS[name] = [_o + 278 * i + j for i in range(N_SPR) for j in range(lo, hi)]
_o2 = _o + 278 * N_SPR
for name, lo, hi in (('small_present', 0, 1), ('small_type', 1, 33), ('small_move', 33, 35)):
    GROUPS[name] = [_o2 + 35 * i + j for i in range(N_EXT + N_CLU + N_BOUNCE) for j in range(lo, hi)]


def targets(t: dict, nxt: dict, cur: dict, dev) -> torch.Tensor:
    """The readout's targets (B, RES_OUT) for transitions t from state cur to the real next frame nxt."""
    b = len(t['st'])
    y = torch.zeros(b, RES_OUT, device=dev)
    y[:, 0:3] = F.one_hot(t['st'].long(), 3).float()
    mm = t['mmove'].float()
    # Mario's move clamped to +-4 tiles: teleports / room changes in the recordings (training variance of the y move
    # 300 vs 1 on validation) dominated the squared loss (ospF: smooth L1); validation max 3.7
    y[:, 3:5] = mm.clamp(-4, 4)
    y[:, 5:5 + MARIO_DIM] = nxt['mario'].float()
    ns, cs = nxt['spr'].long(), cur['spr'].long()
    pres = (ns[..., 0] > 0).float()
    sp = torch.zeros(b, N_SPR, 278, device=dev)
    sp[..., 0] = pres
    sp[..., 1:257] = F.one_hot(ns[..., 1].clamp(0, 255), 256).float() * pres[..., None]
    sp[..., 257:273] = F.one_hot(ns[..., 2].clamp(0, 15), 16).float() * pres[..., None]
    own = (ns[..., 3:5] - cs[..., 3:5]).float() / 16 + mm[:, None]
    keep_v = cs[..., 5:7].float() / 32  # "keeps its speed" (1/16 px per frame, 8 frames, tiles)
    # a slot reused by a new sprite elsewhere (2.6% of the moves, 98% of their variance): target = keeps its speed
    jump = ((own - keep_v).abs() > 3).any(-1, keepdim=True) | (cs[..., :1] == 0)
    sp[..., 273:275] = torch.where(jump, keep_v, own) * pres[..., None]
    sp[..., 275:277] = ns[..., 5:7].float() / torch.tensor([48.0, 64.0], device=dev) * pres[..., None]
    sp[..., 277] = (ns[..., 7] & 1).float() * pres
    y[:, 5 + MARIO_DIM:5 + MARIO_DIM + 278 * N_SPR] = sp.flatten(1)
    sm = []
    for key in ('ext', 'clu', 'bnc'):
        nx, cx = nxt[key].long(), cur[key].long()
        pr = (nx[..., 0] > 0).float()
        z = torch.zeros(b, nx.shape[1], 35, device=dev)
        z[..., 0] = pr
        z[..., 1:33] = F.one_hot(nx[..., 0].clamp(0, 31), 32).float() * pr[..., None]
        mv = (nx[..., 1:3] - cx[..., 1:3]).float() / 16
        jump = (mv.abs() > 3).any(-1, keepdim=True) | (cx[..., :1] == 0)  # reused slot / new object: no move target
        z[..., 33:35] = torch.where(jump, torch.zeros_like(mv), mv) * pr[..., None]
        sm.append(z)
    y[:, 5 + MARIO_DIM + 278 * N_SPR:] = torch.cat(sm, 1).flatten(1)
    return y


class Acc:
    """phi'phi, phi'Y, sum phi, sum Y, sum Y^2 and the count, float64 on the GPU."""

    def __init__(self, p: int, q: int, dev):
        self.G = torch.zeros(p, p, dtype=torch.float64, device=dev)
        self.B = torch.zeros(p, q, dtype=torch.float64, device=dev)
        self.sp = torch.zeros(p, dtype=torch.float64, device=dev)
        self.sy = torch.zeros(q, dtype=torch.float64, device=dev)
        self.syy = torch.zeros(q, dtype=torch.float64, device=dev)
        self.n = 0

    def add(self, phi: torch.Tensor, y: torch.Tensor) -> None:
        self.G += (phi.T @ phi).double()
        self.B += (phi.T @ y).double()
        self.sp += phi.sum(0).double()
        self.sy += y.sum(0).double()
        self.syy += (y * y).sum(0).double()
        self.n += len(phi)


def batches(g: dict, bs: int, dev):
    """The data dict of a file chunk (host memory) -> (state, targets) per batch of transitions, on the GPU."""
    n = len(g['tr']['cur'])
    for lo in range(0, n, bs):
        idx = torch.arange(lo, min(n, lo + bs))
        t = {k: v[idx] for k, v in g['tr'].items()}
        b = len(idx)
        fr = torch.cat([t['cur'], t['nxt']])
        gb = {k: g[k][fr] for k in ('mario', 'spr', 'ext', 'clu', 'bnc', 'frame') if k in g}
        gb['tiles'] = g['tiles'][t['root']]
        gb = {k: v.to(dev, non_blocking=True) for k, v in gb.items()}
        t = {k: v.to(dev, non_blocking=True) for k, v in t.items()}
        cur, nxt = torch.arange(b, device=dev), torch.arange(b, 2 * b, device=dev)
        s = state(gb, cur, torch.arange(b, device=dev), t['sub0'], t['move'], t['prev'])
        nx = {k: gb[k][nxt] for k in ('mario', 'spr', 'ext', 'clu', 'bnc')}
        yield s, t, targets(t, nx, s, dev)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='runs/smw/obj_misc')
    p.add_argument('--out', default='runs/smw/obj_f0/models')
    p.add_argument('--tag', default='resF')
    p.add_argument('--n', type=int, default=4096, help='reservoir units')
    p.add_argument('--ticks', type=int, default=3)
    p.add_argument('--leak', type=float, default=0.5)
    p.add_argument('--rho', type=float, default=0.9)
    p.add_argument('--density', type=float, default=0.01)
    p.add_argument('--seed', type=int, default=0, help='reservoir seed; the val split uses 0 like ospF')
    p.add_argument('--max-files', type=int, default=0)
    p.add_argument('--chunk', type=int, default=20, help='files loaded at a time (host memory)')
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--dev', default='cuda')
    p.add_argument('--direct-files', type=int, default=3, help='validation files predicted directly to choose the penalty')
    p.add_argument('--direct-max', type=int, default=100000)
    p.add_argument('--solve-only', action='store_true', help='re-solve from the saved sums (<tag>_sums.pt)')
    a = p.parse_args()
    dev = a.dev
    t0 = time.time()
    files = sorted(Path(a.data, 'train').glob('*.npz'))
    rng = np.random.default_rng(0)  # ospF's split (smw_obj_train: seed 0, 4% of the files for validation)
    if a.max_files and len(files) > a.max_files:
        files = sorted(rng.choice(files, a.max_files, replace=False).tolist())
    is_val = rng.random(len(files)) < 0.04
    sets = {'train': [f for f, v in zip(files, is_val) if not v], 'val': [f for f, v in zip(files, is_val) if v]}
    if not sets['val']:  # tiny test runs
        sets['val'] = [sets['train'].pop()]
    kw = {'arch': 'reservoir', 'prev_act': True, 'frame_input': True, 'res_n': a.n, 'res_ticks': a.ticks,
          'res_leak': a.leak, 'res_rho': a.rho, 'res_density': a.density, 'res_seed': a.seed, 'res_gain': 1.0}
    model = ObjectWorldModel(**kw).to(dev).eval()
    # gain: the input drive at unit standard deviation (measured on the first validation file)
    g = load(sets['val'][:1], 'cpu', 8, False, True, False, False, False, 0, False)
    s, t, _y = next(batches(g, a.batch, dev))
    with torch.no_grad():
        sd = float((model.res_input(s, t['act'].long()) @ model.r_win).std())
    kw['res_gain'] = round(1.0 / sd, 4)
    model = ObjectWorldModel(**kw).to(dev).eval()
    print(f'reservoir {a.n} units, input {model.r_win.shape[0]}, features {model.phi_dim}, outputs {RES_OUT}; '
          f'gain {kw["res_gain"]} (drive std was {sd:.3f}); {len(sets["train"])} training / {len(sets["val"])} '
          f'validation files', flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sums = out / f'{a.tag}_sums.pt'
    acc = {k: Acc(model.phi_dim, RES_OUT, dev) for k in sets}
    if a.solve_only:
        saved = torch.load(sums, map_location=dev)
        for k in acc:
            acc[k].__dict__.update(saved[k])
        del saved
    with torch.no_grad():
        for k, fl in ({} if a.solve_only else sets).items():
            for c in range(0, len(fl), a.chunk):
                g = load(fl[c:c + a.chunk], 'cpu', 8, False, True, False, False, False, 0, False)
                for s, t, y in batches(g, a.batch, dev):
                    acc[k].add(model.res_features(s, t['act'].long()), y)
                del g
                el = time.time() - t0
                print(f'{k}: files {min(len(fl), c + a.chunk)}/{len(fl)}, {acc[k].n} transitions | {el / 60:.1f} min',
                      flush=True)
    if not a.solve_only:
        torch.save({k: {f: getattr(v, f) for f in ('G', 'B', 'sp', 'sy', 'syy', 'n')} for k, v in acc.items()}, sums)
    # centre (the constant column, last, stays out: the bias), eigendecompose once, choose the penalty per output group
    A, V = acc['train'], acc['val']
    n, n_val = A.n, V.n
    mu, my = A.sp / n, A.sy / n
    keep = torch.arange(model.phi_dim - 1, device=dev)
    Gc = (A.G / n - torch.outer(mu, mu))[keep][:, keep]
    Bc = (A.B / n - torch.outer(mu, my))[keep]
    ev, U = torch.linalg.eigh(Gc)
    UB = U.T @ Bc
    del Gc, Bc, A, V, acc  # GPU memory for the direct validation below
    torch.cuda.empty_cache()

    def solve(lam):
        W = torch.zeros(model.phi_dim, RES_OUT, dtype=torch.float64, device=dev)
        W[keep] = U @ (UB / (ev + lam).clamp(min=1e-12)[:, None])
        W[-1] = my - mu[keep] @ W[keep]
        return W

    # validation error by direct prediction (float32 features and readout, as the model runs) on the first validation
    # files: the error from the summed statistics (syy - 2 B.W + W'GW) cancels catastrophically when W is large and,
    # clamped at 0, reported R^2 1.0 for weights whose real predictions were off by 10^4 (first full fit, 12-13).
    g = load(sets['val'][:a.direct_files], 'cpu', 8, False, True, False, False, False, 0, False)
    PH = torch.empty(a.direct_max, model.phi_dim, device=dev)
    Y = torch.empty(a.direct_max, RES_OUT, device=dev)
    m = 0
    with torch.no_grad():
        for s, t, y in batches(g, a.batch, dev):
            k = min(len(y), a.direct_max - m)
            PH[m:m + k], Y[m:m + k] = model.res_features(s, t['act'].long())[:k], y[:k]
            m += k
            if m >= a.direct_max:
                break
    del g
    PH, Y = PH[:m], Y[:m]
    var0 = Y.double().var(0).clamp(min=1e-12)
    base = (Y.double() - my).pow(2).mean(0).clamp(min=1e-12)  # error of predicting the training mean

    def direct(W, dt=torch.float32):
        e = torch.zeros(RES_OUT, dtype=torch.float64, device=dev)
        Wd = W.to(dt)
        for i in range(0, len(PH), 8192):
            e += ((PH[i:i + 8192].to(dt) @ Wd).double() - Y[i:i + 8192].double()).pow(2).sum(0)
        return e / len(PH)

    lams = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    errs = {}
    for lam in lams:
        Wl = solve(lam)
        errs[lam] = direct(Wl)
        print(f'  lambda {lam:g}: max |W| {float(Wl.abs().max()):.3g}', flush=True)
    W = torch.zeros(model.phi_dim, RES_OUT, dtype=torch.float64, device=dev)
    report = {}
    for name, cols in GROUPS.items():
        cols = list(range(*cols)) if isinstance(cols, tuple) else cols
        ci = torch.tensor(cols, device=dev)
        best = min(lams, key=lambda lm: float(errs[lm][ci].sum()))
        if float(errs[best][ci].sum()) < float(base[ci].sum()):
            W[:, ci] = solve(best)[:, ci]
            err = errs[best][ci]
        else:  # worse than the training mean at every penalty (small objects' moves, 12-13): predict the mean
            best, err = 'mean', base[ci]
            W[-1, ci] = my[ci]
        report[name] = {'lambda': best, 'val_r2': round(1 - float(err.sum() / var0[ci].sum()), 4),
                        'skill_vs_mean': round(1 - float(err.sum() / base[ci].sum()), 4)}
    e16 = direct(W, torch.float16)
    for name, cols in GROUPS.items():
        cols = list(range(*cols)) if isinstance(cols, tuple) else cols
        ci = torch.tensor(cols, device=dev)
        report[name]['val_r2_fp16'] = round(1 - float(e16[ci].sum() / var0[ci].sum()), 4)
        print(f'  {name:14s} lambda {report[name]["lambda"]}  validation R^2 {report[name]["val_r2"]:.4f} '
              f'(fp16 {report[name]["val_r2_fp16"]:.4f}), skill vs training mean {report[name]["skill_vs_mean"]:.4f}', flush=True)
    model.readout.data = W.float()
    np.savez(out / f'{a.tag}.npz', kw=json.dumps(kw), **{'w:readout': W.float().cpu().numpy()})
    (out / f'{a.tag}_ridge.json').write_text(json.dumps({'kw': kw, 'train_transitions': n, 'val_transitions': n_val,
                                                         'direct_val_transitions': len(PH), 'groups': report, 'minutes': round((time.time() - t0) / 60, 1)},
                                                        indent=1))
    print(f'saved {out / a.tag}.npz | {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
