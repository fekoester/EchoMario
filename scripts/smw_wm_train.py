#!/usr/bin/env python
"""Trains the world model (smw_world_model.py) on the GPU (~/venvs/rocm) from smw_wm_collect.py data, and reports
how well it transfers to levels it never saw (--test: data collected on the fold's held-out levels).

Everything lives on the GPU, packed: per frame 616 cell codes (uint8, index into the codebook of bit patterns),
sprite speeds (int8) and Mario's values (fp16), ~1.9 KB. A batch is --groups branch points with their 8 plans each;
the plans of a branch point share one encoded context, and consecutive branch points along a path (runs of --chunk)
share most context frames: every distinct frame of a batch goes through the CNN once (frame count padded to a few
fixed sizes, so MIOpen tunes its kernels once). Per plan, 2 of the 8 stored future frames are decoded per step.

Validation: 4 % of the training-level jobs (same levels, other runs: fit) and the held-out levels (transfer). Metrics:
  dead@k     Brier score of P(dead by decision k), and the share of correct calls (threshold 0.5), k = 8, 30
  gain@30    mean absolute error of the ground gained after 30 decisions (tiles)
  frame@k    cell accuracy of the predicted frame at k = 1, 8 on cells that are not empty in the target, and the same
             for "nothing moves" (the context's last frame as the prediction) as a baseline
  plan       at each branch point, the plan with the best predicted value ((1 - P(dead)) * gain - 20 P(dead)):
             its true death rate and gain, against a random plan and the best plan in hindsight

    ~/venvs/rocm/bin/python scripts/smw_wm_train.py --data runs/smw/wm_f0 --out runs/smw/wm_f0/models --tag wm
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from smw_world_model import PLAN, TARGET_K, WorldModel

warnings.filterwarnings('ignore', message='.*attention on Current AMD GPU is still experimental.*')
N_PLANS = 8
SPRITE_BITS = sum(1 << c for c in range(7, 13))  # enemy, platform sprite, item, projectile, goal channels
DEATH_COST = 20.0  # tiles


def load(files: list[Path], threads: int) -> dict:
    """Reads the job files into one set of numpy arrays (frame indices made global)."""
    def one(f):
        z = np.load(f)
        return {k: z[k] for k in ('pat', 'vel', 'sc', 'ctx', 'actions', 'status', 'gain', 'dx', 'dy', 'tgt', 'kind')}

    with ThreadPoolExecutor(threads) as pool:
        parts = list(pool.map(one, files))
    off = np.cumsum([0] + [len(p['pat']) for p in parts])
    out = {}
    for k in parts[0]:
        arrs = [p[k] for p in parts]
        if k in ('ctx', 'tgt'):
            arrs = [np.where(a >= 0, a + o, -1) for a, o in zip(arrs, off)]
        out[k] = np.concatenate(arrs)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='runs/smw/wm_f0')
    p.add_argument('--out', default='runs/smw/wm_f0/models')
    p.add_argument('--tag', default='wm')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--groups', type=int, default=32, help='branch points per batch (x 8 plans)')
    p.add_argument('--chunk', type=int, default=8, help='consecutive branch points per batch run (they share frames)')
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--wd', type=float, default=0.01)
    p.add_argument('--d', type=int, default=256)
    p.add_argument('--layers', type=int, default=6)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--width', type=int, default=32)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--frame-w', type=float, default=1.0, help='weight of the frame prediction loss')
    p.add_argument('--load-threads', type=int, default=16)
    p.add_argument('--max-files', type=int, default=0)
    p.add_argument('--extra', nargs='*', default=[], help='more training folders (*.npz), e.g. on-policy data')
    p.add_argument('--init', default='', help='start from this model (fine-tuning); new cell patterns get new rows')
    a = p.parse_args()
    dev = 'cuda'
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    files = sorted(Path(a.data, 'train').glob('*.npz'))
    if a.max_files:
        files = files[:a.max_files]
    for d in a.extra:
        files += sorted(Path(d).glob('*.npz'))
    rng = np.random.default_rng(0)
    is_val = rng.random(len(files)) < 0.04
    sets = {'train': [f for f, v in zip(files, is_val) if not v], 'val': [f for f, v in zip(files, is_val) if v],
            'test': sorted(Path(a.data, 'test').glob('*.npz'))}
    D = {k: load(v, a.load_threads) for k, v in sets.items() if v}
    # codebook of cell bit patterns (all sets: it is a lossless encoding of the input, not something learned)
    book = np.unique(np.concatenate([np.unique(d['pat']) for d in D.values()]))
    init = np.load(a.init, allow_pickle=True) if a.init else None
    if init is not None:
        book = np.union1d(book, init['book'])
    assert len(book) <= 256, f'{len(book)} cell patterns'
    sprite = torch.from_numpy((book & SPRITE_BITS) > 0).to(dev)
    G = {}  # per set: GPU tensors
    for name, d in D.items():
        n = len(d['actions'])
        assert n % N_PLANS == 0 and (d['ctx'][::N_PLANS] == d['ctx'][N_PLANS - 1::N_PLANS]).all(), 'plans not grouped'
        G[name] = {
            'code': torch.from_numpy(np.searchsorted(book, d['pat']).astype(np.uint8)).to(dev),
            'vel': torch.from_numpy(d['vel']).to(dev), 'sc': torch.from_numpy(d['sc']).to(dev),
            'ctx': torch.from_numpy(d['ctx'][::N_PLANS].astype(np.int64)).to(dev),
            'act': torch.from_numpy(d['actions'].reshape(-1, N_PLANS, PLAN).astype(np.int64)).to(dev),
            'st': torch.from_numpy(d['status'].reshape(-1, N_PLANS, PLAN).astype(np.int64)).to(dev),
            'mot': torch.from_numpy(np.stack([d['gain'], d['dx'], d['dy']], -1).reshape(-1, N_PLANS, PLAN, 3)
                                    .astype(np.float32) / 16).to(dev),
            'tgt': torch.from_numpy(d['tgt'].reshape(-1, N_PLANS, len(TARGET_K)).astype(np.int64)).to(dev),
            'kind': d['kind'][::N_PLANS]}
    del D
    gb = sum(t.numel() * t.element_size() for g in G.values() for t in g.values() if torch.is_tensor(t)) / 1e9
    print(' | '.join(f"{k}: {len(g['ctx'])} branch points, {len(g['code'])} frames" for k, g in G.items()) +
          f' | {len(book)} cell patterns | {gb:.1f} GB on the GPU | loaded in {time.time() - t0:.0f} s', flush=True)

    kw = {'n_codes': len(book), 'n_act': 10, 'd': a.d, 'layers': a.layers, 'heads': a.heads, 'width': a.width,
          'dropout': a.dropout}
    torch.manual_seed(0)
    model = WorldModel(**kw).to(dev)
    if init is not None:
        state = {n[2:]: torch.from_numpy(init[n]) for n in init.files if n.startswith('w:')}
        pos = torch.from_numpy(np.searchsorted(book, init['book']))  # old code -> new code
        for k_, v in list(state.items()):  # rows / output channels indexed by cell code
            if k_.endswith('emb.weight'):
                new = model.state_dict()[k_].clone().cpu()
                new[pos] = v
                state[k_] = new
            elif k_.startswith('dec.out.2.'):
                new = model.state_dict()[k_].clone().cpu()
                new[pos] = v[:len(pos)]
                new[-2:] = v[-2:]  # the two speed channels
                state[k_] = new
        model.load_state_dict(state)
        print(f'initialised from {a.init} ({len(init["book"])} -> {len(book)} cell patterns)', flush=True)
    print(f'model: {sum(q.numel() for q in model.parameters()) / 1e6:.2f} M parameters', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    tr = G['train']
    n_groups = len(tr['ctx'])
    steps = a.epochs * (n_groups // a.groups + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    tk = torch.tensor(TARGET_K, device=dev) - 1
    VSCALE = torch.tensor([48.0, 64.0], device=dev)  # noqa: N806

    def bucket(n: int, step: int = 128) -> int:
        """A few fixed sizes: MIOpen tunes its conv kernels once per input shape."""
        return -(-n // step) * step if n <= 16 * step else -(-n // (8 * step)) * (8 * step)

    def decode(g: dict, hk: torch.Tensor, last: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """hk (n, d) action tokens, last (n,) frame index of the context's newest frame."""
        n = len(hk)
        pad = bucket(n, 256) - n
        hk, last = torch.cat([hk, hk[-1:].expand(pad, -1)]), torch.cat([last, last[-1:].expand(pad)])
        return tuple(o[:n] for o in model.dec(hk, g['code'][last].long(), g['vel'][last].float() / VSCALE))

    def encode(g: dict, ctx_idx: torch.Tensor) -> torch.Tensor:
        """Context tokens (n, CTX, d); every distinct frame encoded once (count padded to fixed sizes)."""
        u, inv = torch.unique(ctx_idx, return_inverse=True)
        nu = len(u)
        u = torch.cat([u, u[-1:].expand(bucket(nu) - nu)])
        z = model.enc(g['code'][u].long(), g['vel'][u].float() / VSCALE,
                      g['sc'][u].float())
        return z[inv]

    def losses(g: dict, gi: torch.Tensor, n_frames: int = 2) -> tuple[torch.Tensor, dict]:
        h = model(encode(g, g['ctx'][gi]), g['act'][gi])  # (G, P, K, d)
        st_logit, mot = model.heads(h)
        st, mt = g['st'][gi], g['mot'][gi]
        l_st = F.cross_entropy(st_logit.flatten(0, 2).float(), st.flatten())
        alive = (st == 0).float()[..., None].expand_as(mt).clone()
        alive[..., 0] = 1.0  # ground gained is defined after death too (frozen)
        l_mot = (F.smooth_l1_loss(mot.float(), mt, reduction='none') * alive).sum() / alive.sum()
        # frames: n_frames random stored slots per plan
        slots = torch.randint(len(TARGET_K), (*gi.shape, N_PLANS, n_frames), device=dev)
        tgt = torch.gather(g['tgt'][gi], 2, slots)  # (G, P, n)
        ok = tgt >= 0
        hk = torch.gather(h, 2, tk[slots][..., None].expand(-1, -1, -1, h.shape[-1]))[ok]
        last = g['ctx'][gi][:, -1][:, None, None].expand(-1, N_PLANS, n_frames)[ok]
        code_l, vel_p, sc_p = decode(g, hk, last)
        ti = tgt[ok]
        code_t = g['code'][ti].long()
        l_code = F.cross_entropy(code_l.flatten(0, 1).float(), code_t.flatten())
        vel_t = g['vel'][ti].float() / VSCALE
        spr = sprite[code_t].float()[..., None]
        l_vel = ((vel_p.float() - vel_t) ** 2 * spr).sum() / spr.sum().clamp(min=1)
        l_sc = F.mse_loss(sc_p.float(), g['sc'][ti].float())
        total = l_st + l_mot + a.frame_w * (l_code + l_vel + l_sc)
        return total, {'status': l_st.item(), 'motion': l_mot.item(), 'cells': l_code.item(), 'vel': l_vel.item(),
                       'scal': l_sc.item()}

    @torch.no_grad()
    def evaluate(name: str) -> dict:
        model.eval()
        g = G[name]
        n = len(g['ctx'])
        acc = {k: [] for k in ('p30', 'd30', 'p8', 'd8', 'gain_err', 'f1', 'f8', 'c1', 'c8', 'pick_dead', 'pick_gain',
                               'rand_dead', 'rand_gain', 'best_dead', 'best_gain')}
        for s in range(0, n, 64):
            gi = torch.arange(s, min(s + 64, n), device=dev)
            with torch.autocast('cuda', dtype=torch.float16):
                h = model(encode(g, g['ctx'][gi]), g['act'][gi])
                st_logit, mot = model.heads(h)
            pr = st_logit.float().softmax(-1)
            st, mt = g['st'][gi], g['mot'][gi]
            for k, pk, dk in ((PLAN - 1, 'p30', 'd30'), (7, 'p8', 'd8')):
                acc[pk].append(((pr[..., k, 1] - (st[..., k] == 1).float()) ** 2).flatten())
                acc[dk].append(((pr[..., k, 1] > 0.5) == (st[..., k] == 1)).float().flatten())
            acc['gain_err'].append((mot[..., -1, 0].float() - mt[..., -1, 0]).abs().flatten())
            # plan choice
            pd, gain = pr[..., -1, 1], mot[..., -1, 0].float()
            pick = ((1 - pd) * gain - DEATH_COST * pd).argmax(1)
            true_dead, true_gain = (st[..., -1] == 1).float(), mt[..., -1, 0]
            true_val = true_gain - (DEATH_COST + 100) * true_dead
            best = true_val.argmax(1)
            i = torch.arange(len(gi), device=dev)
            acc['pick_dead'].append(true_dead[i, pick])
            acc['pick_gain'].append(true_gain[i, pick])
            acc['best_dead'].append(true_dead[i, best])
            acc['best_gain'].append(true_gain[i, best])
            acc['rand_dead'].append(true_dead.mean(1))
            acc['rand_gain'].append(true_gain.mean(1))
            # frames at k = 1 (slot 0) and k = 8 (slot 5), non-empty target cells; baseline: last context frame
            for slot, fk, ck in ((0, 'f1', 'c1'), (5, 'f8', 'c8')):
                tgt = g['tgt'][gi][..., slot]
                ok = tgt >= 0
                if not ok.any():
                    continue
                with torch.autocast('cuda', dtype=torch.float16):
                    last_i = g['ctx'][gi][:, -1][:, None].expand(-1, N_PLANS)[ok]
                    code_l, _, _ = decode(g, h[:, :, TARGET_K[slot] - 1][ok], last_i)
                code_t = g['code'][tgt[ok]].long()
                last = g['code'][g['ctx'][gi][:, -1]][:, None].expand(-1, N_PLANS, -1)[ok].long()
                ne = code_t != 0
                acc[fk].append((code_l.argmax(-1) == code_t)[ne].float())
                acc[ck].append((last == code_t)[ne].float())
        model.train()
        r = {k: float(torch.cat(v).mean()) for k, v in acc.items() if v}
        return {k: round(v, 4) for k, v in r.items()}

    def fmt_eval(name: str, r: dict) -> str:
        return (f"{name}: dead@8 {r['d8']:.3f} (brier {r['p8']:.3f})  dead@30 {r['d30']:.3f} (brier {r['p30']:.3f})  "
                f"gain@30 err {r['gain_err']:.2f} tiles  frame@1 {r['f1']:.3f} (static {r['c1']:.3f})  frame@8 "
                f"{r['f8']:.3f} (static {r['c8']:.3f})  | plan: dead {r['pick_dead']:.3f} gain {r['pick_gain']:.1f} "
                f"(random {r['rand_dead']:.3f} / {r['rand_gain']:.1f}, best {r['best_dead']:.3f} / {r['best_gain']:.1f})")

    # runs of --chunk consecutive branch points (same trajectory: they share context frames)
    n_runs = -(-n_groups // a.chunk)
    curve = []
    t_train = time.time()
    n_b = -(-n_groups // a.groups)
    print(f'{a.epochs} epochs x {n_b} batches of {a.groups} branch points x {N_PLANS} plans', flush=True)
    for ep in range(a.epochs):
        te0 = time.time()
        off = int(rng.integers(a.chunk))
        order = np.concatenate([np.arange(max(0, r * a.chunk - off), min(n_groups, (r + 1) * a.chunk - off))
                                for r in rng.permutation(n_runs + 1)])
        order = torch.from_numpy(order).to(dev)
        tot = {}
        for bi, s in enumerate(range(0, len(order), a.groups)):
            gi = order[s:s + a.groups]
            with torch.autocast('cuda', dtype=torch.float16):
                loss, parts = losses(tr, gi)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            for k, v in parts.items():
                tot[k] = tot.get(k, 0.0) + v
            if bi % 20 == 0 or bi + 1 == n_b:
                el = time.time() - te0
                done = (bi + 1) / n_b
                bar = '#' * int(30 * done) + '-' * (30 - int(30 * done))
                left = (a.epochs - ep - done) * el / done
                print(f'\r  epoch {ep + 1:2d}/{a.epochs} [{bar}] {100 * done:5.1f}%  ' +
                      ' '.join(f'{k} {v / (bi + 1):.3f}' for k, v in tot.items()) +
                      f'  {(bi + 1) / el:4.1f} batches/s  run left ~{int(left) // 60}:{int(left) % 60:02d}   ',
                      end='', flush=True)
        rows = {name: evaluate(name) for name in ('val', 'test') if name in G}
        curve.append({'epoch': ep + 1, 'loss': {k: round(v / n_b, 4) for k, v in tot.items()}, **rows})
        print(f"\repoch {ep + 1}/{a.epochs} ({time.time() - te0:.0f} s, total {(time.time() - t_train) / 60:.1f} min)  "
              + ' '.join(f'{k} {v / n_b:.3f}' for k, v in tot.items()) + ' ' * 40, flush=True)
        for name, r in rows.items():
            print('   ' + fmt_eval(name, r), flush=True)
    state = {n_: t.detach().float().cpu().numpy() for n_, t in model.state_dict().items()}
    np.savez(out / f'{a.tag}.npz', kw=json.dumps(kw), book=book, **{f'w:{n_}': t for n_, t in state.items()})
    res = {'args': vars(a), 'kw': kw, 'curve': curve, 'seconds': round(time.time() - t0),
           'branch_points': {k: len(g['ctx']) for k, g in G.items()}}
    (out / f'{a.tag}.json').write_text(json.dumps(res, indent=1))
    print(f"done ({res['seconds']} s)", flush=True)


if __name__ == '__main__':
    main()
