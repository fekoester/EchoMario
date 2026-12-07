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
from smw_world_model import CELLS, CTX, PLAN, TARGET_K, WorldModel

warnings.filterwarnings('ignore', message='.*attention on Current AMD GPU is still experimental.*')


def _malloc_settings() -> None:
    """Buffers over 128 KB via mmap and give freed memory back: with glibc's defaults the per-batch gathers of sprite
    speeds (a few MB, varying sizes, several threads) fragmented the heap, and host memory grew ~2 MB/s (all data: 23 ->
    27 GB in 3 epochs, killed by earlyoom). Measured on a small run: +80 MB vs +2 MB per 36 s."""
    try:
        import ctypes
        libc = ctypes.CDLL('libc.so.6')
        libc.mallopt(-3, 131072)  # M_MMAP_THRESHOLD
        libc.mallopt(-1, 131072)  # M_TRIM_THRESHOLD
    except OSError:
        pass


_malloc_settings()
N_PLANS = 8
SPRITE_BITS = sum(1 << c for c in range(7, 13))  # enemy, platform sprite, item, projectile, goal channels
DEATH_COST = 20.0  # tiles


def scan(f: Path) -> tuple[np.ndarray, int, int]:
    """Cell patterns, frame count and branch count of a job file (first pass of the loader)."""
    z = np.load(f)
    pat = z['pat']
    return np.unique(pat), len(pat), len(z['status'])


def to_gpu(files: list[Path], sizes: list[tuple[int, int]], lut: np.ndarray, dev: str, threads: int) -> dict:
    """Second pass: preallocated GPU tensors; each file is read in a thread and written straight into its slice
    (CPU memory holds only a few files at a time, not the whole set). Frame indices are made global."""
    n_f, n_b = sum(s[0] for s in sizes), sum(s[1] for s in sizes)
    assert n_b % N_PLANS == 0
    g = {'code': torch.empty(n_f, CELLS, dtype=torch.uint8, device=dev),
         'sc': torch.empty(n_f, 19, dtype=torch.float16, device=dev),
         'ctx': torch.empty(n_b // N_PLANS, CTX, dtype=torch.int64, device=dev),
         'act': torch.empty(n_b // N_PLANS, N_PLANS, PLAN, dtype=torch.int64, device=dev),
         'st': torch.empty(n_b // N_PLANS, N_PLANS, PLAN, dtype=torch.int64, device=dev),
         'mot': torch.empty(n_b // N_PLANS, N_PLANS, PLAN, 3, dtype=torch.float32, device=dev),
         'tgt': torch.empty(n_b // N_PLANS, N_PLANS, len(TARGET_K), dtype=torch.int64, device=dev)}
    fo = np.cumsum([0] + [s[0] for s in sizes])
    bo = np.cumsum([0] + [s[1] // N_PLANS for s in sizes])
    kinds = [None] * len(files)
    vparts = [None] * len(files)  # sprite speeds, sparse: (global frame, cell, speeds) of the cells that move

    def one(i):
        z = np.load(files[i])
        f0, f1, b0, b1 = fo[i], fo[i + 1], bo[i], bo[i + 1]
        ctx, tgt = z['ctx'].astype(np.int64), z['tgt'].astype(np.int64)
        assert (ctx[::N_PLANS] == ctx[N_PLANS - 1::N_PLANS]).all(), f'{files[i]}: plans not grouped'
        g['code'][f0:f1] = torch.from_numpy(lut[z['pat']]).to(dev)
        v = z['vel']
        fr, cell = np.nonzero((v != 0).any(-1))
        vparts[i] = (fr + f0, cell.astype(np.int16), v[fr, cell])
        g['sc'][f0:f1] = torch.from_numpy(z['sc']).to(dev)
        g['ctx'][b0:b1] = torch.from_numpy(ctx[::N_PLANS] + f0).to(dev)
        g['act'][b0:b1] = torch.from_numpy(z['actions'].reshape(-1, N_PLANS, PLAN).astype(np.int64)).to(dev)
        g['st'][b0:b1] = torch.from_numpy(z['status'].reshape(-1, N_PLANS, PLAN).astype(np.int64)).to(dev)
        mot = np.stack([z['gain'], z['dx'], z['dy']], -1).astype(np.float32) / 16
        g['mot'][b0:b1] = torch.from_numpy(mot.reshape(-1, N_PLANS, PLAN, 3)).to(dev)
        g['tgt'][b0:b1] = torch.from_numpy(np.where(tgt >= 0, tgt + f0, -1).reshape(-1, N_PLANS, len(TARGET_K))).to(dev)
        kinds[i] = z['kind'][::N_PLANS]

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(one, range(len(files))))
    torch.cuda.synchronize()
    g['kind'] = np.concatenate(kinds)
    fr = np.concatenate([x[0] for x in vparts])
    g['voff'] = torch.from_numpy(np.r_[0, np.cumsum(np.bincount(fr, minlength=n_f))]).to(dev)
    g['vcell'] = torch.from_numpy(np.concatenate([x[1] for x in vparts])).to(dev)
    g['vval'] = torch.from_numpy(np.concatenate([x[2] for x in vparts])).to(dev)
    return g


VSCALE_CPU = torch.tensor([48.0, 64.0])


def gather_vel(g: dict, idx: torch.Tensor) -> torch.Tensor:
    """Sprite speeds of frames idx (GPU long) as dense scaled floats (n, CELLS, 2) on the GPU. Only ~0.6% of cells
    move (~4 per frame), so to_gpu keeps them sparse on the GPU (frame offsets, cell, speeds): ~0.3 GB for 13M frames
    instead of 16 GB of dense int8 in pinned host memory, which filled RAM and swap."""
    dev = idx.device
    off = g['voff']
    start = off[idx]
    cnt = off[idx + 1] - start
    out = torch.zeros(len(idx), CELLS, 2, device=dev)
    tot = int(cnt.sum())
    if tot:
        row = torch.repeat_interleave(torch.arange(len(idx), device=dev), cnt, output_size=tot)
        pos = torch.arange(tot, device=dev) + torch.repeat_interleave(start - (torch.cumsum(cnt, 0) - cnt), cnt,
                                                                      output_size=tot)
        out[row, g['vcell'][pos].long()] = g['vval'][pos].float() / VSCALE_CPU.to(dev)
    return out


ROWS, COLS = 22, 28


def shift_frames(x: torch.Tensor, dr: torch.Tensor, dc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x (n, CELLS, ...) frames, dr / dc (n,) whole-cell moves of the view -> x seen from the moved view, i.e.
    out[r, c] = x[r + dr, c + dc] (n, CELLS, ...), and valid (n, CELLS): False where the cell was outside the old view."""
    n, dev = len(x), x.device
    r = torch.arange(ROWS, device=dev)[None] + dr[:, None]
    c = torch.arange(COLS, device=dev)[None] + dc[:, None]
    valid = (((r >= 0) & (r < ROWS))[:, :, None] & ((c >= 0) & (c < COLS))[:, None, :]).flatten(1)
    src = (r.clamp(0, ROWS - 1)[:, :, None] * COLS + c.clamp(0, COLS - 1)[:, None, :]).flatten(1)
    out = torch.gather(x, 1, src.view(n, CELLS, *([1] * (x.dim() - 2))).expand_as(x))
    return out, valid


def align(code_old: torch.Tensor, code_new: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor, terrain: torch.Tensor
          ) -> tuple[torch.Tensor, torch.Tensor]:
    """The grid is aligned to Mario's tile, so between two frames the view moves by a whole number of cells: floor or
    ceil of Mario's movement (dx, dy in tiles) on each axis. Picks the candidate under which the terrain (solid /
    platform cells, terrain[code]) of the old frame matches the new one best (99-100% on the data) -> dr, dc (n,)."""
    best, bdr, bdc = None, None, None
    for dr in (torch.floor(dy), torch.ceil(dy)):
        for dc in (torch.floor(dx), torch.ceil(dx)):
            dr_, dc_ = dr.long(), dc.long()
            s, v = shift_frames(code_old, dr_, dc_)
            agree = ((terrain[s] == terrain[code_new]) & v).sum(1).float() / v.sum(1).clamp(min=1)
            if best is None:
                best, bdr, bdc = agree, dr_, dc_
            else:
                m = agree > best
                best, bdr, bdc = torch.where(m, agree, best), torch.where(m, dr_, bdr), torch.where(m, dc_, bdc)
    return bdr, bdc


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
    p.add_argument('--spatial', action='store_true', help='patch tokens of the newest frame in the context')
    p.add_argument('--frame-w', type=float, default=1.0, help='weight of the frame prediction loss')
    p.add_argument('--change-w', type=float, default=0.0, help='extra weight of the cells that really change (after '
                   'shifting the old frame by the view\'s move; ~1%% of cells): cell loss weight 1 + change_w')
    p.add_argument('--align-base', action='store_true', help='the frame decoder starts from the newest context frame '
                   'shifted to the target\'s view, so it only has to predict what changes')
    p.add_argument('--load-threads', type=int, default=16)
    p.add_argument('--max-files', type=int, default=0)
    p.add_argument('--seed', type=int, default=0, help='model init and batch order (the validation split is fixed)')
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
    sets = {k: v for k, v in sets.items() if v}
    with ThreadPoolExecutor(a.load_threads) as pool:
        scans = {k: list(pool.map(scan, v)) for k, v in sets.items()}
    # codebook of cell bit patterns (all sets: it is a lossless encoding of the input, not something learned)
    book = np.unique(np.concatenate([u for sc in scans.values() for u, _, _ in sc]))
    init = np.load(a.init, allow_pickle=True) if a.init else None
    if init is not None:
        book = np.union1d(book, init['book'])
    assert len(book) <= 256, f'{len(book)} cell patterns'
    sprite = torch.from_numpy((book & SPRITE_BITS) > 0).to(dev)
    terrain = torch.from_numpy((book & 3) > 0).to(dev)  # solid / platform
    lut = np.zeros(1 << 13, np.uint8)  # cell bit pattern -> code
    lut[book] = np.arange(len(book))
    G = {k: to_gpu(v, [(n_f, n_b) for _, n_f, n_b in scans[k]], lut, dev, a.load_threads) for k, v in sets.items()}
    gb = sum(t.numel() * t.element_size() for g in G.values() for t in g.values() if torch.is_tensor(t) and t.is_cuda) / 1e9
    print(' | '.join(f"{k}: {len(g['ctx'])} branch points, {len(g['code'])} frames" for k, g in G.items()) +
          f' | {len(book)} cell patterns | {gb:.1f} GB on the GPU (sprite speeds sparse) | loaded in {time.time() - t0:.0f} s', flush=True)

    kw = {'n_codes': len(book), 'n_act': 10, 'd': a.d, 'layers': a.layers, 'heads': a.heads, 'width': a.width,
          'dropout': a.dropout, 'spatial': a.spatial}
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(1000 + a.seed)  # batch order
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

    def vel(g: dict, idx: torch.Tensor) -> torch.Tensor:
        """Sprite speeds of frames idx (scaled floats on the GPU)."""
        return gather_vel(g, idx)

    def bucket(n: int, step: int = 128) -> int:
        """A few fixed sizes: MIOpen tunes its conv kernels once per input shape."""
        return -(-n // step) * step if n <= 16 * step else -(-n // (8 * step)) * (8 * step)

    def view_change(g: dict, last: torch.Tensor, ti: torch.Tensor, mot_k: torch.Tensor):
        """Old frame (codes, speeds) shifted to the target's view, valid cells, and the cells that really changed."""
        old, new = g['code'][last].long(), g['code'][ti].long()
        dr, dc = align(old, new, mot_k[:, 1], mot_k[:, 2], terrain)
        s_code, valid = shift_frames(old, dr, dc)
        s_vel, _ = shift_frames(vel(g, last), dr, dc)
        s_code = torch.where(valid, s_code, 0)
        s_vel = s_vel * valid[..., None]
        return s_code, s_vel, valid, valid & (s_code != new)

    def decode(g: dict, hk: torch.Tensor, last: torch.Tensor, base: tuple | None = None) -> tuple[torch.Tensor, ...]:
        """hk (n, d) action tokens, last (n,) frame index of the context's newest frame; base: (codes, speeds) to
        start from instead of that frame (--align-base: the frame shifted to the target's view)."""
        n = len(hk)
        pad = bucket(n, 256) - n
        code, v = (g['code'][last].long(), vel(g, last)) if base is None else base
        hk = torch.cat([hk, hk[-1:].expand(pad, -1)])
        code, v = torch.cat([code, code[-1:].expand(pad, -1)]), torch.cat([v, v[-1:].expand(pad, -1, -1)])
        return tuple(o[:n] for o in model.dec(hk, code, v))

    def encode(g: dict, ctx_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Context tokens (n, CTX, d) and, for spatial models, the newest frame's patch tokens (n, 42, d); every
        distinct frame encoded once (count padded to fixed sizes)."""
        u, inv = torch.unique(ctx_idx, return_inverse=True)
        nu = len(u)
        u = torch.cat([u, u[-1:].expand(bucket(nu) - nu)])
        z = model.enc(g['code'][u].long(), vel(g, u), g['sc'][u].float(), maps=model.spatial)
        if not model.spatial:
            return z[inv], None
        z, fmap = z
        return z[inv], model.spatial_tokens(fmap[inv[:, -1]])

    def encode_plans(g: dict, gi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        tok, sp = encode(g, g['ctx'][gi])
        return tok, g['act'][gi], sp

    def losses(g: dict, gi: torch.Tensor, n_frames: int = 2) -> tuple[torch.Tensor, dict]:
        h = model(*encode_plans(g, gi))  # (G, P, K, d)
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
        ti = tgt[ok]
        base, w_cell = None, None
        if a.change_w or a.align_base:
            mot_k = torch.gather(g['mot'][gi], 2, tk[slots][..., None].expand(-1, -1, -1, 3))[ok]
            s_code, s_vel, _valid, changed = view_change(g, last, ti, mot_k)
            base = (s_code, s_vel) if a.align_base else None
            w_cell = 1.0 + a.change_w * changed.float()
        code_l, vel_p, sc_p = decode(g, hk, last, base)
        code_t = g['code'][ti].long()
        if w_cell is None:
            l_code = F.cross_entropy(code_l.flatten(0, 1).float(), code_t.flatten())
        else:
            ce = F.cross_entropy(code_l.flatten(0, 1).float(), code_t.flatten(), reduction='none').view_as(w_cell)
            l_code = (ce * w_cell).sum() / w_cell.sum()
        vel_t = vel(g, ti)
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
        acc = {k: [] for k in ('p30', 'd30', 'p8', 'd8', 'gain_err', 'f1', 'f8', 'c1', 'c8', 'x1', 'x8', 'pick_dead', 'pick_gain',
                               'rand_dead', 'rand_gain', 'best_dead', 'best_gain')}
        for s in range(0, n, 64):
            gi = torch.arange(s, min(s + 64, n), device=dev)
            with torch.autocast('cuda', dtype=torch.float16):
                h = model(*encode_plans(g, gi))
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
            for slot, fk, ck, xk in ((0, 'f1', 'c1', 'x1'), (5, 'f8', 'c8', 'x8')):
                tgt = g['tgt'][gi][..., slot]
                ok = tgt >= 0
                if not ok.any():
                    continue
                last_i = g['ctx'][gi][:, -1][:, None].expand(-1, N_PLANS)[ok]
                s_code, s_vel, _valid, changed = view_change(g, last_i, tgt[ok], mt[:, :, TARGET_K[slot] - 1][ok])
                with torch.autocast('cuda', dtype=torch.float16):
                    code_l, _, _ = decode(g, h[:, :, TARGET_K[slot] - 1][ok], last_i,
                                          (s_code, s_vel) if a.align_base else None)
                code_t = g['code'][tgt[ok]].long()
                if changed.any():  # cells that really change (after the view's move): the physics part
                    acc[xk].append((code_l.argmax(-1) == code_t)[changed].float())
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
                f"{r['f8']:.3f} (static {r['c8']:.3f})  changed cells @1 {r.get('x1', float('nan')):.3f} @8 "
                f"{r.get('x8', float('nan')):.3f}  | plan: dead {r['pick_dead']:.3f} gain {r['pick_gain']:.1f} "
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
        if hasattr(torch._C, '_host_emptyCache'):
            torch._C._host_emptyCache()  # give cached pinned host blocks back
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
