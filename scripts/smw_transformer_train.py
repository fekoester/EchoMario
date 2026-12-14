#!/usr/bin/env python
"""Trains the temporal transformer student (smw_transformer.py) on the GPU (~/venvs/rocm): the A* teacher data
plus DAgger data, one held-out level fold. Every executed step of every episode is kept on the GPU (fp16, one
dense row per step, ~4 GB for 200k steps); a decision's input is its step and the steps 4, 8, .., 116 before
it (clamped at the episode start).

Speed: a batch is built from runs of --chunk consecutive decisions of an episode, which share most of their 30
frames, and each distinct frame goes through the frame CNN once per batch (the loss is the same as encoding every
input on its own; only the batch composition changes). The data files are read by --load-threads threads.
Measured on all 240k decisions (fold 0, RX 7800 XT): an epoch takes 43 s with runs of 16 vs 225 s with fully random
batches (--chunk 1), but fits less per epoch: 36 epochs of runs of 16 (26 min) reach about the fit of 18 random
epochs (75 min; val quality 0.795 vs 0.813). Play alone was the same within noise in all variants.

Fit regime by default (no dropout / weight decay, keep the last epoch; 3% random decisions of the training
levels for a validation curve). The held-out fold's teacher decisions are scored offline at the end.

    ~/venvs/rocm/bin/python scripts/smw_transformer_train.py --data runs/smw/astar_v4_dev/data \
        runs/smw/dagger_v4_f0_cap/data --iters 0,1,2,3 --fold 0 --out runs/smw/transformer_f0

Writes <out>/{tag}_fold{k}.npz (weights + kwargs) and {tag}.json."""
from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from smw_transformer import CH, GRID, NSCAL, TemporalTransformer

Q_CLIP = 32.0
STREAM_KEY = 'v2_22x28_12_6'


def q_targets(scores: np.ndarray) -> np.ndarray:
    """make_targets(..., 'q', 32): 1 for the best button, 0 for 32 px or more worse."""
    rel = np.clip(scores - scores.max(1, keepdims=True), -Q_CLIP, 0.0)
    return (1.0 + rel / Q_CLIP).astype(np.float32)


def quality(pred: np.ndarray, Y: np.ndarray, deadly: np.ndarray, labels: np.ndarray) -> dict:
    a = pred.argmax(1)
    i = np.arange(len(a))
    doomed = deadly[:, :8].all(1)  # every button deadly: nothing to choose
    return {'quality': round(float(Y[i, a].mean()), 4), 'deadly': round(float(deadly[i, a].mean()), 4),
            'deadly_avoidable': round(float(deadly[i, a][~doomed].mean()), 4),
            'agree': round(float((a == labels).mean()), 4)}


warnings.filterwarnings('ignore', message='.*attention on Current AMD GPU is still experimental.*')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--data', nargs='+', required=True, help='replay-log folders (their ../streams hold the observations)')
    p.add_argument('--iters', default='0,1,2,3', help='which collection rounds (file prefix iterN_) to use')
    p.add_argument('--fold-meta', default='runs/smw/astar_v4_dev/student/meta.npz', help='level -> fold')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--out', default='runs/smw/transformer_f0')
    p.add_argument('--tag', default='tf')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--wd', type=float, default=0.0)
    p.add_argument('--d', type=int, default=128)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--ctx', type=int, default=30)
    p.add_argument('--stride', type=int, default=4)
    p.add_argument('--width', type=int, default=32)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--budget', type=int, default=0,
                   help='training samples in total (epochs = budget / training decisions, at least 3); 0: use --epochs')
    p.add_argument('--chunk', type=int, default=16,
                   help='consecutive decisions of an episode per batch run (they share frames); 1: fully random batches')
    p.add_argument('--load-threads', type=int, default=16)
    p.add_argument('--fp32', action='store_true', help='no fp16 autocast (fp16 is 30%% faster on the 7800 XT, bf16 slower)')
    a = p.parse_args()
    dev = 'cuda'
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    iters = None if a.iters == 'all' else {int(i) for i in a.iters.split(',')}
    m = np.load(a.fold_meta)
    fold_of = {str(lv): int(f) for lv, f in zip(m['levels'], m['fold'])}

    t0 = time.time()
    files = []
    for d in map(Path, a.data):
        for f in sorted(d.glob('iter*_*.npz')):
            it = int(re.match(r'iter(\d+)_', f.name).group(1))
            if iters is None or it in iters:
                files.append((f, it, d.parent / 'streams' / STREAM_KEY / f'{f.stem}.npz'))
    # the grid takes few distinct values per channel (0/1 for 13 channels, a few hundred multiples of 1/64 and
    # 1/24 for the last two): one byte per cell through a codebook per channel, half of fp16, so several times more
    # steps fit on the GPU
    pool = ThreadPoolExecutor(a.load_threads)

    def scan(arg):
        f, _, sp = arg
        g = sparse.load_npz(sp).tocsr()
        assert g.shape[1] == GRID + NSCAL, f'{sp}: {g.shape[1]} columns'
        g = g[:, :GRID].tocoo()
        return [np.unique(g.data[g.col % CH == c]) for c in range(CH)], g.shape[0], len(np.load(f)['scores'])

    scanned = list(pool.map(scan, files))
    books = [{0.0} for _ in range(CH)]
    for vals, _, _ in scanned:
        for c in range(CH):
            books[c].update(vals[c].tolist())
    assert max(map(len, books)) <= 256, f'{[len(b) for b in books]} distinct grid values per channel: too many'
    book = np.zeros((CH, 256), np.float32)
    for c, b in enumerate(books):
        b = sorted(b)
        book[c, :len(b)], book[c, len(b):] = b, np.inf  # inf padding keeps every row sorted for searchsorted

    cell_ch = np.arange(GRID) % CH
    keep = [(fi, rows) for fi, (_, rows, n_s) in zip(files, scanned) if n_s > 0]
    first = np.concatenate([[0], np.cumsum([rows for _, rows in keep])])
    n = int(first[-1])
    XG_np, XS_np = np.empty((n, GRID), np.uint8), np.empty((n, NSCAL), np.float16)

    def load(i):
        (f, it, sp), _ = keep[i]
        z = np.load(f)
        obs = sparse.load_npz(sp).toarray().astype(np.float32)
        code = np.empty((len(obs), GRID), np.uint8)
        for c in range(CH):
            code[:, c::CH] = np.searchsorted(book[c], obs[:, c:GRID:CH])
        assert np.array_equal(book[cell_ch, code], obs[:, :GRID]), f'{f}: grid value outside the codebook'
        XG_np[first[i]:first[i + 1]], XS_np[first[i]:first[i + 1]] = code, obs[:, GRID:]
        S = z['scores'].astype(np.float64)
        return (first[i] + z['sample_pos'], np.full(len(S), first[i]), q_targets(S), S <= -1000, z['labels'],
                [str(z['level'])] * len(S), [it == 0] * len(S))

    parts = list(pool.map(load, range(len(keep))))
    pool.shutdown()
    gpos, start, Ys, deadly, labels, levels, teacher = (list(x) for x in zip(*parts))
    levels, teacher = sum(levels, []), sum(teacher, [])
    XG, XS = torch.from_numpy(XG_np).to(dev), torch.from_numpy(XS_np).to(dev)
    XG_np = XS_np = None  # free the CPU copy
    BOOK = torch.from_numpy(book.ravel()).to(dev)
    OFF = torch.from_numpy(cell_ch * 256).to(dev)  # cell -> start of its channel's codebook
    gpos, start = np.concatenate(gpos), np.concatenate(start)
    Y, deadly, labels = np.concatenate(Ys), np.concatenate(deadly), np.concatenate(labels)
    levels, teacher = np.array(levels), np.array(teacher)
    fold = np.array([fold_of[lv] for lv in levels])
    print(f'{len(Y)} decisions ({teacher.sum()} teacher, {(~teacher).sum()} DAgger), {n} steps on the GPU '
          f'({(XG.numel() + 2 * XS.numel()) / 1e9:.1f} GB), loaded in {time.time() - t0:.0f} s', flush=True)
    offs = torch.arange(a.ctx - 1, -1, -1, device=dev) * a.stride  # oldest first
    G, S0, Yg = (torch.from_numpy(v).to(dev) for v in (gpos, start, Y))

    def run(idx: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Model output for decisions idx; every distinct frame of the batch goes through the CNN once."""
        pos = torch.maximum(G[idx, None] - offs[None], S0[idx, None])  # (batch, ctx) step rows
        u, inv = torch.unique(pos, return_inverse=True)
        nu = len(u)
        # pad to a few fixed sizes: MIOpen tunes its conv kernels once per input shape, and a new frame count in
        # every batch would make it tune all the time
        size = -(-nu // 128) * 128 if nu <= 2048 else -(-nu // 1024) * 1024
        u = torch.cat([u, u[-1:].expand(size - nu)])
        z = model.enc(torch.cat([BOOK[XG[u].long() + OFF], XS[u].float()], -1))
        return model.from_tokens(z[inv]), nu

    rng = np.random.default_rng(a.fold)
    k = a.fold
    is_val = (fold != k) & (rng.random(len(Y)) < 0.03)
    tr = np.nonzero((fold != k) & ~is_val)[0]
    va = np.nonzero(is_val)[0]
    te = np.nonzero((fold == k) & teacher)[0]  # held-out levels, teacher's own runs
    kw = {'n_act': Y.shape[1], 'd': a.d, 'layers': a.layers, 'heads': a.heads, 'ctx': a.ctx, 'stride': a.stride,
          'width': a.width, 'dropout': a.dropout}
    torch.manual_seed(k)
    model = TemporalTransformer(**kw).to(dev)
    print(f'model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, context {a.ctx} frames x '
          f'{a.stride} steps = {a.ctx * a.stride / 30:.1f} s', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    if a.budget:
        a.epochs = max(3, round(a.budget / len(tr)))
    steps = a.epochs * (len(tr) // a.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)

    half = not a.fp32
    scaler = torch.amp.GradScaler(enabled=half)

    def predict(idx: np.ndarray) -> np.ndarray:
        model.eval()
        res = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=half):
            for s in range(0, len(idx), 512):
                res.append(run(torch.from_numpy(idx[s:s + 512]).to(dev))[0].float().cpu().numpy())
        model.train()
        return np.concatenate(res)

    # runs of --chunk consecutive training decisions of one episode (tr is sorted, so an episode's decisions are
    # contiguous); each epoch shifts the run boundaries by a random offset and shuffles the runs
    ep_tr = start[tr]
    new_ep = np.r_[True, ep_tr[1:] != ep_tr[:-1]]
    rank = np.arange(len(tr)) - np.maximum.accumulate(np.where(new_ep, np.arange(len(tr)), 0))

    def epoch_order() -> np.ndarray:
        if a.chunk <= 1:
            return rng.permutation(tr)
        gid = np.cumsum(new_ep | ((rank + rng.integers(a.chunk)) % a.chunk == 0)) - 1
        return tr[np.argsort(rng.permutation(gid[-1] + 1)[gid], kind='stable')]

    def fmt(sec: float) -> str:
        return f'{int(sec) // 60}:{int(sec) % 60:02d}'

    curve = []
    n_b = (len(tr) + a.batch - 1) // a.batch
    t_train = time.time()
    print(f'{a.epochs} epochs x {n_b} batches of {a.batch}; columns: val = 3% of the training decisions, held-out = '
          f'teacher runs on the {len(set(levels[te]))} held-out levels (every 5 epochs). quality: mean q of the chosen '
          'button (1 = as good as the best); deadly (avoidable): picks a button the teacher found deadly while a safe '
          'one existed', flush=True)
    for ep in range(a.epochs):
        te0 = time.time()
        perm = torch.from_numpy(epoch_order()).to(dev)
        tot, seen, n_frames = 0.0, 0, 0
        for bi, s in enumerate(range(0, len(perm), a.batch)):
            b = perm[s:s + a.batch]
            with torch.autocast('cuda', dtype=torch.float16, enabled=half):
                out_b, nu = run(b)
            n_frames += nu
            loss = torch.mean((out_b.float() - Yg[b]) ** 2)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach()) * len(b)
            seen += len(b)
            if bi % 10 == 0 or bi + 1 == n_b:
                el = time.time() - te0
                done = (bi + 1) / n_b
                total_left = (a.epochs - ep - done) * el / done
                bar = '#' * int(30 * done) + '-' * (30 - int(30 * done))
                print(f'\r  epoch {ep + 1:2d}/{a.epochs} [{bar}] {100 * done:5.1f}%  loss {tot / seen:.4f}  '
                      f'lr {sched.get_last_lr()[0]:.1e}  {(bi + 1) / el:4.1f} batches/s  {n_frames / (bi + 1):4.0f} frames/batch  '
                      f'epoch {fmt(el)}/{fmt(el / done)}  run left ~{fmt(total_left)}   ', end='', flush=True)
        v = quality(predict(va), Y[va], deadly[va], labels[va])
        h = quality(predict(te), Y[te], deadly[te], labels[te]) if ep % 5 == 4 or ep + 1 == a.epochs else None
        curve.append({'epoch': ep + 1, 'loss': round(tot / len(tr), 5), 'val': v, 'heldout': h})
        print(f"\repoch {ep + 1:2d}/{a.epochs}  loss {tot / len(tr):.4f}  val quality {v['quality']:.3f} deadly "
              f"{v['deadly_avoidable']:.3f} agree {v['agree']:.3f}" +
              (f"  | held-out quality {h['quality']:.3f} deadly {h['deadly_avoidable']:.3f} agree {h['agree']:.3f}"
               if h else '') + f"  ({time.time() - te0:.0f} s, total {fmt(time.time() - t_train)})" + ' ' * 30,
              flush=True)
    res = {'args': vars(a), 'kw': kw, 'decisions': {'train': len(tr), 'val': len(va), 'heldout': len(te)},
           'heldout': quality(predict(te), Y[te], deadly[te], labels[te]),
           'train': quality(predict(tr), Y[tr], deadly[tr], labels[tr]), 'curve': curve,
           'seconds': round(time.time() - t0)}
    state = {n_: t.detach().float().cpu().numpy() for n_, t in model.state_dict().items()}
    np.savez(out / f'{a.tag}_fold{k}.npz', kw=json.dumps(kw), **{f'w:{n_}': t for n_, t in state.items()})
    (out / f'{a.tag}.json').write_text(json.dumps(res, indent=1))
    print(f"done: held-out {res['heldout']}  train {res['train']}  ({res['seconds']} s)", flush=True)


if __name__ == '__main__':
    main()
