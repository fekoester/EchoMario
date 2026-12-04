#!/usr/bin/env python
"""Trains the CNN student (smw_cnn.py) on the A* data, one model per level fold (same folds as the ridge readout),
on the GPU (RX 7800 XT, fp32: bf16 convolutions are 3x slower there). Epochs are picked on two of the training levels' runs held back (inner
validation, by the offline quality: mean q target of the chosen button); the held-out fold is only scored.

    ~/venvs/rocm/bin/python scripts/smw_cnn_train.py --data runs/smw/astar_v4/data [--epochs 40]

Writes <data>/../student/cnn_fold{k}.npz (weights as numpy + model kwargs) and cnn.json."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from smw_cnn import CNN


def quality(pred: np.ndarray, Y: np.ndarray, deadly: np.ndarray, labels: np.ndarray) -> dict:
    a = pred.argmax(1)
    i = np.arange(len(a))
    return {'quality': round(float(Y[i, a].mean()), 4), 'deadly': round(float(deadly[i, a].mean()), 4),
            'agree': round(float((a == labels).mean()), 4)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='runs/smw/astar_v4/data')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--folds', default='0,1,2,3')
    p.add_argument('--tag', default='cnn')
    p.add_argument('--last', action='store_true',
                   help='fit the fold: keep the last epoch, validate on 3%% random decisions of the training levels')
    p.add_argument('--student', default='', help='folder with X.npy + meta.npz (default: <data>/../student)')
    p.add_argument('--all', action='store_true',
                   help='capacity test: train on every decision (fold -1), keep the last epoch; can it copy the teacher?')
    a = p.parse_args()
    dev = 'cuda'
    out = Path(a.student) if a.student else Path(a.data).parent / 'student'
    m = np.load(out / 'meta.npz')
    Y, fold, deadly, labels, levels = m['Y'], m['fold'], m['deadly'], m['labels'], m['levels']
    X = torch.from_numpy(np.load(out / 'X.npy')).to(dev)  # float16 on the GPU (~1 GB per 20k decisions)
    Yg = torch.from_numpy(Y).to(dev)
    kw = {'n_act': Y.shape[1], 'width': a.width, 'hidden': a.hidden, 'dropout': a.dropout}
    report = {'args': vars(a), 'folds': {}}
    for k in ([-1] if a.all else map(int, a.folds.split(','))):
        t0 = time.time()
        rng = np.random.default_rng(k if k >= 0 else 99)
        train_lv = sorted(set(levels[fold != k].tolist()))
        val_lv = set(rng.choice(train_lv, size=max(2, len(train_lv) // 8), replace=False).tolist())
        is_val = np.isin(levels, list(val_lv)) if not (a.all or a.last) else (rng.random(len(levels)) < 0.03)
        tr = np.nonzero((fold != k) & ~is_val)[0]
        va = np.nonzero(is_val)[0]
        te = np.nonzero(fold == k)[0] if not a.all else va
        torch.manual_seed(k if k >= 0 else 99)
        model = CNN(**kw).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        steps = a.epochs * (len(tr) // a.batch + 1)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)

        def predict(idx, model=model):
            model.eval()
            outp = []
            with torch.no_grad():
                for s in range(0, len(idx), 2048):
                    outp.append(model(X[torch.from_numpy(idx[s:s + 2048]).to(dev)].float()).cpu().numpy())
            model.train()
            return np.concatenate(outp)

        best, curve = None, []
        for ep in range(a.epochs):
            perm = torch.from_numpy(rng.permutation(tr)).to(dev)
            tot = 0.0
            for s in range(0, len(perm), a.batch):
                b = perm[s:s + a.batch]
                loss = torch.mean((model(X[b].float()) - Yg[b]) ** 2)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                tot += float(loss.detach()) * len(b)
            v = quality(predict(va), Y[va], deadly[va], labels[va])
            curve.append({'epoch': ep + 1, 'loss': round(tot / len(tr), 5), **{f'val_{n}': x for n, x in v.items()}})
            if best is None or v['quality'] > best[0] or a.all or a.last:
                best = (v['quality'], ep + 1, {n: t.detach().float().cpu().numpy() for n, t in model.state_dict().items()})
            print(f"fold {k} epoch {ep + 1:3d}  loss {tot / len(tr):.4f}  val {v}", flush=True)
        model.load_state_dict({n: torch.from_numpy(t) for n, t in best[2].items()})
        res = {'best_epoch': best[1], 'val_levels': sorted(val_lv), 'test': quality(predict(te), Y[te], deadly[te], labels[te]),
               'train': quality(predict(tr), Y[tr], deadly[tr], labels[tr]), 'curve': curve,
               'seconds': round(time.time() - t0)}
        report['folds'][k] = res
        np.savez(out / (f'{a.tag}_all.npz' if a.all else f'{a.tag}_fold{k}.npz'), kw=json.dumps(kw), **{f'w:{n}': t for n, t in best[2].items()})
        print(f"fold {k}: best epoch {best[1]}  test {res['test']}  train {res['train']}  ({res['seconds']} s)", flush=True)
        (out / f'{a.tag}.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
