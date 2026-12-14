#!/usr/bin/env python
"""What kills Mario on the 64 held-out levels, and is it new to the model? (2026-12-12; all 4 folds, recipe A)
Every death spot saved by the held-out plays (smw_wm_play.py --save-deaths, last decision before the death) is put into
one class, first match wins:
  new sprite   a sprite / extended / cluster object within 64 px of Mario whose type is rare in the fold's training
               recordings (< --min-frames object frames, or on < --min-levels training levels)
  new tile     a tile id in Mario's window that is rare in the fold's training maps (same rule, cells)
  auto-scroll  the camera pins Mario at the left screen edge (camera x - Mario x > -40 px; normal is ~ -108)
  known sprite a sprite within 64 px (type well covered in training)
  known pit    nothing of the above: a pit / fall or a known hazard with nothing new around
Then per level the gap to the oracle (oracle progress - A progress, both starts) is split over the classes of A's deaths
on that level (equal shares per death; levels without an A death count as 'no death'). The per-file type counts are
cached in --cache.

    PYTHONPATH=scripts:src .venv/bin/python scripts/dev/wm/death_causes.py [--recipe A] [--min-frames 2000]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

R = Path('runs/smw/obj_f0')
M = R / 'models'
# fold -> (training recordings, {recipe: (model, play tags, deaths folder)})
FOLDS = {0: ('runs/smw/obj_misc/train', {'A': ('ospF', ['spF_d1', 'spF_d2'], 'deaths')})}
for k in (1, 2, 3):
    FOLDS[k] = (f'runs/smw/obj_fold{k}/train', {'A': (f'ospF_f{k}', [f'pA_f{k}_1', f'pA_f{k}_2'], f'deaths_f{k}')})
for k in (0, 1, 2, 3):
    for r, (m, p) in {'B': ('ospFR', 'pB'), 'C': ('ospFh', 'pC'), 'D': ('ospFu', 'pD')}.items():
        if not (k == 0 and r == 'B'):
            FOLDS[k][1][r] = (f'{m}_f{k}', [f'{p}_f{k}_1', f'{p}_f{k}_2'], f'deaths_f{k}')
FOLDS[0][1]['B'] = ('ospFR', ['spFR_d1', 'spFR_d2'], 'deaths_fr')
CLASSES = ['new sprite', 'new tile', 'auto-scroll', 'known sprite', 'known pit']


def file_counts(f: str, cache: Path) -> dict:
    """Object-frame counts per sprite / extended / cluster type and cell counts per tile id of one recording."""
    real = os.path.realpath(f)
    c = cache / (real.replace('/', '_') + '.npz')
    if c.exists():
        z = np.load(c)
        return {k: z[k] for k in z.files}
    z = np.load(real)
    s = z['obj_sprites']
    out = {'spr': np.bincount(s[..., 1][s[..., 0] > 0].astype(np.int64), minlength=256),
           'ext': np.bincount(z['obj_extended'][..., 0].ravel().astype(np.int64), minlength=256),
           'clu': np.bincount(z['obj_cluster'][..., 0].ravel().astype(np.int64), minlength=256),
           'tile': np.bincount(z['obj_tiles'].ravel().astype(np.int64), minlength=1024)}
    for k in ('ext', 'clu'):
        out[k][0] = 0
    np.savez(c, **out)
    return out


def coverage(train_dir: str, cache: Path) -> dict:
    """Summed counts, plus '<key>_lv': on how many training levels each type / tile id occurs (>= 50 frames)."""
    tot, per_lv = None, defaultdict(lambda: None)
    for f in sorted(Path(train_dir).glob('*.npz')):
        c = file_counts(str(f), cache)
        tot = {k: v.copy() for k, v in c.items()} if tot is None else {k: tot[k] + c[k] for k in tot}
        lv = f.name.split('~')[0]
        per_lv[lv] = {k: v.copy() for k, v in c.items()} if per_lv[lv] is None else {k: per_lv[lv][k] + c[k] for k in c}
    for k in list(tot):
        tot[k + '_lv'] = sum((v[k] >= 50).astype(int) for v in per_lv.values())
    return tot


def classify(ring: list, cov: dict, min_frames: int, min_levels: int) -> tuple[str, str]:
    def rare(key, t):  # few frames, or only on fewer than min_levels training levels
        return cov[key][t] < min_frames or cov[key + '_lv'][t] < min_levels
    o = ring[-1]['objs']
    sp = np.asarray(o['sprites'], int)
    near = sp[(sp[:, 0] > 0) & (np.abs(sp[:, 3]) < 64) & (np.abs(sp[:, 4]) < 64)]
    new = [f'spr 0x{t:02X} ({cov["spr_lv"][t]} lv)' for t in sorted(set(near[:, 1].tolist())) if rare('spr', t)]
    for key, arr in (('ext', o['extended']), ('clu', o['cluster'])):
        a = np.asarray(arr, int)
        m = (a[:, 0] > 0) & (np.abs(a[:, 1]) < 64) & (np.abs(a[:, 2]) < 64)
        new += [f'{key} 0x{t:02X} ({cov[key + "_lv"][t]} lv)' for t in sorted(set(a[m, 0].tolist())) if rare(key, t)]
    if new:
        return 'new sprite', ' '.join(new)
    tl = np.asarray(o['tiles'], int).ravel()
    rt = sorted({t for t in tl.tolist() if t != 0x200 and rare('tile', t)})
    if rt:
        return 'new tile', ' '.join(f'0x{t:03X} ({cov["tile_lv"][t]} lv)' for t in rt)
    if int(o['misc'][6]) > -40:
        return 'auto-scroll', f'cam {int(o["misc"][6])}'
    if len(near):
        return 'known sprite', ' '.join(f'0x{t:02X}' for t in sorted(set(near[:, 1].tolist())))
    return 'known pit', ''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--recipe', default='A')
    ap.add_argument('--min-frames', type=int, default=2000)
    ap.add_argument('--min-levels', type=int, default=2)
    ap.add_argument('--cache', default=os.environ.get('DC_CACHE', '/tmp/claude-1000/death_causes_cache'))
    ap.add_argument('--spots', action='store_true', help='list every death spot')
    a = ap.parse_args()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    gap_by = Counter()
    n_by, n_all, gap_tot, prog = Counter(), 0, 0.0, []
    per_level_rows = []
    for k, (train_dir, recipes) in FOLDS.items():
        if a.recipe not in recipes:
            continue
        model, tags, ddir = recipes[a.recipe]
        cov = coverage(train_dir, cache)
        o = Path('runs/smw/wm_f0') / ('oracle_p24.json' if k == 0 else f'oracle_p24_f{k}.json')
        orc = defaultdict(list)
        for x in json.loads(o.read_text()):
            if x['part'] == 'test':
                orc[x['level']].append(x['progress'])
        ours = defaultdict(list)
        for t in tags:
            f = M / f'{model}.{t}.play.json'
            if f.exists():
                for x in json.loads(f.read_text()):
                    ours[x['level']].append(x['progress'])
        deaths = defaultdict(list)
        for t in tags:
            for f in sorted((R / ddir).glob(f'*_{t}.pkl')):
                d = pickle.load(open(f, 'rb'))
                c, what = classify(d['ring'], cov, a.min_frames, a.min_levels)
                deaths[d['level']].append((c, what, d['progress']))
                n_by[c] += 1
                n_all += 1
                if a.spots:
                    print(f'  f{k} {d["level"]:18s} {d["progress"]:.2f}  {c:12s} {what}')
        for lv in sorted(set(orc) | set(ours)):
            g = float(np.mean(orc[lv]) - np.mean(ours[lv])) if lv in orc and lv in ours else 0.0
            prog.append(np.mean(ours[lv]) if lv in ours else np.nan)
            gap_tot += g
            ds = deaths.get(lv, [])
            if ds:
                for c, _, _ in ds:
                    gap_by[c] += g / len(ds)
            else:
                gap_by['no death'] += g
            cl = Counter(c for c, _, _ in ds)
            per_level_rows.append((g, k, lv, np.mean(orc.get(lv, [np.nan])), np.mean(ours.get(lv, [np.nan])),
                                   ', '.join(f'{c} {n}' for c, n in cl.most_common()),
                                   '; '.join(sorted({w for _, w, _ in ds if w}))[:70]))
    L = len(per_level_rows)
    print(f'recipe {a.recipe}: {n_all} deaths on {L} levels; rare = < {a.min_frames} frames or on < {a.min_levels} of the fold\'s training levels')
    print(f'{"class":13s} {"deaths":>7s} {"share":>6s} {"gap to oracle":>14s} {"share of gap":>13s}')
    for c in CLASSES + ['no death']:
        print(f'{c:13s} {n_by[c]:7d} {n_by[c] / max(n_all, 1):6.0%} {gap_by[c] / L:14.3f} {gap_by[c] / gap_tot:13.0%}')
    print(f'{"total":13s} {n_all:7d} {"":6s} {gap_tot / L:14.3f}   (mean oracle - {a.recipe} per level)')
    print('\nlevels with the largest gap:  fold level  oracle  ours  deaths by class  | what is new')
    for g, k, lv, oo, uu, cl, w in sorted(per_level_rows, reverse=True)[:20]:
        print(f'  {g:+.2f}  f{k} {lv:18s} {oo:.2f}  {uu:.2f}  {cl:32s} | {w}')


if __name__ == '__main__':
    main()
