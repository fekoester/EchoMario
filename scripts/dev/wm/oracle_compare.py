#!/usr/bin/env python
"""Old oracle (oracle_mpc.py, oracle_p24*.json) vs the audited oracle2 (oracle2_f<k>.json) per fold and per level:
progress, goals, deaths, episodes that ended stuck, rooms passed; paired per-level difference with its se.

    python3 scripts/dev/wm/oracle_compare.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

W = Path('runs/smw/wm_f0')


ALL = W / 'oracle2_all.json'  # chain_oracle2.sh: all folds in one run (rows carry 'fold')


def load(f, fold=None):
    if fold is not None and not f.exists() and ALL.exists():
        return [x for x in json.loads(ALL.read_text()) if x['part'] == 'test' and x.get('fold') == fold]
    return [x for x in json.loads(f.read_text()) if x['part'] == 'test'] if f.exists() else []


def stuck(x):
    return not x['goal'] and not x['died'] and x['steps'] < 3599 if 'stagnated' not in x else x['stagnated']


rows, lv_old, lv_new = [], defaultdict(list), defaultdict(list)
print(f'{"fold":5s} {"oracle":8s} {"n":>3s} {"progress":>8s} {"goal":>5s} {"died":>5s} {"stuck":>6s} {"rooms":>6s}')
for k in range(4):
    for name, f, store in (('old', W / ('oracle_p24.json' if k == 0 else f'oracle_p24_f{k}.json'), lv_old),
                           ('oracle2', W / f'oracle2_f{k}.json', lv_new)):
        d = load(f, k if name == 'oracle2' else None)
        if not d:
            continue
        for x in d:
            store[(k, x['level'])].append(x)
        print(f'{k:5d} {name:8s} {len(d):3d} {np.mean([x["progress"] for x in d]):8.3f} {sum(x["goal"] for x in d):5d} '
              f'{sum(x["died"] for x in d):5d} {sum(stuck(x) for x in d):6d} {np.mean([x.get("rooms", 0) for x in d]):6.2f}')
common = sorted(set(lv_old) & set(lv_new))
if len(common) > 1:
    for key, name in (('progress', 'progress'), ('goal', 'goal rate')):
        a = np.array([np.mean([float(x[key]) for x in lv_old[c]]) for c in common])
        b = np.array([np.mean([float(x[key]) for x in lv_new[c]]) for c in common])
        d = b - a
        print(f'{name}: old {a.mean():.3f} -> oracle2 {b.mean():.3f} on {len(common)} levels, diff {d.mean():+.3f} '
              f'(se {d.std(ddof=1) / np.sqrt(len(d)):.3f}); better on {(d > 0.02).sum()}, worse on {(d < -0.02).sum()}')
    print('\nlevels that changed most (fold, level: old -> oracle2 progress, goals):')
    ch = sorted(common, key=lambda c: -abs(np.mean([x['progress'] for x in lv_new[c]]) - np.mean([x['progress'] for x in lv_old[c]])))
    for c in ch[:15]:
        o, n = lv_old[c], lv_new[c]
        print(f'  f{c[0]} {c[1]:18s} {np.mean([x["progress"] for x in o]):.2f} -> {np.mean([x["progress"] for x in n]):.2f}  '
              f'goals {sum(x["goal"] for x in o)} -> {sum(x["goal"] for x in n)}')
