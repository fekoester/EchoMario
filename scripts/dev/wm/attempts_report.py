#!/usr/bin/env python
"""Report of scripts/dev/wm/attempts.sh (2026-12-14): per attempt progress / goals / deaths of the learning arm (L: fine-tuned
on its own recordings of the held-out levels) and the control (C: the same fine-tunes without them), paired per
(level, start) against attempt 1 and L against C at the same attempt; run-to-run noise from the plays with the same
model and rule (A1, L1, C1). Per level: progress over the attempts.

    python3 scripts/dev/wm/attempts_report.py [--per-level] [--dir=runs/smw/attempts_s1]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

M = Path(next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--dir=')), 'runs/smw/attempts')) / 'models'


def load(tag: str) -> dict | None:
    f = sorted(M.glob(f'*.{tag}.play.json'))
    if not f:
        return None
    return {(r['level'], int(r['noop'])): r for r in json.loads(f[0].read_text())}


def paired(a: dict, b: dict) -> str:
    k = sorted(set(a) & set(b))
    d = np.array([a[x]['progress'] - b[x]['progress'] for x in k])
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan')
    return f'{d.mean():+.3f} ({se:.3f}, {int((d > 0.005).sum())}+/{int((d < -0.005).sum())}-)'


def main() -> None:
    runs = {t: load(t) for t in ['A0', 'A1', 'A2', 'A3'] + [f'{a}{r}' for a in 'LC' for r in range(1, 21)]}
    runs = {t: r for t, r in runs.items() if r}
    print(f'{"run":4s} {"progress":>8s} {"goals":>5s} {"died":>5s} | {"vs attempt 1":>22s} | {"L vs C":>22s}')
    for t, r in runs.items():
        v = list(r.values())
        line = (f'{t:4s} {np.mean([x["progress"] for x in v]):8.3f} {sum(x["goal"] for x in v):5d} '
                f'{sum(x["died"] for x in v):5d}')
        if t[0] in 'LC' and t[1:] != '1' and f'{t[0]}1' in runs:
            line += f' | {paired(r, runs[t[0] + "1"]):>22s}'
        else:
            line += f' | {"":>22s}'
        if t[0] == 'L' and f'C{t[1:]}' in runs:
            line += f' | {paired(r, runs["C" + t[1:]]):>22s}'
        print(line)
    same = [runs[t] for t in ('A1', 'L1', 'C1') if t in runs]
    if len(same) >= 2:
        print('noise (same model and rule): ' + ', '.join(
            f'{a} - {b} {paired(same[i], same[j])}' for i, a in enumerate(('A1', 'L1', 'C1')[:len(same)])
            for j, b in enumerate(('A1', 'L1', 'C1')[:len(same)]) if j > i))
    if '--per-level' in sys.argv:
        tags = [t for t in runs if t[0] in 'LC']
        print(f'\n{"level":18s} {"st":>3s} | ' + ' '.join(f'{t:>5s}' for t in tags))
        for k in sorted(next(iter(runs.values()))):
            print(f'{k[0]:18s} {k[1]:3d} | ' + ' '.join(
                f'{runs[t][k]["progress"]:5.2f}' if k in runs[t] else '    -' for t in tags))


if __name__ == '__main__':
    main()
