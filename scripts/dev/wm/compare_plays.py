#!/usr/bin/env python
"""Held-out play of world models over repeated runs: per-run progress, mean, and the paired per-episode difference
(episodes = level x start, averaged over each model's runs) with its standard error. Single 32-episode runs of the
same weights differ by ~0.1 progress per episode, so models are compared on several runs.

    .venv/bin/python scripts/dev/wm/compare_plays.py owm1=owm1.std,owm1.audit owm1_P=owm1_P.audit,owm1_P.p2
(names = <weights>.<tag> of runs/smw/obj_f0/models/<weights>.<tag>.play.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

M = Path('runs/smw/obj_f0/models')


def episodes(name: str) -> dict:
    rows = json.loads((M / f'{name}.play.json').read_text())
    return {(r['level'], r['noop']): r['progress'] for r in rows if r['part'] == 'test'}


def main() -> None:
    models = {}
    for arg in sys.argv[1:]:
        name, runs = arg.split('=')
        eps = [episodes(r) for r in runs.split(',') if (M / f'{r}.play.json').exists()]
        if not eps:
            print(f'{name:10s} no finished runs')
            continue
        keys = sorted(set.intersection(*(set(e) for e in eps)))
        models[name] = {k: np.mean([e[k] for e in eps]) for k in keys}
        print(f"{name:10s} runs {' '.join(f'{np.mean(list(e.values())):.3f}' for e in eps)}  mean "
              f"{np.mean(list(models[name].values())):.3f} (n {len(eps)} runs x {len(keys)} episodes)")
    names = list(models)
    base = names[0]
    for n in names[1:]:
        keys = sorted(set(models[base]) & set(models[n]))
        d = np.array([models[n][k] - models[base][k] for k in keys])
        print(f'{n} - {base}: {d.mean():+.3f} (se {d.std(ddof=1) / np.sqrt(len(d)):.3f}), better on '
              f'{(d > 0.01).sum()}, worse on {(d < -0.01).sum()} of {len(d)}')


if __name__ == '__main__':
    main()
