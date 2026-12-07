#!/usr/bin/env python
"""Learning curve of a probed world-model training (smw_obj_train.py --probe-every): held-out imagined-rollout scores
per probe, with owm1 and the grid model A as reference lines.

    .venv/bin/python scripts/dev/wm/plot_curve.py runs/smw/obj_f0/models/owm1_R2_curve.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

REF = {'test_brier8': {'owm1': 0.126, 'owm1_R': 0.105, 'grid A': 0.116},
       'test_brier30': {'owm1': 0.281, 'owm1_R': 0.214, 'grid A': 0.184},
       'test_pick': {'owm1': 0.465, 'owm1_R': 0.394, 'grid A': 0.327}}
TITLE = {'test_brier8': 'held-out Brier@8 (lower = better)', 'test_brier30': 'held-out Brier@30 (lower = better)',
         'test_pick': 'held-out: picked plan dies (lower = better)', 'val_brier30': 'training levels (val) Brier@30'}


def main() -> None:
    f = Path(sys.argv[1])
    rows = [json.loads(ln) for ln in f.read_text().splitlines() if ln.strip()]
    ep = [r['epoch'] for r in rows]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for ax, key in zip(axs.flat, TITLE):
        ax.plot(ep, [r[key] for r in rows], 'o-', color='C0', label=f.stem.replace('_curve', ''))
        best = [r for r in rows if r.get('best')]
        if key != 'val_brier30' and best:
            ax.plot([best[-1]['epoch']], [best[-1][key]], '*', ms=14, color='C3', label='best Brier@30 so far')
        for i, (name, v) in enumerate(REF.get(key, {}).items()):
            ax.axhline(v, ls='--', lw=1, color=f'C{i + 1}', label=name)
        ax.set_title(TITLE[key], fontsize=10)
        ax.set_xlabel('epochs of continued rollout training')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f'{f.stem}: {len(rows)} probes, last {rows[-1]["time"]}')
    fig.tight_layout()
    out = f.with_suffix('.png')
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == '__main__':
    main()
