#!/usr/bin/env python
"""Live view of a world-model training run next to the earlier models (2026-12-11). Every few seconds: the run's
progress bar / ETA / speed (last status line of its log), its probe curve (<tag>_curve.jsonl: held-out Brier@8 /
@30, picked plan dies, Mario / sprite drift after 8 / 30 decisions), and the same metrics of the reference models
(their best probe) with their held-out play scores (*.play.json, mean over runs). Lower is better everywhere except
play.

    python3 scripts/dev/wm/progress_view.py ospH --refs ospF,ospFR,ospR,ospFRc,ospFR2
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

M = Path('runs/smw/obj_f0/models')
COLS = (('test_brier8', 'B@8', '{:.4f}'), ('test_brier30', 'B@30', '{:.4f}'), ('test_pick', 'dies', '{:.1%}'),
        ('test_drift_m8', 'M@8', '{:.1f}'), ('test_drift_m30', 'M@30', '{:.1f}'), ('test_drift_s8', 'S@8', '{:.1f}'),
        ('test_drift_s30', 'S@30', '{:.1f}'))


def curve(tag: str) -> list[dict]:
    f = M / f'{tag}_curve.jsonl'
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def play(tag: str) -> str:
    runs = []
    for f in sorted(M.glob(f'{tag}.*.play.json')):
        if 'smoke' in f.name or 'audit' in f.name or '.pad.' in f.name or '.st_' in f.name or '.st2_' in f.name or 'leaktest' in f.name or '.ens' in f.name or '.sc_' in f.name or '.gb' in f.name:
            continue
        d = json.loads(f.read_text())
        if len(d) == 32:
            runs.append(sum(x['progress'] for x in d) / 32)
    return f'{sum(runs) / len(runs):.3f} ({len(runs)})' if runs else '-'


def row(name: str, p: dict, extra: str = '') -> str:
    return f'  {name:14s} ' + ' '.join(f'{fmt.format(p[k]):>7s}' if k in p else f'{"-":>7s}' for k, _, fmt in COLS) + \
        f'  {extra}'


def status(tag: str) -> str:
    f = M / f'{tag}.log'
    if not f.exists():
        return '(no log yet)'
    tail = f.read_bytes()[-4000:].decode('utf-8', 'replace').replace('\r', '\n').splitlines()
    for line in reversed(tail):
        if ' ep ' in line and '|' in line:
            m = re.search(r'ep ([\d.]+)/(\d+) \[([#-]+)\]\s+(\d+)%.*?\| lr ([\d.e-]+) \| ([\d.]+) b/s (\d+) tr/s \| '
                          r'([\d:]+) run, ([\d:]+) left', line)
            if m:
                ep, eps, bar, pct, lr, bs, trs, run, left = m.groups()
                return f'epoch {ep}/{eps} [{bar}] {pct}% | {trs} transitions/s | {run} run, {left} left | lr {lr}'
            return line.strip()[:160]
        if 'saved' in line or 'trained in' in line:
            return line.strip()
    return tail[-1][:160] if tail else ''


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--refs', default='ospF,ospFR,ospR,ospFRc,ospFR2')
    p.add_argument('--every', type=float, default=10)
    p.add_argument('--once', action='store_true')
    a = p.parse_args()
    refs = a.refs.split(',')
    while True:
        out = [f'{time.strftime("%H:%M:%S")}  training {a.tag}', '  ' + status(a.tag), '',
               '  held-out probes (lower = better; dies = the model\'s picked plan really dies; M/S = Mario / sprite '
               'drift px after 8 / 30 decisions)',
               f'  {"model":14s} ' + ' '.join(f'{h:>7s}' for _, h, _ in COLS) + '  play (runs)']
        for r in refs:
            c = [x for x in curve(r) if 'test_brier30' in x]
            if c:
                best = min(c, key=lambda x: x['test_brier30'])
                out.append(row(r, best, f'{play(r)}   best probe, epoch {best["epoch"]:.1f}'))
        out.append('  ' + '-' * 80)
        for x in curve(a.tag):
            if 'test_brier30' in x:
                ck = play(f'{a.tag}_e{x["epoch"]:.1f}')  # checkpoint played during training (ckpt_play.sh)
                out.append(row(f'{a.tag} @{x["epoch"]:.1f}', x, (ck + '   ' if ck != '-' else '') + x.get('time', '')))
        fin = play(a.tag)
        if fin != '-':
            out.append(f'  {a.tag} final play: {fin}')
        if not a.once:
            print('\033[2J\033[H', end='')
        print('\n'.join(out), flush=True)
        if a.once:
            break
        time.sleep(a.every)


if __name__ == '__main__':
    main()
