#!/usr/bin/env python
"""Video of a planner playing, with what it thinks (2026-12-12; stage 2, after think_record.py for the world model or
think_oracle.py for the oracle). Replays the recorded episode in the emulator (the same buttons from the same start:
the game is deterministic) and draws at every frame:
  on the game: the chosen plan's future as the planner sees it (dots for the next 30 decisions = 4 s, green -> red with
  the predicted risk of death), the next best alternatives (thin cyan lines), and for the world model the enemies it
  imagines one decision (0.13 s) ahead (orange boxes: on the sprite if the model is right; think_check.py measured 1-2 px median error on known levels); for the oracle these futures are real (played in a copy of the game);
  in the panel: the chosen plan's buttons, its predicted death risk / ground / value, the risk per imagined decision,
  all candidates (ground vs risk), and the chosen plan's risk and ground over the episode so far.
Videos come from the ROM: never commit them.

    PYTHONPATH=scripts:scripts/dev/wm:src .venv/bin/python scripts/dev/wm/think_video.py \\
        runs/smw/videos/think/LE8_0_model.pkl --out runs/smw/videos/think/LE8_0_model.mp4
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from collections import deque  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from echomario.envs.smw_env import SMWEnv, grid_kwargs  # noqa: E402

S = 3  # game scale
GW, GH = 256 * S, 224 * S
TOP = 44
PW = 520
W, H = GW + PW, GH + TOP
FPS = 30  # one env step = 2 frames of the 60 Hz game: real time
BTN = ['idle', 'R', 'R run', 'jump', 'R jump', 'R run jump', 'L', 'L jump', 'up', 'down']
BTN_COL = [(90, 90, 90), (80, 200, 80), (40, 140, 255), (230, 200, 60), (120, 230, 200), (40, 220, 255),
           (220, 110, 220), (230, 80, 160), (255, 255, 255), (150, 110, 60)]  # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREY, CYAN, ORANGE = (235, 235, 235), (150, 150, 150), (230, 220, 60), (40, 150, 255)


def risk_col(r: float) -> tuple[int, int, int]:
    r = float(np.clip(r, 0, 1))
    return (40, int(220 * (1 - r) + 40 * r), int(60 * (1 - r) + 240 * r))


def text(img, s, x, y, scale=0.5, col=WHITE, th=1):
    cv2.putText(img, s, (x, y), FONT, scale, col, th, cv2.LINE_AA)


def ram_pos(env: SMWEnv) -> tuple[np.ndarray, np.ndarray]:
    w = env._wram()
    m = np.array([int(w[0x94]) | int(w[0x95]) << 8, int(w[0x96]) | int(w[0x97]) << 8], float)
    c = np.array([int(w[0x1462]) | int(w[0x1463]) << 8, int(w[0x1464]) | int(w[0x1465]) << 8], float)
    return m, c


def to_px(world: np.ndarray, cam: np.ndarray) -> np.ndarray:
    return ((world - cam) * S).astype(int)


def chart(img, x, y, w, h, series, ymax, title, labels=()):
    cv2.rectangle(img, (x, y), (x + w, y + h), (70, 70, 70), 1)
    text(img, title, x, y - 6, 0.45, GREY)
    for (vals, col, th) in series:
        if len(vals) < 2:
            continue
        xs = x + np.linspace(0, w, len(vals))
        ys = y + h - np.clip(np.asarray(vals, float) / ymax, 0, 1) * h
        cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32)], False, col, th, cv2.LINE_AA)
    for k, (s, col) in enumerate(labels):
        text(img, s, x + w - 150, y + 14 + 14 * k, 0.4, col)


def frame(game: np.ndarray, rec: dict, dec: dict | None, d: int, m0, cam, hist, info, alpha: float) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    g = cv2.resize(cv2.cvtColor(game, cv2.COLOR_RGB2BGR), (GW, GH), interpolation=cv2.INTER_NEAREST)
    model = rec['agent'] == 'model'
    who = 'WORLD MODEL planner (recipe A)' if model else 'ORACLE planner (real game as its model)'
    text(img, f"{who}  |  {rec['level']}, start {rec['noop']}", 10, 29, 0.75, WHITE, 2)
    if dec is not None:
        # the futures, anchored in the level (they stay put while the camera moves)
        anchor = m0 + np.array([8.0, 24.0])
        for j in range(len(dec['idx']) - 1, -1, -1):
            pts = to_px(anchor + np.vstack([[0, 0], dec['move'][j]]), cam)
            if j:
                cv2.polylines(g, [pts.astype(np.int32)], False, CYAN, 1, cv2.LINE_AA)
                if dec['pdead'][j].sum() > 0.5:
                    k = int(np.argmax(np.cumsum(dec['pdead'][j]) > 0.5)) + 1
                    cv2.drawMarker(g, tuple(pts[k]), CYAN, cv2.MARKER_TILTED_CROSS, 14, 2)
                continue
            cum = np.cumsum(dec['pdead'][0])
            cv2.polylines(g, [pts.astype(np.int32)], False, (220, 220, 220), 1, cv2.LINE_AA)
            for k in range(1, len(pts)):
                cv2.circle(g, tuple(pts[k]), 5 if k % 5 == 0 else 3, risk_col(cum[k - 1]), -1, cv2.LINE_AA)
            if cum[-1] > 0.5:
                k = int(np.argmax(cum > 0.5)) + 1
                cv2.drawMarker(g, tuple(pts[k]), (40, 40, 255), cv2.MARKER_TILTED_CROSS, 22, 3)
        if model and dec.get('boxes'):  # imagined sprites at THIS frame's time (see main: lerp of two predictions)
            for typ, w0, w1 in dec['boxes']:
                p = to_px(w0 + (w1 - w0) * alpha, cam)
                cv2.rectangle(g, tuple(p), tuple(p + 16 * S), ORANGE, 2)
                text(g, f'{int(typ):02X}', int(p[0]), int(p[1]) - 4, 0.45, ORANGE)
    img[TOP:, :GW] = g
    x0 = GW + 16
    y = TOP + 26
    prog = float(info.get('progress', 0.0)) if isinstance(info, dict) else 0.0
    text(img, f'decision {d}   ({d * 4 * 2 / 60:.1f} s)    progress {prog:.2f}', x0, y, 0.55)
    y += 30
    if dec is None:
        return img
    b = dec['idx'][0]
    text(img, 'chosen plan, next 30 decisions (4 s):', x0, y, 0.5, GREY)
    y += 8
    cw = (PW - 40) // 30
    for k, a in enumerate(dec['plan']):
        cv2.rectangle(img, (x0 + k * cw, y), (x0 + (k + 1) * cw - 2, y + 22), BTN_COL[int(a)], -1)
    y += 40
    text(img, f"now: {BTN[dec['button']]}", x0, y, 0.6, BTN_COL[dec['button']], 2)
    y += 30
    pd, gn, vl = float(dec['pd'][b]), float(dec['gain'][b]), float(dec['val'][b])
    what = 'predicts' if model else 'knows (played it)'
    text(img, f'it {what}:  death {pd:.0%}   ground +{gn:.1f} tiles', x0, y, 0.55, risk_col(pd))
    y += 22
    text(img, f'value {vl:.1f}  (= ground x survival - 20 x death)', x0, y, 0.45, GREY)
    y += 34
    series = [(np.r_[0, np.cumsum(dec['pdead'][j])], CYAN if j else (60, 60, 255), 1 if j else 2)
              for j in range(len(dec['idx']) - 1, -1, -1)]
    chart(img, x0, y, PW - 40, 80, series, 1.0, 'risk of death along the plan (red = chosen, cyan = next best)')
    y += 112
    # all candidates: ground (x) vs death risk (y)
    cx, cy, cw2, ch = x0, y, PW - 40, 120
    cv2.rectangle(img, (cx, cy), (cx + cw2, cy + ch), (70, 70, 70), 1)
    text(img, f"all {len(dec['val'])} candidate plans: ground ->, death risk ^", cx, cy - 6, 0.45, GREY)
    gx = np.clip(dec['gain'] / 30.0, 0, 1)
    gy = np.clip(dec['pd'], 0, 1)
    for i in range(len(gx)):
        if i in dec['idx']:
            continue
        cv2.circle(img, (int(cx + gx[i] * cw2), int(cy + ch - gy[i] * ch)), 2, (160, 160, 160), -1)
    for j, i in enumerate(dec['idx'][::-1]):
        cv2.circle(img, (int(cx + gx[i] * cw2), int(cy + ch - gy[i] * ch)), 6 if i == b else 4,
                   (60, 60, 255) if i == b else CYAN, -1)
    y += ch + 34
    chart(img, x0, y, PW - 40, 80, [(np.asarray([h[1] for h in hist]) / 30, (80, 220, 80), 1),
                                    (np.asarray([h[0] for h in hist]), (60, 60, 255), 2)], 1.0,
          'chosen plan over the last 150 decisions', [('death risk', (60, 60, 255)), ('ground / 30', (80, 220, 80))])
    y += 110
    text(img, 'on the game: dots = the chosen plan\'s future', x0, y, 0.42, GREY)
    y += 17
    text(img, '(green -> red: rising risk of death, X: death),', x0, y, 0.42, GREY)
    y += 17
    text(img, 'cyan = next best plans' + (', orange = sprites as it imagines them' if model else
                                          ' (all futures really played)'), x0, y, 0.42, GREY)
    return img


def card(writer, lines, n):
    img = np.zeros((H, W, 3), np.uint8)
    for k, (s, sc) in enumerate(lines):
        text(img, s, 60, 200 + 60 * k, sc, WHITE, 2)
    for _ in range(n):
        writer.write(img)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('rec')
    p.add_argument('--out', required=True)
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    a = p.parse_args()
    rec = pickle.load(open(a.rec, 'rb'))
    cfg = json.loads((Path(a.base) / 'results.json').read_text())['config']
    env = SMWEnv(rec['level'], max_steps=rec['max_steps'], **grid_kwargs(cfg))
    env.through_exits = True
    _obs, info = env.reset()
    env.set_render(True)
    for _ in range(rec['noop']):
        _obs, _r, _te, _tr, info = env.step(0)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix('.raw.mp4')
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    who = 'World model planner (recipe A, ospF)' if rec['agent'] == 'model' else 'Oracle: same planner, real game'
    card(writer, [(who, 1.1), (f"{rec['level']}, start {rec['noop']} (held-out level)", 0.9)], FPS * 2)
    hist: deque = deque(maxlen=150)
    done = False
    prev_im: dict = {}  # slot -> (type, world position) the previous decision imagined for this decision's start
    for d, dec in enumerate(rec['decisions']):
        m0, _ = ram_pos(env)
        if rec['agent'] == 'model':
            # where the model imagines each sprite one decision (8 frames) ahead; a frame k/4 into the decision shows the
            # imagined position for its own time: between the previous decision's prediction for now and this one's
            # for the next decision start (the box sits on the sprite when the model is right)
            cur = {i: (int(t), m0 + dec['move'][0][0] + np.array([x, y], float))
                   for i, (pr, t, x, y) in enumerate(dec['spr'][0]) if pr}
            dec = {**dec, 'boxes': [(t, prev_im[i][1] if i in prev_im and prev_im[i][0] == t else w, w)
                                    for i, (t, w) in cur.items()]}
            prev_im = cur
        b = dec['idx'][0]
        hist.append((float(dec['pd'][b]), float(dec['gain'][b])))
        for k in range(4):
            _m, cam = ram_pos(env)
            writer.write(frame(env.render(), rec, dec, d, m0, cam, hist, info, k / 4))
            _obs, _r, te, tr, info = env.step(dec['button'])
            if te or tr:
                done = True
                break
        if done:
            break
    _m, cam = ram_pos(env)
    last = frame(env.render(), rec, None, len(rec['decisions']), m0, cam, hist, info, 0)
    for _ in range(FPS):
        writer.write(last)
    s = rec['summary']
    ok = abs(float(info['progress']) - s['progress']) < 1e-6
    res = 'reached the goal' if s['goal'] else 'died' if s['died'] else 'ran out of time / stalled'
    card(writer, [(who, 1.0), (f"{rec['level']}: progress {s['progress']:.2f}, {res}", 0.9)]
         + ([] if ok else [(f"(replay drifted: {float(info['progress']):.2f})", 0.6)]), FPS * 2)
    writer.release()
    env.close()
    if shutil.which('ffmpeg'):
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(raw), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                        '-crf', '23', str(out)], check=True)
        raw.unlink()
    else:
        raw.rename(out)
    print(f"{out}: {len(rec['decisions'])} decisions, replay progress {float(info['progress']):.2f} "
          f"(recorded {s['progress']:.2f}){'' if ok else '  DRIFT'}", flush=True)


if __name__ == '__main__':
    main()
