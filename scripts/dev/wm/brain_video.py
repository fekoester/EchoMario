#!/usr/bin/env python
"""Brain-view video of the world-model player (2026-12-14; stage 2 after brain_record.py).

Replays the recorded episodes in the emulator (same buttons from the same start: the game is deterministic) and draws,
at every frame, a 1920 x 1080 dashboard in the think-video style (think_video.py):
  game        the chosen plan's imagined future (dots for the next 30 decisions = 4 s, green -> red with the predicted
              risk of death, X = predicted death), the next best plans (cyan), the enemies as the model imagines them
              one decision ahead (orange), objects of a type it has (almost) never seen (magenta "?"), and where the
              Mario token looks (white lines to the objects, thicker = more attention);
  1 input     what the model gets: the terrain window around Mario (tile classes as the game treats them) with the
              objects, shaded by the Mario token's attention to the 42 terrain patches; the object list;
  2 neurons   the transformer's activity: the Mario token's 256 neurons after each of the 6 layers, and every token
              after the last layer (each neuron relative to its own average over the episode);
  3 imagine   the chosen plan's buttons, its risk along the 30 imagined decisions (with the alternatives), all 128
              candidates (ground vs risk), the decision (value = ground x survival - 20 x death + 5 x goal);
  controller  the SNES buttons pressed now;
  learning    progress over the attempts on the 32 held-out episodes (learning arm vs the control).
Several recordings make one video, with title cards in between. Videos come from the ROM: never commit them.

    PYTHONPATH=scripts:scripts/dev/wm:src .venv/bin/python scripts/dev/wm/brain_video.py \\
        runs/smw/videos/brain/YoshiIsland1_20_a1.pkl runs/smw/videos/brain/YoshiIsland1_20_a6.pkl \\
        --out runs/smw/videos/brain/YoshiIsland1_20.mp4
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from collections import deque  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from echomario.envs.smw_env import SMWEnv, grid_kwargs  # noqa: E402
from echomario.envs.smw_tiles import TILE_CLASS  # noqa: E402

W, H, FPS, S = 1920, 1080, 30, 3
GX, GY, GW, GH = 16, 76, 256 * S, 224 * S
RX = GX + GW + 16  # right column
RW = W - RX - 16
BG, PANEL, EDGE = (17, 14, 12), (36, 29, 25), (62, 52, 46)  # BGR
WHITE, GREY, DIM = (235, 235, 235), (160, 160, 160), (110, 110, 110)
CYAN, ORANGE, MAGENTA, RED, GREEN = (230, 220, 60), (40, 150, 255), (220, 80, 230), (70, 70, 255), (90, 220, 90)
ACCENT = {'1': (255, 190, 90), '2': (120, 200, 255), '3': (140, 230, 140), 'c': (200, 200, 200), 'l': (90, 210, 255)}
BTN = ['idle', 'right', 'run right', 'jump', 'jump right', 'run + jump right', 'left', 'jump left', 'up', 'down']
PAD = [(), ('RIGHT',), ('RIGHT', 'Y'), ('B',), ('RIGHT', 'B'), ('RIGHT', 'Y', 'B'), ('LEFT',), ('LEFT', 'B'), ('UP',),
       ('DOWN',)]
BTN_COL = [(90, 90, 90), (80, 200, 80), (40, 140, 255), (230, 200, 60), (120, 230, 200), (40, 220, 255),
           (220, 110, 220), (230, 80, 160), (255, 255, 255), (150, 110, 60)]
TILE_COL = {0: (30, 24, 20), 1: (70, 110, 150), 2: (90, 150, 190), 3: (80, 130, 170), 4: (150, 90, 40),
            5: (60, 140, 60), 6: (60, 60, 200), 7: (40, 200, 230), 8: (12, 10, 8), 9: (50, 40, 36)}
TILE_NAME = ['empty', 'solid', 'platform', 'slope', 'water', 'climb', 'hazard', 'coin']
TCLS = np.asarray(list(TILE_CLASS) + [8, 9])
FONT_DIR = '/usr/share/fonts/truetype/dejavu/'
_fonts: dict = {}


def font(size: int, bold: bool = False):
    k = (size, bold)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(FONT_DIR + ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'), size)
    return _fonts[k]


class Text:
    """Text is queued while the shapes are drawn with OpenCV, then drawn with PIL (anti-aliased TrueType) in one pass."""

    def __init__(self):
        self.q: list = []

    def __call__(self, s, x, y, size=16, col=WHITE, bold=False, anchor='la'):
        self.q.append((str(s), int(x), int(y), size, col, bold, anchor))

    def flush(self, img: np.ndarray) -> np.ndarray:
        if not self.q:
            return img
        pil = Image.fromarray(img[..., ::-1])
        d = ImageDraw.Draw(pil)
        for s, x, y, size, col, bold, anchor in self.q:
            d.text((x, y), s, font=font(size, bold), fill=(col[2], col[1], col[0]), anchor=anchor)
        self.q = []
        return np.asarray(pil)[..., ::-1].copy()


def panel(img, t: Text, x, y, w, h, title='', key='c', sub=''):
    cv2.rectangle(img, (x, y), (x + w, y + h), PANEL, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), EDGE, 1)
    if title:
        cv2.rectangle(img, (x, y), (x + 4, y + 28), ACCENT[key], -1)
        t(title, x + 14, y + 6, 17, ACCENT[key], True)
        if sub:
            t(sub, x + w - 12, y + 9, 13, GREY, anchor='ra')


def risk_col(r: float) -> tuple[int, int, int]:
    r = float(np.clip(r, 0, 1))
    return (40, int(220 * (1 - r) + 40 * r), int(60 * (1 - r) + 240 * r))


def heat(z: np.ndarray) -> np.ndarray:
    """z-scores -> BGR: blue (below its average) - dark - orange (above)."""
    z = np.clip(z / 2.5, -1, 1)[..., None]
    neg = np.array([255, 140, 60], float)
    pos = np.array([40, 160, 255], float)
    base = np.array([40, 32, 28], float)
    return np.where(z > 0, base + z * (pos - base), base - z * (neg - base)).astype(np.uint8)


def ram_pos(env: SMWEnv) -> tuple[np.ndarray, np.ndarray]:
    w = env._wram()
    m = np.array([int(w[0x94]) | int(w[0x95]) << 8, int(w[0x96]) | int(w[0x97]) << 8], float)
    c = np.array([int(w[0x1462]) | int(w[0x1463]) << 8, int(w[0x1464]) | int(w[0x1465]) << 8], float)
    return m, c


def to_px(world: np.ndarray, cam: np.ndarray) -> np.ndarray:
    return ((world - cam) * S).astype(int)


def chart(img, t, x, y, w, h, series, ymax, title, labels=()):
    cv2.rectangle(img, (x, y), (x + w, y + h), EDGE, 1)
    t(title, x, y - 20, 13, GREY)
    for vals, col, th in series:
        if len(vals) < 2:
            continue
        xs = x + np.linspace(0, w, len(vals))
        ys = y + h - np.clip(np.asarray(vals, float) / ymax, 0, 1) * h
        cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32)], False, col, th, cv2.LINE_AA)
    for k, (s, col) in enumerate(labels):
        t(s, x + w - 8, y + 6 + 16 * k, 12, col, anchor='ra')


# ------------------------------------------------------------------------------------------------ static parts
def controller(img, t: Text, x, y, w, h, button: int):
    panel(img, t, x, y, w, h, 'CONTROLLER', 'c', 'buttons pressed now')
    on = set(PAD[button])
    cx, cy = x + w // 2, y + 40 + (h - 40) // 2 - 10
    body = (70, 62, 58)
    cv2.ellipse(img, (cx - 95, cy), (78, 70), 0, 0, 360, body, -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx + 95, cy), (78, 70), 0, 0, 360, body, -1, cv2.LINE_AA)
    cv2.rectangle(img, (cx - 95, cy - 70), (cx + 95, cy + 70), body, -1)
    lit, off = (90, 240, 255), (40, 36, 34)
    dx, dy, a = cx - 100, cy, 17
    for name, (ox, oy) in {'UP': (0, -1), 'DOWN': (0, 1), 'LEFT': (-1, 0), 'RIGHT': (1, 0)}.items():
        px, py = dx + ox * 2 * a, dy + oy * 2 * a
        cv2.rectangle(img, (px - a, py - a), (px + a, py + a), lit if name in on else off, -1)
    cv2.rectangle(img, (dx - a, dy - a), (dx + a, dy + a), off, -1)
    fx, fy, r = cx + 100, cy, 19
    face = {'X': (0, -1, (230, 150, 80)), 'B': (0, 1, (80, 200, 230)), 'Y': (-1, 0, (90, 200, 90)),
            'A': (1, 0, (80, 80, 230))}
    for name, (ox, oy, col) in face.items():
        px, py = fx + ox * 40, fy + oy * 40
        pressed = name in on
        cv2.circle(img, (px, py), r + (4 if pressed else 0), col if pressed else (60, 56, 54), -1, cv2.LINE_AA)
        t(name, px, py, 15, (20, 20, 20) if pressed else GREY, True, 'mm')
    t('Y = run', fx - 40, cy + 82, 12, GREY, anchor='mm')
    t('B = jump', fx + 40, cy + 82, 12, GREY, anchor='mm')
    t(BTN[button], cx, y + h - 22, 20, BTN_COL[button], True, 'mm')


def learning(img, t: Text, x, y, w, h, curve: dict, attempt: int):
    panel(img, t, x, y, w, h, 'LEARNING OVER ATTEMPTS', 'l')
    lv, cv = curve['L'], curve['C']
    n = max(len(lv), 1)
    bx, by, bw, bh = x + 40, y + 50, w - 60, h - 132
    cv2.line(img, (bx, by + bh), (bx + bw, by + bh), EDGE, 1)
    for v in (0.2, 0.4):
        yy = int(by + bh - v / 0.5 * bh)
        cv2.line(img, (bx, yy), (bx + bw, yy), (52, 44, 40), 1)
        t(f'{v:.1f}', bx - 8, yy, 11, DIM, anchor='rm')
    step = bw / n
    for i, v in enumerate(lv):
        x0 = int(bx + i * step + 5)
        x1 = int(bx + (i + 1) * step - 5)
        col = ACCENT['l'] if i + 1 == attempt else (120, 100, 80)
        cv2.rectangle(img, (x0, int(by + bh - v / 0.5 * bh)), (x1, by + bh), col, -1)
        t(f'{i + 1}', (x0 + x1) // 2, by + bh + 12, 12, WHITE if i + 1 == attempt else GREY, i + 1 == attempt, 'mm')
    pts = [(int(bx + (i + 0.5) * step), int(by + bh - v / 0.5 * bh)) for i, v in enumerate(cv)]
    for p in pts:
        cv2.circle(img, p, 4, GREY, -1, cv2.LINE_AA)
    if len(pts) > 1:
        cv2.polylines(img, [np.array(pts, np.int32)], False, GREY, 1, cv2.LINE_AA)
    t('attempt', bx + bw // 2, by + bh + 28, 12, GREY, anchor='mm')
    t('mean progress on 16 unseen levels x 2 starts', x + w // 2, y + h - 34, 12, GREY, anchor='mm')
    t('bars: fine-tuned on its own play    dots: control (no own play)', x + w // 2, y + h - 16, 11, GREY,
      anchor='mm')


# ------------------------------------------------------------------------------------------------ per decision
def objects_world(dec: dict, m0: np.ndarray) -> list[tuple]:
    return [(kind, slot, typ, m0 + np.array([dx, dy], float), unk) for kind, slot, typ, dx, dy, unk in dec['objects']]


def brain_panels(dec: dict, rec: dict, norm: dict, hist, curve, d: int) -> tuple[np.ndarray, Text]:
    """Everything right of the game and below it: drawn once per decision."""
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = BG
    t = Text()
    # ---------------------------------------------------------------- 1 input
    px, py, pw, ph = RX, GY, 560, 336
    panel(img, t, px, py, pw, ph, '1  INPUT', '1', 'what the world model gets')
    cs = 11
    mx, my = px + 14, py + 40
    tiles = dec['tiles']
    cls = TCLS[np.clip(tiles, 0, len(TCLS) - 1)]
    rows, cols = tiles.shape
    att = dec['att_mario'][-1]
    n_tok = len(dec['tokens'])
    t_att = att[n_tok:]  # 42 terrain patches (6 x 7)
    t_att = t_att / max(t_att.max(), 1e-6)
    rare = rec.get('rare_tile')
    for r in range(rows):
        for c in range(cols):
            col = np.array(TILE_COL[int(cls[r, c])], float)
            a = t_att[min(5, r * 6 // rows) * 7 + min(6, c * 7 // cols)]
            col = col * (0.85 + 0.35 * a) + np.array([25, 25, 25]) * a
            x0, y0 = mx + c * cs, my + r * cs
            cv2.rectangle(img, (x0, y0), (x0 + cs - 1, y0 + cs - 1), tuple(int(v) for v in col), -1)
            if rare is not None and 0 <= tiles[r, c] < len(rare) and rare[tiles[r, c]] and cls[r, c] not in (0, 8):
                cv2.rectangle(img, (x0, y0), (x0 + cs - 1, y0 + cs - 1), MAGENTA, 1)
    mr, mc = 12, 6  # Mario's feet in the window
    cv2.rectangle(img, (mx + mc * cs, my + (mr - 2) * cs), (mx + (mc + 1) * cs - 1, my + mr * cs - 1), RED, -1)
    for kind, slot, typ, dx, dy, unk in dec['objects']:
        c, r = mc + dx / 16, mr - 2 + dy / 16
        if 0 <= c < cols and 0 <= r < rows:
            x0, y0 = int(mx + c * cs), int(my + r * cs)
            cv2.rectangle(img, (x0, y0), (x0 + cs, y0 + cs), MAGENTA if unk else ORANGE, -1 if kind == 'spr' else 1)
    cv2.rectangle(img, (mx - 1, my - 1), (mx + cols * cs, my + rows * cs), EDGE, 1)
    ly = my + rows * cs + 10
    for k, (ci, name) in enumerate([(1, 'solid'), (2, 'platform'), (4, 'water'), (6, 'hazard'), (7, 'coin')]):
        cv2.rectangle(img, (mx + k * 62, ly), (mx + k * 62 + 10, ly + 10), TILE_COL[ci], -1)
        t(name, mx + k * 62 + 14, ly - 2, 11, GREY)
    t('terrain 22 x 28 tiles around Mario (red); brighter = Mario token attends', mx, ly + 16, 11, GREY)
    lx = mx + cols * cs + 18
    t('Mario', lx, my, 14, WHITE, True)
    m = dec['mario0']
    t(f'speed x {m[0]:+.2f}  y {m[1]:+.2f}', lx, my + 20, 12, GREY)
    t(f'objects ({len(dec["objects"])})', lx, my + 48, 14, WHITE, True)
    for k, (kind, slot, typ, dx, dy, unk) in enumerate(dec['objects'][:9]):
        name = {'spr': 'sprite', 'ext': 'shot', 'clu': 'cluster', 'bnc': 'block'}[kind]
        t(f'{name} {typ:02X}  {dx / 16:+.1f}, {dy / 16:+.1f}', lx, my + 70 + 19 * k, 12, MAGENTA if unk else WHITE)
    if any(o[5] for o in dec['objects']):
        t('magenta = never / rarely seen', lx, my + 248, 11, MAGENTA)
        t('-> treated as dangerous', lx, my + 262, 11, MAGENTA)
    # ---------------------------------------------------------------- 2 neurons
    nx, ny, nw, nh = px + pw + 12, GY, RW - pw - 12, 336
    panel(img, t, nx, ny, nw, nh, '2  NEURON ACTIVITY', '2', 'transformer, 6 layers x 256 neurons')
    hid = dec['hidden'].astype(np.float32)  # (layers, T, d)
    z = (hid[:, 0] - norm['mu']) / norm['sd']  # Mario token, per layer
    cw = (nw - 70) / hid.shape[2]
    hx, hy, lh = nx + 56, ny + 58, 14
    t('Mario token after each layer', hx, hy - 20, 12, GREY)
    im = heat(z)  # (layers, d, 3)
    im = cv2.resize(im, (int(cw * hid.shape[2]), lh * len(z)), interpolation=cv2.INTER_NEAREST)
    img[hy:hy + im.shape[0], hx:hx + im.shape[1]] = im
    for li in range(len(z)):
        t(f'L{li + 1}', hx - 8, hy + li * lh + lh // 2, 11, GREY, anchor='rm')
    ty = hy + im.shape[0] + 34
    t('every token after the last layer', hx, ty - 20, 12, GREY)
    toks = dec['tokens'][:13]
    zt = (hid[-1, :len(toks)] - norm['mu_last']) / norm['sd_last']
    imt = cv2.resize(heat(zt), (int(cw * hid.shape[2]), 12 * len(toks)), interpolation=cv2.INTER_NEAREST)
    img[ty:ty + imt.shape[0], hx:hx + imt.shape[1]] = imt
    typ_of = {o[1]: o[2] for o in dec['objects']}
    unk_of = {o[1]: o[5] for o in dec['objects']}
    for k, (kind, slot) in enumerate(toks):
        if kind in ('mario', 'button'):
            lab = 'Mario' if kind == 'mario' else 'button'
        elif kind == 'spawn':
            lab = 'new ' + ['sprite', 'shot', 'cluster', 'block'][slot]
        else:
            lab = f"{({'spr': 'sprite', 'ext': 'shot', 'clu': 'cluster', 'bnc': 'block'})[kind]} {typ_of.get(slot, 0):02X}"
        a = float(dec['att_mario'][-1][k])
        t(lab, hx - 8, ty + 12 * k + 6, 10, MAGENTA if unk_of.get(slot) else GREY, anchor='rm')
        cv2.rectangle(img, (hx + imt.shape[1] + 4, ty + 12 * k + 2), (hx + imt.shape[1] + 4 + int(a * 40),
                                                                     ty + 12 * k + 10), WHITE, -1)
    t('blue below / orange above the neuron\'s average; bar = attention of Mario', nx + 14, ny + nh - 20, 11, GREY)
    # ---------------------------------------------------------------- 3 imagination
    qx, qy, qw, qh = RX, GY + 348, RW, H - 12 - (GY + 348)
    b = dec['idx'][0]
    panel(img, t, qx, qy, qw, qh, '3  IMAGINATION AND DECISION', '3',
          f'{len(dec["val"])} candidate plans imagined 30 decisions (4 s) ahead, every decision (0.13 s)')
    x0, y0 = qx + 16, qy + 58
    t('chosen plan: buttons for the next 30 decisions', x0, y0 - 20, 13, GREY)
    sw = (qw // 2 - 40) / 30
    for k, a in enumerate(dec['plan']):
        cv2.rectangle(img, (int(x0 + k * sw), y0), (int(x0 + (k + 1) * sw) - 2, y0 + 20), BTN_COL[int(a)], -1)
    pd, gn, vl = float(dec['pd'][b]), float(dec['gain'][b]), float(dec['val'][b])
    haz = float(dec['hazard'][0].sum())
    t(f'now: {BTN[dec["button"]]}', x0, y0 + 30, 20, BTN_COL[dec['button']], True)
    t(f'predicted: death {pd:.0%}   ground +{gn:.1f} tiles   value {vl:.1f}', x0, y0 + 62, 15, risk_col(pd))
    t('value = ground x survival - 20 x death + 5 x goal' + (f'   (unknown things add {haz:.0%} death)' if haz > 0.005
                                                             else ''), x0, y0 + 84, 12, MAGENTA if haz > .005 else GREY)
    series = [(np.r_[0, np.cumsum(dec['pdead'][j])], CYAN if j else RED, 1 if j else 2)
              for j in range(len(dec['idx']) - 1, -1, -1)]
    chart(img, t, x0, y0 + 150, qw // 2 - 40, 120, series, 1.0, 'risk of death along the imagined 30 decisions',
          [('chosen', RED), ('next best', CYAN)])
    chart(img, t, x0, y0 + 330, qw // 2 - 40, 120, [(np.asarray([h[1] for h in hist]) / 30, GREEN, 1),
                                                    (np.asarray([h[0] for h in hist]), RED, 2)], 1.0,
          'chosen plan over the last 150 decisions', [('death risk', RED), ('ground / 30', GREEN)])
    # candidates scatter
    sx, sy, sw2, sh = qx + qw // 2 + 40, y0 + 6, qw // 2 - 60, qh - 140
    cv2.rectangle(img, (sx, sy), (sx + sw2, sy + sh), EDGE, 1)
    t(f'all {len(dec["val"])} candidates: imagined ground ->, risk of death ^', sx, sy - 20, 13, GREY)
    gx = np.clip(dec['gain'] / 30.0, 0, 1)
    gy = np.clip(dec['pd'], 0, 1)
    for i in range(len(gx)):
        if i not in dec['idx']:
            cv2.circle(img, (int(sx + gx[i] * sw2), int(sy + sh - gy[i] * sh)), 3, (150, 150, 150), -1, cv2.LINE_AA)
    for i in dec['idx'][::-1]:
        cv2.circle(img, (int(sx + gx[i] * sw2), int(sy + sh - gy[i] * sh)), 8 if i == b else 5,
                   RED if i == b else CYAN, -1, cv2.LINE_AA)
    t('0', sx, sy + sh + 6, 11, DIM)
    t('30 tiles', sx + sw2, sy + sh + 6, 11, DIM, anchor='ra')
    t('100 %', sx - 6, sy, 11, DIM, anchor='ra')
    t('0 %', sx - 6, sy + sh - 10, 11, DIM, anchor='ra')
    t('game: dots = imagined future of the chosen plan (green -> red: risk), cyan = next best plans, '
      'orange = enemies as imagined, white lines = attention', qx + 16, qy + qh - 22, 12, GREY)
    # ---------------------------------------------------------------- below the game
    cy0 = GY + GH + 12
    controller(img, t, GX, cy0, 372, H - cy0 - 12, dec['button'])
    learning(img, t, GX + 384, cy0, GW - 384, H - cy0 - 12, curve, rec['attempt'])
    return img, t


def game_layer(game: np.ndarray, dec: dict | None, m0, cam, alpha: float) -> np.ndarray:
    g = cv2.resize(cv2.cvtColor(game, cv2.COLOR_RGB2BGR), (GW, GH), interpolation=cv2.INTER_NEAREST)
    if dec is None:
        return g
    # attention lines (Mario token -> objects, last layer)
    over = g.copy()
    att = dec['att_mario'][-1]
    tok_slot = {slot: k for k, (kind, slot) in enumerate(dec['tokens']) if kind not in ('mario', 'button', 'spawn')}
    obj_att = [float(att[tok_slot[o[1]]]) for o in dec['objects'] if o[1] in tok_slot]
    amax = max(obj_att + [1e-6])
    mc = to_px(m0 + np.array([8.0, 16.0]), cam)
    for kind, slot, typ, w, unk in objects_world(dec, m0):
        if slot not in tok_slot:
            continue
        a = float(att[tok_slot[slot]]) / amax
        cv2.line(over, tuple(mc), tuple(to_px(w + 8, cam)), (255, 255, 255), max(1, int(1 + 5 * a)), cv2.LINE_AA)
    g = cv2.addWeighted(over, 0.45, g, 0.55, 0)
    anchor = m0 + np.array([8.0, 24.0])
    for j in range(len(dec['idx']) - 1, -1, -1):
        pts = to_px(anchor + np.vstack([[0, 0], dec['move'][j]]), cam)
        if j:
            cv2.polylines(g, [pts.astype(np.int32)], False, CYAN, 1, cv2.LINE_AA)
            continue
        cum = np.cumsum(dec['pdead'][0])
        cv2.polylines(g, [pts.astype(np.int32)], False, (220, 220, 220), 1, cv2.LINE_AA)
        for k in range(1, len(pts)):
            cv2.circle(g, tuple(pts[k]), 5 if k % 5 == 0 else 3, risk_col(cum[k - 1]), -1, cv2.LINE_AA)
        if cum[-1] > 0.5:
            k = int(np.argmax(cum > 0.5)) + 1
            cv2.drawMarker(g, tuple(pts[k]), (40, 40, 255), cv2.MARKER_TILTED_CROSS, 22, 3)
    for typ, w0, w1 in dec.get('boxes', []):
        p = to_px(w0 + (w1 - w0) * alpha, cam)
        cv2.rectangle(g, tuple(p), tuple(p + 16 * S), ORANGE, 2)
    for kind, slot, typ, w, unk in objects_world(dec, m0):
        if unk:
            p = to_px(w, cam)
            cv2.rectangle(g, tuple(p - 3), tuple(p + 16 * S + 3), MAGENTA, 2)
            cv2.putText(g, '?', (int(p[0]) + 16 * S + 6, int(p[1]) + 18), cv2.FONT_HERSHEY_DUPLEX, 0.9, MAGENTA, 2,
                        cv2.LINE_AA)
    return g


def header(img, t: Text, rec: dict, d: int, prog: float):
    t('EchoMario', 18, 14, 30, WHITE, True)
    t('a Super Mario World player that imagines the future with a learned world model', 200, 24, 17, GREY)
    att = rec['attempt']
    tag = 'ATTEMPT 1 - before learning' if att == 1 else f'ATTEMPT {att} - after learning from {att - 1} own attempts'
    t(tag, W - 18, 10, 20, ACCENT['l'] if att > 1 else (120, 170, 255), True, 'ra')
    t(f'{rec["level"]} (never in training), start {rec["noop"]}   |   decision {d}  ({d * 8 / 60:.1f} s)   |   '
      f'progress {prog:.2f}', W - 18, 40, 15, GREY, anchor='ra')


def card(writer, lines: list[tuple[str, int, tuple, bool]], n: int):
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = BG
    t = Text()
    y = H // 2 - sum(s + 18 for _, s, _, _ in lines) // 2
    for s, size, col, bold in lines:
        t(s, W // 2, y, size, col, bold, 'ma')
        y += size + 18
    img = t.flush(img)
    for _ in range(n):
        writer.write(img)


def norms(rec: dict) -> dict:
    hm = np.stack([d['hidden'][:, 0].astype(np.float32) for d in rec['decisions']])  # (D, layers, d)
    hl = np.concatenate([d['hidden'][-1].astype(np.float32) for d in rec['decisions']])  # (sum T, d)
    return {'mu': hm.mean(0), 'sd': hm.std(0) + 1e-3, 'mu_last': hl.mean(0), 'sd_last': hl.std(0) + 1e-3}


def attempt_curve(dirs: str) -> dict:
    out = {}
    for arm in 'LC':
        v = []
        for r in range(1, 21):
            f = glob.glob(f'{dirs}/*.{arm}{r}.play.json')
            if not f:
                break
            d = json.loads(Path(f[0]).read_text())
            v.append(sum(x['progress'] for x in d) / len(d))
        out[arm] = v
    return out


def play(writer, rec: dict, base: str, curve: dict) -> dict:
    cfg = json.loads((Path(base) / 'results.json').read_text())['config']
    env = SMWEnv(rec['level'], max_steps=rec['max_steps'] + rec['noop'], **grid_kwargs(cfg))
    env.through_exits = True
    _obs, info = env.reset()
    env.set_render(True)
    for _ in range(rec['noop']):
        _obs, _r, _te, _tr, info = env.step(0)
    nm = norms(rec)
    hist: deque = deque(maxlen=150)
    prev_im: dict = {}
    done = False
    m0 = ram_pos(env)[0]
    for d, dec in enumerate(rec['decisions']):
        m0, _ = ram_pos(env)
        cur = {i: (int(tp), m0 + dec['move'][0][0] + np.array([x, y], float))
               for i, (pr, tp, x, y) in enumerate(dec['spr'][0]) if pr}
        dec = {**dec, 'boxes': [(tp, prev_im[i][1] if i in prev_im and prev_im[i][0] == tp else w, w)
                                for i, (tp, w) in cur.items()]}
        prev_im = cur
        b = dec['idx'][0]
        hist.append((float(dec['pd'][b]), float(dec['gain'][b])))
        base_img, bt = brain_panels(dec, rec, nm, hist, curve, d)
        for k in range(4):
            _m, cam = ram_pos(env)
            img = base_img.copy()
            img[GY:GY + GH, GX:GX + GW] = game_layer(env.render(), dec, m0, cam, k / 4)
            cv2.rectangle(img, (GX - 1, GY - 1), (GX + GW, GY + GH), EDGE, 1)
            t = Text()
            t.q = list(bt.q)
            header(img, t, rec, d, float(info.get('progress', 0.0)))
            writer.write(t.flush(img))
            _obs, _r, te, tr, info = env.step(dec['button'])
            if te or tr:
                done = True
                break
        if done:
            break
    for _ in range(FPS):
        img = base_img.copy()
        img[GY:GY + GH, GX:GX + GW] = game_layer(env.render(), None, m0, m0, 0)
        t = Text()
        t.q = list(bt.q)
        header(img, t, rec, len(rec['decisions']), float(info.get('progress', 0.0)))
        writer.write(t.flush(img))
    env.close()
    return {'replay_progress': float(info['progress'])}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('recs', nargs='+')
    p.add_argument('--out', required=True)
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    p.add_argument('--attempts', default='runs/smw/attempts/models', help='play results of attempts.sh (the curve)')
    a = p.parse_args()
    curve = attempt_curve(a.attempts)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix('.raw.avi')
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'MJPG'), FPS, (W, H))
    acc = ACCENT['l']
    card(writer, [('EchoMario', 64, WHITE, True),
                  ('A Super Mario World player that imagines the future', 30, GREY, False),
                  ('', 10, GREY, False),
                  ('An object world model (a 6-layer transformer, 5.3 M weights) predicts what happens next,', 22,
                   WHITE, False),
                  ('128 candidate button plans are imagined 4 s ahead every 0.13 s, the best one is played.', 22, WHITE,
                   False),
                  ('Things it has (almost) never seen count as dangerous. After every attempt it is fine-tuned', 22,
                   WHITE, False),
                  ('on its own play of the level - no teacher data of these levels, like a human retrying.', 22,
                   WHITE, False)], FPS * 7)
    lc = curve['L']
    for k, f in enumerate(a.recs):
        rec = pickle.load(open(f, 'rb'))
        s = rec['summary']
        att = rec['attempt']
        lines = [(f'Attempt {att}', 52, acc if att > 1 else (120, 170, 255), True),
                 (f'{rec["level"]}, start {rec["noop"]} - a level it never saw in training', 26, WHITE, False)]
        if att == 1:
            lines.append(('The world model only knows the training levels.', 22, GREY, False))
        else:
            lines.append((f'The world model was fine-tuned on its own {att - 1} earlier attempts at the 16 unseen '
                          f'levels.', 22, GREY, False))
        card(writer, lines, FPS * 3)
        r = play(writer, rec, a.base, curve)
        res = 'reached the goal' if s['goal'] else 'died' if s['died'] else 'stalled / ran out of time'
        card(writer, [(f'Attempt {att}: progress {s["progress"]:.2f}, {res}', 40, WHITE, True)]
             + ([(f'(replay check: {r["replay_progress"]:.2f})', 16, DIM, False)]
                if abs(r['replay_progress'] - s['progress']) > 1e-6 else []), FPS * 2)
        print(f'{f}: replay {r["replay_progress"]:.2f} recorded {s["progress"]:.2f}', flush=True)
    if lc:
        card(writer, [('Over all 16 unseen levels x 2 starts', 34, WHITE, True),
                      ('mean progress per attempt: ' + '  '.join(f'{v:.2f}' for v in lc), 24, acc, False),
                      ('control (same extra training, without its own play): ' + '  '.join(
                          f'{v:.2f}' for v in curve['C']), 22, GREY, False),
                      ('', 8, GREY, False),
                      ('github.com/fekoester/EchoMario', 22, WHITE, False)], FPS * 6)
    writer.release()
    if shutil.which('ffmpeg'):
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(raw), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                        '-crf', '22', '-preset', 'slow', str(out)], check=True)
        raw.unlink()
    else:
        raw.rename(out.with_suffix('.avi'))
    print(f'-> {out}', flush=True)


if __name__ == '__main__':
    main()
