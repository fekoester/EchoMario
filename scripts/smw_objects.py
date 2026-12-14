"""Every object of the current SMW scene, read from the game's RAM, for the object-centric world model.

Instead of a grid of hand-made categories (solid / enemy / item ...), each object keeps its real identity so the model
can learn what it does: a Goomba vs a Boo, a key, a P-switch, a pipe vs plain ground, a ? block vs a used block.

  mario     (MARIO_DIM,) float32: speeds, sub-tile position, power-up, ground / duck / climb / swim / spin / carry /
            Yoshi / star / invulnerable, facing, P-meter, dying
  sprites   (12, SPR_DIM) int16, one row per sprite slot (the game has 12): present, type number, status ($14C8:
            normal, stunned, carried, kicked, dying...), x / y relative to Mario (pixels), x / y speed, facing, the
            game's six property bytes per sprite type ("tweakers": can be jumped on, spin-jump only, hurts, immune to
            fire, ...), blocked-by-terrain bits, a state byte, two timers
  extended  (10, 5) int16: fireballs, hammers, bones ... (type, x, y, vx, vy)
  cluster   (20, 3) int16: Boo rings, ... (type, x, y)
  bounce    (4, 3) int16: blocks that were just hit (type, x, y)
  tiles     (ROWS, COLS) uint16: Map16 tile number (0x000-0x1FF: pipe, ? block, used block, coin, door, keyhole, note
            block, ground, slope ...) of layer 1 (and an interactive layer 2) around Mario, the same window as the grid
            observation; 0x200 = outside the level
  flags     (2,) uint8: level-wide water, layer 2 interacts

Positions are relative to Mario's position (pixels), so the scene is described from his point of view.
"""
from __future__ import annotations

import numpy as np

MARIO_DIM = 24
SPR_DIM = 20
N_SPR, N_EXT, N_CLU, N_BOUNCE = 12, 10, 20, 4
OUTSIDE = 0x200
SPR_FIELDS = ('present', 'type', 'status', 'x', 'y', 'vx', 'vy', 'facing', 'tw1656', 'tw1662', 'tw166e', 'tw167a',
              'tw1686', 'tw190f', 'blocked', 'state', 'timer1540', 'timer154c', 'timer1558', 'slot')


def _u16(w: np.ndarray, lo: int, hi: int) -> int:
    v = int(w[lo]) | (int(w[hi]) << 8)
    return v - 0x10000 if v >= 0x8000 else v


def _s8(v) -> int:
    v = int(v)
    return v - 256 if v >= 128 else v


WIDE_ROWS, WIDE_COLS, WIDE_R0, WIDE_C0 = 32, 72, 18, 24  # = smw_obj_model's: the wide terrain map around Mario
# Per-sprite RAM tables not in 'sprites' (2026-12-10: recorded sprites move differently from identical recorded states;
# these hold the game's misc behaviour counters / phases, sub-pixels, slope and off-screen state): 'sprites_misc'
SPR_MISC = (0x1504, 0x1510, 0x151C, 0x1528, 0x1534, 0x1564, 0x1570, 0x1594, 0x15AC, 0x15B8, 0x15D0, 0x1602, 0x160E,
            0x1626, 0x163E, 0x187B, 0x1FD6, 0x1FE2, 0x14EC, 0x14F8, 0x15A0, 0x15C4)
# Global state: Mario's x / y sub-pixels, the frame counters ($13, $14), the RNG bytes, the camera relative to Mario
MISC_FIELDS = ('mario_subx', 'mario_suby', 'frame13', 'frame14', 'rng0', 'rng1', 'cam_dx', 'cam_dy')


def _window(env, w: np.ndarray, mx: int, my: int, rows: int, cols: int, rows_above: int, cols_behind: int) -> np.ndarray:
    """Map16 tiles of layer 1 (+ an interactive layer 2 on top) in a window around Mario; OUTSIDE outside the level."""
    from echomario.envs.smw_env import LAYER2_Y_OFFSET  # noqa: PLC0415

    feet_ty, mx_t = (my + 24) // 16, (mx + 8) // 16
    top, left = feet_ty - rows_above, mx_t - cols_behind
    ty, tx = np.meshgrid(np.arange(top, top + rows), np.arange(left, left + cols), indexing='ij')
    t1 = env._tiles(w, ty, tx, False)
    if int(w[0x5B]) & 0x80:  # an interactive layer 2 (moving floors / ceilings): its non-empty tiles go on top
        dx = (env._u16(w, 0x1466) - env._u16(w, 0x1462)) // 16
        dy = (env._u16(w, 0x1468) - env._u16(w, 0x1464) - LAYER2_Y_OFFSET) // 16
        t2 = env._tiles(w, ty + dy, tx + dx, True)
        t1 = np.where((t2 > 0x025) & (t2 >= 0), t2, t1)
    return np.where(t1 < 0, OUTSIDE, t1).astype(np.uint16)


def extract(env, w: np.ndarray | None = None, wide: bool = False) -> dict:
    """All objects of the scene (see the module docstring). env: an SMWEnv (for its RAM, tile reader and window).
    wide: also 'tiles_wide', the WIDE_ROWS x WIDE_COLS map around Mario (the planner's terrain for rollouts)."""
    w = env._wram() if w is None else w
    mx, my = int(w[0x94]) | (int(w[0x95]) << 8), int(w[0x96]) | (int(w[0x97]) << 8)
    p = int(w[0x19])
    mario = np.array([
        _s8(w[0x7B]) / 48.0, _s8(w[0x7D]) / 64.0, ((mx + 8) % 16) / 16.0, ((my + 24) % 16) / 16.0,
        float(p == 0), float(p == 1), float(p == 2), float(p == 3),
        float(bool(w[0x13EF]) or bool(w[0x1471])), float(bool(w[0x72])),  # on ground, in the air
        float(bool(w[0x73])), float(bool(w[0x74])), float(bool(w[0x75])),  # ducking, climbing, swimming
        float(bool(w[0x140D])), float(bool(w[0x148F])), float(bool(w[0x187A])),  # spin jump, carrying, on Yoshi
        float(int(w[0x1490]) > 0), float(int(w[0x1497]) > 0),  # star, invulnerable after a hit
        float(int(w[0x76]) & 1), int(w[0x13E4]) / 112.0,  # facing right, P-meter
        float(int(w[0x71]) == 9), float(int(w[0x71]) != 0),  # dying, in a special animation (pipe, door, ...)
        float(bool(w[0x1493]) or bool(w[0x13C6])), float(int(w[0x13F9]) > 0),  # goal reached, behind a net / layer
    ], np.float32)
    assert len(mario) == MARIO_DIM

    spr = np.zeros((N_SPR, SPR_DIM), np.int16)
    for i in range(N_SPR):
        st = int(w[0x14C8 + i])
        if st == 0:
            continue
        sx, sy = _u16(w, 0xE4 + i, 0x14E0 + i), _u16(w, 0xD8 + i, 0x14D4 + i)
        spr[i] = (1, int(w[0x9E + i]), st, sx - mx, sy - my, _s8(w[0xB6 + i]), _s8(w[0xAA + i]), int(w[0x157C + i]),
                  int(w[0x1656 + i]), int(w[0x1662 + i]), int(w[0x166E + i]), int(w[0x167A + i]), int(w[0x1686 + i]),
                  int(w[0x190F + i]), int(w[0x1588 + i]), int(w[0xC2 + i]), int(w[0x1540 + i]), int(w[0x154C + i]),
                  int(w[0x1558 + i]), i)
    ext = np.zeros((N_EXT, 5), np.int16)
    for i in range(N_EXT):
        t = int(w[0x170B + i])
        if t:
            ext[i] = (t, _u16(w, 0x171F + i, 0x1733 + i) - mx, _u16(w, 0x1715 + i, 0x1729 + i) - my,
                      _s8(w[0x1747 + i]), _s8(w[0x173D + i]))
    clu = np.zeros((N_CLU, 3), np.int16)
    for i in range(N_CLU):
        t = int(w[0x1892 + i])
        if t:
            clu[i] = (t, _u16(w, 0x1E16 + i, 0x1E3E + i) - mx, _u16(w, 0x1E02 + i, 0x1E2A + i) - my)
    bounce = np.zeros((N_BOUNCE, 3), np.int16)
    for i in range(N_BOUNCE):
        t = int(w[0x1699 + i])
        if t:
            bounce[i] = (t, _u16(w, 0x16A5 + i, 0x16AD + i) - mx, _u16(w, 0x16A1 + i, 0x16A9 + i) - my)

    layer2 = bool(int(w[0x5B]) & 0x80)
    tiles = _window(env, w, mx, my, env.rows, env.cols, env.rows_above, env.cols_behind)
    out = {'mario': mario, 'sprites': spr, 'extended': ext, 'cluster': clu, 'bounce': bounce, 'tiles': tiles,
           'flags': np.array([int(w[0x85]) > 0, layer2], np.uint8)}
    if wide:
        out['tiles_wide'] = _window(env, w, mx, my, WIDE_ROWS, WIDE_COLS, WIDE_R0, WIDE_C0)
    out['sprites_misc'] = np.stack([w[a:a + N_SPR] for a in SPR_MISC], 1).astype(np.uint8)  # (12, len(SPR_MISC))
    out['misc'] = np.array([w[0x13DA], w[0x13DC], w[0x13], w[0x14], w[0x148D], w[0x148E],
                            _u16(w, 0x1462, 0x1463) - mx, _u16(w, 0x1464, 0x1465) - my], np.int16)
    return out
