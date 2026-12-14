#!/usr/bin/env python
"""Trains the object world model (smw_obj_model.py) on object data from smw_wm_collect.py --objects (GPU, ~/venvs/rocm).

A transition = the objects before a decision (the branch start, or the state after the previous decision of the same
plan), the button, and the objects after it (plus Mario's status and movement). The terrain input is the branch
start's view shifted by Mario's movement so far, exactly as in a rollout.

Test (held-out levels): every plan of a branch point is imagined from the branch start for 30 decisions with the
model's own predictions (rollout); P(dead by decision k) = 1 - prod(1 - P(dies in decision j)) is scored like the
grid world model's test line (Brier@8 / @30, picked plan of 8).

    PYTHONPATH=scripts ~/venvs/rocm/bin/python scripts/smw_obj_train.py --data runs/smw/obj_f0 --epochs 3
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rocm_fast  # noqa: F401  (before torch: fast attention on RDNA3)
import torch
import torch.nn.functional as F
from smw_obj_model import (
    MARIO_FLAGS,
    N_TILE,
    WIDE_C0,
    WIDE_COLS,
    WIDE_R0,
    WIDE_ROWS,
    ObjectWorldModel,
    shift_tiles,
    step_state,
)
from smw_objects import N_BOUNCE, N_CLU, N_EXT

warnings.filterwarnings('ignore', message='.*attention on Current AMD GPU is still experimental.*')
PLAN, N_PLANS, DEATH_COST = 30, 8, 20.0
MARIO_CONT = [0, 1, 2, 3, 19]
MARIO_BIN = [i for i in MARIO_FLAGS if i != 19]


# wide terrain (--wide-terrain): the level map around a branch start, stitched from the 22 x 28 windows of all frames
# recorded in its plans (the level does not move), so imagined Mario does not walk into unknown tiles. Mario's feet
# are on row WIDE_R0, column WIDE_C0 (the normal window: row 12, column 6).
UNKNOWN = 0x201
PREV_UNKNOWN = 10  # the previous button's 'unknown' value = the model's n_act (set in main)


def stitch_terrain(tiles_of, root_frame: int, sub: np.ndarray, plan_frames: np.ndarray, plan_dx: np.ndarray,
                   plan_dy: np.ndarray) -> np.ndarray:
    """Wide map (WIDE_ROWS, WIDE_COLS) around one branch start: its own window first, then the windows of the frames
    after decisions of its plans (plan_frames (n,), Mario's movement since the start plan_dx / plan_dy (n,) px, sub:
    his in-tile position at the start, px), each placed by Mario's tile offset; earlier sources win."""
    w = np.full((WIDE_ROWS, WIDE_COLS), UNKNOWN, np.uint16)
    dcs = np.floor((sub[0] + plan_dx) / 16).astype(int)
    drs = np.floor((sub[1] + plan_dy) / 16).astype(int)
    for f, dr, dc in [(root_frame, 0, 0), *zip(plan_frames, drs, dcs)]:
        r0, c0 = WIDE_R0 - 12 + dr, WIDE_C0 - 6 + dc
        ra, rb, ca, cb = max(r0, 0), min(r0 + 22, WIDE_ROWS), max(c0, 0), min(c0 + 28, WIDE_COLS)
        if ra >= rb or ca >= cb:
            continue
        src = tiles_of(f)[ra - r0:rb - r0, ca - c0:cb - c0]
        dst = w[ra:rb, ca:cb]
        m = dst == UNKNOWN
        dst[m] = src[m]
    return w


# compact frame storage: the position columns stay int16, every other column fits a byte (0..255, or -128..127 for
# the speed columns): ~500 instead of ~770 bytes per frame
PACK = {'spr': (3, (5, 6)), 'ext': (1, (3, 4)), 'clu': (1, ()), 'bnc': (1, ())}  # first position column, signed cols


class Packed:
    """Object frames (N, slots, C) kept as int16 positions (2 columns from `lo`) + uint8 for the rest; indexing gives
    the original int16 rows back (frames[idx] -> (len(idx), slots, C)), so code can use it like the int16 tensor."""

    def __init__(self, pos: torch.Tensor, rest: torch.Tensor, lo: int, signed: tuple):
        self.pos, self.rest, self.lo = pos, rest, lo
        c = rest.shape[-1] + 2
        cols = [j for j in range(c) if j not in (lo, lo + 1)]
        self.signed = torch.tensor([j in signed for j in cols], device=rest.device)

    def __getitem__(self, idx):
        b = self.rest[idx].to(torch.int16)
        b = torch.where(self.signed & (b > 127), b - 256, b)
        return torch.cat([b[..., :self.lo], self.pos[idx], b[..., self.lo:]], -1)

    def __len__(self) -> int:
        return len(self.pos)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.pos, self.rest))


class SparsePacked:
    """Object frames (N, slots, C) with only the occupied slots stored (2026-12-12; ~23% of sprite slots and ~2% of
    the other kinds hold something, empty slots are all zeros): per frame its object count (uint8), per object its
    slot (uint8), int16 positions and uint8 rest as in Packed. Indexing gives exactly the dense int16 rows of Packed
    (empty slots = zeros), without a GPU->CPU sync: each frame's up-to-`slots` objects are gathered at fixed size and
    scattered into their slots. 5-6x less memory than Packed for the frames."""

    def __init__(self, count: torch.Tensor, slot: torch.Tensor, pos: torch.Tensor, rest: torch.Tensor, slots: int,
                 lo: int, signed: tuple):
        self.start = torch.zeros(len(count) + 1, dtype=torch.int32, device=count.device)
        self.start[1:] = torch.cumsum(count.to(torch.int32), 0)
        if not len(rest):  # no object of this kind at all: one zero row, so the fixed-size gather has a target
            slot, pos, rest = slot.new_zeros(1), pos.new_zeros(1, *pos.shape[1:]), rest.new_zeros(1, *rest.shape[1:])
        self.slot, self.pos, self.rest, self.lo, self.slots = slot, pos, rest, lo, slots
        c = rest.shape[-1] + 2
        cols = [j for j in range(c) if j not in (lo, lo + 1)]
        self.signed = torch.tensor([j in signed for j in cols], device=rest.device)

    def __getitem__(self, idx):
        n = len(self)
        if isinstance(idx, slice):
            idx = torch.arange(n, device=self.start.device)[idx]
        idx = torch.as_tensor(idx, device=self.start.device).long()
        shape, f = idx.shape, idx.reshape(-1)
        f = torch.where(f < 0, f + n, f)
        s0 = self.start[f].long()
        cnt = self.start[f + 1].long() - s0
        j = torch.arange(self.slots, device=f.device)
        valid = j[None] < cnt[:, None]  # (B, slots): the frame's k-th stored object exists
        o = torch.where(valid, s0[:, None] + j[None], 0)
        b = self.rest[o].to(torch.int16)
        b = torch.where(self.signed & (b > 127), b - 256, b)
        row = torch.cat([b[..., :self.lo], self.pos[o], b[..., self.lo:]], -1) * valid[..., None]
        tgt = torch.where(valid, self.slot[o].long(), self.slots)  # absent -> a spare slot that is dropped
        out = torch.zeros((len(f), self.slots + 1, row.shape[-1]), dtype=torch.int16, device=f.device)
        out.scatter_(1, tgt[..., None].expand(-1, -1, row.shape[-1]), row)
        return out[:, :self.slots].reshape(*shape, self.slots, row.shape[-1])

    def __len__(self) -> int:
        return len(self.start) - 1

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.start, self.slot, self.pos, self.rest))


class Wide:
    """A compactly stored integer table (e.g. uint8 buttons) that indexes as int64, like the original."""

    def __init__(self, x: torch.Tensor):
        self.x = x

    def __getitem__(self, idx):
        return self.x[idx].long()

    def __len__(self) -> int:
        return len(self.x)

    @property
    def shape(self):
        return self.x.shape

    def nbytes(self) -> int:
        return self.x.numel() * self.x.element_size()


def pack_sparse(a: np.ndarray, key: str) -> tuple[np.ndarray, ...]:
    """(N, slots, C) -> per-frame object counts, per-object slots, int16 positions, uint8 rest (SparsePacked)."""
    nz = (a != 0).any(-1)
    fr, sl = np.nonzero(nz)  # frame-major: each frame's objects are contiguous, in slot order
    pos, rest = pack(a[fr, sl], key)
    return nz.sum(1).astype(np.uint8), sl.astype(np.uint8), pos, rest


def pack(a: np.ndarray, key: str) -> tuple[np.ndarray, np.ndarray]:
    lo, _ = PACK[key]
    rest = np.concatenate([a[..., :lo], a[..., lo + 2:]], -1)
    return a[..., lo:lo + 2].astype(np.int16), (rest & 0xFF).astype(np.uint8)


def wide_tiles(f: Path, z, uniq: np.ndarray, root_obj: np.ndarray, ok_b: np.ndarray) -> np.ndarray:
    """Stitched wide maps (R, WIDE_ROWS, WIDE_COLS) of a file's branch starts uniq, cached next to the data
    (<data>/wide/<part>/<file>.npy; regenerable, not in git)."""
    cache = f.parent.parent / 'wide' / f.parent.name / (f.stem + '.npy')
    if cache.exists():
        w = np.load(cache)
        if len(w) == len(uniq):
            return w
    tiles, mar = z['obj_tiles'], z['obj_mario']
    tgt, dx, dy = z['obj_tgt'], z['dx'].astype(np.int64), z['dy'].astype(np.int64)
    ks = np.arange(1, 30, 3)
    w = np.empty((len(uniq), WIDE_ROWS, WIDE_COLS), np.uint16)
    branches = np.where(ok_b)[0]
    by_root = {}
    for b in branches:
        by_root.setdefault(int(root_obj[b]), []).append(b)
    for i, r in enumerate(uniq):
        bs = np.array(by_root[int(r)])
        fr, ddx, ddy = tgt[bs][:, ks].ravel(), dx[bs][:, ks].ravel(), dy[bs][:, ks].ravel()
        ok = fr >= 0
        w[i] = stitch_terrain(lambda j: tiles[j], int(r), mar[r, 2:4].astype(np.float32) * 16, fr[ok], ddx[ok], ddy[ok])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, w)
    return w


def load(files: list[Path], dev: str, threads: int, wide: bool = False, misc: bool = False,
         lflags: bool = False, smisc: bool = True, cam: bool = False, hist: int = 0, dense: bool = False) -> dict:
    """All object frames on the GPU plus a transition table. Frames: mario (N, 24) fp16, spr (N, 12, 20), ext, clu,
    bnc as Packed (int16 positions + uint8 rest; indexing gives int16); tiles only of branch starts (R, 22, 28) int16,
    with wide the stitched maps (R, WIDE_ROWS, WIDE_COLS) instead."""
    def one(f):
        """One file, reduced right away to what training needs (host memory: the tile windows of all frames would be
        ~1.2 KB per frame, only the branch starts' are kept); indices are file-local (offsets added below)."""
        try:
            z = np.load(f)
            files_ok = 'obj_tgt' in z.files
        except (OSError, ValueError, zipfile.BadZipFile) as e:  # e.g. still being written by a running collection
            print(f'skipping unreadable {f.name}: {e}', flush=True)
            return None
        if not files_ok:
            return None
        out = {'mario': z['obj_mario']}
        if lflags:  # level-wide flags of every frame: water level, interactive layer 2
            out['lflags'] = z['obj_flags'].astype(np.uint8)
        if misc:  # extra RAM fields (recordings since 2026-12-10): frame counter $14, the 22 sprite tables
            if 'obj_misc' not in z.files:
                return None
            out['frame'] = (z['obj_misc'][:, 3].astype(np.int64) & 0xFF).astype(np.uint8)
            if cam:  # the camera relative to Mario (px): auto-scrolling screens (cam_input models)
                out['cam'] = z['obj_misc'][:, 6:8].astype(np.int16)
            if smisc:  # the 22 sprite tables: 264 bytes per frame, only for --spr-misc
                out['smisc'] = z['obj_sprites_misc']
        for k, src in (('spr', 'obj_sprites'), ('ext', 'obj_extended'), ('clu', 'obj_cluster'), ('bnc', 'obj_bounce')):
            if dense:
                out[k + '_p'], out[k + '_b'] = pack(z[src], k)
            else:  # only the occupied slots (SparsePacked)
                a = z[src]
                out['slots_' + k] = a.shape[1]
                out[k + '_n'], out[k + '_s'], out[k + '_p'], out[k + '_b'] = pack_sparse(a, k)
        root_obj = z['frame_obj'][z['ctx'][:, -1]]  # (Nb,) object frame of each branch's start
        ok_b = root_obj >= 0
        uniq, inv = np.unique(root_obj[ok_b], return_inverse=True)
        out['tiles'] = (wide_tiles(f, z, uniq, root_obj, ok_b) if wide else z['obj_tiles'][uniq]).astype(np.int16)
        rid = np.full(len(root_obj), -1)
        rid[ok_b] = inv
        sub = np.stack([out['mario'][:, 2], out['mario'][:, 3]], -1).astype(np.float32) * 16  # (x+8)%16, (y+24)%16
        dxy = np.stack([z['dx'], z['dy']], -1).astype(np.float32)  # (Nb, 30, 2) pixels since the branch start
        ot, st, actions = z['obj_tgt'], z['status'], z['actions']
        # transition k of a plan is used while all targets up to k exist and Mario was alive before decision k
        alive_before = np.concatenate([np.ones((len(st), 1), bool), np.cumprod(st[:, :-1] == 0, 1).astype(bool)], 1)
        valid = ok_b[:, None] & np.cumprod(ot >= 0, 1).astype(bool) & alive_before
        cur = np.concatenate([root_obj[:, None], ot[:, :-1]], 1)
        prev_move = np.concatenate([np.zeros((len(st), 1, 2), np.float32), dxy[:, :-1]], 1)
        plan_of = np.cumsum(ok_b) - 1  # plan index of each valid branch
        bb, kk = np.nonzero(valid)
        if hist:  # object frames of the last `hist` decisions before each transition (context before the branch + plan)
            ctx = z['ctx']
            seq = np.concatenate([np.where(ctx >= 0, z['frame_obj'][np.maximum(ctx, 0)], -1), ot], 1)
            c0 = ctx.shape[1] - 1  # seq[:, c0] = the branch start, seq[:, c0 + k] = the state before decision k

            def hist_of(rows, ks):
                ix = (c0 + ks)[:, None] - hist + np.arange(hist)[None]
                return np.where(ix >= 0, seq[rows[:, None], np.maximum(ix, 0)], -1).astype(np.int64)
        ix_t = np.int64 if dense else np.int32  # indices < 2^31; torch indexes with int32 as well (half the memory)
        out['tr'] = {'root': rid[bb].astype(ix_t), 'cur': cur[bb, kk].astype(ix_t), 'nxt': ot[bb, kk].astype(ix_t),
                     'act': actions[bb, kk], 'st': st[bb, kk], 'mmove': (dxy[bb, kk] - prev_move[bb, kk]) / 16,
                     'sub0': sub[root_obj[bb]], 'move': prev_move[bb, kk], 'plan': plan_of[bb].astype(ix_t),
                     'k': kk.astype(ix_t),
                     # previous decision's button (PREV_UNKNOWN = the model's n_act: the branch start's previous button
                     # is not stored)
                     'prev': np.where(kk > 0, actions[bb, np.maximum(kk - 1, 0)], PREV_UNKNOWN).astype(np.uint8)}
        out['plans'] = {'root_t': rid[ok_b].astype(ix_t), 'root_f': root_obj[ok_b].astype(ix_t),
                        'act': actions[ok_b].astype(np.int64 if dense else np.uint8),
                        'st': st[ok_b].astype(np.int64 if dense else np.uint8)}
        if hist:
            out['tr']['hist'] = hist_of(bb, kk).astype(ix_t)
            out['plans']['hist'] = hist_of(np.nonzero(ok_b)[0], np.zeros(int(ok_b.sum()), int)).astype(ix_t)
        out['n'], out['n_root'], out['n_plan'] = len(out['mario']), len(uniq), int(ok_b.sum())
        return out
    def one_safe(f):  # a file still being written by a running collection is skipped, not fatal
        try:
            return one(f)
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile, zlib.error) as e:
            print(f'skipping unreadable {f.name}: {type(e).__name__} {e}', flush=True)
            return None
    with ThreadPoolExecutor(threads) as pool:
        parts = [p for p in pool.map(one_safe, files) if p is not None]
    off, n_root, n_plan = 0, 0, 0
    for z in parts:  # file-local indices -> global
        t, pl = z['tr'], z['plans']
        t['root'] += n_root
        t['cur'] += off
        t['nxt'] += off
        if 'hist' in t:
            t['hist'][t['hist'] >= 0] += off
            pl['hist'][pl['hist'] >= 0] += off
        t['plan'] += n_plan
        pl['root_t'] += n_root
        pl['root_f'] += off
        off, n_root, n_plan = off + z['n'], n_root + z['n_root'], n_plan + z['n_plan']

    def cat(dicts):  # straight into a preallocated tensor, freeing each file's array (no second host copy)
        first = dicts[0]
        out = {}
        for k in list(first):
            x = torch.empty((sum(len(d[k]) for d in dicts), *first[k].shape[1:]),
                            dtype=torch.from_numpy(first[k][:0]).dtype, device=dev)
            i = 0
            for d in dicts:
                a = d.pop(k)
                x[i:i + len(a)] = torch.from_numpy(np.ascontiguousarray(a)).to(dev)
                i += len(a)
            out[k] = x
        return out
    slots = {o: parts[0].get('slots_' + o) for o in PACK}
    sfx = ('_p', '_b') if dense else ('_n', '_s', '_p', '_b')
    g = cat([{k: z.pop(k) for k in ('mario', 'tiles', *(o + s for o in PACK for s in sfx),
                                    *(('frame',) if misc else ()), *(('smisc',) if misc and smisc else ()),
                                    *(('cam',) if misc and cam else ()),
                                    *(('lflags',) if lflags else ()))}
             for z in parts])
    for o, (lo, signed) in PACK.items():
        if dense:
            g[o] = Packed(g.pop(o + '_p'), g.pop(o + '_b'), lo, signed)
        else:
            g[o] = SparsePacked(g.pop(o + '_n'), g.pop(o + '_s'), g.pop(o + '_p'), g.pop(o + '_b'), slots[o], lo,
                                signed)
    g['tr'] = cat([z.pop('tr') for z in parts])
    g['plans'] = cat([z.pop('plans') for z in parts])
    if len(g['tr']['act']) and int(g['tr']['act'].max()) >= PREV_UNKNOWN:
        raise SystemExit(f"data has button {int(g['tr']['act'].max())}: train with --n-act 19")
    if not dense:
        g['plans']['act'], g['plans']['st'] = Wide(g['plans']['act']), Wide(g['plans']['st'])
    return g


def hist_state(g: dict, hist: torch.Tensor) -> dict:
    """(B, K) object frame indices (-1 unknown) -> the model's history inputs 'hsp' (B, K, 12, 7), 'hmar' (B, K, 7)."""
    from smw_obj_model import hist_raw_mar, hist_raw_spr  # noqa: PLC0415
    b, k = hist.shape
    ok = (hist >= 0).reshape(-1)
    ix = hist.clamp(min=0).reshape(-1)
    hsp = hist_raw_spr(g['spr'][ix].long()) * ok[:, None, None]
    hmar = hist_raw_mar(g['mario'][ix].float()) * ok[:, None]
    return {'hsp': hsp.view(b, k, *hsp.shape[1:]), 'hmar': hmar.view(b, k, -1)}


def state(g: dict, cur: torch.Tensor, root: torch.Tensor, sub0: torch.Tensor, move: torch.Tensor,
          prev: torch.Tensor | None = None, hist: torch.Tensor | None = None) -> dict:
    tot = sub0 + move
    dc = torch.div(tot[:, 0], 16, rounding_mode='floor').long()
    dr = torch.div(tot[:, 1], 16, rounding_mode='floor').long()
    return {'mario': g['mario'][cur].float(), 'spr': g['spr'][cur].long(), 'ext': g['ext'][cur].long(),
            'clu': g['clu'][cur].long(), 'bnc': g['bnc'][cur].long(),
            'tiles': shift_tiles(g['tiles'][root].long(), dr, dc), **({} if prev is None else {'prev': prev.long()}),
            **({'frame': g['frame'][cur].long()} if 'frame' in g else {}),
            **({'cam': g['cam'][cur].float()} if 'cam' in g else {}),
            **({'smisc': g['smisc'][cur].long()} if 'smisc' in g else {}),
            **({'lflags': g['lflags'][cur].float()} if 'lflags' in g else {}),
            **(hist_state(g, hist) if hist is not None else {})}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='runs/smw/obj_f0')
    p.add_argument('--out', default='runs/smw/obj_f0/models')
    p.add_argument('--tag', default='owm')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--d', type=int, default=256)
    p.add_argument('--layers', type=int, default=6)
    p.add_argument('--max-files', type=int, default=0)
    p.add_argument('--max-frames', type=int, default=0, help='use files up to this many object frames')
    p.add_argument('--dense-frames', action='store_true', help='old storage (all object slots, int64 indices); '
                   'default: only occupied slots + int32 indices, the same data in ~1/3 of the memory')
    p.add_argument('--extra', default='', help='more training data (comma-separated dirs of *.npz, e.g. on-policy '
                   'recordings of the planner): always used in full; --max-frames fills up with --data files')
    p.add_argument('--test-files', type=int, default=0, help='load only this many held-out files (a fixed random '
                   'subset: GPU memory; the probes use --probe-plans of them). 0 = all (the full --eval)')
    p.add_argument('--test-plans', type=int, default=8000, help='held-out plans imagined for the test line')
    p.add_argument('--arch', default='slots', choices=('slots', 'sparse'), help='slots: a token for every object '
                   'slot (owm1..3); sparse: only present objects + spawn tokens, terrain as a fixed reference')
    p.add_argument('--amp', default='fp16', choices=('fp16', 'bf16'), help='mixed precision of training; bf16 '
                   'needs no loss scaling (no GPU->CPU sync per step)')
    p.add_argument('--compile', action='store_true', help='torch.compile the forward + loss (and its backward)')
    p.add_argument('--conv-search', action='store_true', help='let MIOpen search the conv algorithms')
    p.add_argument('--profile', type=int, default=0, help='profile this many batches (after 20), print the top '
                   'GPU kernels and stop')
    p.add_argument('--seed', type=int, default=0, help='weights init, and with --max-frames the data subset')
    p.add_argument('--dev', default='cuda')
    p.add_argument('--n-act', type=int, default=10, help='buttons of the action input: 10, or 19 for data with the AZ '
                   'teacher\'s full button set (az_wm_collect.py)')
    p.add_argument('--prev-act', action='store_true', help='the previous decision\'s button as input (fresh B press '
                   'starts a jump)')
    p.add_argument('--timer-vals', action='store_true', help='sprite timers as values, not only > 0')
    p.add_argument('--frame-input', action='store_true', help='the frame counter $14 as input (recordings with the '
                   'extra RAM fields only)')
    p.add_argument('--own-motion', action='store_true', help='sprite head predicts corrections to "keeps its speed" '
                   '(smw_obj_model own_motion)')
    p.add_argument('--type-drop', type=float, default=0.0, help='unknown-type embedding: replace sprite types by it '
                   'with this probability in training, always for types seen < --type-min times (smw_obj_model)')
    p.add_argument('--type-min', type=int, default=2000)
    p.add_argument('--tile-class', action='store_true', help='terrain cells get their measured game behaviour class; '
                   'the tile id embedding becomes a correction (smw_obj_model tile_class); with --init: added to the model')
    p.add_argument('--tile-drop', type=float, default=0.1)
    p.add_argument('--tile-min', type=int, default=200, help='--tile-class: ids seen fewer times (cells) get no correction')
    p.add_argument('--hist', type=int, default=0, help='the last N decisions of every sprite slot and of Mario as input '
                   '(smw_obj_model hist; train from scratch)')
    p.add_argument('--cam-input', action='store_true', help='the camera relative to Mario as input and its change as '
                   'output (auto-scrolling screens; recordings with the extra RAM fields; with --init: added)')
    p.add_argument('--prop-add', action='store_true', help='property-byte MLP (zero-init) + type embedding dropped for '
                   'rare types and with --prop-drop (smw_obj_model prop_add); with --init: added to the model')
    p.add_argument('--prop-drop', type=float, default=0.1)
    p.add_argument('--prop-embed', action='store_true', help='sprite identity = MLP of the property bytes + a per-type '
                   'correction starting at zero (smw_obj_model prop_embed)')
    p.add_argument('--corr-wd', type=float, default=0.1, help='--prop-embed: weight decay of the per-type corrections')
    p.add_argument('--spr-misc', action='store_true', help='the 22 extra sprite RAM tables as input (same data)')
    p.add_argument('--misc-data', action='store_true', help='load the extra RAM fields (needed by --frame-input / '
                   '--spr-misc; skips files without them), also for a baseline on the same files')
    p.add_argument('--level-flags', action='store_true', help='the level-wide flags (water level, layer 2) as input')
    p.add_argument('--wide-terrain', action='store_true', help='terrain of a branch start stitched from all its '
                   'recorded frames (32 x 72 tiles around Mario instead of the 22 x 28 window): no unknown tiles ahead')
    p.add_argument('--w-move', type=float, default=1.0, help='weight of Mario\'s movement loss (drift: precise '
                   'positions; a 2 px error costs only ~0.002 at weight 1)')
    p.add_argument('--w-mcont', type=float, default=1.0, help='weight of Mario\'s continuous next state (speeds, '
                   'sub-tile position, P-meter)')
    p.add_argument('--w-spos', type=float, default=1.0, help='weight of the sprites\' position change and speeds '
                   '(also extended / cluster / bounce positions)')
    p.add_argument('--beta', type=float, default=1.0, help='smooth-L1 beta (in tiles) of the position / movement '
                   'losses: smaller = L1-like, stronger pull on pixel-sized errors')
    p.add_argument('--train-on-cpu', action='store_true', help='keep the training set in host memory (all data: ~0.8 KB '
                   'per frame would not fit the GPU); each batch is gathered on the CPU (in a prefetch thread) and copied '
                   'over, val / test stay on the GPU. Not with --rollout')
    p.add_argument('--init', default='', help='start from these weights (.npz), e.g. to fine-tune with --rollout')
    p.add_argument('--rollout', type=float, default=0.0, help='imagined-rollout batches per teacher-forced batch: a pool '
                   'of --batch plans is imagined with the model\'s own predictions (each starts at the real state of a '
                   'random decision), every imagined step trained against what really happened next')
    p.add_argument('--eval', default='', help='only evaluate these weights (.npz) on the held-out set, no training')
    p.add_argument('--sched', default='onecycle', choices=('onecycle', 'const'),
                   help='const: short warm-up, then a constant learning rate (open-ended training with --patience)')
    p.add_argument('--probe-every', type=float, default=0.0, help='every this many epochs: score the imagined held-out '
                   'rollouts on a fixed set of --probe-plans plans, log a curve row (<tag>_curve.jsonl), keep the best '
                   'weights (<tag>_best.npz)')
    p.add_argument('--probe-plans', type=int, default=16000)
    p.add_argument('--log-every', type=int, default=200, help='a status line (progress bar, losses, lr, speed, ETA, '
                   'held-out score) every this many batches')
    p.add_argument('--patience', type=int, default=0, help='stop after this many probes without a better held-out '
                   'Brier@30 (0 = run all --epochs)')
    a = p.parse_args()
    dev = a.dev
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = a.conv_search  # MIOpen: search conv algorithms (the default ran wrw per sample)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    files = sorted(Path(a.data, 'train').glob('*.npz'))
    extra = sorted(f for d in a.extra.split(',') if d for f in Path(d).glob('*.npz') if f.stat().st_size)
    n_extra = sum(int(np.load(f, mmap_mode='r')['obj_mario'].shape[0]) for f in extra)
    if extra:
        print(f'extra data: {len(extra)} files, {n_extra} object frames', flush=True)
    rng = np.random.default_rng(a.seed)  # data subset and val split follow the seed (ensembles: different subsets)
    if a.max_files and len(files) > a.max_files:
        files = sorted(rng.choice(files, a.max_files, replace=False).tolist())
    if a.max_frames:  # a random subset of files up to this many object frames (GPU memory: ~0.8 KB per frame)
        keep, n_fr = [], n_extra
        for f in rng.permutation(files):
            n_fr += int(np.load(f, mmap_mode='r')['obj_mario'].shape[0]) if f.stat().st_size else 0
            keep.append(f)
            if n_fr >= a.max_frames:
                break
        files = sorted(keep)
    files = files + extra
    is_val = rng.random(len(files)) < 0.04
    sets = {'train': [f for f, v in zip(files, is_val) if not v], 'val': [f for f, v in zip(files, is_val) if v],
            'test': sorted(Path(a.data, 'test').glob('*.npz'))}
    if a.test_files and not a.eval and len(sets['test']) > a.test_files:
        sets['test'] = sorted(np.random.default_rng(0).choice(sets['test'], a.test_files, replace=False).tolist())
    if a.eval:
        sets = {'test': sets['test']}
    assert not (a.train_on_cpu and a.rollout), '--rollout needs the training set on the GPU'
    misc = a.misc_data or a.frame_input or a.spr_misc or a.cam_input
    global PREV_UNKNOWN
    PREV_UNKNOWN = json.loads(str(np.load(a.eval or a.init)['kw'])).get('n_act', 10) if (a.eval or a.init) else a.n_act
    G = {k: load(v, 'cpu' if a.train_on_cpu and k == 'train' else dev, 16, a.wide_terrain, misc, a.level_flags,
                 a.spr_misc, a.cam_input, a.hist, a.dense_frames)
         for k, v in sets.items() if v}

    def nbytes(gs):
        return sum(t.nbytes() if isinstance(t, (Packed, SparsePacked, Wide)) else t.numel() * t.element_size()
                   for g in gs for t in [*g.values(), *g['tr'].values(), *g['plans'].values()]
                   if torch.is_tensor(t) or isinstance(t, (Packed, SparsePacked, Wide))) / 1e9
    print(' | '.join(f"{k}: {len(g['tr']['cur'])} transitions, {len(g['plans']['act'])} plans" for k, g in G.items())
          + f" | {nbytes([g for k, g in G.items() if not (a.train_on_cpu and k == 'train')]):.1f} GB on the GPU"
          + (f", {nbytes([G['train']]):.1f} GB in host memory" if a.train_on_cpu else '')
          + f' | loaded in {time.time() - t0:.0f} s', flush=True)

    kw = {'d': a.d, 'layers': a.layers, 'heads': 8, **({'arch': a.arch} if a.arch != 'slots' else {}),
          **({'prev_act': True} if a.prev_act else {}), **({'timer_vals': True} if a.timer_vals else {}),
          **({'frame_input': True} if a.frame_input else {}), **({'spr_misc': True} if a.spr_misc else {}),
          **({'level_flags': True} if a.level_flags else {}), **({'own_motion': True} if a.own_motion else {}),
          **({'type_drop': a.type_drop} if a.type_drop > 0 else {}), **({'prop_embed': True} if a.prop_embed else {}),
          **({'tile_class': True, 'tile_drop': a.tile_drop} if a.tile_class else {}),
          **({'prop_add': True, 'prop_drop': a.prop_drop} if a.prop_add else {}),
          **({'cam_input': True} if a.cam_input else {}), **({'hist': a.hist} if a.hist else {}),
          **({'n_act': a.n_act} if a.n_act != 10 else {})}
    if a.eval or a.init:
        z = np.load(a.eval or a.init)
        kw = json.loads(str(z['kw']))
        add = {**({'tile_class': True, 'tile_drop': a.tile_drop} if a.tile_class and not kw.get('tile_class') else {}),
               **({'prop_add': True, 'prop_drop': a.prop_drop} if a.prop_add and not kw.get('prop_add') else {}),
               **({'cam_input': True} if a.cam_input and not kw.get('cam_input') else {})}
        added = bool(a.init and add)
        if added:  # fine-tune a model without these parts: they start as no-ops
            kw.update(add)
    model = ObjectWorldModel(**kw).to(dev)
    if a.eval or a.init:
        miss = model.load_state_dict({k[2:]: torch.from_numpy(z[k]) for k in z.files if k.startswith('w:')},
                                     strict=not added)
        if added:
            print(f'added to the loaded model: {miss.missing_keys}', flush=True)
    if kw.get('tile_class') and 'train' in G and not a.eval and (not a.init or 'tile_class' in add):
        cnt = torch.bincount(G['train']['tiles'].reshape(-1).long(), minlength=N_TILE)[:N_TILE]
        model.tile_seen.copy_((cnt >= a.tile_min).to(model.tile_seen.device))
        print(f'tile ids: {int((cnt > 0).sum())} in the training maps, {int(model.tile_seen.sum())} seen >= '
              f'{a.tile_min} times (the rest: game class only)', flush=True)
    if a.eval or (a.init and 'prop_add' not in add):
        pass
    elif (kw.get('type_drop', 0) > 0 or kw.get('prop_embed') or kw.get('prop_add')) and 'train' in G:  # types seen at least --type-min times (sprite frames)
        rest = G['train']['spr'].rest  # Packed: columns 0 present, 1 type
        cnt = torch.zeros(256, dtype=torch.long, device=rest.device)
        for c in range(0, len(rest), 1 << 20):
            r = rest[c:c + (1 << 20)]
            cnt += torch.bincount(r[..., 1][r[..., 0] > 0].long(), minlength=256)
        model.type_seen.copy_((cnt >= a.type_min).to(model.type_seen.device))
        print(f'sprite types: {int((cnt > 0).sum())} in the training data, {int(model.type_seen.sum())} seen >= '
              f'{a.type_min} times (the rest -> unknown type)', flush=True)
    groups = [{'params': [q for n_, q in model.named_parameters() if not (kw.get('prop_embed') and n_ == 'spr_type.weight')]}]
    if kw.get('prop_embed'):  # per-type corrections: pulled to zero unless the data keeps them up
        groups.append({'params': [model.spr_type.weight], 'weight_decay': a.corr_wd})
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.01, fused=dev == 'cuda')  # one kernel
    tr = G.get('train', G['test'])['tr']
    n_tr = len(tr['cur'])
    steps = int(a.epochs * (n_tr // a.batch) * (1 + a.rollout))
    if a.sched == 'const':
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 500))
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps + 1, pct_start=0.05)
    amp_dt = torch.bfloat16 if a.amp == 'bf16' else torch.float16
    scaler = torch.amp.GradScaler(enabled=dev == 'cuda' and a.amp == 'fp16')  # bf16 needs no loss scaling (no sync)
    vel_scale = torch.tensor([48.0, 64.0], device=dev)
    sparse = getattr(model, 'arch', 'slots') == 'sparse'

    def host_batch(g: dict, idx: torch.Tensor) -> tuple[dict, dict]:
        """Training set in host memory: the batch's transitions and only the frames / terrain they use, re-indexed
        (cur = 0..B-1, nxt = B..2B-1, root = 0..B-1) and copied to the GPU as a small stand-alone data dict."""
        t = {k: v[idx] for k, v in g['tr'].items()}
        b = len(idx)
        fr = torch.cat([t['cur'], t['nxt']])
        if 'hist' in t:  # the history frames come along (re-indexed after cur and nxt; -1 stays unknown)
            h = t['hist'].reshape(-1)
            fr = torch.cat([fr, h.clamp(min=0)])
            t['hist'] = torch.where(h >= 0, 2 * b + torch.arange(len(h), device=h.device), -1).view(b, -1)
        gb = {k: g[k][fr] for k in ('mario', 'spr', 'ext', 'clu', 'bnc', 'frame', 'cam', 'smisc', 'lflags') if k in g}
        gb['tiles'] = g['tiles'][t['root']]
        t['cur'], t['nxt'], t['root'] = torch.arange(b), torch.arange(b, 2 * b), torch.arange(b)
        if idx.device.type == 'cpu':
            to = lambda d: {k: v.pin_memory().to(dev, non_blocking=True) for k, v in d.items()}  # noqa: E731
            return to(gb), to(t)
        t['cur'], t['nxt'], t['root'] = (torch.arange(lo, lo + b, device=dev) for lo in (0, b, 0))  # no H2D copy
        return gb, t

    def prep(g: dict, idx) -> dict:
        """Everything of a batch that does not depend on the weights: its frames and state, and with the sparse
        architecture its token layout sizes, copied to the host asynchronously (2026-12-12). Prepared one batch ahead,
        the layout's GPU->CPU read waits only for this gather, not for the previous step, so the CPU queues the next
        step while the GPU still runs the previous one (was: a full sync per batch, GPU ~70% busy)."""
        g, t = idx if isinstance(idx, tuple) else host_batch(g, idx)
        s = state(g, t['cur'], t['root'], t['sub0'], t['move'], t['prev'], t.get('hist'))
        p = {'g': g, 't': t, 's': s}
        if sparse:
            p['budget'] = torch.cat([s[k][..., 0] > 0 for k in ('spr', 'ext', 'clu', 'bnc')], 1).sum(1)
            n_tok = p['budget'].long() + 6
            p['sizes'] = torch.stack([n_tok.sum(), n_tok.max()]).to('cpu', non_blocking=True)
            p['ev'] = torch.cuda.Event() if dev == 'cuda' else None
            if p['ev'] is not None:
                p['ev'].record()
        return p

    def run(p: dict) -> tuple[torch.Tensor, dict]:
        lay = None
        if sparse:  # packed token layout from the present objects (sizes read on the host, outside the compiled step)
            if p['ev'] is not None:
                p['ev'].synchronize()
            lay = model.layout(p['budget'], tuple(int(v) for v in p['sizes']))
        return step_fn(p['g'], p['s'], p['t'], p['t']['mmove'].float(), lay)[:2]

    def losses(g: dict, idx) -> tuple[torch.Tensor, dict]:
        """idx: the batch's transitions, or (data, transitions) already gathered by host_batch. The compiled step
        only sees the batch's own frames as plain tensors (the stored frames are Packed)."""
        return run(prep(g, idx))

    def masked_mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Mean of x over the entries where w (same leading shape) is 1, without a GPU->CPU sync (0 if none)."""
        x = x.reshape(*w.shape, -1).mean(-1)
        return (x * w).sum() / w.sum().clamp(min=1)

    def step_loss(g: dict, s: dict, t: dict, mmove_tgt: torch.Tensor, lay: dict | None = None):
        """Loss of one decision from state s (real or imagined) against the real next frame t['nxt']; positions are
        targets relative to s, so from an imagined state they pull the drift back to reality. No GPU->CPU syncs:
        per-object losses are masked means over the present objects, the loss parts are returned as GPU tensors."""
        with torch.autocast('cuda', dtype=amp_dt, enabled=dev == 'cuda'):
            o = model(s, t['act'].long(), lay) if lay is not None else model(s, t['act'].long())
        o = {k: v.float() for k, v in o.items() if k != 'overflow'}
        nm = g['mario'][t['nxt']].float()
        ns, cs = g['spr'][t['nxt']].long(), s['spr']
        l_st = F.cross_entropy(o['status'], t['st'].long())
        l_mv = a.w_move * F.smooth_l1_loss(o['mmove'], mmove_tgt, beta=a.beta)
        l_m = a.w_mcont * F.mse_loss(o['mario'][:, MARIO_CONT], nm[:, MARIO_CONT]) + \
            F.binary_cross_entropy_with_logits(o['mario'][:, MARIO_BIN], nm[:, MARIO_BIN])
        pres = ns[..., 0] > 0
        w = pres.float()
        l_sp = F.binary_cross_entropy_with_logits(o['spr_present'], w)
        dpos = (ns[..., 3:5] - cs[..., 3:5]).float() / 16
        l_sp = l_sp + masked_mean(F.cross_entropy(o['spr_type'].transpose(1, 2), ns[..., 1], reduction='none'), w) \
            + masked_mean(F.cross_entropy(o['spr_status'].transpose(1, 2), ns[..., 2].clamp(0, 15), reduction='none'),
                          w) \
            + a.w_spos * masked_mean(F.smooth_l1_loss(o['spr_own'], dpos + mmove_tgt[:, None], reduction='none',
                                                      beta=a.beta) if 'spr_own' in o else
                                     F.smooth_l1_loss(o['spr_dpos'], dpos, reduction='none', beta=a.beta), w) \
            + a.w_spos * masked_mean(F.smooth_l1_loss(o['spr_vel'], ns[..., 5:7].float() / vel_scale,
                                                      reduction='none', beta=a.beta), w) \
            + masked_mean(F.binary_cross_entropy_with_logits(o['spr_facing'], (ns[..., 7] & 1).float(),
                                                             reduction='none'), w)
        l_sm = 0.0
        i = 0
        for key, n in (('ext', N_EXT), ('clu', N_CLU), ('bnc', N_BOUNCE)):
            nx, cx = g[key][t['nxt']].long(), s[key]
            ob = o['small'][:, i:i + n]
            i += n
            wr = (nx[..., 0] > 0).float()
            l_sm = l_sm + F.binary_cross_entropy_with_logits(ob[..., 0], wr) \
                + masked_mean(F.cross_entropy(ob[..., 1:33].transpose(1, 2), nx[..., 0].clamp(0, 31), reduction='none'),
                              wr) \
                + a.w_spos * masked_mean(F.smooth_l1_loss(ob[..., 33:35], (nx[..., 1:3] - cx[..., 1:3]).float() / 16,
                                                          reduction='none', beta=a.beta), wr)
        total = l_st + l_mv + l_m + l_sp + 0.3 * l_sm
        parts = {'status': l_st, 'move': l_mv, 'mario': l_m, 'sprites': l_sp, 'small': l_sm}
        if 'cam' in o and 'cam' in s:  # camera relative to Mario after the decision (from a real or imagined state)
            l_cam = F.smooth_l1_loss(o['cam'], (g['cam'][t['nxt']].float() - s['cam']) / 16, beta=a.beta)
            total = total + l_cam
        return total, {k: v.detach() for k, v in parts.items()}, o

    step_fn = torch.compile(step_loss, dynamic=True) if a.compile else step_loss

    # ---------------------------------------------------------------- imagined-rollout training (--rollout)
    gt = G.get('train', G['test'])
    if a.rollout:
        n_pl = len(gt['plans']['act'])
        plan_tr = torch.full((n_pl, PLAN + 1), -1, dtype=torch.long, device=dev)  # transition of (plan, decision k)
        plan_tr[gt['tr']['plan'], gt['tr']['k']] = torch.arange(n_tr, device=dev)
    pool: dict = {}

    def pool_new(n: int) -> dict:
        """n pool rows starting at the real state of random transitions (any decision of any plan)."""
        j = torch.randint(n_tr, (n,), device=dev)
        t = {k: v[j] for k, v in gt['tr'].items()}
        s = state(gt, t['cur'], t['root'], t['sub0'], t['move'], t['prev'], t.get('hist'))
        return {'plan': t['plan'], 'k': t['k'], 'sub0': t['sub0'].float(), 'move': t['move'].float(),
                'tiles0': gt['tiles'][t['root']].long(), **{'s_' + k: v for k, v in s.items()}}

    def pool_reset(rows: torch.Tensor) -> None:
        for k, v in pool_new(len(rows)).items():
            if k not in pool:
                pool[k] = torch.zeros((a.batch, *v.shape[1:]), dtype=v.dtype, device=dev)
            pool[k][rows] = v

    def pool_reset_masked(end: torch.Tensor) -> None:
        """Rows where `end` restart at random real states, without a GPU->CPU sync (new starts for all rows are
        drawn, the finished rows take them)."""
        for k, v in pool_new(a.batch).items():
            pool[k] = torch.where(end.view(-1, *([1] * (v.dim() - 1))), v, pool[k])

    step_state_fn = torch.compile(step_state, dynamic=True) if a.compile else step_state

    def rollout_loss() -> tuple[torch.Tensor, dict]:
        """One imagined decision of the pool, through the same compiled loss step as the real batches (the batch's
        next frames gathered into plain tensors, sparse token layout)."""
        if not pool:
            pool_reset(torch.arange(a.batch, device=dev))
        j = plan_tr[pool['plan'], pool['k']]
        t = {k: v[j] for k, v in gt['tr'].items()}
        s = {k[2:]: v for k, v in pool.items() if k.startswith('s_')}
        real_after = t['move'].float() + 16 * t['mmove'].float()  # Mario's real movement after this decision
        gb = {k: gt[k][t['nxt']] for k in ('mario', 'spr', 'ext', 'clu', 'bnc', 'cam') if k in gt}
        tb = {**t, 'nxt': torch.arange(len(j), device=dev)}
        lay = model.layout(torch.cat([s[k][..., 0] > 0 for k in ('spr', 'ext', 'clu', 'bnc')], 1).sum(1)) if sparse \
            else None
        loss, parts, o = step_fn(gb, s, tb, (real_after - pool['move']) / 16, lay)
        with torch.no_grad():
            s2, mv2 = step_state_fn(s, {k: v.detach() for k, v in o.items()}, pool['sub0'], pool['move'],
                                    pool['tiles0'], t['act'].long())
            for k, v in s2.items():
                pool['s_' + k] = v
            pool['move'] = mv2
            pool['k'] = pool['k'] + 1
            nxt = plan_tr[pool['plan'], pool['k'].clamp(max=PLAN)]
            pool_reset_masked((t['st'] != 0) | (pool['k'] >= PLAN) | (nxt < 0))
        return loss, {'r_' + k: v for k, v in parts.items() if k in ('status', 'move', 'sprites')}

    @torch.no_grad()
    def rollout_eval(g: dict, n_plans: int) -> dict:
        """Imagine plans from their branch start with the model's own predictions; score P(dead by k), and the
        drift: after 8 and 30 imagined decisions, Mario's position error and the position error of sprites present in
        both the imagined and the real state (px; only while the real plan is still running)."""
        model.eval()
        pl = g['plans']
        if 'plan_tr' not in g:  # transition of (plan, decision k): the real state after each decision
            g['plan_tr'] = torch.full((len(pl['act']), PLAN + 1), -1, dtype=torch.long, device=dev)
            g['plan_tr'][g['tr']['plan'], g['tr']['k']] = torch.arange(len(g['tr']['cur']), device=dev)
        drift = {f'{q}{k}': [] for q in ('m', 's') for k in (8, 30)}
        # whole branch points (groups of 8 plans) drawn at random over all files, so every level is represented
        # (the first n plans would be the first few files = a few levels in alphabetical order)
        n_grp = len(pl['act']) // N_PLANS
        gsel = torch.randperm(n_grp, generator=torch.Generator().manual_seed(0))[:max(1, n_plans // N_PLANS)].sort().values
        sel = (gsel[:, None] * N_PLANS + torch.arange(N_PLANS)).flatten().to(dev)
        p8, p30, d8, d30, pick, rnd, best = [], [], [], [], [], [], []
        for c in range(0, len(sel), 512):
            ix = sel[c:c + 512]
            root_f, root_t = pl['root_f'][ix], pl['root_t'][ix]
            tiles0 = g['tiles'][root_t].long()
            s = {'mario': g['mario'][root_f].float(), 'spr': g['spr'][root_f].long(), 'ext': g['ext'][root_f].long(),
                 'clu': g['clu'][root_f].long(), 'bnc': g['bnc'][root_f].long(), 'tiles': shift_tiles(tiles0, z0 := torch.zeros(len(ix), dtype=torch.long, device=dev), z0),  # the start window (also from a wide map)
                 'prev': torch.full((len(ix),), PREV_UNKNOWN, dtype=torch.long, device=dev),  # before the branch: unknown
                 **({'frame': g['frame'][root_f].long()} if 'frame' in g else {}),
                 **({'cam': g['cam'][root_f].float()} if 'cam' in g else {}),
                 **({'smisc': g['smisc'][root_f].long()} if 'smisc' in g else {}),
                 **({'lflags': g['lflags'][root_f].float()} if 'lflags' in g else {}),
                 **(hist_state(g, pl['hist'][ix]) if 'hist' in pl else {})}
            sub0 = s['mario'][:, 2:4] * 16
            move = torch.zeros(len(ix), 2, device=dev)
            alive = torch.ones(len(ix), device=dev)  # P(still playing: neither dead nor at a goal / door)
            dead_by = torch.zeros(len(ix), device=dev)
            pdead = torch.zeros(len(ix), PLAN, device=dev)
            for k in range(PLAN):
                with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
                    o = model(s, pl['act'][ix, k])
                o = {kk: v.float() for kk, v in o.items()}
                pr = o['status'].softmax(-1)
                dead_by = dead_by + alive * pr[:, 1]
                alive = alive * pr[:, 0]
                pdead[:, k] = dead_by
                s, move = step_state(s, o, sub0, move, tiles0, pl['act'][ix, k])
                if k + 1 in (8, 30):
                    j = g['plan_tr'][ix, k]
                    ok = j >= 0
                    t = {kk: v[j.clamp(min=0)] for kk, v in g['tr'].items()}
                    real = t['move'].float() + 16 * t['mmove'].float()
                    drift[f'm{k + 1}'].append((move - real).abs().sum(-1)[ok])
                    ns = g['spr'][t['nxt']].long()
                    both = (s['spr'][..., 0] > 0) & (ns[..., 0] > 0) & ok[:, None]
                    drift[f's{k + 1}'].append((s['spr'][..., 3:5] - ns[..., 3:5]).abs().sum(-1).float()[both])
            st = pl['st'][ix]
            dead = (st == 1).float()
            p8.append((pdead[:, 7] - dead[:, 7]) ** 2)
            p30.append((pdead[:, -1] - dead[:, -1]) ** 2)
            d8.append(((pdead[:, 7] > 0.5).float() == dead[:, 7]).float())
            d30.append(((pdead[:, -1] > 0.5).float() == dead[:, -1]).float())
            # plan choice among the 8 plans of a branch point (plans are stored in groups of 8)
            if len(ix) % N_PLANS == 0:
                pdg, dg = pdead[:, -1].view(-1, N_PLANS), dead[:, -1].view(-1, N_PLANS)
                pick.append(dg.gather(1, pdg.argmin(1, keepdim=True))[:, 0])
                rnd.append(dg.mean(1))
                best.append(dg.min(1).values)
        model.train()
        cat = lambda v: float(torch.cat(v).mean())  # noqa: E731
        return {'p8': cat(p8), 'p30': cat(p30), 'd8': cat(d8), 'd30': cat(d30), 'pick': cat(pick), 'rand': cat(rnd),
                'best': cat(best), **{'drift_' + k: cat(v) for k, v in drift.items()}}

    @torch.no_grad()
    def onestep_eval(g: dict) -> dict:
        model.eval()
        n = len(g['tr']['cur'])
        idx = torch.randperm(n, device=dev)[:20000]
        acc_st, err_mv, err_sp = [], [], []
        for c in range(0, len(idx), 2048):
            i = idx[c:c + 2048]
            t = {k: v[i] for k, v in g['tr'].items()}
            s = state(g, t['cur'], t['root'], t['sub0'], t['move'], t['prev'], t.get('hist'))
            with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
                o = model(s, t['act'].long())
            acc_st.append((o['status'].argmax(-1) == t['st']).float())
            err_mv.append((o['mmove'].float() - t['mmove']).abs().sum(-1) * 16)
            ns = g['spr'][t['nxt']].long()
            both = (ns[..., 0] > 0) & (s['spr'][..., 0] > 0)
            if both.any():
                err_sp.append(((o['spr_dpos'].float() * 16 - (ns[..., 3:5] - s['spr'][..., 3:5]).float()).abs()
                               .sum(-1))[both])
        model.train()
        return {'status_acc': float(torch.cat(acc_st).mean()), 'mario_px': float(torch.cat(err_mv).mean()),
                'sprite_px': float(torch.cat(err_sp).mean()) if err_sp else float('nan')}

    def report(name: str, g: dict) -> str:
        r1, r = onestep_eval(g), rollout_eval(g, a.test_plans)
        return (f"   {name}: one step: status acc {r1['status_acc']:.3f}, Mario move err {r1['mario_px']:.1f} px, "
                f"sprite move err {r1['sprite_px']:.1f} px | imagined 30 decisions: dead@8 {r['d8']:.3f} (brier "
                f"{r['p8']:.3f})  dead@30 {r['d30']:.3f} (brier {r['p30']:.3f}) | plan: dead {r['pick']:.3f} (random "
                f"{r['rand']:.3f}, best {r['best']:.3f}) | drift Mario {r['drift_m8']:.1f} / {r['drift_m30']:.1f} px, sprites "
                f"{r['drift_s8']:.1f} / {r['drift_s30']:.1f} px after 8 / 30 decisions")

    def save(path: Path) -> None:
        state_d = {n_: t.detach().float().cpu().numpy() for n_, t in model.state_dict().items()}
        np.savez(path, kw=json.dumps(kw), **{f'w:{k}': v for k, v in state_d.items()})

    print(f'{a.epochs} epochs x {n_tr // a.batch} batches of {a.batch} transitions', flush=True)
    step, curve = 0, []
    if a.eval:
        print(report('test', G['test']), flush=True)
        return
    nb = n_tr // a.batch
    probe_n = max(1, int(a.probe_every * nb)) if a.probe_every else 0
    best_p30, bad, stop, n_probe, last = float('inf'), 0, False, 0, {}
    t_run = time.time()
    curve_f = out / f'{a.tag}_curve.jsonl'
    if probe_n:
        curve_f.unlink(missing_ok=True)

    def probe(ep_frac: float, tot: dict, cnt: dict) -> bool:
        """Held-out learning-curve point; True when training should stop (no gain for --patience probes)."""
        nonlocal best_p30, bad, n_probe, last
        tp = time.time()
        r, r1 = rollout_eval(G['test'], a.probe_plans), onestep_eval(G['test'])
        rv = rollout_eval(G['val'], 4000) if 'val' in G else {'p30': float('nan')}
        better = r['p30'] < best_p30 - 1e-4
        if better:
            best_p30, bad = r['p30'], 0
            save(out / f'{a.tag}_best.npz')
        else:
            bad += 1
        row = {'probe': n_probe, 'epoch': round(ep_frac, 3), 'step': step, 'lr': opt.param_groups[0]['lr'],
               'time': time.strftime('%H:%M:%S'), **{k: round(float(v) / cnt[k], 4) for k, v in tot.items()},
               'test_status_acc': round(r1['status_acc'], 4), 'test_mario_px': round(r1['mario_px'], 2),
               'test_brier8': round(r['p8'], 4), 'test_brier30': round(r['p30'], 4), 'test_pick': round(r['pick'], 4),
               'val_brier30': round(rv['p30'], 4), 'best': better, 'probe_s': round(time.time() - tp),
               **{'test_' + k: round(r[k], 2) for k in r if k.startswith('drift_')}}
        with curve_f.open('a') as f:
            f.write(json.dumps(row) + '\n')
        if n_probe == 0:
            print('\n   PROBE  epoch   time      test: brier@8 brier@30 picked-dies status-acc | drift px: Mario @8 @30, '
                  'sprites @8 @30 | val brier@30', flush=True)
        print(f"\n   PROBE {n_probe:3d} {ep_frac:6.2f}  {row['time']}       {r['p8']:.4f}  {r['p30']:.4f}    "
              f"{r['pick']:.4f}     {r1['status_acc']:.4f}   | {r['drift_m8']:6.1f} {r['drift_m30']:6.1f} {r['drift_s8']:6.1f} "
              f"{r['drift_s30']:6.1f} |  {rv['p30']:.4f}  "
              f"{'* best' if better else f'(no gain {bad}/{a.patience or chr(8734)})'}", flush=True)
        n_probe += 1
        last = {'p30': r['p30'], 'pick': r['pick']}
        return bool(a.patience) and bad >= a.patience

    if probe_n:
        probe(0.0, {}, {})
    prefetch = ThreadPoolExecutor(1) if a.train_on_cpu else None
    for ep in range(a.epochs):
        perm = torch.randperm(n_tr, device='cpu' if a.train_on_cpu else dev)
        if prefetch:
            nxt_b = prefetch.submit(host_batch, G['train'], perm[:a.batch])
        tot, cnt, seen, t_ep, r_due = {}, {}, 0, time.time(), 0.0
        for bi in range(nb):
            if a.profile < 0 and bi == 20:  # timing only (no profiler overhead): -profile batches after warm-up
                torch.cuda.synchronize()
                t_prof = time.perf_counter()
            if a.profile < 0 and bi == 20 - a.profile:
                torch.cuda.synchronize()
                print(f'timing: {(time.perf_counter() - t_prof) * 1e3 / -a.profile:.1f} ms per batch of {a.batch}, '
                      f'GPU peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB', flush=True)
                return
            if a.profile > 0 and bi == 20:  # after warm-up: profile a.profile batches, print the top GPU kernels, stop
                torch.cuda.synchronize()
                prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                          torch.profiler.ProfilerActivity.CUDA])
                prof.start()
                t_prof = time.perf_counter()
            if a.profile > 0 and bi == 20 + a.profile:
                torch.cuda.synchronize()
                wall = (time.perf_counter() - t_prof) * 1e3 / a.profile
                prof.stop()
                gpu = [e for e in prof.key_averages() if e.device_type.name == 'CUDA']
                kern = sum(e.self_device_time_total for e in gpu) / 1e3 / a.profile
                syncs = sum(e.count for e in prof.key_averages() if e.key == 'aten::_local_scalar_dense')
                print(f'profile: {wall:.1f} ms per batch of {a.batch}, GPU kernels {kern:.1f} ms ({kern / wall:.0%} busy), '
                      f'{sum(e.count for e in gpu) / a.profile:.0f} kernels and {syncs / a.profile:.1f} syncs per batch')
                for e in sorted(gpu, key=lambda e: -e.self_device_time_total)[:25]:
                    print(f'  {e.self_device_time_total / 1e3 / a.profile:7.2f} ms {e.count // a.profile:4d}x  {e.key[:100]}')
                return
            if prefetch:  # this batch was gathered while the previous one trained; start gathering the next
                cur_b = nxt_b.result()
                if bi + 1 < nb:
                    nxt_b = prefetch.submit(host_batch, G['train'], perm[(bi + 1) * a.batch:(bi + 2) * a.batch])
                jobs = [lambda cur_b=cur_b: losses(None, cur_b)]
            else:
                if bi == 0:
                    nxt_p = prep(G['train'], perm[:a.batch])
                cur_p = nxt_p
                if bi + 1 < nb:  # queue the next batch's gather before this step (see prep)
                    nxt_p = prep(G['train'], perm[(bi + 1) * a.batch:(bi + 2) * a.batch])
                jobs = [lambda cur_p=cur_p: run(cur_p)]
            r_due += a.rollout
            while r_due >= 1:
                jobs.append(rollout_loss)
                r_due -= 1
            for job in jobs:
                loss, parts = job()
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                if step < steps:
                    sched.step()
                step += 1
                for k, v in parts.items():
                    tot[k] = tot.get(k, 0.0) + v
                    cnt[k] = cnt.get(k, 0) + 1
            seen += 1
            if bi % a.log_every == 0 or bi == nb - 1:
                # one status line: progress, losses (teacher-forced / on imagined states), lr, speed, ETA, held-out score
                done = (bi + 1) / nb
                el = time.time() - t_ep
                rate = (bi + 1) / max(el, 1e-6)
                left = (nb - bi - 1) / rate + (a.epochs - ep - 1) * nb / rate
                bar = '#' * int(20 * done) + '-' * (20 - int(20 * done))
                ab = {'status': 'st', 'move': 'mv', 'mario': 'mar', 'sprites': 'spr', 'small': 'sml'}
                tf = ' '.join(f'{ab.get(k, k)} {float(v) / cnt[k]:.3f}' for k, v in tot.items() if not k.startswith('r_'))
                ro = ' '.join(f'{ab.get(k[2:], k)} {float(v) / cnt[k]:.3f}' for k, v in tot.items()
                              if k.startswith('r_'))
                fmt = lambda x: f'{int(x // 3600)}:{int(x % 3600 // 60):02d}:{int(x % 60):02d}'  # noqa: E731
                ln = (f" ep {ep + done:.2f}/{a.epochs} [{bar}] {100 * done:3.0f}% | loss {tf}"
                      + (f' | imagined {ro}' if ro else '')
                      + f" | lr {opt.param_groups[0]['lr']:.1e} | {rate:.1f} b/s {rate * a.batch * (1 + a.rollout):.0f}"
                      f" tr/s | {fmt(time.time() - t_run)} run, {fmt(left)} left max"
                      + (f" | GPU peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB" if dev == 'cuda' else ''))
                if probe_n:
                    nxt = (probe_n - (bi + 1) % probe_n) / rate
                    ln += (f" | held-out B@30 {last.get('p30', float('nan')):.4f} best {best_p30:.4f} "
                           f"picked-dies {last.get('pick', float('nan')):.3f} no-gain {bad}/{a.patience or '-'}"
                           f" next probe {fmt(nxt)}")
                print(ln, flush=True)
            if probe_n and (bi + 1) % probe_n == 0:
                stop = probe(ep + (bi + 1) / nb, tot, cnt)
                if stop:
                    print(f'   no held-out gain for {a.patience} probes: stopping (best brier@30 {best_p30:.4f})',
                          flush=True)
                    break
        print(flush=True)
        lines = [report(name, G[name]) for name in ('val', 'test') if name in G]
        for ln in lines:
            print(ln, flush=True)
        curve.append({'epoch': ep + 1, **{k: round(float(v) / cnt[k], 4) for k, v in tot.items()}, 'report': lines})
        if stop:
            break
    save(out / f'{a.tag}.npz')
    (out / f'{a.tag}.json').write_text(json.dumps({'args': vars(a), 'curve': curve}, indent=1))
    print(f'saved {out / a.tag}.npz ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
