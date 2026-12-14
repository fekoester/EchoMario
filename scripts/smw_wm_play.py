#!/usr/bin/env python
"""Plays SMW with the learned world model (smw_world_model.py) as the only "simulator": at every decision it scores
a few hundred candidate plans of 30 buttons inside the model and plays the first button of the best one (model
predictive control). No emulator save / load: a standalone player.

Candidates per decision: sticky random plans (as in the training data), every button held for 4 s, and the previous
decision's best plan shifted by one decision plus mutations of it; then --cem rounds keep the best --elite plans and
mutate them (each decision re-drawn with probability 0.2). Value of a plan: (1 - P(dead)) * ground gained - 20 tiles *
P(dead) + 5 tiles * P(goal / door), all predicted for decision 30 (4 s).

Runs as one process on the GPU (~/venvs/rocm) with --workers emulator processes (smw_wm_env_server.py, .venv); every
round all running episodes send their newest frame, the frames are encoded once (tokens cached per episode), and all
episodes are planned in one batch.

Protocol as smw_transformer_eval.py (held-out levels from --starts, training levels from --train-starts, through doors
and pipes, 3600 steps). Results: <weights stem>.<tag>.play.json.

    PYTHONPATH=scripts ~/venvs/rocm/bin/python scripts/smw_wm_play.py runs/smw/wm_f0/models/wm.npz --workers 15
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import time
import warnings
from collections import deque
from functools import partial
from multiprocessing.connection import Listener, wait
from pathlib import Path

import numpy as np
import rocm_fast  # noqa: F401  (before torch: fast attention on RDNA3)
import torch
from smw_obj_model import N_SLOT
from smw_transformer import TemporalTransformer
from smw_world_model import CTX, PLAN, WorldModel

warnings.filterwarnings('ignore', message='.*attention on Current AMD GPU is still experimental.*')
N_ACT, MOVE = 10, 8


class Student:
    """The imitation student (smw_transformer.py, trained on the lookahead teacher) as a prior for the planner: its
    value per button for the current decision (q: 1 = the teacher's best button, 0 = 2 tiles or more worse). It sees
    the same 30 decision frames (4 steps apart) as the world model; frames come packed and are unpacked on the GPU."""

    def __init__(self, path: str, dev: str):
        z = np.load(path, allow_pickle=True)
        self.model = TemporalTransformer(**json.loads(str(z['kw']))).to(dev).eval()
        self.model.load_state_dict({n[2:]: torch.from_numpy(z[n]) for n in z.files if n.startswith('w:')})
        self.dev = dev
        self.bits = (1 << torch.arange(13, device=dev)).int()
        self.scale = torch.tensor([48.0, 64.0], device=dev)

    @torch.inference_mode()
    def encode(self, frames: list) -> torch.Tensor:
        n = len(frames)
        size = -(-n // 16) * 16
        idx = np.r_[np.arange(n), np.full(size - n, n - 1)]
        pat = torch.from_numpy(np.stack([f[0] for f in frames])[idx].astype(np.int32)).to(self.dev)
        vel = torch.from_numpy(np.stack([f[1] for f in frames])[idx]).to(self.dev).float() / self.scale
        sc = torch.from_numpy(np.stack([f[2] for f in frames])[idx]).to(self.dev).float()
        g = torch.cat([((pat[..., None] & self.bits) > 0).float(), vel], -1)
        return self.model.enc(torch.cat([g.flatten(1), sc], 1))[:n].float()

    @torch.inference_mode()
    def values(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens (G, CTX, d), oldest first -> q (G, N_ACT)."""
        return self.model.from_tokens(tokens).float()


class Planner:
    """path: one world model, or several separated by commas (an ensemble: every plan is judged by all of them;
    P(dead) = mean + risk * spread, ground = mean - risk * spread, so plans the models disagree about look worse)."""

    def __init__(self, path: str, dev: str, n_plans: int, cem: int, elite: int, death_cost: float, goal_bonus: float,
                 seed: int = 0, n_mut: int = 16, risk: float = 1.0):
        self.models, self.luts = [], []
        self.known = np.zeros(1 << 13, bool)
        for pth in path.split(','):
            z = np.load(pth, allow_pickle=True)
            m = WorldModel(**json.loads(str(z['kw']))).to(dev).eval()
            m.load_state_dict({n[2:]: torch.from_numpy(z[n]) for n in z.files if n.startswith('w:')})
            lut = np.zeros(1 << 13, np.uint8)  # cell bit pattern -> code (patterns never seen in training -> empty)
            lut[z['book']] = np.arange(len(z['book']))
            self.models.append(m)
            self.luts.append(lut)
            self.known[z['book']] = True
        self.model, self.risk = self.models[0], risk
        self.dev, self.n_plans, self.cem, self.elite, self.n_mut = dev, n_plans, cem, elite, n_mut
        self.death_cost, self.goal_bonus = death_cost, goal_bonus
        self.gen = torch.Generator(dev).manual_seed(seed)
        self.unknown_cells = 0
        self.prior_w = 0.0
        self.noise: torch.Tensor | None = None  # (G, 1) tiles of random value noise per episode (stall mode)
        self.scale = torch.tensor([48.0, 64.0], device=dev)

    def rand(self, *shape):
        return torch.rand(shape, device=self.dev, generator=self.gen)

    def randint(self, n, *shape):
        return torch.randint(n, shape, device=self.dev, generator=self.gen)

    def sticky(self, g: int, n: int) -> torch.Tensor:
        p = self.randint(MOVE, g, n, PLAN)
        p[..., 0] = torch.where(self.rand(g, n) < 0.15, self.randint(N_ACT, g, n), p[..., 0])
        keep = self.rand(g, n, PLAN) < 0.7
        for k in range(1, PLAN):
            p[..., k] = torch.where(keep[..., k], p[..., k - 1], p[..., k])
        return p

    def structured(self, g: int, n: int) -> torch.Tensor:
        """--struct-cands (2026-12-11, stall_search.py: at stall spots no sticky plan gets past; going left first opens
        ChocolateIsland3, up / down held first L5A): half the plans go left / left-jump for 1-12 decisions, half hold up
        or down for 1-8, then a sticky plan."""
        p = self.sticky(g, n)
        k = torch.arange(PLAN, device=self.dev)
        h = n // 2
        n_left = self.randint(12, g, h, 1) + 1
        left = torch.where(self.rand(g, h, PLAN) < 0.5, 6, 7)  # left, left_jump
        p[:, :h] = torch.where(k < n_left, left, p[:, :h])
        n_ud = self.randint(8, g, n - h, 1) + 1
        ud = 8 + self.randint(2, g, n - h, 1)  # up or down, held
        p[:, h:] = torch.where(k < n_ud, ud.expand(-1, -1, PLAN), p[:, h:])
        return p

    def mutate(self, plans: torch.Tensor, p: float = 0.2) -> torch.Tensor:
        return torch.where(self.rand(*plans.shape) < p, self.randint(MOVE, *plans.shape), plans)

    @torch.inference_mode()
    def encode(self, frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]], maps: bool = False):
        """Packed frames -> tokens (n, models, d); with maps=True also the spatial tokens (n, models, 42, d) (zeros
        for models without them). The batch is padded to a multiple of 16 (fixed conv shapes)."""
        pat = np.stack([f[0] for f in frames])
        self.unknown_cells += int((~self.known[pat]).sum())
        n = len(frames)
        size = -(-n // 16) * 16
        idx = np.r_[np.arange(n), np.full(size - n, n - 1)]
        vel = torch.from_numpy(np.stack([f[1] for f in frames])[idx]).to(self.dev).float() / self.scale
        sc = torch.from_numpy(np.stack([f[2] for f in frames])[idx]).to(self.dev).float()
        out, sps = [], []
        for m, lut in zip(self.models, self.luts):
            code = torch.from_numpy(lut[pat][idx].astype(np.int64)).to(self.dev)
            with torch.autocast(self.dev, dtype=torch.float16, enabled=self.dev == 'cuda'):
                if maps and m.spatial:
                    tok, fmap = m.enc(code, vel, sc, maps=True)
                    sps.append(m.spatial_tokens(fmap[:n]).float())
                else:
                    tok = m.enc(code, vel, sc)
                    sps.append(torch.zeros(n, 42, tok.shape[-1], device=self.dev))
            out.append(tok[:n].float())
        tok = torch.stack(out, 1)
        return (tok, torch.stack(sps, 1)) if maps else tok

    @torch.inference_mode()
    def value(self, ctx: torch.Tensor, plans: torch.Tensor, sp: torch.Tensor | None = None,
              prior: torch.Tensor | None = None, dc: torch.Tensor | None = None
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """ctx (G, CTX, models, d), sp (G, models, 42, d) -> value, P(dead by decision 30), ground (tiles), (G, P).
        prior (G, N_ACT): the student's q for the first button; adds self.prior_w * (q - max q) tiles.
        dc (G, 1): death cost per episode (stall mode), default self.death_cost."""
        prs, gains = [], []
        for i, m in enumerate(self.models):
            with torch.autocast(ctx.device.type, dtype=torch.float16, enabled=ctx.device.type == 'cuda'):
                st, mot = m.heads(m(ctx[:, :, i], plans, None if sp is None else sp[:, i])[..., -1:, :])
            prs.append(st.float().softmax(-1)[..., 0, :])
            gains.append(mot.float()[..., 0, 0])
        pr, gain = torch.stack(prs), torch.stack(gains)
        if len(self.models) > 1:
            pd = (pr[..., 1].mean(0) + self.risk * pr[..., 1].std(0)).clamp(0, 1)
            pg = pr[..., 2].mean(0)
            gain = gain.mean(0) - self.risk * gain.std(0)
        else:
            pd, pg, gain = pr[0, ..., 1], pr[0, ..., 2], gain[0]
        val = (1 - pd) * gain - (self.death_cost if dc is None else dc) * pd + self.goal_bonus * pg
        if self.noise is not None:  # stall mode: random preference among plans (explore when stuck)
            val = val + self.noise * torch.randn(val.shape, device=val.device, generator=self.gen)
        if prior is not None:
            q = prior - prior.max(1, keepdim=True).values
            val = val + self.prior_w * torch.gather(q, 1, plans[..., 0])
        return val, pd, gain

    @torch.inference_mode()
    def plan(self, ctx: torch.Tensor, prev: torch.Tensor, sp: torch.Tensor | None = None,
             prior: torch.Tensor | None = None, dc: torch.Tensor | None = None
             ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """ctx (G, CTX, models, d) tokens, prev (G, PLAN) previous best plans -> best plans (G, PLAN), their predicted
        P(dead) and ground (G,)."""
        g = len(ctx)
        shifted = torch.cat([prev[:, 1:], prev[:, -1:]], 1)[:, None]
        const = torch.arange(N_ACT, device=self.dev)[None, :, None].expand(g, N_ACT, PLAN)
        n_mut = self.n_mut
        cand = torch.cat([shifted, self.mutate(shifted.expand(g, n_mut, PLAN)), const,
                          self.sticky(g, self.n_plans - 1 - n_mut - N_ACT)], 1)
        val, pd, gain = self.value(ctx, cand, sp, prior, dc)
        for _ in range(self.cem):
            top = val.topk(self.elite, 1).indices
            elites = torch.gather(cand, 1, top[..., None].expand(-1, -1, PLAN))
            pick = self.randint(self.elite, g, self.n_plans - self.elite)
            new = self.mutate(torch.gather(elites, 1, pick[..., None].expand(-1, -1, PLAN)))
            cand = torch.cat([elites, new], 1)
            v2, pd2, g2 = self.value(ctx, new, sp, prior, dc)
            val = torch.cat([torch.gather(val, 1, top), v2], 1)
            pd = torch.cat([torch.gather(pd, 1, top), pd2], 1)
            gain = torch.cat([torch.gather(gain, 1, top), g2], 1)
        b = val.argmax(1)
        i = torch.arange(g, device=self.dev)
        return torch.gather(cand, 1, b[:, None, None].expand(-1, 1, PLAN))[:, 0], pd[i, b], gain[i, b]


def obj_step(model, s: dict, act: torch.Tensor, sub0, move, tiles0, alive, dead_by, goal_by, best_x, ovf,
             lay: dict | None = None):
    """One imagined decision of a batch of plans: model prediction, death / goal probabilities accumulated, next state,
    furthest x so far (tiles: ground gained). Sparse models get a fixed packed-token layout lay (per-plan object
    budgets, no GPU->CPU sync); ovf collects whether any plan had more objects than its budget."""
    from smw_obj_model import step_state  # noqa: PLC0415
    o = model(s, act, lay) if lay is not None else model(s, act)
    if 'overflow' in o:
        ovf = ovf | o.pop('overflow')
    o = {kk: v.float() for kk, v in o.items()}
    pr = o['status'].softmax(-1)
    dead_by, goal_by = dead_by + alive * pr[:, 1], goal_by + alive * pr[:, 2]
    alive = alive * pr[:, 0]
    s, move = step_state(s, o, sub0, move, tiles0, act)
    return s, move, alive, dead_by, goal_by, torch.maximum(best_x, move[:, 0] / 16), ovf


class ObjPlanner(Planner):
    """The same model-predictive control, with the object world model (smw_obj_model.py) as the simulator: every
    candidate plan is imagined decision by decision from the current objects (each prediction fed back in).
    Cautious planning against model exploitation (the planner picks the plans the model is most wrong about):
    path = several comma-separated models -> each imagines every plan on its own; the value uses P(dead) mean + risk *
    std and ground mean - risk * std over the models. gain_cap: imagined ground is capped (tiles; real ground over 30
    decisions is at most ~27, the models sometimes imagine 40+)."""

    def __init__(self, path: str, dev: str, n_plans: int, cem: int, elite: int, death_cost: float, goal_bonus: float,
                 seed: int = 0, n_mut: int = 16, risk: float = 1.0, gain_cap: float = 0.0, compile: bool = False,
                 half: bool = True):
        from smw_obj_model import ObjectWorldModel  # noqa: PLC0415
        self.omodels = []
        for w in path.split(','):
            z = np.load(w, allow_pickle=True)
            m = ObjectWorldModel(**json.loads(str(z['kw']))).to(dev).eval()
            m.load_state_dict({n[2:]: torch.from_numpy(z[n]) for n in z.files if n.startswith('w:')})
            self.omodels.append(m)
        self.dev, self.n_plans, self.cem, self.elite, self.n_mut = dev, n_plans, cem, elite, n_mut
        self.death_cost, self.goal_bonus, self.risk, self.gain_cap = death_cost, goal_bonus, risk, gain_cap
        self.gen = torch.Generator(dev).manual_seed(seed)
        self.prior_w, self.noise, self.unknown_cells, self.models = 0.0, None, 0, []
        # compile: one rollout step (model + state update) fused by torch.compile, ~2x faster; the episode batch is
        # padded to 1, 2, 4, 8, ... so each model compiles only a few shapes (cached on disk for later runs)
        self.compile, self.half = compile, half and dev == 'cuda'
        if self.half:  # pure fp16 weights: no per-op casts, half the memory traffic (features computed in fp32)
            for m in self.omodels:
                m.half()
                m.fast = getattr(m, 'arch', 'slots') == 'sparse'  # Triton attention, terrain once per distinct view
        self.step_fn = {id(m): torch.compile(partial(obj_step, m)) if compile else partial(obj_step, m)
                        for m in self.omodels}
        self.overflows = 0  # rollouts redone with a larger object budget (sparse models)
        self.hist_pad = False  # --hist-pad: missing history at an episode's start = copies of the earliest frame
        self.struct_cands = False  # --struct-cands: 16 left-first / up-down-first candidates (structured)
        # unknown territory (2026-12-13, --unk-*): LUTs of object types / tile ids that are rare in what the model has
        # seen; in every imagined decision a plan whose Mario is near one of them dies with probability unk_p (objects)
        # / unk_tile (tiles), on top of the model's own P(dead): "never seen = dangerous" by default
        self.unk: dict | None = None
        self.unk_p, self.unk_tile, self.unk_r = 0.0, 0.0, 24
        self.safe = 0.0  # --safe: choose only among plans with P(dead) <= the lowest + safe
        self.temp = 0.0  # --temp: stochastic choice, P(plan) ~ exp(value / temp) (tiles); 0 = the best plan

    def batch(self, objs: list[dict], hists: list[list[dict]] | None = None) -> dict:
        """Objects of G episodes (smw_objects.extract) -> batched state tensors. hists: per episode the objects of
        its previous decisions (oldest first; models with hist use the last `hist` of them, missing ones = unknown)."""
        def st(k, dt):
            return torch.from_numpy(np.stack([o[k] for o in objs]).astype(dt)).to(self.dev)
        out = {'mario': st('mario', np.float32), 'spr': st('sprites', np.int64), 'ext': st('extended', np.int64),
               'clu': st('cluster', np.int64), 'bnc': st('bounce', np.int64), 'tiles': st('tiles', np.int64)}
        if 'tiles_wide' in objs[0]:  # --wide-terrain: the map the rollouts cut their terrain from
            out['tiles0'] = st('tiles_wide', np.int64)
        if 'misc' in objs[0]:  # the frame counter $14 (models with frame_input; +8 per imagined decision)
            if any(getattr(m, 'frame_input', False) for m in self.omodels):
                out['frame'] = st('misc', np.int64)[:, 3] & 0xFF
            if any(getattr(m, 'cam_input', False) for m in self.omodels):  # camera relative to Mario (px)
                out['cam'] = st('misc', np.float32)[:, 6:8]
            if any(getattr(m, 'spr_misc', False) for m in self.omodels):
                out['smisc'] = st('sprites_misc', np.int64)
        if any(getattr(m, 'level_flags', False) for m in self.omodels):
            out['lflags'] = st('flags', np.float32)
        k = max(getattr(m, 'hist', 0) for m in self.omodels)
        if k:
            from smw_obj_model import HMAR_COLS, HSP_COLS  # noqa: PLC0415
            hsp = np.zeros((len(objs), k, 12, 7), np.float32)
            hmar = np.zeros((len(objs), k, 7), np.float32)
            for i, h in enumerate(hists or [[] for _ in objs]):
                h = list(h)
                if self.hist_pad and len(h) < k:  # episode start: pad with the earliest frame (as if it had been so)
                    h = [h[0] if h else objs[i]] * (k - len(h)) + h
                for j, o in enumerate(h[-k:][::-1]):  # newest last
                    hsp[i, k - 1 - j] = np.asarray(o['sprites'], np.float32)[:, list(HSP_COLS)]
                    hmar[i, k - 1 - j, 0] = 1
                    hmar[i, k - 1 - j, 1:] = np.asarray(o['mario'], np.float32)[list(HMAR_COLS)]
            out['hsp'], out['hmar'] = torch.from_numpy(hsp).to(self.dev), torch.from_numpy(hmar).to(self.dev)
        return out

    @torch.inference_mode()
    def imagine(self, model, ctx: dict, plans: torch.Tensor):
        """One model: plans (G, P, K) imagined from the objects ctx -> P(dead by K), P(goal by K), ground (tiles)."""
        lay = None
        if getattr(model, 'arch', 'slots') == 'sparse':  # per-plan object budget: present at the start + 2
            n0 = torch.cat([ctx[k][..., 0] > 0 for k in ('spr', 'ext', 'clu', 'bnc')], 1).sum(1)
            lay = model.layout((n0 + 2).clamp(max=N_SLOT).repeat_interleave(plans.shape[1]))
        pd, pg, gain, ovf = self._imagine(model, ctx, plans, lay)
        if lay is not None and bool(ovf):  # more objects spawned than a budget: redo exactly with all slots
            self.overflows += 1
            n = len(lay['budget'])
            pd, pg, gain, ovf = self._imagine(model, ctx, plans, model.layout(
                torch.full((n,), N_SLOT, device=self.dev), (n * (N_SLOT + 6), N_SLOT + 6)))
        return pd, pg, gain

    def _imagine(self, model, ctx: dict, plans: torch.Tensor, lay: dict | None):
        g, n_p, k_n = plans.shape
        step = self.step_fn[id(model)]
        s = {k: v.repeat_interleave(n_p, 0) for k, v in ctx.items()}
        acts = plans.reshape(g * n_p, k_n)
        tiles0 = s.pop('tiles0') if 'tiles0' in s else s['tiles']  # wide map (--wide-terrain) or the start window
        sub0 = s['mario'][:, 2:4] * 16
        move = torch.zeros(g * n_p, 2, device=self.dev)
        alive = torch.ones(g * n_p, device=self.dev)
        dead_by, goal_by, best_x = (torch.zeros(g * n_p, device=self.dev) for _ in range(3))
        ovf = torch.zeros((), dtype=torch.bool, device=self.dev)
        start_unk = self.unknown_at_start(s) if self.unk is not None else None
        # fp32 weights: one autocast region for the whole rollout (fp16 weight copies made once, not every step)
        with torch.autocast(self.dev, dtype=torch.float16, enabled=self.dev == 'cuda' and not self.half):
            for k in range(k_n):
                s, move, alive, dead_by, goal_by, best_x, ovf = step(s, acts[:, k].contiguous(), sub0, move, tiles0,
                                                                      alive, dead_by, goal_by, best_x, ovf, lay)
                if self.unk is not None:
                    h = self.hazard(s, move, start_unk)
                    dead_by, alive = dead_by + alive * h, alive * (1 - h)
        return dead_by.view(g, n_p), goal_by.view(g, n_p), best_x.view(g, n_p), ovf

    def unknown_at_start(self, s: dict) -> dict:
        """The rare-type objects of the real start state: sprite slots (B, 12) and positions (B, M, 2) px relative to
        Mario. The model may delete or rename an object it does not know in its rollout; these keep it."""
        u = self.unk
        sp = s['spr']
        slot = (sp[..., 0] > 0) & u['spr'][sp[..., 1].clamp(0, 255)]
        pos, m = [sp[..., 3:5]], [slot]
        for key in ('ext', 'clu'):
            x = s[key]
            pos.append(x[..., 1:3])
            m.append((x[..., 0] > 0) & u[key][x[..., 0].clamp(0, 255)])
        return {'slot': slot, 'pos': torch.cat(pos, 1).float(), 'mask': torch.cat(m, 1)}

    def hazard(self, s: dict, move: torch.Tensor, st: dict) -> torch.Tensor:
        """P(death) in this imagined decision from unknown things near Mario: an object of a rare type within unk_r px
        (imagined sprites / extended / cluster objects of a rare type, the start's rare sprites in their imagined slots,
        or a start rare object where it was at the start, relative to Mario's imagined movement), or a rare tile id in
        the cells around Mario (window rows 10-13, columns 5-7)."""
        u, r = self.unk, self.unk_r
        sp = s['spr']
        near = (sp[..., 0] > 0) & (sp[..., 3].abs() < r) & (sp[..., 4].abs() < r)
        hit = (near & (u['spr'][sp[..., 1].clamp(0, 255)] | st['slot'])).any(1)
        rel = st['pos'] - move[:, None]
        hit = hit | (st['mask'] & (rel.abs() < r).all(-1)).any(1)
        for key in ('ext', 'clu'):
            x = s[key]
            nr = (x[..., 0] > 0) & (x[..., 1].abs() < r) & (x[..., 2].abs() < r)
            hit = hit | (nr & u[key][x[..., 0].clamp(0, 255)]).any(1)
        h = self.unk_p * hit.float()
        if self.unk_tile > 0:
            t = s['tiles'][:, 10:14, 5:8].reshape(len(sp), -1)
            th = u['tile'][t.clamp(0, len(u['tile']) - 1)].any(1)
            h = 1 - (1 - h) * (1 - self.unk_tile * th.float())
        return h

    def choose(self, val: torch.Tensor) -> torch.Tensor:
        """Index of the plan to play per episode: the best, or with --temp a sample ~ exp(value / temp)."""
        if self.temp <= 0:
            return val.argmax(1)
        return torch.multinomial(torch.softmax(val.float() / self.temp, 1), 1, generator=self.gen)[:, 0]

    @torch.inference_mode()
    def value(self, ctx: dict, plans: torch.Tensor, sp=None, prior=None, dc=None):
        """ctx: batched object state (G episodes), plans (G, P, K) -> value, P(dead by K), ground gained (G, P).
        The returned P(dead) and ground are the models' mean (what the audit compares with the real game); the value
        uses the cautious ones."""
        pds, pgs, gains = map(torch.stack, zip(*[self.imagine(m, ctx, plans) for m in self.omodels]))
        pd, pg, gain = pds.mean(0), pgs.mean(0), gains.mean(0)
        pd_v, gain_v = pd, gain
        if len(self.omodels) > 1:
            pd_v = (pd + self.risk * pds.std(0)).clamp(0, 1)
            gain_v = gain - self.risk * gains.std(0)
        if self.gain_cap > 0:
            gain_v = gain_v.clamp(max=self.gain_cap)
        val = (1 - pd_v) * gain_v - (self.death_cost if dc is None else dc) * pd_v + self.goal_bonus * pg
        if self.noise is not None:
            val = val + self.noise * torch.randn(val.shape, device=val.device, generator=self.gen)
        if prior is not None:
            q = prior - prior.max(1, keepdim=True).values
            val = val + self.prior_w * torch.gather(q, 1, plans[..., 0])
        return val, pd, gain

    @torch.inference_mode()
    def plan(self, ctx: dict, prev: torch.Tensor, sp=None, prior=None, dc=None):
        g = len(prev)
        # the button pressed in the last decision (the previous best plan's first; idle at the episode start): models
        # with prev_act need it, a fresh B press starts a jump
        ctx = {**ctx, 'prev': prev[:, 0].long()}
        shifted = torch.cat([prev[:, 1:], prev[:, -1:]], 1)[:, None]
        const = torch.arange(N_ACT, device=self.dev)[None, :, None].expand(g, N_ACT, PLAN)
        n_st = 16 if self.struct_cands else 0
        cand = torch.cat([shifted, self.mutate(shifted.expand(g, self.n_mut, PLAN)), const,
                          self.sticky(g, self.n_plans - 1 - self.n_mut - N_ACT - n_st),
                          *([self.structured(g, n_st)] if n_st else [])], 1)
        val, pd, gain = self.value(ctx, cand, None, prior, dc)
        for _ in range(self.cem):
            top = val.topk(self.elite, 1).indices
            elites = torch.gather(cand, 1, top[..., None].expand(-1, -1, PLAN))
            pick = self.randint(self.elite, g, self.n_plans - self.elite)
            new = self.mutate(torch.gather(elites, 1, pick[..., None].expand(-1, -1, PLAN)))
            cand = torch.cat([elites, new], 1)
            v2, pd2, g2 = self.value(ctx, new, None, prior, dc)
            val = torch.cat([torch.gather(val, 1, top), v2], 1)
            pd = torch.cat([torch.gather(pd, 1, top), pd2], 1)
            gain = torch.cat([torch.gather(gain, 1, top), g2], 1)
        if self.safe > 0:  # --safe: only plans whose P(dead) is within this margin of the safest one
            val = torch.where(pd <= pd.min(1, keepdim=True).values + self.safe, val, torch.full_like(val, -1e9))
        b = self.choose(val)
        i = torch.arange(g, device=self.dev)
        return torch.gather(cand, 1, b[:, None, None].expand(-1, 1, PLAN))[:, 0], pd[i, b], gain[i, b]


    @torch.inference_mode()
    def hybrid(self, ctx: dict, prev: torch.Tensor, cand: torch.Tensor, real: torch.Tensor, modes: list[str],
               novel: torch.Tensor, shortlist: int = 4):
        """Hybrid planning (diagnosis of the gap to the oracle, 2026-12-13): the same candidates (G, N, K), judged by
        the model and in the real game (real (G, N, 2): status 0 alive / 1 dead / 2 goal-or-exit, ground in tiles); each
        episode's mode decides which judgement the value uses:
          M  model only              O  real game only (oracle)
          H1 real death / goal, model ground       H2 model death / goal, real ground
          H3 the model's top `shortlist` plans, the real game picks among them
          H4 real game while a new object / tile (rare in training) is near Mario, model otherwise
        -> chosen index (G,), model P(dead), P(goal), ground (G, N) (for the logs)."""
        ctx = {**ctx, 'prev': prev[:, 0].long()}
        pds, pgs, gains = map(torch.stack, zip(*[self.imagine(m, ctx, cand) for m in self.omodels]))
        pd, pg, gain = pds.mean(0), pgs.mean(0), gains.mean(0)
        gain_m = gain.clamp(max=self.gain_cap) if self.gain_cap > 0 else gain
        st, r_gain = real[..., 0], real[..., 1]
        r_pd, r_pg = (st == 1).float(), (st == 2).float()

        def v(pd_, pg_, g_):
            return (1 - pd_) * g_ - self.death_cost * pd_ + self.goal_bonus * pg_
        v_m, v_r = v(pd, pg, gain_m), v(r_pd, r_pg, r_gain)
        top = v_m.topk(min(shortlist, v_m.shape[1]), 1).indices
        table = {'M': v_m, 'O': v_r, 'H1': v(r_pd, r_pg, gain_m), 'H2': v(pd, pg, r_gain),
                 'H3': torch.full_like(v_m, -1e9).scatter(1, top, torch.gather(v_r, 1, top)),
                 'H4': torch.where(novel[:, None], v_r, v_m)}
        val = torch.stack([table[m][j] for j, m in enumerate(modes)])
        return val.argmax(1), pd, pg, gain


def novelty_rule(train_dir: str, min_frames: int = 2000, min_levels: int = 2, own_dirs: tuple = (),
                 own_frames: int = 300, luts: bool = False):
    """scripts/dev/wm/death_causes.py's rule as a function objs -> bool: a sprite / extended / cluster object within
    64 px of Mario whose type is rare in the fold's training recordings, or a rare tile id in Mario's window."""
    import sys  # noqa: PLC0415
    sys.path.insert(0, str(Path(__file__).parent / 'dev' / 'wm'))
    from death_causes import coverage  # noqa: PLC0415
    cache = Path(os.environ.get('DC_CACHE', '/tmp/claude-1000/death_causes_cache'))
    cache.mkdir(parents=True, exist_ok=True)
    cov = coverage(train_dir, cache)
    rare = {k: (cov[k] < min_frames) | (cov[k + '_lv'] < min_levels) for k in ('spr', 'ext', 'clu', 'tile')}
    for d in own_dirs:  # the agent's own attempts (--record-test): what it has met there often enough is known now
        own = coverage(d, cache) if Path(d).is_dir() and any(Path(d).glob('*.npz')) else None
        if own is not None:
            for k in rare:
                rare[k] = rare[k] & (own[k] < own_frames)

    def novel(o: dict) -> bool:
        sp = np.asarray(o['sprites'], int)
        m = (sp[:, 0] > 0) & (np.abs(sp[:, 3]) < 64) & (np.abs(sp[:, 4]) < 64)
        if rare['spr'][sp[m, 1]].any():
            return True
        for key, arr in (('ext', o['extended']), ('clu', o['cluster'])):
            x = np.asarray(arr, int)
            m = (x[:, 0] > 0) & (np.abs(x[:, 1]) < 64) & (np.abs(x[:, 2]) < 64)
            if rare[key][x[m, 0]].any():
                return True
        tl = np.asarray(o['tiles'], int).ravel()
        return bool(rare['tile'][tl[tl != 0x200]].any())
    return (novel, rare) if luts else novel


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('weights')
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--workers', type=int, default=15)
    p.add_argument('--starts', default='0,20')
    p.add_argument('--train-starts', default='0')
    p.add_argument('--parts', default='test,train')
    p.add_argument('--plans', type=int, default=256)
    p.add_argument('--cem', type=int, default=1)
    p.add_argument('--elite', type=int, default=32)
    p.add_argument('--mutations', type=int, default=16, help='mutated copies of the shifted previous best plan')
    p.add_argument('--risk', type=float, default=1.0, help='ensemble: weight of the models\' disagreement')
    p.add_argument('--wide-terrain', action='store_true', help='--obj: rollouts cut the terrain from the 32 x 72 tile map '
                   'around Mario read from RAM (no unknown tiles ahead; models trained with --wide-terrain)')
    p.add_argument('--compile', action='store_true', help='--obj: torch.compile the rollout step (~2x faster '
                   'planning after a few minutes of compiling on the first run; results differ like fp16 noise)')
    p.add_argument('--fp32', action='store_true', help='--obj: fp32 weights with autocast instead of pure fp16 '
                   '(the default since 12-08; same statistics, faster)')
    p.add_argument('--gain-cap', type=float, default=0.0, help='--obj: cap on imagined ground (tiles; 0 = none)')
    p.add_argument('--death-cost', type=float, default=20.0)
    p.add_argument('--goal-bonus', type=float, default=5.0)
    p.add_argument('--student', default='', help='student weights (smw_transformer_train.py) as a prior on the '
                   'first button: value += --prior * (q - max q) tiles')
    p.add_argument('--prior', type=float, default=4.0)
    p.add_argument('--stall-steps', type=int, default=0, help='stall mode: after this many steps without progress '
                   'the death cost drops to --stall-death-cost (take risks instead of waiting at a false alarm)')
    p.add_argument('--stall-death-cost', type=float, default=5.0)
    p.add_argument('--stall-noise', type=float, default=0.0, help='stall mode: random noise (tiles) on plan values')
    p.add_argument('--max-steps', type=int, default=3600)
    p.add_argument('--tag', default='play')
    p.add_argument('--record', default='', help='on-policy data: play training levels (from random points of the '
                   'teacher runs) and record branches into this folder (smw_wm_collect.py format)')
    p.add_argument('--mutate', action='store_true', help='--record: play mutated training levels (new situations)')
    p.add_argument('--until', default='', help='--record: stop handing out episodes at HH:MM')
    p.add_argument('--env-python', default='.venv/bin/python')
    p.add_argument('--obj', action='store_true', help='weights are an object world model (smw_obj_train.py)')
    p.add_argument('--audit', action='store_true', help='every chosen plan is also played out in a copy of the real '
                   'game: predicted vs real P(dead) / ground of the chosen plans (<out>.audit.json)')
    p.add_argument('--save-snaps', default='', help='folder: every episode saves the emulator state, objects and 8 '
                   'decisions of history every 25th decision (at most 20; scripts/dev/wm/snap_real.py)')
    p.add_argument('--struct-cands', action='store_true', help='--obj: 16 of the candidates go left first or hold '
                   'up / down first (stall spots that no sticky plan passes)')
    p.add_argument('--hist-pad', action='store_true', help='history models: at an episode start, fill the missing '
                   'history with copies of the earliest frame instead of "unknown"')
    p.add_argument('--save-deaths', default='', help='folder: every episode that ends in death saves the emulator '
                   'state, objects and played plan of its last 12 decisions there (scripts/dev/wm/death_audit.py)')
    p.add_argument('--hybrid', type=int, default=0, help='--obj: hybrid diagnosis with this many candidates per '
                   'decision, all played in the real game too (ObjPlanner.hybrid, scripts/dev/wm/hybrid_play.sh)')
    p.add_argument('--modes', default='M,O,H1,H2,H3,H4', help='--hybrid: modes, each plays every held-out episode')
    p.add_argument('--hybrid-runs', type=int, default=1)
    p.add_argument('--only-levels', default='', help='comma-separated levels (tests)')
    p.add_argument('--shortlist', type=int, default=4, help='--hybrid H3: size of the model\'s shortlist')
    p.add_argument('--hybrid-log', default='', help='--hybrid: folder for the per-decision logs (one npz per episode)')
    p.add_argument('--unk-p', type=float, default=0.0, help='--obj: unknown territory: P(death) per imagined decision '
                   'with an object of a rare type within --unk-r px of Mario (rare = in --novel-train, minus what the '
                   'agent met >= 300 frames in --unk-own)')
    p.add_argument('--unk-tile', type=float, default=0.0, help='--obj: the same for rare tile ids around Mario')
    p.add_argument('--unk-r', type=int, default=24)
    p.add_argument('--unk-own', default='', help='comma-separated dirs of the agent\'s own recordings (--record-test)')
    p.add_argument('--unk-luts', default='', help='npz with the rare-type / rare-tile tables (scripts/dev/wm/'
                   'export_unk_luts.py; the pretrained release ships them) instead of computing them from --novel-train')
    p.add_argument('--safe', type=float, default=0.0, help='--obj: choose only among plans whose P(dead) is at most '
                   'the lowest + this')
    p.add_argument('--temp', type=float, default=0.0, help='--obj: stochastic choice, P(plan) ~ exp(value / temp)')
    p.add_argument('--record-test', default='', help='folder: the held-out episodes record their own attempts '
                   '(chosen plan + 7 sticky plans every 2nd decision, real outcomes; smw_wm_collect format)')
    p.add_argument('--novel-train', default='runs/smw/obj_misc/train', help='--hybrid H4: training recordings that '
                   'define which object types / tiles are rare')
    a = p.parse_args()
    dev = 'cuda'
    if a.obj:
        planner = ObjPlanner(a.weights, dev, a.plans, a.cem, a.elite, a.death_cost, a.goal_bonus, n_mut=a.mutations,
                             risk=a.risk, gain_cap=a.gain_cap, compile=a.compile, half=not a.fp32)
    else:
        planner = Planner(a.weights, dev, a.plans, a.cem, a.elite, a.death_cost, a.goal_bonus, n_mut=a.mutations,
                          risk=a.risk)
    planner.prior_w = a.prior
    if a.obj and (a.unk_p > 0 or a.unk_tile > 0):
        if a.unk_luts:
            rare = {k: v.astype(bool) for k, v in np.load(a.unk_luts).items()}
        else:
            _, rare = novelty_rule(a.novel_train, own_dirs=tuple(x for x in a.unk_own.split(',') if x), luts=True)
        planner.unk = {k: torch.from_numpy(v).to(dev) for k, v in rare.items()}
        planner.unk_p, planner.unk_tile, planner.unk_r = a.unk_p, a.unk_tile, a.unk_r
        print('unknown territory: rare sprite types ' + ' '.join(f'{t:02X}' for t in np.flatnonzero(rare['spr'][:256])
              if t) + f"; rare tile ids {int(rare['tile'].sum())}", flush=True)
    if a.obj:
        planner.temp, planner.safe = a.temp, a.safe
    if a.obj:
        planner.hist_pad, planner.struct_cands = a.hist_pad, a.struct_cands
    student = Student(a.student, dev) if a.student else None
    base = Path(a.base)
    m = np.load(base / 'student' / 'meta.npz')
    fold_of = {str(lv): int(f) for lv, f in zip(m['levels'], m['fold'])}  # meta lists one row per sample
    rng = np.random.default_rng(int(time.time()))
    if a.record:
        rec_dir = Path(a.record)
        rec_dir.mkdir(parents=True, exist_ok=True)
        srcs = []
        for f in sorted((base / 'data').glob('iter0_*.npz')):
            z = np.load(f)
            if fold_of[str(z['level'])] != a.fold and len(z['prefix']) == 0 and int(z['mutate']) < 0 \
                    and not float(np.nan_to_num(z['end_fraction'])) and len(z['actions']) > 8:
                srcs.append((str(f), str(z['level']), len(z['actions'])))
        hh, mm = map(int, (a.until or '23:59').split(':'))
        stop_at = time.time() + ((hh * 60 + mm) * 60 - (time.localtime().tm_hour * 3600 + time.localtime().tm_min * 60
                                                         + time.localtime().tm_sec)) % 86400
        run_id = int(time.time()) % 10 ** 6

        train_levels = sorted(lv for lv, f in fold_of.items() if f != a.fold)

        def gen():
            i = 0
            while time.time() < stop_at:
                i += 1
                if a.mutate:  # a mutated training level from its start (no teacher run to start from)
                    lv, seed = train_levels[int(rng.integers(len(train_levels)))], int(rng.integers(1 << 20))
                    yield {'level': lv, 'noop': int(rng.integers(0, 41)), 'part': 'train', 'max_steps': a.max_steps,
                           'mutate': seed, 'seed': int(rng.integers(1 << 30)), 'objects': a.obj, 'wide': a.wide_terrain,
                           'record': str(rec_dir / f'{lv}~opm{run_id}_{i}.npz')}
                    continue
                src, lv, n = srcs[int(rng.integers(len(srcs)))]
                start = 0 if rng.random() < 0.25 else int(rng.integers(0, n - 8)) // 4 * 4
                yield {'level': lv, 'noop': int(rng.integers(0, 41)), 'part': 'train', 'max_steps': a.max_steps,
                       'src': src, 'start': start, 'seed': int(rng.integers(1 << 30)), 'objects': a.obj, 'wide': a.wide_terrain,
                       'record': str(rec_dir / f'{lv}~op{run_id}_{i}.npz')}
        jobs = gen()
        n_jobs = '?'
    else:
        job_list = []
        for lv, f in sorted(fold_of.items()):
            part = 'test' if f == a.fold else 'train'
            if a.only_levels and lv not in a.only_levels.split(','):
                continue
            if part in a.parts.split(','):
                for n in (a.starts if part == 'test' else a.train_starts).split(','):
                    job_list.append({'level': lv, 'noop': int(n), 'part': part, 'max_steps': a.max_steps,
                                     'objects': a.obj, 'wide': a.wide_terrain, 'audit': a.audit,
                                     **({'deaths': str(Path(a.save_deaths) / f'{lv}_{n}_{a.tag}.pkl')}
                                        if a.save_deaths else {}),
                                     **({'snaps': str(Path(a.save_snaps) / f'{lv}_{n}_{a.tag}.pkl')}
                                        if a.save_snaps else {}),
                                     **({'record': str(Path(a.record_test) / f'{lv}~att{n}_{a.tag}.npz'),
                                         'seed': int(rng.integers(1 << 30))} if a.record_test and part == 'test' else {})})
        job_list.sort(key=lambda j: j['part'] != 'test')
        if a.hybrid:  # every episode once per mode and run, interleaved so that partial results stay comparable
            job_list = [{**j, 'hybrid': a.hybrid, 'mode': m, 'run': r, 'seed': 1000003 * r + 7919 * n + 13 * k,
                         **({'deaths': str(Path(a.save_deaths) / f"{j['level']}_{j['noop']}_{a.tag}_{m}_{r}.pkl")}
                            if a.save_deaths else {})}
                        for r in range(a.hybrid_runs) for n, j in enumerate(job_list)
                        for k, m in enumerate(a.modes.split(','))]
        jobs, n_jobs = iter(job_list), len(job_list)
    key = secrets.token_bytes(16)
    # backlog: with the default of 1, a burst of 8 connecting emulators can lose one under load (seen 12-08: the
    # planner waited in accept() for 5 h)
    listener = Listener(('127.0.0.1', 0), authkey=key, backlog=64)
    env = dict(os.environ, PYTHONPATH='scripts', OMP_NUM_THREADS='1')
    n_proc = a.workers if a.record else min(a.workers, n_jobs)
    procs = [subprocess.Popen([a.env_python, '-W', 'ignore', 'scripts/smw_wm_env_server.py',
                               str(listener.address[1]), key.hex(), str(base / 'results.json')], env=env)
             for _ in range(n_proc)]
    pipes = [listener.accept() for _ in procs]
    print(f'{n_jobs} episodes on {len(pipes)} emulator processes; {a.plans} plans x {1 + a.cem} rounds per decision'
          + (f'; recording into {a.record} until {time.strftime("%H:%M", time.localtime(stop_at))}' if a.record else ''),
          flush=True)

    def fresh() -> dict:
        return {'trace': deque(maxlen=8), 'ohist': deque(maxlen=16), 'tokens': deque(maxlen=CTX), 'stok': deque(maxlen=CTX), 'prev': torch.zeros(PLAN, dtype=torch.long, device=dev), 'pred': None}

    if a.record_test:
        Path(a.record_test).mkdir(parents=True, exist_ok=True)
    novel_fn = novelty_rule(a.novel_train) if a.hybrid else None
    hlog = Path(a.hybrid_log) if a.hybrid_log else None
    if hlog:
        hlog.mkdir(parents=True, exist_ok=True)
    out = Path(a.record) / 'play.json' if a.record else Path(a.weights.split(',')[0]).with_suffix(f'.{a.tag}.play.json')
    state: dict[int, dict] = {}
    for i, c in enumerate(pipes):
        j = next(jobs, None)
        c.send(j)
        if j is None:
            continue
        state[i] = fresh()
        state[i]['mode'], state[i]['run'] = j.get('mode'), j.get('run', 0)
    conn_id = {id(c): i for i, c in enumerate(pipes)}
    rows, calib = [], []  # calib: (predicted P(dead), predicted gain, real dead, real gain) of chosen plans
    t0 = time.time()
    decisions, rounds, t_gpu, branches = 0, 0, 0.0, 0
    while state:
        pending = {}
        for c in wait([pipes[i] for i in state]):
            i = conn_id[id(c)]
            kind, *msg = c.recv()
            if kind == 'init':
                for tk in ([] if a.obj else planner.encode(msg[0])):
                    state[i]['tokens'].append(tk)
                if student is not None:
                    for tk in student.encode(msg[0]):
                        state[i]['stok'].append(tk)
            elif kind == 'end':
                r = msg[0]
                if a.hybrid:
                    h = state[i]['hlog']
                    r['decisions'] = len(h['chosen'])
                    r['novel_frac'] = float(np.mean(h['novel'])) if h['novel'] else 0.0
                    if hlog and h['chosen']:
                        np.savez_compressed(
                            hlog / f"{r['mode']}_{r['level']}_{r['noop']}_{a.tag}_{state[i]['run']}.npz",
                            cands=np.stack(h['cands']), real=np.stack(h['real']).astype(np.float16),
                            m_pd=np.stack(h['pd']).astype(np.float16), m_pg=np.stack(h['pg']).astype(np.float16),
                            m_gain=np.stack(h['gain']).astype(np.float16), chosen=np.asarray(h['chosen'], np.uint8),
                            novel=np.asarray(h['novel'], bool), since=np.asarray(h['since'], np.int32),
                            meta=json.dumps({**r, 'run': state[i]['run'], 'shortlist': a.shortlist}))
                rows.append({**r, 'policy': 'wm', 'trace': list(state[i]['trace']),
                             **({'audit': state[i].get('audit', [])} if a.audit else {})})  # last 8 chosen (P(dead), gain)
                branches += r.get('branches', 0)
                cal = np.asarray(calib[-2000:]) if calib else np.zeros((1, 4))
                if a.hybrid:
                    out.write_text(json.dumps(rows, indent=1))  # partial results survive a crash
                print(time.strftime('%H:%M:%S ') + f"{len(rows):4d}/{n_jobs} {r.get('mode', r['part']):5s} {r['level']:18s} "
                      f"prog {r['progress']:.2f} goal {int(r['goal'])} died {int(r['died'])} | {r['steps']} steps, "
                      f"{r['seconds']} s" + (f" | {branches} branches; chosen plans (last 2000): P(dead) "
                                             f"{cal[:, 0].mean():.3f} -> real {cal[:, 2].mean():.3f}, gain "
                                             f"{cal[:, 1].mean():.1f} -> {cal[:, 3].mean():.1f}" if a.record else ''),
                      flush=True)
                j = next(jobs, None)
                c.send(j)
                if j is None:
                    del state[i]
                else:
                    state[i] = fresh()
                    state[i]['mode'], state[i]['run'] = j.get('mode'), j.get('run', 0)
            else:
                frame, outcome, *extra = msg
                state[i]['since'] = extra[0] if extra else 0
                state[i]['objs'] = extra[1] if len(extra) > 1 else None
                if a.hybrid:
                    state[i]['cands'], state[i]['real'] = extra[2], extra[3]
                if outcome is not None and state[i]['pred'] is not None:
                    calib.append((*state[i]['pred'], float(outcome[0] == 1), outcome[1]))
                    state[i].setdefault('audit', []).append((*state[i]['pred'], int(outcome[0]), outcome[1]))
                pending[i] = frame
        if not pending:
            continue
        tg = time.time()
        ids = list(pending)
        if a.obj:
            ctx, sp = planner.batch([state[i]['objs'] for i in ids], [list(state[i]['ohist']) for i in ids]), None
            for i in ids:  # this decision's objects become history for the next ones
                state[i]['ohist'].append(state[i]['objs'])
        else:
            tok, sp = planner.encode([pending[i] for i in ids], maps=True)
            ctx = []
            for j, i in enumerate(ids):
                q = state[i]['tokens']
                q.append(tok[j])
                ctx.append(torch.stack([q[0]] * (CTX - len(q)) + list(q)))
            ctx = torch.stack(ctx)
        prior = None
        if student is not None:
            stok, sctx = student.encode([pending[i] for i in ids]), []
            for j, i in enumerate(ids):
                q = state[i]['stok']
                q.append(stok[j])
                sctx.append(torch.stack([q[0]] * (CTX - len(q)) + list(q)))
            prior = student.values(torch.stack(sctx))
        dc = None
        planner.noise = None
        if a.stall_steps:
            stuck = [state[i]['since'] >= a.stall_steps for i in ids]
            dc = torch.tensor([[a.stall_death_cost if s else a.death_cost] for s in stuck], device=dev)
            planner.noise = torch.tensor([[a.stall_noise if s else 0.0] for s in stuck], device=dev)
        if a.hybrid:
            prev = torch.stack([state[i]['prev'] for i in ids])
            cand = torch.from_numpy(np.stack([state[i]['cands'] for i in ids]).astype(np.int64)).to(dev)
            real = torch.from_numpy(np.stack([state[i]['real'] for i in ids]).astype(np.float32)).to(dev)
            nov = [novel_fn(state[i]['objs']) for i in ids]
            b, mpd, mpg, mgain = planner.hybrid(ctx, prev, cand, real, [state[i]['mode'] for i in ids],
                                                torch.tensor(nov, device=dev), a.shortlist)
            gi = torch.arange(len(ids), device=dev)
            best, pd, gain = cand[gi, b], mpd[gi, b], mgain[gi, b]
            bl, mpd, mpg, mgain = b.tolist(), mpd.cpu().numpy(), mpg.cpu().numpy(), mgain.cpu().numpy()
            for j, i in enumerate(ids):
                h = state[i].setdefault('hlog', {k: [] for k in ('cands', 'real', 'pd', 'pg', 'gain', 'chosen',
                                                                 'novel', 'since')})
                for k, v in (('cands', state[i]['cands']), ('real', state[i]['real']), ('pd', mpd[j]),
                             ('pg', mpg[j]), ('gain', mgain[j]), ('chosen', bl[j]), ('novel', nov[j]),
                             ('since', state[i]['since'])):
                    h[k].append(v)
        else:
            best, pd, gain = planner.plan(ctx, torch.stack([state[i]['prev'] for i in ids]), sp, prior, dc)
        plans, pd, gain = best.tolist(), pd.tolist(), gain.tolist()
        t_gpu += time.time() - tg
        for j, i in enumerate(ids):
            state[i]['prev'] = best[j]
            state[i]['pred'] = (pd[j], gain[j])
            state[i]['trace'].append((round(pd[j], 3), round(gain[j], 1)))
            pipes[i].send(plans[j] if a.record or a.audit or a.hybrid or a.record_test else plans[j][0])
        decisions += len(ids)
        rounds += 1
    for pr in procs:
        pr.wait()
    el = time.time() - t0
    out.write_text(json.dumps(rows, indent=1))
    for m in (a.modes.split(',') if a.hybrid else []):
        r = [x for x in rows if x.get('mode') == m]
        if r:
            print(f"hybrid {m:3s}: prog {np.mean([x['progress'] for x in r]):.3f} goal {np.mean([x['goal'] for x in r]):.3f}"
                  f" died {np.mean([x['died'] for x in r]):.3f} (n {len(r)})", flush=True)
    for part in ('test', 'train'):
        r = [x for x in rows if x['part'] == part]
        if r and not a.record:
            print(f"{part}: wm prog {np.mean([x['progress'] for x in r]):.3f} goal {np.mean([x['goal'] for x in r]):.3f}"
                  f" died {np.mean([x['died'] for x in r]):.3f} (n {len(r)})", flush=True)
    if calib:
        cal = np.asarray(calib)
        print(f'chosen plans ({len(cal)}): predicted P(dead) {cal[:, 0].mean():.3f}, real {cal[:, 2].mean():.3f}; '
              f'predicted gain {cal[:, 1].mean():.1f}, real {cal[:, 3].mean():.1f} tiles', flush=True)
    print(f'{decisions} decisions in {el:.0f} s ({decisions / el:.0f}/s, {rounds} rounds, GPU {t_gpu:.0f} s); '
          f'{planner.unknown_cells} cells with an unknown pattern -> {out}', flush=True)


if __name__ == '__main__':
    main()
