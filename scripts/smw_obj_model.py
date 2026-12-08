"""Object-centric world model for real SMW: one decision (a button held 4 steps) at a time, from the scene's objects.

Input (smw_objects.py, all relative to Mario): Mario's state; the 12 sprite slots (type, status, the game's property
bytes, position, speed, facing, timers); 10 extended sprites (projectiles), 20 cluster sprites (Boo rings), 4 bounce
sprites (blocks being hit); the terrain as Map16 tile ids around Mario (22 x 28, as 42 patch tokens); the button.
Every object is a token (empty slots too, so the model can predict spawns into them); one transformer lets every
object attend to every other one, Mario and the terrain.

Output, the change over the decision:
  status    alive / dead / goal-or-door (of Mario, this decision)
  mario     Mario's moved distance (dx, dy in tiles), his next state vector (speeds, flags)
  sprites   per slot: present next, type next, status next, position change relative to Mario (tiles), next speeds,
            facing; the same (present, type, position change) for extended / cluster / bounce sprites
The terrain is not predicted (it is the level, read once): in a rollout it is the starting view shifted by Mario's
predicted movement (cells that come into view from outside the starting window are unknown).

Rollouts (planner): state -> predicted next state -> ... for a whole plan; done by rollout() in batches of plans.
"""
from __future__ import annotations

import math

import torch
from smw_objects import MARIO_DIM, N_BOUNCE, N_CLU, N_EXT, N_SPR
from torch import nn

ROWS, COLS = 22, 28
N_TILE = 0x202  # 0x000-0x1FF Map16 ids, 0x200 outside the level, 0x201 unknown (outside the starting window)
MARIO_FLAGS = list(range(4, MARIO_DIM))  # 0/1 flags (P-meter 19 is a fraction, treated alike)
N_ACT = 10


def fourier(xy: torch.Tensor, n: int = 8) -> torch.Tensor:
    """(..., 2) positions in tiles -> (..., 4n) sin / cos features at scales 1/2 .. 64 tiles."""
    f = 2 ** torch.arange(n, device=xy.device, dtype=xy.dtype) / 64 * math.pi
    a = xy[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


def bits(x: torch.Tensor, n: int = 8) -> torch.Tensor:
    """(...,) int -> (..., n) float bits."""
    return ((x[..., None].long() >> torch.arange(n, device=x.device)) & 1).float()


class ObjectWorldModel(nn.Module):
    def __init__(self, d: int = 256, layers: int = 6, heads: int = 8, width: int = 32, dropout: float = 0.0):
        super().__init__()
        self.d = d
        nf = 32  # fourier features of a position
        self.kind = nn.Embedding(7, d)  # mario, action, sprite, extended, cluster, bounce, terrain
        self.mario = nn.Linear(MARIO_DIM, d)
        self.act = nn.Embedding(N_ACT, d)
        self.spr_type, self.spr_status, self.spr_state = nn.Embedding(256, d), nn.Embedding(16, d), nn.Embedding(256, d)
        self.spr_slot = nn.Embedding(N_SPR, d)
        self.spr_lin = nn.Linear(nf + 4 + 48 + 8 + 3 + 1, d)  # pos, speeds+facing+present, tweakers, blocked, timers
        self.ext_type, self.clu_type, self.bnc_type = nn.Embedding(32, d), nn.Embedding(16, d), nn.Embedding(16, d)
        self.small_lin = nn.Linear(nf + 3, d)  # pos, speeds, present
        self.tile = nn.Embedding(N_TILE, 16)
        self.conv = nn.Sequential(nn.Conv2d(16, width, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(width, 2 * width, 3, stride=2, padding=1), nn.GELU(),
                                  nn.Conv2d(2 * width, 2 * width, 3, stride=2, padding=1), nn.GELU())
        self.tile_proj = nn.Linear(2 * width, d)
        self.tile_pos = nn.Parameter(torch.randn(42, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation='gelu', batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.h_status = nn.Linear(d, 3)
        self.h_mmove = nn.Linear(d, 2)
        self.h_mario = nn.Linear(d, MARIO_DIM)
        # sprites: present, type (256), status (16), dpos (2), speeds (2), facing
        self.h_spr = nn.Linear(d, 1 + 256 + 16 + 2 + 2 + 1)
        self.h_small = nn.Linear(d, 1 + 32 + 2)  # present, type, dpos

    # ------------------------------------------------------------------ tokens
    def tokens(self, s: dict, act: torch.Tensor) -> torch.Tensor:
        """s: state dict of tensors (batch first): mario (B, MARIO_DIM) float, spr (B, 12, 20) long, ext (B, 10, 5),
        clu (B, 20, 3), bnc (B, 4, 3) long (positions in pixels relative to Mario), tiles (B, ROWS, COLS) long;
        act (B,) long -> (B, T, d)."""
        k = self.kind.weight
        b = len(act)
        t_m = (self.mario(s['mario']) + k[0])[:, None]
        t_a = (self.act(act) + k[1])[:, None]
        sp = s['spr']
        pres = sp[..., 0].float()
        pos = sp[..., 3:5].float() / 16
        cont = torch.cat([fourier(pos), sp[..., 5:6].float() / 48, sp[..., 6:7].float() / 64, (sp[..., 7:8] & 1).float(),
                          pres[..., None], bits(sp[..., 8:14]).flatten(-2), bits(sp[..., 14]),
                          (sp[..., 16:19] > 0).float(), (sp[..., 15:16] > 0).float()], -1)
        t_s = (self.spr_lin(cont) + self.spr_type(sp[..., 1].clamp(0, 255)) + self.spr_status(sp[..., 2].clamp(0, 15))
               + self.spr_state(sp[..., 15].clamp(0, 255)) + self.spr_slot.weight + k[2])
        t_s = t_s * pres[..., None] + (self.spr_slot.weight + k[2]) * (1 - pres[..., None])  # empty slot: slot + kind

        def small(x, emb, kind, n_type):
            pr = (x[..., 0] > 0).float()
            spd = x[..., 3:5].float() / 48 if x.shape[-1] >= 5 else torch.zeros_like(x[..., 1:3].float())
            c = torch.cat([fourier(x[..., 1:3].float() / 16), spd[..., :2], pr[..., None]], -1)
            t = self.small_lin(c) + emb(x[..., 0].clamp(0, n_type - 1)) + k[kind]
            return t * pr[..., None] + k[kind] * (1 - pr[..., None])

        t_e = small(s['ext'], self.ext_type, 3, 32)
        t_c = small(s['clu'], self.clu_type, 4, 16)
        t_b = small(s['bnc'], self.bnc_type, 5, 16)
        f = self.conv(self.tile(s['tiles']).permute(0, 3, 1, 2))  # (B, 2w, 6, 7)
        t_t = self.tile_proj(f.flatten(2).transpose(1, 2)) + self.tile_pos + k[6]
        return torch.cat([t_m, t_a, t_s, t_e, t_c, t_b, t_t], 1).reshape(b, -1, self.d)

    def forward(self, s: dict, act: torch.Tensor) -> dict:
        h = self.ln(self.tf(self.tokens(s, act)))
        i = 2
        hs = h[:, i:i + N_SPR]
        i += N_SPR
        hsm = h[:, i:i + N_EXT + N_CLU + N_BOUNCE]
        hm = h[:, 0] + h[:, 1]
        o = self.h_spr(hs)
        return {'status': self.h_status(hm), 'mmove': self.h_mmove(hm), 'mario': self.h_mario(hm),
                'spr_present': o[..., 0], 'spr_type': o[..., 1:257], 'spr_status': o[..., 257:273],
                'spr_dpos': o[..., 273:275], 'spr_vel': o[..., 275:277], 'spr_facing': o[..., 277],
                'small': self.h_small(hsm)}


# ---------------------------------------------------------------------- state update (rollouts)
def shift_tiles(tiles0: torch.Tensor, dr: torch.Tensor, dc: torch.Tensor) -> torch.Tensor:
    """The starting view (B, ROWS, COLS) seen after the view moved by dr / dc whole tiles: out[r, c] =
    tiles0[r + dr, c + dc]; cells from outside the starting view are 0x201 (unknown)."""
    b, dev = len(tiles0), tiles0.device
    r = torch.arange(ROWS, device=dev)[None] + dr[:, None]
    c = torch.arange(COLS, device=dev)[None] + dc[:, None]
    ok = ((r >= 0) & (r < ROWS))[:, :, None] & ((c >= 0) & (c < COLS))[:, None, :]
    out = tiles0[torch.arange(b, device=dev)[:, None, None], r.clamp(0, ROWS - 1)[:, :, None],
                 c.clamp(0, COLS - 1)[:, None, :]]
    return torch.where(ok, out, N_TILE - 1)


@torch.no_grad()
def step_state(s: dict, out: dict, sub0: torch.Tensor, move: torch.Tensor, tiles0: torch.Tensor) -> tuple[dict, torch.Tensor]:
    """Predicted next state from a model output (argmax / thresholds). sub0 (B, 2): Mario's sub-tile position (pixels,
    x then y) at the rollout start, move (B, 2): his total movement so far (pixels). Returns (state, new move)."""
    mv = move + out['mmove'].float() * 16
    mario = out['mario'].float().clone()
    f0 = MARIO_FLAGS[0]  # the flags are the columns f0.. (a slice, not a list index: capturable as a GPU graph)
    mario[:, f0:] = (mario[:, f0:] > 0).float()
    mario[:, 19] = out['mario'][:, 19].float().clamp(0, 1)
    sp = s['spr'].clone()
    pres = out['spr_present'] > 0
    sp[..., 0] = pres.long()
    sp[..., 1] = torch.where(pres, out['spr_type'].argmax(-1), 0)
    sp[..., 2] = torch.where(pres, out['spr_status'].argmax(-1), 0)
    sp[..., 3:5] = sp[..., 3:5] + (out['spr_dpos'].float() * 16).round().long()
    vel = out['spr_vel'].float()  # no tensor built from Python numbers here: keeps the step capturable as a GPU graph
    sp[..., 5] = (vel[..., 0] * 48.0).round().long()
    sp[..., 6] = (vel[..., 1] * 64.0).round().long()
    sp[..., 7] = (out['spr_facing'] > 0).long()
    sp = sp * pres[..., None].long()
    sm = out['small'].float()
    smalls = []
    i = 0
    for key, n in (('ext', N_EXT), ('clu', N_CLU), ('bnc', N_BOUNCE)):
        x = s[key].clone()
        o = sm[:, i:i + n]
        i += n
        pr = o[..., 0] > 0
        x[..., 0] = torch.where(pr, o[..., 1:33].argmax(-1).clamp(min=1), 0)
        x[..., 1:3] = x[..., 1:3] + (o[..., 33:35] * 16).round().long()
        smalls.append(x * pr[..., None].long())
    tot = sub0 + mv
    dc, dr = torch.div(tot[:, 0], 16, rounding_mode='floor').long(), torch.div(tot[:, 1], 16, rounding_mode='floor').long()
    return ({'mario': mario, 'spr': sp, 'ext': smalls[0], 'clu': smalls[1], 'bnc': smalls[2],
             'tiles': shift_tiles(tiles0, dr, dc)}, mv)
