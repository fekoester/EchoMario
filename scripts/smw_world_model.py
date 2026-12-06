"""World model for real SMW: what happens if Mario plays a given plan of buttons from the current situation?

Input: the last 4 s of play (30 frames at 4-step spacing, data from smw_wm_collect.py) and a plan of 30 buttons
(one per decision, each held 4 steps). One transformer reads 30 context tokens (one per frame: a small CNN over the
22 x 28 grid + Mario's 19 values) and 30 action tokens (button + time slot). Context tokens attend only to the
context, so they do not depend on the plan and are computed once for all plans from the same situation (8 plans per
branch point in training, hundreds when planning). Action token k attends to the context and to the actions 1..k.

Outputs per decision k (from action token k):
  status   3 logits: alive / dead / goal-or-door (absorbing: once dead, dead)
  motion   ground gained (furthest x), Mario's dx and dy since the start, in tiles (16 px)
  frame    (for the stored k only) the predicted grid: per cell a class over the bit patterns seen in the data,
           the sprite speeds, and Mario's 19 values
The frame (predicted from the token and the context's newest frame) is the "world model" part (the physics of the game); status and motion are what a planner needs.

Cells come in as the index of their bit pattern (a codebook built from the data, see smw_wm_train.py) and go through
an embedding table, instead of 13 unpacked floats.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

ROWS, COLS, NSCAL = 22, 28, 19
CELLS = ROWS * COLS
CTX, PLAN = 30, 30
TARGET_K = (1, 2, 3, 4, 6, 8, 12, 16)


class FrameEncoder(nn.Module):
    def __init__(self, n_codes: int, d: int, width: int = 32, emb: int = 16):
        super().__init__()
        self.emb = nn.Embedding(n_codes, emb)
        self.conv = nn.Sequential(
            nn.Conv2d(emb + 2, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(2 * width, 2 * width, 3, stride=2, padding=1), nn.GELU())
        self.proj = nn.Linear(2 * width * ((ROWS + 3) // 4) * ((COLS + 3) // 4) + NSCAL, d)

    def forward(self, code: torch.Tensor, vel: torch.Tensor, sc: torch.Tensor, maps: bool = False):
        """code (n, CELLS) long, vel (n, CELLS, 2) float, sc (n, NSCAL) float -> token (n, d); with maps=True also
        the conv feature map (n, 2 * width, 6, 7) (for the spatial tokens of the newest frame)."""
        x = torch.cat([self.emb(code), vel], -1).reshape(-1, ROWS, COLS, self.emb.embedding_dim + 2)
        f = self.conv(x.permute(0, 3, 1, 2))
        tok = self.proj(torch.cat([f.flatten(1), sc], 1))
        return (tok, f) if maps else tok


class FrameDecoder(nn.Module):
    """Predicts a future frame from an action token and the context's last frame: the token (n, d) is spread over
    the grid and joined with the embedded last frame, then convolutions with one coarser level (receptive field ~15
    cells) work out what changed. Outputs cell class logits (n, CELLS, n_codes), sprite speeds (n, CELLS, 2), scalars (n, NSCAL)."""

    def __init__(self, n_codes: int, d: int, width: int = 32, emb: int = 16):
        super().__init__()
        self.w = width
        self.emb = nn.Embedding(n_codes, emb)
        self.fc = nn.Linear(d, 2 * width * 6 * 7)
        self.up = nn.Sequential(
            nn.GELU(), nn.ConvTranspose2d(2 * width, 2 * width, 4, stride=2, padding=1), nn.GELU(),  # 12 x 14
            nn.ConvTranspose2d(2 * width, width, 4, stride=2, padding=1), nn.GELU())  # 24 x 28
        self.base = nn.Sequential(nn.Conv2d(emb + 2, width, 3, padding=1), nn.GELU())
        c = 2 * width  # (dilated convolutions would be shorter, but PyTorch has no fast kernel for them on ROCm)
        self.mix1 = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.GELU())
        self.down = nn.Sequential(nn.Conv2d(c, c, 3, stride=2, padding=1), nn.GELU(),  # 11 x 14
                                  nn.Conv2d(c, c, 3, padding=1), nn.GELU(),
                                  nn.ConvTranspose2d(c, c, 4, stride=2, padding=1), nn.GELU())  # 22 x 28
        self.out = nn.Sequential(nn.Conv2d(2 * c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, n_codes + 2, 1))
        self.sc = nn.Linear(d, NSCAL)

    def forward(self, h: torch.Tensor, last_code: torch.Tensor, last_vel: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """h (n, d); last_code (n, CELLS) long, last_vel (n, CELLS, 2) float: the context's newest frame."""
        tok = self.up(self.fc(h).reshape(-1, 2 * self.w, 6, 7))[:, :, 1:1 + ROWS]  # crop 24 -> 22 rows
        base = torch.cat([self.emb(last_code), last_vel], -1).reshape(-1, ROWS, COLS, self.emb.embedding_dim + 2)
        x = self.mix1(torch.cat([tok, self.base(base.permute(0, 3, 1, 2))], 1))
        y = self.out(torch.cat([x, self.down(x)], 1))
        y = y.permute(0, 2, 3, 1).reshape(len(h), CELLS, -1)
        return y[..., :-2], y[..., -2:], self.sc(h)


class Block(nn.Module):
    """Pre-norm transformer block over context tokens xc (G, T, d) and action tokens xa (G, P, K, d): context
    tokens attend to the context; action token k attends to the context and to action tokens <= k."""

    def __init__(self, d: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def _split(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        *b, n, _ = x.shape
        q, k, v = self.qkv(x).reshape(*b, n, 3, self.h, -1).unbind(-3)
        return tuple(t.transpose(-2, -3) for t in (q, k, v))  # (..., heads, n, dh)

    def forward(self, xc: torch.Tensor, xa: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g, p, k, d = xa.shape
        qc, kc, vc = self._split(self.ln1(xc))  # (G, h, T, dh)
        qa, ka, va = self._split(self.ln1(xa))  # (G, P, h, K, dh)
        oc = F.scaled_dot_product_attention(qc, kc, vc)
        keys = torch.cat([kc[:, None].expand(g, p, *kc.shape[1:]), ka], -2).flatten(0, 1)
        vals = torch.cat([vc[:, None].expand(g, p, *vc.shape[1:]), va], -2).flatten(0, 1)
        oa = F.scaled_dot_product_attention(qa.flatten(0, 1), keys, vals, attn_mask=mask)
        xc = xc + self.drop(self.out(oc.transpose(1, 2).reshape(g, -1, d)))
        xa = xa + self.drop(self.out(oa.reshape(g, p, self.h, k, -1).transpose(2, 3).reshape(g, p, k, d)))
        return xc + self.drop(self.mlp(self.ln2(xc))), xa + self.drop(self.mlp(self.ln2(xa)))


class WorldModel(nn.Module):
    """spatial=True: besides the 30 frame tokens, the context holds 42 patch tokens of the newest frame (its conv
    feature map, 6 x 7 patches of ~4 x 4 cells, with a learned 2D position), so action tokens can attend to what is
    where around Mario with the same weights everywhere (a frame token mixes all positions through one linear map)."""

    def __init__(self, n_codes: int, n_act: int = 10, d: int = 256, layers: int = 6, heads: int = 8,
                 width: int = 32, dropout: float = 0.0, spatial: bool = False):
        super().__init__()
        self.spatial = spatial
        self.enc = FrameEncoder(n_codes, d, width)
        if spatial:
            self.sp_proj = nn.Linear(2 * width, d)
            self.sp_pos = nn.Parameter(torch.randn(6 * 7, d) * 0.02)
        self.ctx_pos = nn.Parameter(torch.randn(CTX, d) * 0.02)
        self.act = nn.Embedding(n_act, d)
        self.act_pos = nn.Parameter(torch.randn(PLAN, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.status = nn.Linear(d, 3)
        self.motion = nn.Linear(d, 3)  # gain, dx, dy in tiles
        self.dec = FrameDecoder(n_codes, d, width)
        n_ctx = CTX + (42 if spatial else 0)
        mask = torch.ones(PLAN, n_ctx + PLAN, dtype=torch.bool)
        mask[:, n_ctx:] = torch.tril(torch.ones(PLAN, PLAN, dtype=torch.bool))
        self.register_buffer('mask', mask, persistent=False)
        self.n_ctx = n_ctx

    def spatial_tokens(self, fmap: torch.Tensor) -> torch.Tensor:
        """Conv feature maps (G, 2 * width, 6, 7) of the newest frames -> (G, 42, d)."""
        return self.sp_proj(fmap.flatten(2).transpose(1, 2)) + self.sp_pos

    def forward(self, ctx_tokens: torch.Tensor, plans: torch.Tensor, sp: torch.Tensor | None = None) -> torch.Tensor:
        """ctx_tokens (G, CTX, d) (self.enc of the context frames), plans (G, P, K) long, sp (G, 42, d) spatial tokens
        of the newest frame (spatial models) -> hidden (G, P, K, d)."""
        k = plans.shape[-1]
        xc = ctx_tokens + self.ctx_pos
        if self.spatial:
            xc = torch.cat([xc, sp], 1)
        xa = self.act(plans) + self.act_pos[:k]
        mask = self.mask[:k, :self.n_ctx + k]
        for b in self.blocks:
            xc, xa = b(xc, xa, mask)
        return self.ln(xa)

    def heads(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.status(h), self.motion(h)
