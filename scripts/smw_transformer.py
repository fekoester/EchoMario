"""Temporal transformer student for real SMW: the last 4 seconds of play as input.

Every 4th step of the last 4 s (30 frames; a step is 2 game frames, so 30 steps per second) is encoded on its
own by a small CNN over the v2 tile grid (22 x 28, 15 channels) plus Mario's 19 state values, giving one token
per frame. A transformer encoder attends over the 30 tokens (with a learned position per time slot) and the
newest token's output gives one value per button (q targets, as the other students).

Shared by the GPU trainer (smw_transformer_train.py) and the closed-loop test (smw_transformer_eval.py, CPU,
one process per episode)."""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn

ROWS, COLS, CH, NSCAL = 22, 28, 15, 19
GRID = ROWS * COLS * CH
OBS = GRID + NSCAL


class FrameEncoder(nn.Module):
    def __init__(self, d: int, width: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(CH, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(2 * width, 2 * width, 3, stride=2, padding=1), nn.GELU())
        flat = 2 * width * ((ROWS + 3) // 4) * ((COLS + 3) // 4)
        self.proj = nn.Linear(flat + NSCAL, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (n, OBS) -> (n, d)."""
        g = x[:, :GRID].reshape(-1, ROWS, COLS, CH).permute(0, 3, 1, 2)
        return self.proj(torch.cat([self.conv(g).flatten(1), x[:, GRID:]], 1))


class TemporalTransformer(nn.Module):
    def __init__(self, n_act: int = 10, d: int = 128, layers: int = 4, heads: int = 4, ctx: int = 30,
                 stride: int = 4, width: int = 32, dropout: float = 0.0):
        super().__init__()
        self.ctx, self.stride = ctx, stride
        self.enc = FrameEncoder(d, width)
        self.pos = nn.Parameter(torch.zeros(ctx, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation='gelu', batch_first=True,
                                           norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_act))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, ctx, OBS) raw observations, oldest first -> (batch, n_act)."""
        b, t, _ = x.shape
        z = self.enc(x.reshape(b * t, -1)).reshape(b, t, -1) + self.pos[None, :t]
        return self.head(self.tf(z)[:, -1])


class TransformerPolicy:
    """Student policy for smw_imitation.play (feature mode 'input'). Weights travel as numpy arrays; the torch
    model is built in the worker on first use. Before 4 s have passed, the oldest frame fills the missing slots
    (as in training, where the context is clamped at the episode start)."""

    def __init__(self, state: dict, kw: dict):
        self.state, self.kw, self.model = state, kw, None
        self.hist: deque = deque(maxlen=(kw['ctx'] - 1) * kw['stride'] + 1)

    def reset(self) -> None:
        self.hist.clear()

    def observe(self, f: np.ndarray) -> None:
        self.hist.appendleft(np.asarray(f[:OBS], np.float32))

    def values(self, f: np.ndarray) -> np.ndarray:
        if self.model is None:
            torch.set_num_threads(1)
            self.model = TemporalTransformer(**self.kw)
            self.model.load_state_dict({k: torch.from_numpy(v) for k, v in self.state.items()})
            self.model.eval()
        c, s = self.kw['ctx'], self.kw['stride']
        frames = [self.hist[min(k * s, len(self.hist) - 1)] for k in reversed(range(c))]
        with torch.no_grad():
            return self.model(torch.from_numpy(np.stack(frames))[None])[0].numpy()
