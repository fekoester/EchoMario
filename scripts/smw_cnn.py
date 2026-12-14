"""Small CNN student for real SMW: the v2 tile grid (22 x 28, 15 channels) of the current decision step and of
4 and 8 steps before (motion of Mario, enemies, platforms), plus Mario's 19 state values of the same three
steps -> one value per button (q targets, as the ridge readout). Shared by the GPU trainer (smw_cnn_train.py)
and the closed-loop test (smw_student_v4.py, CPU, one process per episode)."""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn

ROWS, COLS, CH, NSCAL = 22, 28, 15, 19
GRID = ROWS * COLS * CH
OBS = GRID + NSCAL
HIST = (0, 4, 8)  # steps back


class CNN(nn.Module):
    def __init__(self, n_act: int = 10, width: int = 64, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        c = CH * len(HIST)
        self.conv = nn.Sequential(
            nn.Conv2d(c, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1), nn.ReLU())
        flat = 2 * width * ((ROWS + 3) // 4) * ((COLS + 3) // 4)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(flat + NSCAL * len(HIST), hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_act))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, len(HIST), OBS) raw observations, newest first."""
        b = x.shape[0]
        g = x[..., :GRID].reshape(b, len(HIST), ROWS, COLS, CH).permute(0, 1, 4, 2, 3).reshape(b, -1, ROWS, COLS)
        s = x[..., GRID:].reshape(b, -1)
        return self.head(torch.cat([self.conv(g).flatten(1), s], 1))


class CNNPolicy:
    """Student policy for smw_imitation.play (feature mode 'input': f = observation + bias). Weights travel as
    numpy arrays (picklable); the torch model is built in the worker on first use."""

    def __init__(self, state: dict, kw: dict):
        self.state, self.kw, self.model = state, kw, None
        self.hist: deque = deque(maxlen=max(HIST) + 1)

    def reset(self) -> None:
        self.hist.clear()

    def observe(self, f: np.ndarray) -> None:
        self.hist.appendleft(np.asarray(f[:OBS], np.float32))

    def values(self, f: np.ndarray) -> np.ndarray:
        if self.model is None:
            torch.set_num_threads(1)
            self.model = CNN(**self.kw)
            self.model.load_state_dict({k: torch.from_numpy(v) for k, v in self.state.items()})
            self.model.eval()
        h = [self.hist[min(k, len(self.hist) - 1)] for k in HIST]  # at the start: repeat the oldest frame
        with torch.no_grad():
            return self.model(torch.from_numpy(np.stack(h))[None])[0].numpy()
