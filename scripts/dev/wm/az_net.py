"""Proposal network for the AlphaZero-style oracle (oracle3.py, 2026-12-12): sees the scene's objects (smw_objects.py)
and proposes the next button (19 = FULL_ACTION_NAMES). It never plays alone: the oracle plays its proposals in a copy
of the real game, and the search result (which first button led to the best real future) is its training target.

Inputs: Mario (24), the 12 sprite slots (type embedding + position / speed / status / the game's property bytes),
extended and cluster objects (type embedding + position), the Map16 tiles around Mario (22 x 28, embedding + 3 convs),
level flags, camera offset, the previous button, stall mode and steps without progress.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

N_BTN = 19
OBS_KEYS = ('mario', 'sprites', 'extended', 'cluster', 'tiles', 'flags', 'misc')


def obs_arrays(o: dict) -> dict:
    """The parts of smw_objects.extract() the network uses, as stored in the self-play files."""
    return {k: np.asarray(o[k]) for k in OBS_KEYS}


def feats(obs: dict, prev, stalled, since) -> dict:
    """Batch of stored observations (arrays with a leading batch axis) -> float / long tensors."""
    spr = np.asarray(obs['sprites'], np.float32)
    s_num = np.concatenate([spr[..., :1], spr[..., 2:3] / 8, spr[..., 3:5] / 128, spr[..., 5:6] / 48,
                            spr[..., 6:7] / 64, spr[..., 7:8], spr[..., 8:14] / 255, spr[..., 14:15] / 15,
                            spr[..., 15:16] / 255, spr[..., 16:19] / 255], -1)  # 18
    ext = np.asarray(obs['extended'], np.float32)
    e_num = np.concatenate([ext[..., 1:3] / 128, ext[..., 3:4] / 48, ext[..., 4:5] / 64], -1)
    clu = np.asarray(obs['cluster'], np.float32)
    misc = np.asarray(obs['misc'], np.float32)
    glob = np.concatenate([np.asarray(obs['mario'], np.float32), np.asarray(obs['flags'], np.float32),
                           misc[..., 6:8] / 256, np.asarray(stalled, np.float32)[..., None],
                           np.minimum(np.asarray(since, np.float32), 900)[..., None] / 300], -1)  # 24 + 2 + 2 + 2
    return {
        'tiles': torch.as_tensor(np.minimum(np.asarray(obs['tiles'], np.int64), 512)),
        's_type': torch.as_tensor(np.asarray(obs['sprites'])[..., 1].astype(np.int64) & 255),
        's_num': torch.as_tensor(s_num), 's_mask': torch.as_tensor(spr[..., 0] > 0),
        'e_type': torch.as_tensor(np.minimum(np.asarray(obs['extended'])[..., 0].astype(np.int64), 31)),
        'e_num': torch.as_tensor(e_num),
        'c_type': torch.as_tensor(np.minimum(np.asarray(obs['cluster'])[..., 0].astype(np.int64), 31)),
        'c_num': torch.as_tensor(clu[..., 1:3] / 128),
        'glob': torch.as_tensor(glob), 'prev': torch.as_tensor(np.asarray(prev, np.int64)),
    }


class PolicyNet(nn.Module):
    def __init__(self, d: int = 256):
        super().__init__()
        self.t_emb = nn.Embedding(513, 8)
        self.conv = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(32 * 6 * 7, 128),
                                  nn.ReLU())
        self.s_emb = nn.Embedding(256, 8)
        self.s_mlp = nn.Sequential(nn.Linear(8 + 18, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.e_emb = nn.Embedding(32, 4)
        self.e_mlp = nn.Sequential(nn.Linear(4 + 4, 32), nn.ReLU())
        self.c_emb = nn.Embedding(32, 4)
        self.c_mlp = nn.Sequential(nn.Linear(4 + 2, 32), nn.ReLU())
        self.p_emb = nn.Embedding(N_BTN, 8)
        self.head = nn.Sequential(nn.Linear(128 + 128 + 32 + 32 + 30 + 8, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(),
                                  nn.Linear(d, N_BTN))

    def forward(self, f: dict) -> torch.Tensor:
        t = self.conv(self.t_emb(f['tiles']).permute(0, 3, 1, 2))
        s = self.s_mlp(torch.cat([self.s_emb(f['s_type']), f['s_num']], -1))
        m = f['s_mask'].unsqueeze(-1).float()
        s = torch.cat([(s * m).sum(1), (s * m - (1 - m) * 1e4).amax(1).clamp(min=0)], -1)
        e = self.e_mlp(torch.cat([self.e_emb(f['e_type']), f['e_num']], -1))
        e = (e * (f['e_type'] > 0).unsqueeze(-1).float()).sum(1)
        c = self.c_mlp(torch.cat([self.c_emb(f['c_type']), f['c_num']], -1))
        c = (c * (f['c_type'] > 0).unsqueeze(-1).float()).sum(1)
        return self.head(torch.cat([t, s, e, c, f['glob'], self.p_emb(f['prev'])], -1))


def load(path: str) -> PolicyNet:
    net = PolicyNet()
    net.load_state_dict(torch.load(path, map_location='cpu'))
    net.eval()
    return net


@torch.no_grad()
def logits_one(net: PolicyNet, o: dict, prev: int, stalled: bool, since: int) -> np.ndarray:
    """One scene (smw_objects.extract dict) -> 19 logits."""
    obs = {k: np.asarray(o[k])[None] for k in OBS_KEYS}
    return net(feats(obs, [prev], [stalled], [since]))[0].numpy()
