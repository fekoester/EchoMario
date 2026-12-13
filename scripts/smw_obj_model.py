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

Two architectures (kw 'arch'):
  slots   (owm1..owm3) every slot is a token, empty or not (90 tokens, ~43 of them empty placeholders), the terrain
          patches go through every layer like the objects.
  sparse  only what is there: Mario, the button, the objects actually present (~3 on average, padded to the most in
          the batch and masked), and 4 spawn tokens (one per object kind) that predict what appears in the empty
          slots. The terrain patches are a fixed reference: every layer's attention also looks at them (keys / values),
          but they are not updated and get no MLP. ~12-15 tokens through the layers instead of 90.
Both give the same per-slot outputs, so training targets and rollouts (step_state) are shared.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from smw_objects import MARIO_DIM, N_BOUNCE, N_CLU, N_EXT, N_SPR
from torch import nn

ROWS, COLS = 22, 28
N_TILE = 0x202  # 0x000-0x1FF Map16 ids, 0x200 outside the level, 0x201 unknown (outside the starting window)
MARIO_FLAGS = list(range(4, MARIO_DIM))  # 0/1 flags (P-meter 19 is a fraction, treated alike)
N_ACT = 10
N_SLOT = N_SPR + N_EXT + N_CLU + N_BOUNCE  # 46 object slots
DEDUP_MIN = 512  # planner: terrain deduplicated from this many plans per batch
KERNEL_MIN = 256  # planner: Triton attention kernel from this many plans (below: compiled SDPA path, faster)
SLOT_KIND = [0] * N_SPR + [1] * N_EXT + [2] * N_CLU + [3] * N_BOUNCE
# reservoir (arch 'reservoir'): input size without the frame counter (Mario 24, button 10, previous button 11, 12 sprite
# slots x 128, 34 small slots x 43, 22 x 28 tiles x 4) and the readout's outputs: status 3, Mario's move 2, Mario's next
# state 24, per sprite slot 278 (present, type 256, status 16, own move 2, speeds 2, facing), per small slot 35
RES_U_FIXED = MARIO_DIM + N_ACT + N_ACT + 1 + N_SPR * 128 + (N_EXT + N_CLU + N_BOUNCE) * 43 + ROWS * COLS * 4
RES_OUT = 3 + 2 + MARIO_DIM + N_SPR * 278 + (N_EXT + N_CLU + N_BOUNCE) * 35
RES_MARIO_BIN = [i for i in MARIO_FLAGS if i != 19]
SNAP_SUB = True  # rollouts: Mario's position within his tile from his summed movement (consistent with the terrain
#                   shift) instead of the model's own prediction of it


def fourier(xy: torch.Tensor, n: int = 8) -> torch.Tensor:
    """(..., 2) positions in tiles -> (..., 4n) sin / cos features at scales 1/2 .. 64 tiles."""
    f = 2 ** torch.arange(n, device=xy.device, dtype=xy.dtype) / 64 * math.pi
    a = xy[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


def bits(x: torch.Tensor, n: int = 8) -> torch.Tensor:
    """(...,) int -> (..., n) float bits."""
    return ((x[..., None].long() >> torch.arange(n, device=x.device)) & 1).float()


HSP_COLS = (0, 1, 3, 4, 5, 6, 2)  # history of a sprite slot: present, type, x, y, vx, vy, status (raw)
HMAR_COLS = (0, 1, 8, 9, 12, 11)  # history of Mario: vx, vy (normalised), on ground, in air, swimming, climbing


def hist_raw_spr(spr: torch.Tensor) -> torch.Tensor:
    """(B, 12, 20) sprites -> (B, 12, 7) float: the fields kept in the history ('hsp')."""
    return spr[..., list(HSP_COLS)].float()


def hist_raw_mar(mario: torch.Tensor) -> torch.Tensor:
    """(B, 24) Mario -> (B, 7) float: valid flag + the fields kept in the history ('hmar')."""
    return torch.cat([torch.ones_like(mario[:, :1]), mario[:, list(HMAR_COLS)].float()], 1)


def tile_classes() -> list[int]:
    """Measured game behaviour of every Map16 tile (src/echomario/envs/smw_tiles.py, scripts/smw_tile_probe.py: empty,
    solid, platform, slope, water, climb, hazard, coin) + 8 outside the level + 9 unknown, per tile id 0..N_TILE-1.
    Loaded by path: the echomario package needs the emulator venv."""
    import importlib.util  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415
    f = Path(__file__).resolve().parents[1] / 'src' / 'echomario' / 'envs' / 'smw_tiles.py'
    spec = importlib.util.spec_from_file_location('smw_tiles', f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return list(m.TILE_CLASS) + [8, 9]


@torch.compiler.disable
def tile_lookup(emb: nn.Embedding, tiles: torch.Tensor) -> torch.Tensor:
    """The tile embedding outside torch.compile: compiled, its backward became an atomic scatter over ~300k lookups
    into ~500 rows (75 ms per batch); eager PyTorch sorts the indices first (1.5 ms)."""
    return emb(tiles)


def conv_gemm(seq: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """The terrain conv stack (Conv2d / GELU) as unfold + one matrix product per conv: the same weights and result as
    seq(x). For training: MIOpen computed the conv weight gradient one sample at a time (2 x 512 small GEMMs and
    1024 im2col kernels per batch of 512)."""
    for m in seq:
        if isinstance(m, nn.Conv2d):
            b, _, h, w = x.shape
            kh, kw = m.kernel_size
            ho = (h + 2 * m.padding[0] - kh) // m.stride[0] + 1
            wo = (w + 2 * m.padding[1] - kw) // m.stride[1] + 1
            # all patches as one strided view (Tensor.unfold, no per-sample im2col kernels: F.unfold launches one
            # per sample on ROCm), then one copy and one matrix product for the whole batch
            xp = F.pad(x, (m.padding[1], m.padding[1], m.padding[0], m.padding[0]))
            cols = xp.unfold(2, kh, m.stride[0]).unfold(3, kw, m.stride[1])  # (B, Cin, Ho, Wo, kh, kw)
            cols = cols.permute(0, 2, 3, 1, 4, 5).reshape(b * ho * wo, -1)  # (B * L, Cin * kh * kw)
            y = cols @ m.weight.reshape(m.out_channels, -1).t().to(cols.dtype)
            if m.bias is not None:
                y = y + m.bias.to(y.dtype)
            x = y.view(b, ho, wo, m.out_channels).permute(0, 3, 1, 2)
        else:
            x = m(x)
    return x


def split_attention(q, k, v, tk, tv, mask, dropout: float = 0.0):
    """Attention of q (B, H, L, hd) over two key / value sets, the objects k, v (B, H, L, hd) (mask (B, 1, 1, L) bool:
    which may be attended to) and the terrain tk, tv (B, H, M, hd), without concatenating them: both score blocks
    share one softmax (fp32), then the two weighted sums are added. Same result as attention over the concatenation."""
    scale = q.shape[-1] ** -0.5
    s_o = (q @ k.transpose(-1, -2)).float() * scale
    s_t = (q @ tk.transpose(-1, -2)).float() * scale
    s_o = s_o.masked_fill(~mask, float('-inf'))
    m = torch.maximum(s_o.amax(-1, keepdim=True), s_t.amax(-1, keepdim=True))
    e_o, e_t = (s_o - m).exp(), (s_t - m).exp()
    z = e_o.sum(-1, keepdim=True) + e_t.sum(-1, keepdim=True)
    if dropout:
        e_o, e_t = F.dropout(e_o, dropout), F.dropout(e_t, dropout)
    return ((e_o / z).to(v.dtype) @ v + (e_t / z).to(tv.dtype) @ tv)


class TerrainLayer(nn.Module):
    """Pre-norm transformer layer of the sparse model: the object tokens attend to each other and to the terrain
    patches (keys / values of the terrain, which itself is not updated), then an MLP on the object tokens only."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.split = False  # split_attention instead of SDPA over the concatenated keys / values
        self.n1, self.nt, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, tk: torch.Tensor, tv: torch.Tensor, lay: dict) -> torch.Tensor:
        """x (T, d): the tokens of all rows packed without padding (layout lay: ObjectWorldModel.layout); tk, tv
        (B, heads, M, d / heads) the terrain's keys / values for this layer (ObjectWorldModel.terrain_kv). Norms,
        projections and the MLP run on the packed tokens; only attention uses a per-row grid (B, Lmax): q / k / v are
        scattered into it, attention is masked to the row's valid tokens + its terrain, the result is gathered back."""
        t, d = x.shape
        b, n = lay['b'], lay['lmax']
        hd = d // self.heads
        h = self.n1(x)
        qkv = F.linear(h, torch.cat([self.q.weight, self.kv.weight]), torch.cat([self.q.bias, self.kv.bias]))
        if lay.get('kernel'):  # planner: Triton kernel straight on the packed tokens, terrain by view index
            from obj_attn_kernel import obj_attention  # noqa: PLC0415
            att = obj_attention(qkv, lay['first'], lay['len'], lay['valid'], tk, tv, lay['view'], self.heads,
                                lay['lmax'])
            x = x + self.o(att)
            return x + self.mlp(self.n2(x))
        grid = qkv.new_zeros(b * n, 3 * d).index_copy(0, lay['grid'], qkv).view(b, n, 3, self.heads, hd)
        q, k, v = grid.permute(2, 0, 3, 1, 4)  # each (B, heads, Lmax, hd)
        p_drop = self.dropout if self.training else 0.0
        if self.split:  # no concatenation of keys / values: one softmax over both score blocks
            att = split_attention(q, k, v, tk, tv, lay['mask'], p_drop)
        else:
            mask = torch.cat([lay['mask'], lay['mask'].new_ones(b, 1, 1, tk.shape[2])], -1)
            att = F.scaled_dot_product_attention(q, torch.cat([k, tk], 2), torch.cat([v, tv], 2), attn_mask=mask,
                                                 dropout_p=p_drop)
        att = att.transpose(1, 2).reshape(b * n, d)[lay['grid']]  # back to the packed tokens (T, d)
        x = x + self.o(att)
        return x + self.mlp(self.n2(x))


class ObjectWorldModel(nn.Module):
    def __init__(self, d: int = 256, layers: int = 6, heads: int = 8, width: int = 32, dropout: float = 0.0,
                 arch: str = 'slots', prev_act: bool = False, timer_vals: bool = False, frame_input: bool = False,
                 spr_misc: bool = False, level_flags: bool = False, own_motion: bool = False, type_drop: float = 0.0,
                 prop_embed: bool = False, tile_class: bool = False, tile_drop: float = 0.0,
                 prop_add: bool = False, prop_drop: float = 0.0, cam_input: bool = False, hist: int = 0,
                 res_n: int = 4096, res_ticks: int = 3, res_leak: float = 0.5, res_rho: float = 0.9,
                 res_density: float = 0.01, res_gain: float = 1.0, res_seed: int = 0, n_act: int = N_ACT):
        """prev_act: the previous decision's button is an input (state key 'prev', N_ACT = unknown): SMW starts a jump
        only on a fresh press of B (on the ground with B held: 99% jump after a decision without B, 4% after one with
        B). timer_vals: the sprites' three timers as values (/ 255), not only "> 0". frame_input: the game's frame
        counter $14 (state key 'frame', 8 bits; many sprites act on its phase; +8 per decision in rollouts).
        spr_misc: the 22 extra per-sprite RAM tables (state key 'smisc' (B, 12, 22), bits; held in rollouts).
        level_flags: the level-wide flags (state key 'lflags' (B, 2): water level, interactive layer 2).
        own_motion (2026-12-10): the sprite head predicts corrections, not values: next speed = current speed + output,
        the sprite's own movement in the level = current speed x 8 frames + output, and its movement relative to Mario
        ('spr_dpos', as before) = own movement - Mario's predicted movement (detached). Without it the model predicted
        sprite motion no better than "keeps its speed" (scripts/dev/wm/sprite_onestep.py). Extra output 'spr_own'
        (tiles), trained against the real own movement.
        type_drop (2026-12-10): an "unknown type" embedding (row 256). In training each sprite's type is replaced by it
        with this probability, and always for types rare in the training data (buffer type_seen, set by the trainer),
        so the model learns to predict a sprite from what carries over to new levels (property bytes, speeds, blocked
        bits). 25% of the sprites on the held-out levels have types that are unseen or rare in training. In eval an
        unseen type keeps its own type number in the prediction (the model cannot name it).
        prop_embed (2026-12-10): a sprite's identity = a shared part computed from the game's per-type property bytes
        (tweakers: stompable, hurts, spin-jump only, stays on ledges ...; an MLP) + a per-type correction that starts at
        zero (the trainer gives it extra weight decay, --type-drop drops it, unseen types have none): common behaviour
        is learned from all sprites of a kind, a rare type only learns how it differs.
        tile_class (2026-12-10): a terrain cell = an embedding of the tile's measured game behaviour (tile_classes) + the
        tile id's embedding as a correction; ids rare in the training maps (buffer tile_seen, set by the trainer) get no
        correction, and in training each cell drops it with probability tile_drop. Killer spot LE8: tile 0x029 (empty in
        the game) never occurs in the training maps and was imagined as ground.
        n_act (2026-12-13): buttons of the action input, 10 (ALL_ACTION_NAMES) or 19 (FULL_ACTION_NAMES: the AZ teacher's
        spin jumps, left run, ...); the previous button's 'unknown' value is n_act (old models: 10)."""
        super().__init__()
        self.n_act = n_act
        self.d, self.arch, self.prev_act, self.timer_vals = d, arch, prev_act, timer_vals
        self.frame_input, self.spr_misc, self.level_flags = frame_input, spr_misc, level_flags
        self.own_motion, self.type_drop, self.prop_embed = own_motion, type_drop, prop_embed
        self.tile_class, self.tile_drop = tile_class, tile_drop
        self.prop_add, self.prop_drop = prop_add, prop_drop
        self.cam_input, self.hist = cam_input, hist
        if arch == 'reservoir':  # 2026-12-13: the transformer replaced by a fixed random reservoir + a ridge readout
            assert n_act == N_ACT, 'the reservoir input has 10 buttons'
            self._init_reservoir(res_n, res_ticks, res_leak, res_rho, res_density, res_gain, res_seed)
            return
        if hist:
            self.hist_spr, self.hist_mar = nn.Linear(hist * 7, d), nn.Linear(hist * 7, d)
        if cam_input:
            self.cam_lin, self.h_cam = nn.Linear(2, d), nn.Linear(d, 2)
            for m_ in (self.cam_lin, self.h_cam):
                nn.init.zeros_(m_.weight)
                nn.init.zeros_(m_.bias)
        assert not (prop_add and (prop_embed or type_drop > 0)), 'prop_add replaces prop_embed / type_drop'
        nf = 32  # fourier features of a position
        self.kind = nn.Embedding(7, d)  # mario, action, sprite, extended, cluster, bounce, terrain
        self.mario = nn.Linear(MARIO_DIM, d)
        self.act = nn.Embedding(n_act, d)
        if prev_act:
            self.prev = nn.Embedding(n_act + 1, d)  # previous button, n_act = unknown (a plan's first decision in data)
        if frame_input:
            self.frame_lin = nn.Linear(8, d)  # bits of the frame counter, added to the button token
        if level_flags:
            self.lflag_lin = nn.Linear(2, d)  # water level / layer 2, added to the Mario token
        self.spr_type, self.spr_status, self.spr_state = nn.Embedding(256, d), nn.Embedding(16, d), nn.Embedding(256, d)
        if type_drop > 0 or prop_embed:  # row 256: unknown type; type_seen: types common enough in the training data
            self.spr_type = nn.Embedding(257, d, padding_idx=256 if prop_embed else None)
            self.register_buffer('type_seen', torch.ones(256, dtype=torch.bool))
        if prop_add:
            self.register_buffer('type_seen', torch.ones(256, dtype=torch.bool))
            self.prop_mlp = nn.Sequential(nn.Linear(48, d), nn.GELU(), nn.Linear(d, d))
            nn.init.zeros_(self.prop_mlp[2].weight)
            nn.init.zeros_(self.prop_mlp[2].bias)
        if prop_embed:  # the type embedding is only a correction: starts at zero; the shared part comes from tweakers
            nn.init.zeros_(self.spr_type.weight)
            self.prop_mlp = nn.Sequential(nn.Linear(48, d), nn.GELU(), nn.Linear(d, d))
        self.spr_slot = nn.Embedding(N_SPR, d)
        self.spr_lin = nn.Linear(nf + 4 + 48 + 8 + 3 + 1 + 3 * timer_vals + 22 * 8 * spr_misc, d)  # pos, speeds+facing+present,
        #                                                                         tweakers, blocked, timers, state
        self.ext_type, self.clu_type, self.bnc_type = nn.Embedding(32, d), nn.Embedding(16, d), nn.Embedding(16, d)
        self.small_lin = nn.Linear(nf + 3, d)  # pos, speeds, present
        self.tile = nn.Embedding(N_TILE, 16)
        if tile_class:
            self.tile_cls = nn.Embedding(10, 16)
            nn.init.zeros_(self.tile_cls.weight)  # added to a trained model (fine-tuning): starts as a no-op
            self.register_buffer('tile_cls_of', torch.tensor(tile_classes(), dtype=torch.long), persistent=False)
            self.register_buffer('tile_seen', torch.ones(N_TILE, dtype=torch.bool))
        self.conv = nn.Sequential(nn.Conv2d(16, width, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(width, 2 * width, 3, stride=2, padding=1), nn.GELU(),
                                  nn.Conv2d(2 * width, 2 * width, 3, stride=2, padding=1), nn.GELU())
        self.tile_proj = nn.Linear(2 * width, d)
        self.tile_pos = nn.Parameter(torch.randn(42, d) * 0.02)
        if arch == 'slots':
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation='gelu', batch_first=True,
                                               norm_first=True)
            self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        else:  # sparse
            self.blocks = nn.ModuleList(TerrainLayer(d, heads, dropout) for _ in range(layers))
            self.spawn = nn.Embedding(4, d)  # one spawn token per object kind (sprite, extended, cluster, bounce)
            self.slot = nn.Embedding(N_SLOT, d)  # which slot an empty-slot prediction is for
            self.spawn_dec = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            self.register_buffer('slot_kind', torch.tensor(SLOT_KIND), persistent=False)
            # 64-bit random hash of a terrain view (22 x 28 tile ids): plans with equal views share the terrain work
            self.register_buffer('tile_hash', torch.randint(-2 ** 62, 2 ** 62, (ROWS * COLS,),
                                                            generator=torch.Generator().manual_seed(0)),
                                 persistent=False)
        self.fast = False  # planner (inference, fp16, GPU): Triton attention kernel + terrain once per distinct view
        self.ln = nn.LayerNorm(d)
        self.h_status = nn.Linear(d, 3)
        self.h_mmove = nn.Linear(d, 2)
        self.h_mario = nn.Linear(d, MARIO_DIM)
        # sprites: present, type (256), status (16), dpos (2), speeds (2), facing
        self.h_spr = nn.Linear(d, 1 + 256 + 16 + 2 + 2 + 1)
        self.h_small = nn.Linear(d, 1 + 32 + 2)  # present, type, dpos

    # ------------------------------------------------------------------ tokens
    def terrain_tokens(self, tiles: torch.Tensor) -> torch.Tensor:
        """Terrain view (B, ROWS, COLS) tile ids -> 42 patch tokens (B, 42, d)."""
        x = tile_lookup(self.tile, tiles)
        if self.tile_class:
            keep = self.tile_seen[tiles]
            if self.training and self.tile_drop > 0:
                keep = keep & (torch.rand(tiles.shape, device=tiles.device) >= self.tile_drop)
            x = x * keep[..., None].to(x.dtype) + tile_lookup(self.tile_cls, self.tile_cls_of[tiles])
        x = x.permute(0, 3, 1, 2)
        f = conv_gemm(self.conv, x) if self.training else self.conv(x)  # (B, 2w, 6, 7)
        return self.tile_proj(f.flatten(2).transpose(1, 2)) + self.tile_pos + self.kind.weight[6]

    def parts(self, s: dict, act: torch.Tensor, terrain: bool = True):
        """s: state dict of tensors (batch first): mario (B, MARIO_DIM) float, spr (B, 12, 20) long, ext (B, 10, 5),
        clu (B, 20, 3), bnc (B, 4, 3) long (positions in pixels relative to Mario), tiles (B, ROWS, COLS) long;
        act (B,) long -> Mario token (B, 1, d), button token (B, 1, d), slot tokens (B, 46, d), terrain (B, 42, d)."""
        k = self.kind.weight
        wdt = k.dtype  # fp32 (training, autocast) or fp16 (planner): features are computed in fp32, then cast
        t_m = self.mario(s['mario'].to(wdt)) + k[0]
        if self.hist:  # missing history (callers without it) = unknown: zeros
            hm = s['hmar'] if 'hmar' in s else t_m.new_zeros(len(t_m), self.hist, 7)
            t_m = t_m + self.hist_mar(hm.flatten(1).to(wdt))
        if self.cam_input:
            t_m = t_m + self.cam_lin((s['cam'].float() / 128).to(wdt))
        if self.level_flags:
            t_m = t_m + self.lflag_lin(s['lflags'].to(wdt))
        t_m = t_m[:, None]
        t_a = self.act(act) + k[1]
        if self.prev_act:
            prev = s['prev'] if 'prev' in s else torch.full_like(act, self.n_act)
            t_a = t_a + self.prev(prev)
        if self.frame_input:
            t_a = t_a + self.frame_lin(bits(s['frame']).to(wdt))
        t_a = t_a[:, None]
        sp = s['spr']
        pres = sp[..., 0].to(wdt)
        pos = sp[..., 3:5].float() / 16
        cont = torch.cat([fourier(pos), sp[..., 5:6].float() / 48, sp[..., 6:7].float() / 64, (sp[..., 7:8] & 1).float(),
                          pres[..., None], bits(sp[..., 8:14]).flatten(-2), bits(sp[..., 14]),
                          (sp[..., 16:19] > 0).float(), (sp[..., 15:16] > 0).float(),
                          *([sp[..., 16:19].float() / 255] if self.timer_vals else []),
                          *([bits(s['smisc']).flatten(-2)] if self.spr_misc else [])], -1).to(wdt)
        tid = sp[..., 1].clamp(0, 255)
        if self.type_drop > 0 or self.prop_embed:
            unk = ~self.type_seen[tid]
            if self.training:
                unk = unk | (torch.rand(tid.shape, device=tid.device) < self.type_drop)
            tid = torch.where(unk, 256, tid)
        if self.prop_embed:
            tid_emb = self.spr_type(tid) + self.prop_mlp(bits(sp[..., 8:14]).flatten(-2).to(wdt))
        elif self.prop_add:
            keep = self.type_seen[tid]
            if self.training and self.prop_drop > 0:
                keep = keep & (torch.rand(tid.shape, device=tid.device) >= self.prop_drop)
            tid_emb = self.spr_type(tid) * keep[..., None].to(wdt) + self.prop_mlp(bits(sp[..., 8:14]).flatten(-2).to(wdt))
        else:
            tid_emb = self.spr_type(tid)
        t_s = (self.spr_lin(cont) + tid_emb + self.spr_status(sp[..., 2].clamp(0, 15))
               + self.spr_state(sp[..., 15].clamp(0, 255)) + self.spr_slot.weight + k[2])
        if self.hist:  # each slot's own history while it holds the same sprite type
            hs = s['hsp'].float() if 'hsp' in s else sp.new_zeros(len(sp), self.hist, 12, 7).float()
            same = ((hs[..., 0] > 0) & (hs[..., 1] == sp[:, None, :, 1].float())).float()
            f = torch.stack([same, hs[..., 2] / 128, hs[..., 3] / 128, hs[..., 4] / 48, hs[..., 5] / 64,
                             (hs[..., 6] == 8).float(), (sp[:, None, :, 3].float() - hs[..., 2]) / 64], -1)
            f = (f * same[..., None]).permute(0, 2, 1, 3).flatten(2)  # (B, 12, hist * 7)
            t_s = t_s + self.hist_spr(f.to(wdt))
        t_s = t_s * pres[..., None] + (self.spr_slot.weight + k[2]) * (1 - pres[..., None])  # empty slot: slot + kind

        def small(x, emb, kind, n_type):
            pr = (x[..., 0] > 0).to(wdt)
            spd = x[..., 3:5].float() / 48 if x.shape[-1] >= 5 else torch.zeros_like(x[..., 1:3].float())
            c = torch.cat([fourier(x[..., 1:3].float() / 16), spd[..., :2], pr[..., None]], -1).to(wdt)
            t = self.small_lin(c) + emb(x[..., 0].clamp(0, n_type - 1)) + k[kind]
            return t * pr[..., None] + k[kind] * (1 - pr[..., None])

        t_e = small(s['ext'], self.ext_type, 3, 32)
        t_c = small(s['clu'], self.clu_type, 4, 16)
        t_b = small(s['bnc'], self.bnc_type, 5, 16)
        t_t = self.terrain_tokens(s['tiles']) if terrain else None
        return t_m, t_a, torch.cat([t_s, t_e, t_c, t_b], 1), t_t

    def tokens(self, s: dict, act: torch.Tensor) -> torch.Tensor:
        """All tokens of the slot architecture (B, 90, d)."""
        t_m, t_a, t_o, t_t = self.parts(s, act)
        return torch.cat([t_m, t_a, t_o, t_t], 1)

    def terrain_kv(self, t_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys / values of the terrain patches (B, M, d) for every layer in one matrix product: each layer's
        LayerNorm affine is folded into its key / value weights (W (g * x_hat + b) + c = (W g) x_hat + (W b + c)), so
        the patches are normalized once -> (layers, B, heads, M, hd) twice."""
        b, m, d = t_t.shape
        heads = self.blocks[0].heads
        w = torch.cat([blk.kv.weight * blk.nt.weight[None] for blk in self.blocks])  # (layers * 2d, d)
        c = torch.cat([blk.kv.weight @ blk.nt.bias + blk.kv.bias for blk in self.blocks])
        x_hat = F.layer_norm(t_t, (d,), eps=self.blocks[0].nt.eps)
        kv = F.linear(x_hat, w.to(x_hat.dtype), c.to(x_hat.dtype)).view(b, m, len(self.blocks), 2, heads, d // heads)
        kv = kv.permute(2, 3, 0, 4, 1, 5)  # (layers, 2, B, heads, M, hd)
        return kv[:, 0], kv[:, 1]

    @staticmethod
    def layout(budget: torch.Tensor, sizes: tuple[int, int] | None = None) -> dict:
        """Packed token layout for rows with these object budgets (B,): row r has 6 fixed tokens (Mario, button, 4
        spawn) + budget[r] object tokens. sizes = (total tokens, longest row) if known (no GPU->CPU sync), else read
        once from the GPU. -> row / position of every packed token, its index in the per-row attention grid."""
        b, dev = len(budget), budget.device
        n_tok = budget.long() + 6
        if sizes is None:
            sizes = tuple(int(v) for v in torch.stack([n_tok.sum(), n_tok.max()]).tolist())
        t, lmax = sizes
        row = torch.repeat_interleave(torch.arange(b, device=dev), n_tok, output_size=t)
        first = torch.cumsum(n_tok, 0) - n_tok
        pos = torch.arange(t, device=dev) - first[row]
        return {'b': b, 'lmax': lmax, 't': t, 'budget': budget.long(), 'row': row, 'pos': pos, 'first': first,
                'grid': row * lmax + pos, 'len': n_tok}

    def hidden_sparse(self, s: dict, act: torch.Tensor, lay: dict | None = None):
        """Sparse architecture -> (Mario / button hidden (B, d), per-slot hidden (B, 46, d), overflow): present objects
        from the layers, empty slots from the spawn token of their kind + the slot embedding. Tokens are packed without
        padding (layout(): one row = 6 fixed tokens + its object budget). lay None: each row's budget is its present
        objects (one GPU->CPU sync); a given lay (planner: fixed per rollout, no sync) may be exceeded by imagined
        spawns -> overflow (bool tensor), the caller then redoes the rollout with larger budgets."""
        fast = self.fast and not self.training and len(act) >= KERNEL_MIN
        t_m, t_a, t_o, t_t = self.parts(s, act, terrain=not fast)
        b, d = len(act), self.d
        pres = torch.cat([s['spr'][..., 0] > 0, s['ext'][..., 0] > 0, s['clu'][..., 0] > 0, s['bnc'][..., 0] > 0], 1)
        n_pres = pres.sum(1)
        if lay is None:
            lay = self.layout(n_pres)
        overflow = (n_pres > lay['budget']).any()
        order = torch.argsort((~pres).to(torch.int8), dim=1, stable=True)  # (B, 46) present slots first
        row, pos = lay['row'], lay['pos']
        is_obj = pos >= 6
        oi = (pos - 6).clamp(0, N_SLOT - 1)
        slot = order[row, oi]  # (T,) which slot an object token shows
        valid = ~is_obj | (oi < n_pres[row])  # object positions beyond the row's present objects are padding
        fixed = torch.cat([t_m, t_a, self.spawn.weight[None].expand(b, -1, -1).to(t_o.dtype)], 1)  # (B, 6, d)
        x = torch.where(is_obj[:, None], t_o[row, slot], fixed[row, pos.clamp(max=5)])  # (T, d)
        if fast:  # terrain encoded once per distinct view; the kernel looks a plan's view up by index
            if b >= DEDUP_MIN:  # finding the distinct views costs a GPU->CPU sync: only worth it for many plans
                key = (s['tiles'].reshape(b, -1).long() * self.tile_hash).sum(1)
                uniq, view = torch.unique(key, return_inverse=True)
                rep = torch.full((len(uniq),), b, device=key.device).scatter_reduce(
                    0, view, torch.arange(b, device=key.device), 'amin')  # a plan showing each view
                tk, tv = self.terrain_kv(self.terrain_tokens(s['tiles'][rep]))
            else:
                view = torch.arange(b, device=act.device)
                tk, tv = self.terrain_kv(self.terrain_tokens(s['tiles']))
            lay = {**lay, 'kernel': True, 'valid': valid, 'view': view}
        else:
            lay = {**lay, 'mask': x.new_zeros(b * lay['lmax'], dtype=torch.bool).index_copy(0, lay['grid'], valid)
                   .view(b, 1, 1, lay['lmax'])}
            tk, tv = self.terrain_kv(t_t)
        for i, blk in enumerate(self.blocks):
            x = blk(x, tk[i].to(x.dtype), tv[i].to(x.dtype), lay)
        h = self.ln(x)
        first = lay['first']
        h_sp = h[first[:, None] + torch.arange(2, 6, device=h.device)]  # (B, 4, d) the spawn tokens
        dec = self.spawn_dec(h_sp[:, self.slot_kind] + self.slot.weight).to(h.dtype)  # (B, 46, d)
        # valid object tokens replace their slot's spawn prediction; the rest write into a dummy row (dropped)
        tgt = torch.where(is_obj & valid, row * N_SLOT + slot, b * N_SLOT)
        hslot = torch.cat([dec.reshape(b * N_SLOT, d), dec.new_zeros(1, d)]).index_copy(0, tgt, h)[:-1]
        return h[first] + h[first + 1], hslot.view(b, N_SLOT, d), overflow

    # ------------------------------------------------------------------ reservoir (arch 'reservoir', 2026-12-13)
    def _init_reservoir(self, n, ticks, leak, rho, density, gain, seed):
        """Everything random and fixed, made from the seed (not saved: only the readout is a parameter): an embedding
        of every tile id (4) and sprite type (16; extended / cluster / bounce types 8), the input weights (scaled by
        gain / sqrt(input size)), a bias and a sparse recurrent matrix with spectral radius ~rho (circular law: entries
        N(0, 1) at this density have radius sqrt(n * density)). The state settles for `ticks` leaky updates on the
        decision's input (the model is Markov, like the transformer: one decision from the current objects)."""
        g = torch.Generator().manual_seed(seed)
        self.res_ticks, self.res_leak = ticks, leak
        self.register_buffer('r_tile', torch.randn(N_TILE, 4, generator=g), persistent=False)
        self.register_buffer('r_stype', torch.randn(256, 16, generator=g), persistent=False)
        self.register_buffer('r_smtype', torch.randn(3, 32, 8, generator=g), persistent=False)
        u_dim = RES_U_FIXED + 8 * self.frame_input
        self.register_buffer('r_win', torch.randn(u_dim, n, generator=g) * (gain / math.sqrt(u_dim)), persistent=False)
        self.register_buffer('r_b', torch.randn(n, generator=g) * 0.2, persistent=False)
        w = torch.randn(n, n, generator=g) * (torch.rand(n, n, generator=g) < density)
        self.register_buffer('r_w', w * (rho / math.sqrt(n * density)), persistent=False)
        self.phi_dim = n + u_dim + 1
        self.readout = nn.Parameter(torch.zeros(self.phi_dim, RES_OUT))

    def res_input(self, s: dict, act: torch.Tensor) -> torch.Tensor:
        """The decision's input vector (B, u_dim): Mario, button, previous button, frame counter bits, every sprite
        slot (present, position (fourier), speeds, facing, property bytes, blocked bits, timers, state, status, type
        embedding; zero when empty), the extended / cluster / bounce slots, every terrain cell's tile embedding."""
        sp = s['spr']
        pres = (sp[..., 0] > 0).float()[..., None]
        spr = torch.cat([pres, fourier(sp[..., 3:5].float() / 16), sp[..., 5:6].float() / 48, sp[..., 6:7].float() / 64,
                         (sp[..., 7:8] & 1).float(), bits(sp[..., 8:14]).flatten(-2), bits(sp[..., 14]),
                         (sp[..., 16:19] > 0).float(), (sp[..., 15:16] > 0).float(),
                         F.one_hot(sp[..., 2].clamp(0, 15), 16).float(),
                         self.r_stype[sp[..., 1].clamp(0, 255)].float()], -1) * pres
        small = []
        for j, key in enumerate(('ext', 'clu', 'bnc')):
            x = s[key]
            pr = (x[..., 0] > 0).float()[..., None]
            spd = x[..., 3:5].float() / 48 if x.shape[-1] >= 5 else torch.zeros_like(x[..., 1:3].float())
            small.append(torch.cat([pr, fourier(x[..., 1:3].float() / 16), spd,
                                    self.r_smtype[j][x[..., 0].clamp(0, 31)].float()], -1) * pr)
        prev = s['prev'] if 'prev' in s else torch.full_like(act, N_ACT)
        parts = [s['mario'].float(), F.one_hot(act.long(), N_ACT).float(), F.one_hot(prev.long().clamp(0, N_ACT),
                                                                                    N_ACT + 1).float()]
        if self.frame_input:
            parts.append(bits(s['frame']) if 'frame' in s else torch.zeros(len(act), 8, device=act.device))
        parts += [spr.flatten(1), torch.cat(small, 1).flatten(1),
                  self.r_tile[s['tiles'].clamp(0, N_TILE - 1)].float().flatten(1)]
        return torch.cat(parts, 1)

    def res_features(self, s: dict, act: torch.Tensor) -> torch.Tensor:
        """-> readout features (B, phi_dim): the reservoir state, the input itself and a constant 1."""
        u = self.res_input(s, act).to(self.r_win.dtype)
        drive = u @ self.r_win + self.r_b
        x = torch.tanh(drive) * self.res_leak
        for _ in range(self.res_ticks - 1):
            x = (1 - self.res_leak) * x + self.res_leak * torch.tanh(x @ self.r_w + drive)
        return torch.cat([x, u, torch.ones_like(x[:, :1])], 1)

    def res_outputs(self, o: torch.Tensor, s: dict) -> dict:
        """Readout (B, RES_OUT) -> the transformer's output dict. Ridge targets of classes and flags are 0/1, so a
        flag's logit is (value - 0.5) (the planner and step_state threshold at 0) and the status logits are log of the
        clamped, renormalised values."""
        b = len(o)
        p = o[:, 0:3].float().clamp(1e-3, 1.0)
        mario = o[:, 5:29].clone()
        fl = torch.tensor(RES_MARIO_BIN, device=o.device)
        mario[:, fl] = mario[:, fl] - 0.5
        sp = o[:, 29:29 + N_SPR * 278].view(b, N_SPR, 278)
        own = sp[..., 273:275]
        out = {'status': (p / p.sum(-1, keepdim=True)).log().to(o.dtype), 'mmove': o[:, 3:5], 'mario': mario,
               'spr_present': sp[..., 0] - 0.5, 'spr_type': sp[..., 1:257], 'spr_status': sp[..., 257:273],
               'spr_own': own, 'spr_dpos': own - o[:, None, 3:5], 'spr_vel': sp[..., 275:277],
               'spr_facing': sp[..., 277] - 0.5}
        sm = o[:, 29 + N_SPR * 278:].view(b, N_EXT + N_CLU + N_BOUNCE, 35).clone()
        sm[..., 0] = sm[..., 0] - 0.5
        out['small'] = sm
        return out

    def forward(self, s: dict, act: torch.Tensor, lay: dict | None = None) -> dict:
        """-> per-slot predictions (see the module docstring); sparse with a given layout (fixed budgets) also
        'overflow'."""
        if self.arch == 'reservoir':
            return self.res_outputs(self.res_features(s, act) @ self.readout, s)
        overflow = None
        if self.arch == 'sparse':
            hm, hslot, overflow = self.hidden_sparse(s, act, lay)
            hs, hsm = hslot[:, :N_SPR], hslot[:, N_SPR:]
        else:
            h = self.ln(self.tf(self.tokens(s, act)))
            hs, hsm = h[:, 2:2 + N_SPR], h[:, 2 + N_SPR:2 + N_SLOT]
            hm = h[:, 0] + h[:, 1]
        o = self.h_spr(hs)
        out = {'status': self.h_status(hm), 'mmove': self.h_mmove(hm), 'mario': self.h_mario(hm),
               'spr_present': o[..., 0], 'spr_type': o[..., 1:257], 'spr_status': o[..., 257:273],
               'spr_dpos': o[..., 273:275], 'spr_vel': o[..., 275:277], 'spr_facing': o[..., 277],
               'small': self.h_small(hsm)}
        if (self.type_drop > 0 or self.prop_embed or self.prop_add) and not self.training:  # an unseen type keeps its number (the model cannot name it)
            t_in = s['spr'][..., 1].clamp(0, 255)
            keep = (~self.type_seen[t_in]) & (s['spr'][..., 0] > 0)
            out['spr_type'] = out['spr_type'] + 1e4 * keep[..., None].to(o.dtype) * F.one_hot(t_in, 256).to(o.dtype)
        if self.cam_input:
            out['cam'] = self.h_cam(hm)
        if self.own_motion:  # corrections to "keeps its speed" (speeds: 1/16 px per frame, 8 frames per decision)
            v = s['spr'][..., 5:7].to(o.dtype)
            own = v / 32 + out['spr_dpos']  # tiles
            out['spr_own'] = own
            out['spr_dpos'] = own - out['mmove'].detach()[:, None, :]
            out['spr_vel'] = torch.stack([v[..., 0] / 48, v[..., 1] / 64], -1) + out['spr_vel']
        if lay is not None and overflow is not None:
            out['overflow'] = overflow
        return out


# ---------------------------------------------------------------------- state update (rollouts)
WIDE_ROWS, WIDE_COLS, WIDE_R0, WIDE_C0 = 32, 72, 18, 24  # a wide map (smw_obj_train.stitch_terrain / the planner's
#                                     RAM read): Mario's feet on row WIDE_R0, column WIDE_C0 (normal window: 12, 6)


def shift_tiles(tiles0: torch.Tensor, dr: torch.Tensor, dc: torch.Tensor) -> torch.Tensor:
    """The window (B, ROWS, COLS) around Mario after he moved dr / dc whole tiles from the start, cut from the start's
    map tiles0: the start's own window (B, ROWS, COLS) -> out[r, c] = tiles0[r + dr, c + dc], or a wide map
    (B, WIDE_ROWS, WIDE_COLS) with the start window at row WIDE_R0 - 12, column WIDE_C0 - 6. Cells outside the map
    are 0x201 (unknown)."""
    b, dev = len(tiles0), tiles0.device
    h, w = tiles0.shape[1], tiles0.shape[2]
    oy, ox = (0, 0) if (h, w) == (ROWS, COLS) else (WIDE_R0 - 12, WIDE_C0 - 6)
    r = torch.arange(ROWS, device=dev)[None] + dr[:, None] + oy
    c = torch.arange(COLS, device=dev)[None] + dc[:, None] + ox
    ok = ((r >= 0) & (r < h))[:, :, None] & ((c >= 0) & (c < w))[:, None, :]
    out = tiles0[torch.arange(b, device=dev)[:, None, None], r.clamp(0, h - 1)[:, :, None],
                 c.clamp(0, w - 1)[:, None, :]]
    return torch.where(ok, out, N_TILE - 1)


@torch.no_grad()
def step_state(s: dict, out: dict, sub0: torch.Tensor, move: torch.Tensor, tiles0: torch.Tensor,
               act: torch.Tensor | None = None) -> tuple[dict, torch.Tensor]:
    """Predicted next state from a model output (argmax / thresholds). sub0 (B, 2): Mario's sub-tile position (pixels,
    x then y) at the rollout start, move (B, 2): his total movement so far (pixels), act: the button of this decision
    (becomes the next state's 'prev'). Returns (state, new move)."""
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
    if SNAP_SUB:  # the same position the terrain shift below uses (mario 2, 3 = (x + 8) % 16 / 16, (y + 24) % 16 / 16)
        mario[:, 2:4] = torch.remainder(tot, 16) / 16
    dc, dr = torch.div(tot[:, 0], 16, rounding_mode='floor').long(), torch.div(tot[:, 1], 16, rounding_mode='floor').long()
    nxt = {'mario': mario, 'spr': sp, 'ext': smalls[0], 'clu': smalls[1], 'bnc': smalls[2],
           'tiles': shift_tiles(tiles0, dr, dc)}
    if act is not None:
        nxt['prev'] = act
    elif 'prev' in s:
        nxt['prev'] = s['prev']
    if 'frame' in s:  # one decision = 8 frames
        nxt['frame'] = torch.remainder(s['frame'] + 8, 256)
    if 'hsp' in s:  # history: the state just left becomes the newest entry
        nxt['hsp'] = torch.cat([s['hsp'][:, 1:], hist_raw_spr(s['spr'])[:, None]], 1)
        nxt['hmar'] = torch.cat([s['hmar'][:, 1:], hist_raw_mar(s['mario'])[:, None]], 1)
    if 'cam' in s:  # camera relative to Mario: predicted change (cam_input models), else held
        nxt['cam'] = s['cam'] + out['cam'].float() * 16 if 'cam' in out else s['cam']
    if 'lflags' in s:  # level-wide: constant
        nxt['lflags'] = s['lflags']
    if 'smisc' in s:  # not predicted: held, cleared for slots that are empty now
        nxt['smisc'] = s['smisc'] * pres[..., None].long()
    return nxt, mv
