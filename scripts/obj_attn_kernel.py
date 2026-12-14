"""Attention kernel of the sparse object world model for planning (Triton, inference only).

The sparse model's tokens are packed without padding: plan r owns the rows first[r] .. first[r] + length[r] - 1 of
qkv (T, 3 * d) (queries | keys | values, heads side by side). Every token attends to the valid tokens of its own plan
and to the terrain patches of the plan's terrain view. Plans that see the same terrain share one entry of the terrain
key / value table tk, tv (U, heads, M, hd), found by view[r].

One program per (plan, head): it loads the plan's queries, keys and values straight from the packed rows, the view's
terrain keys / values, computes one softmax over both score blocks in fp32 and writes the result back into the packed
output (T, d). No per-plan grid, no concatenation of keys / values, no per-plan copy of the terrain.

    out = obj_attention(qkv, first, length, valid, tk, tv, view, heads)
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

NUM_WARPS = 4  # warps per (plan, head) program (1..8 made no difference)
ORDER_BY_VIEW = False  # sorting plans by terrain view gave no gain (an episode's plans are adjacent anyway)


@triton.jit
def _obj_attn(qkv, first, length, valid, tk, tv, view, order, out,
              s_tk_u, s_tk_h, s_tk_m, s_tv_u, s_tv_h, s_tv_m,
              n_terrain, scale,
              D_MODEL: tl.constexpr, HD: tl.constexpr, BLOCK_L: tl.constexpr, BLOCK_M: tl.constexpr):
    h = tl.program_id(0)  # heads vary fastest: a plan's 8 heads run next to each other (shared cache lines)
    r = tl.load(order + tl.program_id(1))  # plans in terrain-view order: plans sharing a view reuse it from cache
    start = tl.load(first + r)
    n = tl.load(length + r)
    offs_l = tl.arange(0, BLOCK_L)
    offs_d = tl.arange(0, HD)
    offs_m = tl.arange(0, BLOCK_M)
    in_row = offs_l < n
    rows = start + offs_l
    base = qkv + rows[:, None] * (3 * D_MODEL) + h * HD + offs_d[None, :]
    q = tl.load(base, mask=in_row[:, None], other=0.0)
    k = tl.load(base + D_MODEL, mask=in_row[:, None], other=0.0)
    v = tl.load(base + 2 * D_MODEL, mask=in_row[:, None], other=0.0)
    key_ok = in_row & (tl.load(valid + rows, mask=in_row, other=0) != 0)
    u = tl.load(view + r)
    t_ok = offs_m < n_terrain
    tkb = tk + u * s_tk_u + h * s_tk_h + offs_m[:, None] * s_tk_m + offs_d[None, :]
    tvb = tv + u * s_tv_u + h * s_tv_h + offs_m[:, None] * s_tv_m + offs_d[None, :]
    kt = tl.load(tkb, mask=t_ok[:, None], other=0.0)
    vt = tl.load(tvb, mask=t_ok[:, None], other=0.0)

    s_o = tl.dot(q, tl.trans(k)) * scale  # (L, L) fp32
    s_o = tl.where(key_ok[None, :], s_o, float('-inf'))
    s_t = tl.dot(q, tl.trans(kt)) * scale  # (L, M) fp32
    s_t = tl.where(t_ok[None, :], s_t, float('-inf'))
    m = tl.maximum(tl.max(s_o, 1), tl.max(s_t, 1))
    p_o = tl.exp(s_o - m[:, None])
    p_t = tl.exp(s_t - m[:, None])
    z = tl.sum(p_o, 1) + tl.sum(p_t, 1)
    acc = tl.dot(p_o.to(v.dtype), v) + tl.dot(p_t.to(vt.dtype), vt)
    o = acc / z[:, None]
    tl.store(out + rows[:, None] * D_MODEL + h * HD + offs_d[None, :], o.to(out.dtype.element_ty),
             mask=in_row[:, None])


@torch.library.custom_op('echomario::obj_attention', mutates_args=())
def _obj_attention_op(qkv: torch.Tensor, first: torch.Tensor, length: torch.Tensor, valid: torch.Tensor,
                      tk: torch.Tensor, tv: torch.Tensor, view: torch.Tensor, heads: int, max_len: int) -> torch.Tensor:
    return _launch(qkv.contiguous(), first, length, valid, tk, tv, view, heads, max_len)


@_obj_attention_op.register_fake
def _(qkv, first, length, valid, tk, tv, view, heads, max_len):
    return qkv.new_empty(qkv.shape[0], qkv.shape[1] // 3)


def obj_attention(qkv: torch.Tensor, first: torch.Tensor, length: torch.Tensor, valid: torch.Tensor,
                  tk: torch.Tensor, tv: torch.Tensor, view: torch.Tensor, heads: int, max_len: int) -> torch.Tensor:
    """qkv (T, 3d) packed queries | keys | values; first, length (B,) each plan's rows; valid (T,) bool (padding
    tokens are not attended to); tk, tv (U, heads, M, hd) terrain keys / values per distinct view (any strides with a
    contiguous last dim); view (B,) the plan's view; max_len >= every length (sets the block size) -> (T, d).
    A custom op, so torch.compile treats it as one opaque call (the block size is chosen at run time)."""
    return _obj_attention_op(qkv, first, length, valid, tk, tv, view, heads, max_len)


def _launch(qkv, first, length, valid, tk, tv, view, heads, max_len):
    t, d3 = qkv.shape
    d = d3 // 3
    hd = d // heads
    out = qkv.new_empty(t, d)
    block_l = max(16, triton.next_power_of_2(max_len))
    block_m = max(16, triton.next_power_of_2(tk.shape[2]))
    order = torch.argsort(view) if ORDER_BY_VIEW else torch.arange(len(view), device=view.device)
    _obj_attn[(heads, len(first))](
        qkv, first, length, valid, tk, tv, view, order, out,
        tk.stride(0), tk.stride(1), tk.stride(2), tv.stride(0), tv.stride(1), tv.stride(2),
        tk.shape[2], hd ** -0.5, D_MODEL=d, HD=hd, BLOCK_L=block_l, BLOCK_M=block_m, num_warps=NUM_WARPS)
    return out


def obj_attention_ref(qkv, first, length, valid, tk, tv, view, heads, max_len):
    """The same in plain PyTorch (fp32), for tests."""
    t, d3 = qkv.shape
    d = d3 // 3
    hd = d // heads
    out = torch.zeros(t, d, dtype=torch.float32, device=qkv.device)
    for r in range(len(first)):
        a, n = int(first[r]), int(length[r])
        x = qkv[a:a + n].float().view(n, 3, heads, hd).permute(1, 2, 0, 3)  # (3, H, n, hd)
        k = torch.cat([x[1], tk[view[r]].float()], 1)
        v = torch.cat([x[2], tv[view[r]].float()], 1)
        mask = torch.cat([valid[a:a + n], torch.ones(tk.shape[2], dtype=torch.bool, device=qkv.device)])
        s = (x[0] @ k.transpose(-1, -2)) * hd ** -0.5
        s = s.masked_fill(~mask, float('-inf'))
        out[a:a + n] = (s.softmax(-1) @ v).transpose(0, 1).reshape(n, d)
    return out
