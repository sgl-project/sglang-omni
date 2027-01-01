# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaNet (GDN) block-level affine state primitives for shared-cache.

Ports ``async_llm``'s block-level GDN state algebra so hybrid linear-attention
models (e.g. Qwen3.5) can share, reorder, and merge blocks across agents
without recomputing linear-attention histories.

Each block stores, per linear-attention layer ``i``:
- ``linear_affine[i] = (A_hat, B_hat)`` in fp32:
  - ``A_hat``: ``[1, H, d_k, d_k]`` linear transition operator
  - ``B_hat``: ``[1, H, d_v, d_k]`` affine state contribution
  Applying a block to an incoming recurrent state ``S`` (``[1, H, d_v, d_k]``)
  yields: ``S_out = S @ A_hat + B_hat``.
- ``linear_conv_state[i]``: rolling causal-conv tail ``[conv_dim, conv_kernel]``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from sglang_omni.kernels.shared_cache_triton import (
    fused_gdn_decode_recurrence,
    fused_gdn_verify_recurrence,
)


class GDNStateCache:
    """Invalidation token shared by a block's affine & conv state dicts."""

    __slots__ = ("prepared",)

    def __init__(self) -> None:
        self.prepared: Optional[object] = None


class GDNStateDict(dict):
    """Dict subclass that invalidates ``GDNStateCache`` on any mutation."""

    def __init__(self, cache: GDNStateCache, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._cache = cache

    def _invalidate(self) -> None:
        self._cache.prepared = None

    def __setitem__(self, key, value) -> None:
        self._invalidate()
        super().__setitem__(key, value)

    def __delitem__(self, key) -> None:
        self._invalidate()
        super().__delitem__(key)

    def clear(self) -> None:
        self._invalidate()
        super().clear()

    def pop(self, *args, **kwargs):
        self._invalidate()
        return super().pop(*args, **kwargs)

    def update(self, *args, **kwargs) -> None:
        self._invalidate()
        super().update(*args, **kwargs)


def gdn_step_affine(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build single-token GDN affine summary ``(A_step, B_step)``.

    Args:
        k: ``[1, H, d_k]`` normalized key
        v: ``[1, H, d_v]`` value
        beta: ``[1, H]`` update gate in ``(0, 1)``
        decay: ``[1, H]`` exponential decay factor ``exp(g)``

    Returns:
        ``(A_step [1, H, d_k, d_k], B_step [1, H, d_v, d_k])`` in fp32 so that
        ``S_next = S @ A_step + B_step`` matches the delta-rule recurrence:
        ``S_next = decay * S @ (I - beta * k^T k) + beta * v k^T``.
    """
    kf = k.to(torch.float32)
    vf = v.to(torch.float32)
    bf = beta.to(torch.float32).unsqueeze(-1).unsqueeze(-1)  # [1, H, 1, 1]
    df = decay.to(torch.float32).unsqueeze(-1).unsqueeze(-1)  # [1, H, 1, 1]

    d_k = kf.shape[-1]
    eye = torch.eye(d_k, dtype=torch.float32, device=kf.device).view(1, 1, d_k, d_k)
    kk = kf.unsqueeze(-1) * kf.unsqueeze(-2)  # [1, H, d_k, d_k]
    a_step = df * (eye - bf * kk)
    b_step = bf * (vf.unsqueeze(-1) * kf.unsqueeze(-2))  # [1, H, d_v, d_k]
    return a_step, b_step


def compose_gdn_affine(
    left: Tuple[torch.Tensor, torch.Tensor],
    right: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compose two consecutive block summaries ``left`` then ``right``.

    Given ``S1 = S0 @ A1 + B1`` and ``S2 = S1 @ A2 + B2``, we have:
      ``A12 = A1 @ A2``
      ``B12 = B1 @ A2 + B2``
    """
    a1, b1 = left
    a2, b2 = right
    a12 = torch.matmul(a1.to(torch.float32), a2.to(torch.float32))
    b12 = torch.matmul(b1.to(torch.float32), a2.to(torch.float32)) + b2.to(torch.float32)
    return a12, b12


def fold_gdn_affine_chain(
    chain: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    init_state: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fold an ordered list of block affine summaries into a single recurrent state.

    If ``init_state`` is None, starts from zeros of shape ``B_hat.shape``.
    """
    if not chain:
        if init_state is None:
            raise ValueError(
                "fold_gdn_affine_chain requires non-empty chain or init_state"
            )
        return init_state.clone()
    state = (
        torch.zeros_like(chain[0][1], dtype=torch.float32)
        if init_state is None
        else init_state.to(torch.float32).clone()
    )
    for a_hat, b_hat in chain:
        state = torch.matmul(state, a_hat.to(torch.float32)) + b_hat.to(torch.float32)
    return state


def merge_gdn_block_states(
    left_affine: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    left_conv: Dict[int, torch.Tensor],
    right_affine: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    right_conv: Dict[int, torch.Tensor],
) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], Dict[int, torch.Tensor]]:
    """Combine GDN affine & rolling conv states when merging/appending two blocks."""
    out_affine: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    out_conv: Dict[int, torch.Tensor] = {}
    all_layers = set(left_affine.keys()) | set(right_affine.keys())
    for lid in all_layers:
        if lid in left_affine and lid in right_affine:
            out_affine[lid] = compose_gdn_affine(left_affine[lid], right_affine[lid])
        elif lid in right_affine:
            a, b = right_affine[lid]
            out_affine[lid] = (a.clone(), b.clone())
        else:
            a, b = left_affine[lid]
            out_affine[lid] = (a.clone(), b.clone())

    for lid in set(left_conv.keys()) | set(right_conv.keys()):
        if lid in right_conv:
            out_conv[lid] = right_conv[lid].clone()
        else:
            out_conv[lid] = left_conv[lid].clone()
    return out_affine, out_conv


def update_rolling_conv_state(
    conv_state: torch.Tensor, new_cols: torch.Tensor
) -> torch.Tensor:
    """Shift a ``[conv_dim, conv_kernel]`` rolling window left and append ``new_cols``.

    ``new_cols`` has shape ``[conv_dim]`` (single decode token) or
    ``[conv_dim, T]`` (prefill chunk).
    """
    if new_cols.ndim == 1:
        new_cols = new_cols.unsqueeze(-1)
    k = conv_state.shape[-1]
    t = new_cols.shape[-1]
    if t >= k:
        return new_cols[:, -k:].contiguous()
    return torch.cat([conv_state[:, t:], new_cols], dim=-1).contiguous()


def update_gdn_affine_rank1(
    a_blk: torch.Tensor,
    b_blk: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compose ``(a_blk, b_blk)`` with a single rank-1 GDN step in ``O(d^2)``.

    Exact algebraic equivalent of
    ``compose_gdn_affine((a_blk, b_blk), gdn_step_affine(k, v, beta, decay))``
    without forming ``torch.eye`` or ``[d, d] @ [d, d]`` matrix products:
      ``A_next = decay * (A - beta * (A @ k) k^T)``
      ``B_next = decay * (B - beta * (B @ k) k^T) + beta * v k^T``
    """
    kf = k.to(torch.float32)  # [..., H, d_k]
    vf = v.to(torch.float32)  # [..., H, d_v]
    bf = beta.to(torch.float32).unsqueeze(-1).unsqueeze(-1)
    df = decay.to(torch.float32).unsqueeze(-1).unsqueeze(-1)
    k_col = kf.unsqueeze(-1)  # [..., H, d_k, 1]
    k_row = kf.unsqueeze(-2)  # [..., H, 1, d_k]
    ak = torch.matmul(a_blk.to(torch.float32), k_col)
    bk = torch.matmul(b_blk.to(torch.float32), k_col)
    a_next = df * (a_blk.to(torch.float32) - bf * ak * k_row)
    b_next = df * (b_blk.to(torch.float32) - bf * bk * k_row) + bf * (
        vf.unsqueeze(-1) * k_row
    )
    return a_next, b_next


def _fast_gdn_prep_and_verify(
    qkv_w: torch.Tensor,
    a_w: torch.Tensor,
    b_w: torch.Tensor,
    *,
    conv_weights: torch.Tensor,
    conv_bias: Optional[torch.Tensor],
    activation: Optional[str],
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    gdn_state: torch.Tensor,
    conv_state: torch.Tensor,
    gdn_state_hist: Optional[torch.Tensor] = None,
    conv_state_hist: Optional[torch.Tensor] = None,
    conv_state_ch_last: bool = False,
    cached_cw_t: Optional[torch.Tensor] = None,
    cached_neg_exp_alog: Optional[torch.Tensor] = None,
    cached_dt_bias: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Vectorized contiguous conv1d + fast L2-norm + fused multi-step Triton GDN recurrence."""
    if qkv_w.device.type == "cpu" or int(conv_weights.shape[1]) != 4:
        return None
    w_dim, k_ver, _ = qkv_w.shape
    key_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim
    orig_dtype = qkv_w.dtype
    cw_t = (
        cached_cw_t
        if cached_cw_t is not None
        else conv_weights.t().to(torch.float32).contiguous()
    )  # [4, C] float32

    if conv_state_ch_last:
        # Zero-transpose path: conv_state is [W, 4, C] contiguous along C!
        x_all = torch.cat(
            [conv_state[:, 1:, :], qkv_w.to(conv_state.dtype)], dim=1
        )  # [W, 3+K, C]
        if conv_state_hist is not None:
            for s in range(k_ver):
                conv_state_hist[s].copy_(x_all[:, s : s + 4, :])
        conv_state.copy_(x_all[:, -4:, :])
    else:
        x_all = torch.cat(
            [conv_state[:, :, 1:].transpose(1, 2), qkv_w.to(conv_state.dtype)], dim=1
        )  # [W, 3+K, C]
        if conv_state_hist is not None:
            for s in range(k_ver):
                conv_state_hist[s].copy_(x_all[:, s : s + 4].transpose(1, 2))
        conv_state.copy_(x_all[:, -4:].transpose(1, 2))

    # Single cast of x_all to fp32 + contiguous vectorized conv1d (preserves MTP acceptance rate)
    xf = x_all.float()
    co = (
        xf[:, 0:k_ver] * cw_t[0]
        + xf[:, 1 : k_ver + 1] * cw_t[1]
        + xf[:, 2 : k_ver + 2] * cw_t[2]
        + xf[:, 3 : k_ver + 3] * cw_t[3]
    )
    if conv_bias is not None:
        co = co + conv_bias.float()
    if activation == "silu":
        co = F.silu(co)

    q_raw, k_raw, v_raw = co.split([key_dim, key_dim, value_dim], dim=-1)
    q = q_raw.view(w_dim, k_ver, num_k_heads, head_k_dim)
    k = k_raw.view(w_dim, k_ver, num_k_heads, head_k_dim)
    q = q * (
        torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-12)
        * (head_k_dim ** -0.5)
    )
    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-12)
    v = v_raw.view(w_dim, k_ver, num_v_heads, head_v_dim)
    beta = torch.sigmoid(b_w.float())
    neg_exp_alog = (
        cached_neg_exp_alog
        if cached_neg_exp_alog is not None
        else -torch.exp(a_log.float()).view(1, 1, num_v_heads)
    )
    dtb = (
        cached_dt_bias
        if cached_dt_bias is not None
        else dt_bias.float().view(1, 1, num_v_heads)
    )
    decay = torch.exp(neg_exp_alog * F.softplus(a_w.float() + dtb))
    return fused_gdn_verify_recurrence(
        q,
        k,
        v,
        beta,
        decay,
        gdn_state,
        out_dtype=orig_dtype,
        gdn_state_hist=gdn_state_hist,
        block_v=32,
    )


def run_gdn_decode_step_static(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    conv_weights: torch.Tensor,
    conv_bias: Optional[torch.Tensor],
    activation: Optional[str],
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    gdn_state: torch.Tensor,
    conv_state: torch.Tensor,
    conv_state_ch_last: bool = False,
    cached_cw_t: Optional[torch.Tensor] = None,
    cached_neg_exp_alog: Optional[torch.Tensor] = None,
    cached_dt_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batched, zero-loop, graph-capturable GDN decode step updating states in place.

    Args:
        mixed_qkv: ``[W, 2 * key_dim + value_dim]``
        a, b: ``[W, num_v_heads]``
        gdn_state: ``[W, num_v_heads, head_v_dim, head_k_dim]`` fp32 (updated in place)
        conv_state: ``[W, conv_dim, K]`` (updated in place)
    """
    orig_dtype = mixed_qkv.dtype
    key_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim
    conv_kernel = int(conv_weights.shape[1])

    # Fast path: contiguous vectorized conv1d + fast L2-norm + fused Triton recurrence (no repeat_interleave)
    fused_out = _fast_gdn_prep_and_verify(
        mixed_qkv.unsqueeze(1),
        a.unsqueeze(1),
        b.unsqueeze(1),
        conv_weights=conv_weights,
        conv_bias=conv_bias,
        activation=activation,
        a_log=a_log,
        dt_bias=dt_bias,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        gdn_state=gdn_state,
        conv_state=conv_state,
        conv_state_ch_last=conv_state_ch_last,
        cached_cw_t=cached_cw_t,
        cached_neg_exp_alog=cached_neg_exp_alog,
        cached_dt_bias=cached_dt_bias,
    )
    if fused_out is not None:
        return fused_out.squeeze(1)

    # 1. Rolling causal depthwise conv1d update (pure tensor ops, static shapes)
    x_col = mixed_qkv.to(conv_state.dtype).unsqueeze(-1)  # [W, conv_dim, 1]
    if conv_kernel > 1:
        new_conv = torch.cat([conv_state[:, :, 1:], x_col], dim=-1)
    else:
        new_conv = x_col
    conv_state.copy_(new_conv)

    conv_out = (
        new_conv.to(torch.float32) * conv_weights.to(torch.float32).unsqueeze(0)
    ).sum(dim=-1)  # [W, conv_dim]
    if conv_bias is not None:
        conv_out = conv_out + conv_bias.to(torch.float32).unsqueeze(0)
    if activation == "silu":
        conv_out = F.silu(conv_out)

    # 2. Split Q/K/V, L2-normalize Q and K, apply GQA repeat
    w_dim = mixed_qkv.shape[0]
    q_raw, k_raw, v_raw = conv_out.split([key_dim, key_dim, value_dim], dim=-1)
    q = F.normalize(
        q_raw.view(w_dim, num_k_heads, head_k_dim), p=2, dim=-1, eps=1e-6
    ) * (head_k_dim ** -0.5)
    k = F.normalize(k_raw.view(w_dim, num_k_heads, head_k_dim), p=2, dim=-1, eps=1e-6)
    v = v_raw.view(w_dim, num_v_heads, head_v_dim)
    if num_v_heads != num_k_heads:
        rep = num_v_heads // num_k_heads
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)

    # 3. Gates & fused in-place Triton rank-1 delta-rule recurrence
    beta = torch.sigmoid(b.to(torch.float32))  # [W, H_v]
    g = -torch.exp(a_log.to(torch.float32)).unsqueeze(0) * F.softplus(
        a.to(torch.float32) + dt_bias.to(torch.float32).unsqueeze(0)
    )
    decay = torch.exp(g)  # [W, H_v]
    out = fused_gdn_decode_recurrence(q, k, v, beta, decay, gdn_state)
    return out.to(orig_dtype)


def run_gdn_verify_step_static(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    num_workers: int,
    k_verify: int,
    conv_weights: torch.Tensor,
    conv_bias: Optional[torch.Tensor],
    activation: Optional[str],
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    gdn_state: torch.Tensor,
    conv_state: torch.Tensor,
    gdn_state_hist: torch.Tensor,
    conv_state_hist: torch.Tensor,
    conv_state_ch_last: bool = False,
    cached_cw_t: Optional[torch.Tensor] = None,
    cached_neg_exp_alog: Optional[torch.Tensor] = None,
    cached_dt_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Graph-capturable multi-token GDN verify step with per-step state snapshots.

    Processes ``k_verify`` consecutive tokens per worker (e.g. ``K_draft + 1``),
    saving ``gdn_state`` and ``conv_state`` into ``gdn_state_hist[step]`` and
    ``conv_state_hist[step]`` so rejected speculative tokens can be rolled back
    in O(1) via::

        gdn_state[w].copy_(gdn_state_hist[n_accept[w] - 1, w])
        conv_state[w].copy_(conv_state_hist[n_accept[w] - 1, w])
    """
    qkv_w = mixed_qkv.view(num_workers, k_verify, -1)
    a_w = a.view(num_workers, k_verify, -1)
    b_w = b.view(num_workers, k_verify, -1)

    # Fast path: contiguous vectorized conv1d + fast L2-norm + fused multi-step Triton recurrence
    fused_out = _fast_gdn_prep_and_verify(
        qkv_w,
        a_w,
        b_w,
        conv_weights=conv_weights,
        conv_bias=conv_bias,
        activation=activation,
        a_log=a_log,
        dt_bias=dt_bias,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        gdn_state=gdn_state,
        conv_state=conv_state,
        gdn_state_hist=gdn_state_hist,
        conv_state_hist=conv_state_hist,
        conv_state_ch_last=conv_state_ch_last,
        cached_cw_t=cached_cw_t,
        cached_neg_exp_alog=cached_neg_exp_alog,
        cached_dt_bias=cached_dt_bias,
    )
    if fused_out is not None:
        return fused_out.reshape(num_workers * k_verify, num_v_heads, head_v_dim)

    outs = []
    for step in range(k_verify):
        out_step = run_gdn_decode_step_static(
            qkv_w[:, step].contiguous(),
            a_w[:, step].contiguous(),
            b_w[:, step].contiguous(),
            conv_weights=conv_weights,
            conv_bias=conv_bias,
            activation=activation,
            a_log=a_log,
            dt_bias=dt_bias,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            gdn_state=gdn_state,
            conv_state=conv_state,
        )
        gdn_state_hist[step].copy_(gdn_state)
        conv_state_hist[step].copy_(conv_state)
        outs.append(out_step)

    return torch.stack(outs, dim=1).reshape(num_workers * k_verify, num_v_heads, head_v_dim)


_WY_CONST_CACHE: Dict[Tuple[str, Any, torch.dtype, int], Tuple[torch.Tensor, ...]] = {}


def _get_wy_consts(
    device: torch.device, dtype: torch.dtype, c_sz: int, d_k: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (str(device), "wy", dtype, c_sz * 100000 + d_k)
    cached = _WY_CONST_CACHE.get(key)
    if cached is not None:
        return cached
    eye_4 = torch.eye(4, dtype=dtype, device=device)
    eye_c = torch.eye(c_sz, dtype=dtype, device=device)
    eye_k = torch.eye(d_k, dtype=dtype, device=device)
    idx = torch.arange(c_sz, device=device)
    causal_mask = idx[:, None] >= idx[None, :]
    strict_mask = idx[:, None] > idx[None, :]
    val = (eye_4, eye_c, eye_k, causal_mask, strict_mask)
    _WY_CONST_CACHE[key] = val
    return val


def _invert_unit_lower_tri_block(
    m_mat: torch.Tensor, eye_4: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Exact batched block-parallel inverse of unit lower-triangular ``[..., C, C]``.

    Converts recursive splitting (62 matmuls for C=64) into ``2 * log2(C/2)``
    high-batch matmuls (10 matmuls for C=64). Pure batched matmuls (no
    ``solve_triangular`` / CPU fallback); requires ``C`` to be a power of 2.
    """
    orig_shape = m_mat.shape
    c = int(orig_shape[-1])
    if c == 1:
        return m_mat
    if c == 2:
        inv = torch.zeros_like(m_mat)
        inv[..., 0, 0] = 1.0
        inv[..., 1, 1] = 1.0
        inv[..., 1, 0] = -m_mat[..., 1, 0]
        return inv
    if eye_4 is None:
        eye_4 = torch.eye(4, dtype=m_mat.dtype, device=m_mat.device)
    if c == 4:
        l_mat = m_mat - eye_4
        l2 = torch.matmul(l_mat, l_mat)
        l3 = torch.matmul(l2, l_mat)
        return eye_4 - l_mat + l2 - l3

    flat = m_mat.reshape(-1, c, c)
    b_sz = int(flat.shape[0])

    # Step 0: invert all C/4 diagonal 4x4 blocks simultaneously (2 batched matmuls)
    nb4 = c // 4
    d4 = (
        torch.diagonal(flat.view(b_sz, nb4, 4, nb4, 4), dim1=1, dim2=3)
        .permute(0, 3, 1, 2)
        .reshape(b_sz * nb4, 4, 4)
    )
    l4 = d4 - eye_4
    l4_2 = torch.matmul(l4, l4)
    l4_3 = torch.matmul(l4_2, l4)
    cur_inv = eye_4 - l4 + l4_2 - l4_3

    # Steps 1..log2(C/4): double block size 4 -> 8 -> 16 -> ... -> C (2 batched matmuls/step)
    step = 4
    while step < c:
        nb = c // (2 * step)
        cur_pair = cur_inv.view(b_sz * nb, 2, step, step)
        a_inv = cur_pair[:, 0]
        d_inv = cur_pair[:, 1]
        mb = flat.view(b_sz, nb, 2, step, nb, 2, step)[:, :, 1, :, :, 0, :]
        b_blk = (
            torch.diagonal(mb, dim1=1, dim2=3)
            .permute(0, 3, 1, 2)
            .reshape(b_sz * nb, step, step)
        )
        bl = -torch.matmul(torch.matmul(d_inv, b_blk), a_inv)
        z = torch.zeros_like(a_inv)
        top = torch.cat([a_inv, z], dim=-1)
        bot = torch.cat([bl, d_inv], dim=-1)
        cur_inv = torch.cat([top, bot], dim=-2)
        step *= 2

    return cur_inv.reshape(orig_shape)


def _chunkwise_wy_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    state: torch.Tensor,
    blk_affine: Optional[Tuple[torch.Tensor, torch.Tensor]],
    chunk_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Exact chunkwise WY-transform GDN forward + block affine summary ``(A, B)``.

    Uses batched block-parallel lower-triangular inversion and Hillis-Steele
    parallel prefix scan over chunks (``O(log n_chunks)`` depth, zero Python
    loop over chunks).

    Args:
        q, k: ``[T, H, d_k]`` float32
        v: ``[T, H, d_v]`` float32
        beta, g: ``[T, H]`` float32 (``g = log(decay) <= 0``)
        state: ``[1, H, d_v, d_k]`` float32
        blk_affine: optional existing ``(A [1, H, d_k, d_k], B [1, H, d_v, d_k])``

    Returns:
        ``(out [T, H, d_v], new_state [1, H, d_v, d_k], new_affine)``
    """
    t_len, n_h, d_k = q.shape
    d_v = v.shape[-1]
    device = q.device

    c_sz = chunk_size
    n_pad = (-t_len) % c_sz
    if n_pad > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, n_pad))
        k = F.pad(k, (0, 0, 0, 0, 0, n_pad))
        v = F.pad(v, (0, 0, 0, 0, 0, n_pad))
        beta = F.pad(beta, (0, 0, 0, n_pad))
        g = F.pad(g, (0, 0, 0, n_pad))
    n_chunks = (t_len + n_pad) // c_sz

    # Single layout transpose [n_chunks, C, H, ...] -> [n_chunks, H, C, ...]
    qc = q.view(n_chunks, c_sz, n_h, d_k).transpose(1, 2).contiguous()
    kc = k.view(n_chunks, c_sz, n_h, d_k).transpose(1, 2).contiguous()
    vc = v.view(n_chunks, c_sz, n_h, d_v).transpose(1, 2).contiguous()
    bc = beta.view(n_chunks, c_sz, n_h).transpose(1, 2).contiguous()
    gc = g.view(n_chunks, c_sz, n_h).transpose(1, 2).contiguous()

    eye_4, eye_c, eye_k, causal_mask, strict_mask = _get_wy_consts(
        device, torch.float32, c_sz, d_k
    )

    # Cumulative log-decay within each chunk (<= 0 for stable exp)
    g_cum = torch.cumsum(gc, dim=-1)  # [n_c, H, C]
    g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # [n_c, H, C, C]
    gamma_causal = torch.exp(torch.where(causal_mask, g_diff, float("-inf")))
    gamma_strict = torch.where(strict_mask, gamma_causal, 0.0)

    # Unit lower-triangular M = I + diag(beta) * ((K @ K^T) * gamma_strict)
    kk = torch.matmul(kc, kc.transpose(-1, -2))  # [n_c, H, C, C]
    m_mat = eye_c + bc.unsqueeze(-1) * (kk * gamma_strict)
    m_inv = _invert_unit_lower_tri_block(m_mat, eye_4=eye_4)  # [n_c, H, C, C]

    # Solve M U = diag(beta) V and M W = diag(beta * exp(G)) K across ALL chunks in parallel
    exp_g = torch.exp(g_cum)  # [n_c, H, C]
    u_all = torch.matmul(m_inv, bc.unsqueeze(-1) * vc)  # [n_c, H, C, d_v]
    w_all = torch.matmul(m_inv, (bc * exp_g).unsqueeze(-1) * kc)  # [n_c, H, C, d_k]
    del m_mat, m_inv

    # Precompute chunk-local attention & affine operators across ALL chunks in parallel
    qk_causal = torch.matmul(qc, kc.transpose(-1, -2)) * gamma_causal  # [n_c, H, C, C]
    del gamma_causal, gamma_strict, kk
    g_end = g_cum[..., -1]  # [n_c, H]
    decay_end = torch.exp(g_end)  # [n_c, H]
    r_vec = torch.exp(g_end.unsqueeze(-1) - g_cum)  # [n_c, H, C]
    k_scaled = kc * r_vec.unsqueeze(-1)  # [n_c, H, C, d_k]

    # Chunk transition operators: A_c [n_c, H, d_k, d_k], B_c [n_c, H, d_v, d_k]
    p_acc = decay_end.unsqueeze(-1).unsqueeze(-1) * eye_k - torch.matmul(
        w_all.transpose(-1, -2), k_scaled
    )
    q_acc = torch.matmul(u_all.transpose(-1, -2), k_scaled)
    del k_scaled, r_vec, decay_end, g_end

    # Hillis-Steele parallel associative prefix scan:
    # (P_2 o P_1)(S) = S (P_1 @ P_2) + (Q_1 @ P_2 + Q_2)
    stride = 1
    while stride < n_chunks:
        p_right = p_acc[stride:]
        p_new = torch.matmul(p_acc[:-stride], p_right)
        q_new = torch.matmul(q_acc[:-stride], p_right) + q_acc[stride:]
        p_acc = torch.cat([p_acc[:stride], p_new], dim=0)
        q_acc = torch.cat([q_acc[:stride], q_new], dim=0)
        del p_right, p_new, q_new
        stride *= 2

    # Compute ALL chunk boundary states in ONE batched matmul
    s0 = state.to(torch.float32)  # [1, H, d_v, d_k]
    s_all = torch.matmul(s0, p_acc) + q_acc  # [n_c, H, d_v, d_k]
    a_tot = p_acc[-1:].clone()
    b_tot = q_acc[-1:].clone()
    del p_acc, q_acc
    s_new = s_all[-1:]  # [1, H, d_v, d_k]
    if n_chunks == 1:
        s_before = s0
    else:
        s_before = torch.cat([s0, s_all[:-1]], dim=0)  # [n_c, H, d_v, d_k]
    del s_all

    # Compute ALL chunk outputs in 3 batched matmuls (zero Python loop)
    st_all = s_before.transpose(-1, -2)  # [n_c, H, d_k, d_v]
    del s_before
    d_all = u_all - torch.matmul(w_all, st_all)  # [n_c, H, C, d_v]
    del u_all, w_all
    o_all = exp_g.unsqueeze(-1) * torch.matmul(qc, st_all) + torch.matmul(
        qk_causal, d_all
    )  # [n_c, H, C, d_v]
    del st_all, d_all, qk_causal

    # Compose total affine summary with existing block affine if present
    if blk_affine is not None:
        a_prev = blk_affine[0].to(torch.float32)
        b_prev = blk_affine[1].to(torch.float32)
        b_tot = torch.matmul(b_prev, a_tot) + b_tot
        a_tot = torch.matmul(a_prev, a_tot)

    out = o_all.transpose(1, 2).reshape(n_chunks * c_sz, n_h, d_v)[:t_len].contiguous()
    return out, s_new, (a_tot, b_tot)


def run_shared_cache_gdn_step(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    conv_weights: torch.Tensor,
    conv_bias: Optional[torch.Tensor],
    activation: Optional[str],
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    layer_id: int,
    gdn_requests: Sequence[Tuple[int, int, Sequence[Any], Any]],
) -> torch.Tensor:
    """Execute one shared-cache GDN step across one or more requests.

    Each entry in ``gdn_requests`` is
    ``(tok_start, tok_end, context_blocks, write_to_block)``.

    For every request, the incoming recurrent state ``S`` is folded from
    ``context_blocks``' per-block affine summaries ``(A_hat, B_hat)`` (plus any
    prior tokens already in ``write_to_block`` when chunk-prefilling or decoding
    into a block not already in ``context_blocks``), the causal depthwise conv
    runs against the block's rolling conv tail, and both
    ``write_to_block.linear_affine[layer_id]`` and
    ``write_to_block.linear_conv_state[layer_id]`` are updated in place.
    """
    device = mixed_qkv.device
    orig_dtype = mixed_qkv.dtype
    conv_dim = int(conv_weights.shape[0])
    conv_kernel = int(conv_weights.shape[1])
    key_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim
    w_f = conv_weights.to(device=device, dtype=torch.float32)
    bias_f = (
        conv_bias.to(device=device, dtype=torch.float32)
        if conv_bias is not None
        else None
    )
    a_log_f = a_log.to(device=device, dtype=torch.float32)
    dt_bias_f = dt_bias.to(device=device, dtype=torch.float32)
    outputs = []

    for start, end, context_blocks, write_to in gdn_requests:
        t_req = end - start
        if t_req <= 0:
            continue

        # 1. Fold incoming recurrent state S from context_blocks
        #    (and write_to's prior tokens if write_to is not already in context_blocks).
        write_in_ctx = any(blk is write_to for blk in context_blocks)
        chain = [
            (blk.linear_affine[layer_id][0].to(device), blk.linear_affine[layer_id][1].to(device))
            for blk in context_blocks
            if layer_id in blk.linear_affine
        ]
        if not write_in_ctx and layer_id in write_to.linear_affine:
            wa, wb = write_to.linear_affine[layer_id]
            chain.append((wa.to(device), wb.to(device)))

        if chain:
            state = fold_gdn_affine_chain(chain)
        else:
            state = torch.zeros(
                (1, num_v_heads, head_v_dim, head_k_dim),
                dtype=torch.float32,
                device=device,
            )

        # 2. Pick incoming rolling causal-conv tail.
        #    If write_to already has tokens (chunked prefill or ongoing decode block),
        #    its own conv state is the most recent tail; otherwise inherit from
        #    the last block in context_blocks that has conv state.
        conv_src: Optional[torch.Tensor] = None
        if write_to.linear_conv_state.get(layer_id) is not None and (
            write_in_ctx or write_to.num_tokens > t_req
        ):
            conv_src = write_to.linear_conv_state[layer_id]
        else:
            for blk in reversed(context_blocks):
                c = blk.linear_conv_state.get(layer_id)
                if c is not None:
                    conv_src = c
                    break
        if conv_src is None:
            conv_state = torch.zeros(
                (conv_dim, conv_kernel), dtype=torch.float32, device=device
            )
        else:
            conv_state = conv_src.to(device=device, dtype=torch.float32)

        # 3. Causal depthwise 1D convolution (pure tensor ops for Ascend NPU compatibility).
        x_req = mixed_qkv[start:end].to(torch.float32).transpose(0, 1)  # [conv_dim, t_req]
        if conv_kernel > 1:
            conv_in = torch.cat([conv_state[:, -(conv_kernel - 1) :], x_req], dim=-1)
        else:
            conv_in = x_req
        if conv_kernel == 4:
            conv_out = (
                conv_in[:, 0:t_req] * w_f[:, 0:1]
                + conv_in[:, 1 : 1 + t_req] * w_f[:, 1:2]
                + conv_in[:, 2 : 2 + t_req] * w_f[:, 2:3]
                + conv_in[:, 3 : 3 + t_req] * w_f[:, 3:4]
            )
        else:
            conv_out = torch.zeros(
                (conv_dim, t_req), dtype=torch.float32, device=device
            )
            for k_idx in range(conv_kernel):
                conv_out = conv_out + conv_in[:, k_idx : k_idx + t_req] * w_f[:, k_idx : k_idx + 1]
        if bias_f is not None:
            conv_out = conv_out + bias_f.unsqueeze(-1)
        write_to.linear_conv_state[layer_id] = update_rolling_conv_state(
            conv_state, x_req
        ).to(orig_dtype)
        if activation == "silu":
            conv_out = F.silu(conv_out)
        conv_out = conv_out.transpose(0, 1)  # [t_req, conv_dim]

        # 4. Split Q/K/V, L2-normalize Q and K, apply GQA repeat.
        q_raw, k_raw, v_raw = conv_out.split([key_dim, key_dim, value_dim], dim=-1)
        q_v = q_raw.view(t_req, num_k_heads, head_k_dim)
        k_v = k_raw.view(t_req, num_k_heads, head_k_dim)
        q = q_v * torch.rsqrt((q_v * q_v).sum(dim=-1, keepdim=True).clamp_min(1e-12)) * (head_k_dim ** -0.5)
        k = k_v * torch.rsqrt((k_v * k_v).sum(dim=-1, keepdim=True).clamp_min(1e-12))
        v = v_raw.view(t_req, num_v_heads, head_v_dim)
        if num_v_heads != num_k_heads:
            rep = num_v_heads // num_k_heads
            q = q.repeat_interleave(rep, dim=1)
            k = k.repeat_interleave(rep, dim=1)

        # 5. Gates & delta-rule recurrence; accumulate per-block affine summary.
        beta = torch.sigmoid(b[start:end].to(torch.float32))  # [t_req, num_v_heads]
        g = -torch.exp(a_log_f).unsqueeze(0) * F.softplus(
            a[start:end].to(torch.float32) + dt_bias_f.unsqueeze(0)
        )

        blk_affine: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if layer_id in write_to.linear_affine:
            wa, wb = write_to.linear_affine[layer_id]
            blk_affine = (wa.to(device), wb.to(device))

        if t_req >= 2:
            # Fast exact chunkwise WY-transform (batched AI-Cube matmuls, zero Python loop over T)
            csz = 64 if t_req >= 64 else (32 if t_req >= 32 else (16 if t_req >= 16 else 8))
            req_out, state, blk_affine = _chunkwise_wy_gdn(
                q, k, v, beta, g, state, blk_affine, chunk_size=csz
            )
            write_to.linear_affine[layer_id] = blk_affine
            outputs.append(req_out)
        else:
            decay = torch.exp(g)  # [t_req, num_v_heads]
            req_outs = []
            for t in range(t_req):
                kt = k[t : t + 1]
                vt = v[t : t + 1]
                bt = beta[t : t + 1]
                dt = decay[t : t + 1]
                dt4 = dt.unsqueeze(-1).unsqueeze(-1)
                state = state * dt4
                v_hat = torch.matmul(state, kt.unsqueeze(-1)).squeeze(-1)
                state = state + (bt.unsqueeze(-1) * (vt - v_hat)).unsqueeze(-1) * kt.unsqueeze(-2)
                out_t = torch.matmul(state, q[t : t + 1].unsqueeze(-1)).squeeze(-1)
                req_outs.append(out_t)
                if blk_affine is None:
                    blk_affine = gdn_step_affine(kt, vt, bt, dt)
                else:
                    blk_affine = update_gdn_affine_rank1(
                        blk_affine[0], blk_affine[1], kt, vt, bt, dt
                    )
            if blk_affine is not None:
                write_to.linear_affine[layer_id] = blk_affine
            outputs.append(torch.cat(req_outs, dim=0))

    if not outputs:
        return torch.empty(
            (0, num_v_heads, head_v_dim), dtype=orig_dtype, device=device
        )
    return torch.cat(outputs, dim=0).to(orig_dtype)
