# SPDX-License-Identifier: Apache-2.0
"""Cross-device Triton kernels for shared-cache async agent attention.

Designed to run identically on both Huawei Ascend NPU (triton-ascend) and
NVIDIA CUDA GPUs without depending on FlashInfer. Every kernel provides a
pure-PyTorch fallback in case Triton compilation fails or is disabled via
``SGLANG_OMNI_DISABLE_SHARED_CACHE_TRITON=1``.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_DISABLE_TRITON = os.environ.get("SGLANG_OMNI_DISABLE_SHARED_CACHE_TRITON", "0") == "1"


# ---------------------------------------------------------------------------
# 1. Per-token RoPE rotation by arbitrary integer offset (block-rel K / seg Q)
# ---------------------------------------------------------------------------

@triton.jit
def _rope_offset_neox_kernel(
    x_ptr,
    offsets_ptr,
    cos_sin_ptr,
    out_ptr,
    stride_xn,
    stride_xh,
    stride_xd,
    stride_cn,
    stride_cd,
    n_heads: tl.constexpr,
    half_dim: tl.constexpr,
    max_pos: int,
    BLOCK_D: tl.constexpr,
):
    """Rotate x[n, h, :] using NeoX half-split RoPE at integer offsets[n]."""
    row_id = tl.program_id(0)
    n = row_id // n_heads
    h = row_id % n_heads

    off = tl.load(offsets_ptr + n).to(tl.int32)
    is_neg = off < 0
    abs_off = tl.where(is_neg, -off, off)
    abs_off = tl.minimum(abs_off, max_pos - 1)

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < half_dim

    c_base = cos_sin_ptr + abs_off * stride_cn
    cos = tl.load(c_base + d_offs * stride_cd, mask=d_mask, other=1.0).to(tl.float32)
    sin = tl.load(c_base + (d_offs + half_dim) * stride_cd, mask=d_mask, other=0.0).to(
        tl.float32
    )
    sin = tl.where(is_neg, -sin, sin)

    x_base = x_ptr + n * stride_xn + h * stride_xh
    o_base = out_ptr + n * stride_xn + h * stride_xh
    x1 = tl.load(x_base + d_offs * stride_xd, mask=d_mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + (d_offs + half_dim) * stride_xd, mask=d_mask, other=0.0).to(
        tl.float32
    )

    # Match SGLang / HuggingFace NeoX rotate_half:
    #   out1 = x1 * cos - x2 * sin
    #   out2 = x2 * cos + x1 * sin
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    tl.store(o_base + d_offs * stride_xd, out1.to(out_ptr.dtype.element_ty), mask=d_mask)
    tl.store(
        o_base + (d_offs + half_dim) * stride_xd,
        out2.to(out_ptr.dtype.element_ty),
        mask=d_mask,
    )


def apply_rope_offset_torch(
    x: torch.Tensor,
    offsets: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox_style: bool = True,
    rotary_dim: Optional[int] = None,
) -> torch.Tensor:
    """Reference PyTorch implementation of per-token offset RoPE rotation.

    Supports both full-head RoPE and Partial RoPE (``rotary_dim < head_dim``),
    where only ``x[..., :rotary_dim]`` is rotated and the tail passes through.
    """
    head_dim = x.shape[-1]
    rdim = head_dim if rotary_dim is None else int(rotary_dim)
    half_dim = rdim // 2
    orig_dtype = x.dtype
    max_pos = cos_sin_cache.shape[0]
    offs = offsets.to(torch.int64)
    abs_offs = offs.abs().clamp(max=max_pos - 1)
    cos = cos_sin_cache[abs_offs, :half_dim].to(torch.float32)
    sin = cos_sin_cache[abs_offs, half_dim : 2 * half_dim].to(torch.float32)
    sin = torch.where((offs < 0).unsqueeze(-1), -sin, sin)
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    x_rot = x[..., :rdim]
    if is_neox_style:
        x1 = x_rot[..., :half_dim].to(torch.float32)
        x2 = x_rot[..., half_dim:].to(torch.float32)
        out_rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    else:
        x1 = x_rot[..., 0::2].to(torch.float32)
        x2 = x_rot[..., 1::2].to(torch.float32)
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        out_rot = torch.stack([o1, o2], dim=-1).flatten(-2)

    if rdim < head_dim:
        return torch.cat([out_rot.to(orig_dtype), x[..., rdim:]], dim=-1)
    return out_rot.to(orig_dtype)


def apply_mrope_offset(
    x: torch.Tensor,
    positions_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_section: Tuple[int, int, int],
    rotary_dim: Optional[int] = None,
) -> torch.Tensor:
    """Apply 3-axis interleaved mRoPE (Qwen3.5 multimodal) at arbitrary 3D offsets.

    Args:
        x: ``[N, num_heads, head_dim]``
        positions_3d: ``[3, N]`` (or ``[N]`` broadcast across all 3 axes for text)
        inv_freq: ``[rotary_dim // 2]`` float32 inverse frequencies
        mrope_section: 3-tuple of section sizes summing to ``rotary_dim // 2``
        rotary_dim: optional partial RoPE dimension (defaults to ``head_dim``)
    """
    head_dim = x.shape[-1]
    rdim = head_dim if rotary_dim is None else int(rotary_dim)
    half_dim = rdim // 2
    orig_dtype = x.dtype

    if positions_3d.ndim == 1:
        pos = positions_3d.to(torch.float32).unsqueeze(0).expand(3, -1)
    else:
        pos = positions_3d.to(torch.float32)

    freqs = torch.einsum("an,d->and", pos, inv_freq.to(torch.float32))  # [3, N, half_dim]
    s0, s1, s2 = mrope_section
    assert s0 + s1 + s2 == half_dim, (
        f"mrope_section {mrope_section} must sum to {half_dim}"
    )
    parts = torch.split(freqs, [s0, s1, s2], dim=-1)
    angles = torch.cat([parts[0][0], parts[1][1], parts[2][2]], dim=-1)  # [N, half_dim]
    cos = torch.cos(angles).unsqueeze(1)  # [N, 1, half_dim]
    sin = torch.sin(angles).unsqueeze(1)

    x_rot = x[..., :rdim]
    x1 = x_rot[..., :half_dim].to(torch.float32)
    x2 = x_rot[..., half_dim:].to(torch.float32)
    out_rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(orig_dtype)
    if rdim < head_dim:
        return torch.cat([out_rot, x[..., rdim:]], dim=-1)
    return out_rot


def apply_mrope_from_cache(
    x: torch.Tensor,
    positions_3d: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    mrope_section: Sequence[int],
    mrope_interleaved: bool = True,
    is_neox_style: bool = True,
    rotary_dim: Optional[int] = None,
) -> torch.Tensor:
    """Apply 3D M-RoPE using an existing ``cos_sin_cache`` (matches Qwen4/SGLang).

    When ``positions_3d[0] == positions_3d[1] == positions_3d[2]`` (text tokens),
    the result matches ``apply_rope_offset_torch`` bit-for-bit.
    """
    if x.shape[0] == 0:
        return x.clone()
    head_dim = x.shape[-1]
    rdim = head_dim if rotary_dim is None else int(rotary_dim)
    half_dim = rdim // 2
    orig_dtype = x.dtype
    max_pos = cos_sin_cache.shape[0]

    s0, s1, s2 = (int(mrope_section[0]), int(mrope_section[1]), int(mrope_section[2]))
    assert s0 + s1 + s2 == half_dim, (
        f"mrope_section {tuple(mrope_section)} must sum to {half_dim}"
    )

    if positions_3d.ndim == 1:
        offs = positions_3d.to(torch.int64).unsqueeze(0).expand(3, -1)
    else:
        offs = positions_3d.to(torch.int64)
    abs_offs = offs.abs().clamp(max=max_pos - 1)
    cos_3 = cos_sin_cache[abs_offs, :half_dim].to(torch.float32)
    sin_3 = cos_sin_cache[abs_offs, half_dim : 2 * half_dim].to(torch.float32)
    sin_3 = torch.where((offs < 0).unsqueeze(-1), -sin_3, sin_3)

    if mrope_interleaved:
        cos = cos_3[0].clone()
        sin = sin_3[0].clone()
        cos[..., 1 : s1 * 3 : 3] = cos_3[1, ..., 1 : s1 * 3 : 3]
        cos[..., 2 : s2 * 3 : 3] = cos_3[2, ..., 2 : s2 * 3 : 3]
        sin[..., 1 : s1 * 3 : 3] = sin_3[1, ..., 1 : s1 * 3 : 3]
        sin[..., 2 : s2 * 3 : 3] = sin_3[2, ..., 2 : s2 * 3 : 3]
    else:
        cos = torch.cat(
            [m[i] for i, m in enumerate(cos_3.split([s0, s1, s2], dim=-1))],
            dim=-1,
        )
        sin = torch.cat(
            [m[i] for i, m in enumerate(sin_3.split([s0, s1, s2], dim=-1))],
            dim=-1,
        )

    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    x_rot = x[..., :rdim]
    if is_neox_style:
        x1 = x_rot[..., :half_dim].to(torch.float32)
        x2 = x_rot[..., half_dim:].to(torch.float32)
        out_rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    else:
        x1 = x_rot[..., 0::2].to(torch.float32)
        x2 = x_rot[..., 1::2].to(torch.float32)
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        out_rot = torch.stack([o1, o2], dim=-1).flatten(-2)

    if rdim < head_dim:
        return torch.cat([out_rot.to(orig_dtype), x[..., rdim:]], dim=-1)
    return out_rot.to(orig_dtype)


def apply_rope_offset(
    x: torch.Tensor,
    offsets: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox_style: bool = True,
    rotary_dim: Optional[int] = None,
) -> torch.Tensor:
    """Apply per-token RoPE rotation using Triton with PyTorch fallback.

    Args:
        x: ``[N, num_heads, head_dim]``
        offsets: ``[N]`` integer offsets (positive, zero, or negative)
        cos_sin_cache: ``[max_pos, rotary_dim]`` with ``[cos, sin]`` halves
        is_neox_style: True for half-split (Qwen3 default), False for interleaved
        rotary_dim: optional partial RoPE dim (rotates ``x[..., :rotary_dim]`` only)
    """
    if x.shape[0] == 0:
        return x.clone()
    head_dim = x.shape[-1]
    rdim = head_dim if rotary_dim is None else int(rotary_dim)
    if _DISABLE_TRITON or not is_neox_style or x.device.type == "cpu":
        return apply_rope_offset_torch(
            x, offsets, cos_sin_cache, is_neox_style=is_neox_style, rotary_dim=rdim
        )

    if rdim < head_dim:
        rot_part = apply_rope_offset(
            x[..., :rdim].contiguous(),
            offsets,
            cos_sin_cache,
            is_neox_style=is_neox_style,
            rotary_dim=None,
        )
        return torch.cat([rot_part, x[..., rdim:]], dim=-1)

    n_tokens, n_heads, _ = x.shape
    half_dim = rdim // 2
    block_d = triton.next_power_of_2(half_dim)
    x_c = x.contiguous()
    offsets_c = offsets.contiguous()
    csc_c = cos_sin_cache.contiguous()
    out = torch.empty_like(x_c)

    _rope_offset_neox_kernel[(n_tokens * n_heads,)](
        x_c,
        offsets_c,
        csc_c,
        out,
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
        csc_c.stride(0),
        csc_c.stride(1),
        n_heads=n_heads,
        half_dim=half_dim,
        max_pos=csc_c.shape[0],
        BLOCK_D=block_d,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Numerically stable LSE merge across segments (replaces flashinfer.merge_states)
# ---------------------------------------------------------------------------

@triton.jit
def _merge_attn_states_kernel(
    out_ptr,
    lse_ptr,
    merged_ptr,
    stride_ow,
    stride_om,
    stride_oh,
    stride_od,
    stride_lw,
    stride_lm,
    stride_lh,
    stride_mw,
    stride_mh,
    stride_md,
    num_segments: int,
    head_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Merge M partial (output, lse) states per (worker, head) using natural-log LSE."""
    w = tl.program_id(0)
    h = tl.program_id(1)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim

    # First pass: find max LSE across segments
    m_i = -float("inf")
    for s in range(0, num_segments):
        lse_s = tl.load(lse_ptr + w * stride_lw + s * stride_lm + h * stride_lh).to(
            tl.float32
        )
        m_i = tl.maximum(m_i, lse_s)

    # Second pass: accumulate exp(lse - max) * out
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    denom = 0.0
    for s in range(0, num_segments):
        lse_s = tl.load(lse_ptr + w * stride_lw + s * stride_lm + h * stride_lh).to(
            tl.float32
        )
        # Guard against -inf - (-inf) = NaN when all segments are masked
        is_valid = lse_s > -1e30
        wt = tl.where(is_valid, tl.exp(lse_s - m_i), 0.0)
        v_s = tl.load(
            out_ptr + w * stride_ow + s * stride_om + h * stride_oh + d_offs * stride_od,
            mask=d_mask & is_valid,
            other=0.0,
        ).to(tl.float32)
        acc += v_s * wt
        denom += wt

    safe_denom = tl.where(denom > 0.0, denom, 1.0)
    res = acc / safe_denom
    tl.store(
        merged_ptr + w * stride_mw + h * stride_mh + d_offs * stride_md,
        res.to(merged_ptr.dtype.element_ty),
        mask=d_mask,
    )


def merge_attn_states_torch(
    outputs: torch.Tensor,
    lses: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference PyTorch LSE state merge.

    Args:
        outputs: ``[W, M, Hq, D]``
        lses: ``[W, M, Hq]`` (natural-log LSE, ``-inf`` for padded segments)
    """
    orig_dtype = outputs.dtype
    lse_f = lses.to(torch.float32)
    m = lse_f.max(dim=1, keepdim=True).values  # [W, 1, Hq]
    valid = torch.isfinite(lse_f) & (lse_f > -1e30)
    safe_m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    weights = torch.where(valid, torch.exp(lse_f - safe_m), torch.zeros_like(lse_f))
    denom = weights.sum(dim=1)  # [W, Hq]
    safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    merged = (outputs.to(torch.float32) * weights.unsqueeze(-1)).sum(dim=1) / safe_denom.unsqueeze(-1)
    merged_lse = torch.where(denom > 0, safe_m.squeeze(1) + torch.log(safe_denom), torch.full_like(denom, float("-inf")))
    return merged.to(orig_dtype), merged_lse


def merge_attn_states(
    outputs: torch.Tensor,
    lses: torch.Tensor,
) -> torch.Tensor:
    """Merge ``[W, M, Hq, D]`` segment outputs weighted by natural-log ``lses [W, M, Hq]``."""
    w_dim, m_dim, h_dim, d_dim = outputs.shape
    if m_dim == 1:
        return outputs[:, 0]
    if _DISABLE_TRITON or outputs.device.type == "cpu":
        merged, _ = merge_attn_states_torch(outputs, lses)
        return merged

    out_c = outputs.contiguous()
    lse_c = lses.to(torch.float32).contiguous()
    merged = torch.empty((w_dim, h_dim, d_dim), dtype=out_c.dtype, device=out_c.device)
    block_d = triton.next_power_of_2(d_dim)

    _merge_attn_states_kernel[(w_dim, h_dim)](
        out_c,
        lse_c,
        merged,
        out_c.stride(0),
        out_c.stride(1),
        out_c.stride(2),
        out_c.stride(3),
        lse_c.stride(0),
        lse_c.stride(1),
        lse_c.stride(2),
        merged.stride(0),
        merged.stride(1),
        merged.stride(2),
        num_segments=m_dim,
        head_dim=d_dim,
        BLOCK_D=block_d,
    )
    return merged


# ---------------------------------------------------------------------------
# 3. Cross-device slot-indexed segment attention returning (out, lse)
# ---------------------------------------------------------------------------

@triton.jit
def _segment_attn_lse_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slots_ptr,
    slot_offsets_ptr,
    slot_lens_ptr,
    out_ptr,
    lse_ptr,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_vs,
    stride_vh,
    stride_vd,
    stride_on,
    stride_oh,
    stride_od,
    stride_ln,
    stride_lh,
    sm_scale: float,
    num_kv_heads: tl.constexpr,
    group_size: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Compute exact attention over arbitrary physical KV slots for one (sub_row, q_head).

    Each program handles one ``(sub_row, q_head)`` pair, iterating over
    ``slot_lens[sub_row]`` physical token slots stored in
    ``slots[slot_offsets[sub_row] : slot_offsets[sub_row] + slot_lens[sub_row]]``.
    Outputs both the attention result and its exact natural-log LSE.
    """
    row = tl.program_id(0)
    qh = tl.program_id(1)
    kvh = qh // group_size

    kv_start = tl.load(slot_offsets_ptr + row).to(tl.int32)
    kv_len = tl.load(slot_lens_ptr + row).to(tl.int32)

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim

    q = tl.load(
        q_ptr + row * stride_qn + qh * stride_qh + d_offs * stride_qd,
        mask=d_mask,
        other=0.0,
    ).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    for block_start in range(0, kv_len, BLOCK_N):
        n_offs = block_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < kv_len
        phys_slots = tl.load(slots_ptr + kv_start + n_offs, mask=n_mask, other=0).to(
            tl.int64
        )

        # Load K block [BLOCK_N, BLOCK_D]
        k_ptrs = (
            k_cache_ptr
            + phys_slots[:, None] * stride_ks
            + kvh * stride_kh
            + d_offs[None, :] * stride_kd
        )
        k = tl.load(k_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(
            tl.float32
        )

        # scores: [BLOCK_N]
        scores = tl.sum(k * q[None, :], axis=1) * sm_scale
        scores = tl.where(n_mask, scores, -float("inf"))

        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_new), 0.0)
        p = tl.where(n_mask, tl.exp(scores - m_new), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=0)

        # Load V block [BLOCK_N, BLOCK_D]
        v_ptrs = (
            v_cache_ptr
            + phys_slots[:, None] * stride_vs
            + kvh * stride_vh
            + d_offs[None, :] * stride_vd
        )
        v = tl.load(v_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(
            tl.float32
        )
        acc = acc * alpha + tl.sum(v * p[:, None], axis=0)
        m_i = m_new

    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / safe_l
    lse = tl.where(l_i > 0.0, m_i + tl.log(safe_l), -float("inf"))

    tl.store(
        out_ptr + row * stride_on + qh * stride_oh + d_offs * stride_od,
        out.to(out_ptr.dtype.element_ty),
        mask=d_mask,
    )
    tl.store(lse_ptr + row * stride_ln + qh * stride_lh, lse)


def segment_attn_lse_torch(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    slot_offsets: torch.Tensor,
    slot_lens: torch.Tensor,
    sm_scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference PyTorch slot-indexed attention returning ``(out, lse)``."""
    n_sub, n_q_heads, head_dim = q.shape
    n_kv_heads = k_cache.shape[1]
    group_size = n_q_heads // n_kv_heads
    out = torch.zeros_like(q)
    lse = torch.full((n_sub, n_q_heads), float("-inf"), dtype=torch.float32, device=q.device)

    offsets_cpu = slot_offsets.tolist()
    lens_cpu = slot_lens.tolist()
    for i in range(n_sub):
        length = int(lens_cpu[i])
        if length <= 0:
            continue
        start = int(offsets_cpu[i])
        idx = slots[start : start + length].to(torch.long)
        k = k_cache[idx].to(torch.float32)  # [L, Hkv, D]
        v = v_cache[idx].to(torch.float32)  # [L, Hkv, D]
        if group_size > 1:
            k = k.repeat_interleave(group_size, dim=1)  # [L, Hq, D]
            v = v.repeat_interleave(group_size, dim=1)
        qi = q[i].to(torch.float32)  # [Hq, D]
        scores = torch.einsum("hd,lhd->hl", qi, k) * sm_scale  # [Hq, L]
        lse_i = torch.logsumexp(scores, dim=-1)  # [Hq]
        probs = torch.exp(scores - lse_i.unsqueeze(-1))
        out_i = torch.einsum("hl,lhd->hd", probs, v)
        out[i] = out_i.to(q.dtype)
        lse[i] = lse_i
    return out, lse


def segment_attn_lse(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    slot_offsets: torch.Tensor,
    slot_lens: torch.Tensor,
    sm_scale: float,
    block_n: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cross-device slot-indexed segment attention returning ``(out, lse)``.

    Args:
        q: ``[N_sub, Hq, D]``
        k_cache: ``[num_slots, Hkv, D]`` (flat ``page_size=1`` view)
        v_cache: ``[num_slots, Hkv, D]``
        slots: ``[total_slot_refs]`` int32/int64 physical slot indices
        slot_offsets: ``[N_sub]`` int32/int64 starting index into ``slots``
        slot_lens: ``[N_sub]`` int32/int64 valid slot count per sub-row
        sm_scale: attention scaling factor (``head_dim ** -0.5``)
    """
    n_sub, n_q_heads, head_dim = q.shape
    if n_sub == 0:
        return (
            torch.empty_like(q),
            torch.empty((0, n_q_heads), dtype=torch.float32, device=q.device),
        )
    if _DISABLE_TRITON or q.device.type == "cpu":
        return segment_attn_lse_torch(
            q, k_cache, v_cache, slots, slot_offsets, slot_lens, sm_scale
        )

    n_kv_heads = k_cache.shape[1]
    group_size = n_q_heads // n_kv_heads
    q_c = q.contiguous()
    slots_c = slots.contiguous()
    off_c = slot_offsets.contiguous()
    len_c = slot_lens.contiguous()

    out = torch.empty_like(q_c)
    lse = torch.empty((n_sub, n_q_heads), dtype=torch.float32, device=q_c.device)
    block_d = triton.next_power_of_2(head_dim)

    _segment_attn_lse_kernel[(n_sub, n_q_heads)](
        q_c,
        k_cache,
        v_cache,
        slots_c,
        off_c,
        len_c,
        out,
        lse,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        sm_scale=float(sm_scale),
        num_kv_heads=n_kv_heads,
        group_size=group_size,
        head_dim=head_dim,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
    )
    return out, lse


# ---------------------------------------------------------------------------
# 4. Chunked causal self-prefill kernel returning (out, lse) — O(S) metadata
# ---------------------------------------------------------------------------

@triton.jit
def _causal_prefill_self_lse_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slots_ptr,
    req_slot_offsets_ptr,
    req_id_ptr,
    q_causal_len_ptr,
    out_ptr,
    lse_ptr,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_vs,
    stride_vh,
    stride_vd,
    stride_on,
    stride_oh,
    stride_od,
    stride_ln,
    stride_lh,
    sm_scale: float,
    num_kv_heads: tl.constexpr,
    group_size: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Causal extend prefill over a block's OWN slots without O(S^2) slot expansion.

    For each query token ``q_row``, it reads the owning request's slot range
    starting at ``req_slot_offsets[req_id[q_row]]`` up to valid length
    ``q_causal_len[q_row]`` (= ``prefix_len + local_t + 1``).
    """
    q_row = tl.program_id(0)
    qh = tl.program_id(1)
    kvh = qh // group_size

    rid = tl.load(req_id_ptr + q_row).to(tl.int32)
    kv_start = tl.load(req_slot_offsets_ptr + rid).to(tl.int32)
    kv_len = tl.load(q_causal_len_ptr + q_row).to(tl.int32)

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim

    q = tl.load(
        q_ptr + q_row * stride_qn + qh * stride_qh + d_offs * stride_qd,
        mask=d_mask,
        other=0.0,
    ).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    for block_start in range(0, kv_len, BLOCK_N):
        n_offs = block_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < kv_len
        phys_slots = tl.load(slots_ptr + kv_start + n_offs, mask=n_mask, other=0).to(
            tl.int64
        )
        k_ptrs = (
            k_cache_ptr
            + phys_slots[:, None] * stride_ks
            + kvh * stride_kh
            + d_offs[None, :] * stride_kd
        )
        k = tl.load(k_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(
            tl.float32
        )
        scores = tl.sum(k * q[None, :], axis=1) * sm_scale
        scores = tl.where(n_mask, scores, -float("inf"))

        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_new), 0.0)
        p = tl.where(n_mask, tl.exp(scores - m_new), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=0)
        v_ptrs = (
            v_cache_ptr
            + phys_slots[:, None] * stride_vs
            + kvh * stride_vh
            + d_offs[None, :] * stride_vd
        )
        v = tl.load(v_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(
            tl.float32
        )
        acc = acc * alpha + tl.sum(v * p[:, None], axis=0)
        m_i = m_new

    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / safe_l
    lse = tl.where(l_i > 0.0, m_i + tl.log(safe_l), -float("inf"))

    tl.store(
        out_ptr + q_row * stride_on + qh * stride_oh + d_offs * stride_od,
        out.to(out_ptr.dtype.element_ty),
        mask=d_mask,
    )
    tl.store(lse_ptr + q_row * stride_ln + qh * stride_lh, lse)


def causal_prefill_self_lse(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    req_slots: torch.Tensor,
    req_slot_offsets: torch.Tensor,
    q_req_id: torch.Tensor,
    q_causal_len: torch.Tensor,
    sm_scale: float,
    block_n: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """O(S) causal extend prefill self-attention returning ``(out, lse)``.

    Args:
        q: ``[total_q_tokens, Hq, D]`` (already rotated to block-relative positions)
        k_cache, v_cache: ``[num_slots, Hkv, D]``
        req_slots: ``[sum(prefix_len + s_len)]`` concatenated physical slots per request
        req_slot_offsets: ``[num_reqs]`` starting index into ``req_slots``
        q_req_id: ``[total_q_tokens]`` request index owning each query row
        q_causal_len: ``[total_q_tokens]`` ``prefix_len + local_t + 1``
    """
    n_q, n_q_heads, head_dim = q.shape
    if n_q == 0:
        return (
            torch.empty_like(q),
            torch.empty((0, n_q_heads), dtype=torch.float32, device=q.device),
        )
    if _DISABLE_TRITON or q.device.type == "cpu":
        # Expand to generic torch reference
        req_off_cpu = req_slot_offsets.tolist()
        req_id_cpu = q_req_id.tolist()
        offsets = torch.tensor(
            [req_off_cpu[r] for r in req_id_cpu], dtype=torch.int32, device=q.device
        )
        return segment_attn_lse_torch(
            q, k_cache, v_cache, req_slots, offsets, q_causal_len, sm_scale
        )

    n_kv_heads = k_cache.shape[1]
    group_size = n_q_heads // n_kv_heads
    q_c = q.contiguous()
    out = torch.empty_like(q_c)
    lse = torch.empty((n_q, n_q_heads), dtype=torch.float32, device=q_c.device)
    block_d = triton.next_power_of_2(head_dim)

    _causal_prefill_self_lse_kernel[(n_q, n_q_heads)](
        q_c,
        k_cache,
        v_cache,
        req_slots.contiguous(),
        req_slot_offsets.contiguous(),
        q_req_id.contiguous(),
        q_causal_len.contiguous(),
        out,
        lse,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        sm_scale=float(sm_scale),
        num_kv_heads=n_kv_heads,
        group_size=group_size,
        head_dim=head_dim,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
    )
    return out, lse


# ---------------------------------------------------------------------------
# 5. Fused multi-segment decode attention:
#    Q-gather + per-segment Q RoPE + paged KV attn + online LSE merge in 1 kernel
# ---------------------------------------------------------------------------

@triton.jit
def _fused_multi_seg_decode_neox_kernel(
    q_ptr,
    cos_sin_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slots_ptr,
    seg_q_pos_ptr,
    seg_offsets_ptr,
    seg_lens_ptr,
    out_ptr,
    stride_qw,
    stride_qh,
    stride_qd,
    stride_cn,
    stride_cd,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_vs,
    stride_vh,
    stride_vd,
    stride_ow,
    stride_oh,
    stride_od,
    sm_scale: float,
    max_pos: int,
    max_segments: tl.constexpr,
    group_size: tl.constexpr,
    head_dim: tl.constexpr,
    half_dim: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    """Single-kernel multi-segment decode with in-register NeoX Q rotation.

    Replaces:
      ``q_sub = q[sub_q_row]``
      ``q_sub_rot = apply_rope_offset(q_sub, sub_q_rope_pos, cos_sin_cache)``
      ``seg_out, seg_lse = segment_attn_lse(...)``
      ``merged = merge_attn_states(seg_out, seg_lse)``
    with a single fused kernel and zero intermediate ``[W*M, Hq, D]`` HBM traffic.
    """
    w = tl.program_id(0)
    qh = tl.program_id(1)
    kvh = qh // group_size

    h_offs = tl.arange(0, BLOCK_HALF)
    h_mask = h_offs < half_dim

    q_base = q_ptr + w * stride_qw + qh * stride_qh
    q1 = tl.load(q_base + h_offs * stride_qd, mask=h_mask, other=0.0).to(tl.float32)
    q2 = tl.load(q_base + (h_offs + half_dim) * stride_qd, mask=h_mask, other=0.0).to(
        tl.float32
    )

    m_i = -float("inf")
    l_i = 0.0
    acc1 = tl.zeros([BLOCK_HALF], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_HALF], dtype=tl.float32)

    for seg in range(0, max_segments):
        flat = w * max_segments + seg
        kv_len = tl.load(seg_lens_ptr + flat).to(tl.int32)
        if kv_len > 0:
            kv_start = tl.load(seg_offsets_ptr + flat).to(tl.int32)
            q_off = tl.load(seg_q_pos_ptr + flat).to(tl.int32)
            is_neg = q_off < 0
            abs_off = tl.where(is_neg, -q_off, q_off)
            abs_off = tl.minimum(abs_off, max_pos - 1)

            c_base = cos_sin_ptr + abs_off * stride_cn
            cos = tl.load(c_base + h_offs * stride_cd, mask=h_mask, other=1.0).to(
                tl.float32
            )
            sin = tl.load(
                c_base + (h_offs + half_dim) * stride_cd, mask=h_mask, other=0.0
            ).to(tl.float32)
            sin = tl.where(is_neg, -sin, sin)

            # In-register NeoX rotation of Q for this segment
            qr1 = q1 * cos - q2 * sin
            qr2 = q2 * cos + q1 * sin

            for block_start in range(0, kv_len, BLOCK_N):
                n_offs = block_start + tl.arange(0, BLOCK_N)
                n_mask = n_offs < kv_len
                phys_slots = tl.load(
                    slots_ptr + kv_start + n_offs, mask=n_mask, other=0
                ).to(tl.int64)

                k_base = k_cache_ptr + phys_slots[:, None] * stride_ks + kvh * stride_kh
                k1 = tl.load(
                    k_base + h_offs[None, :] * stride_kd,
                    mask=n_mask[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                k2 = tl.load(
                    k_base + (h_offs[None, :] + half_dim) * stride_kd,
                    mask=n_mask[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)

                scores = (
                    tl.sum(k1 * qr1[None, :], axis=1)
                    + tl.sum(k2 * qr2[None, :], axis=1)
                ) * sm_scale
                scores = tl.where(n_mask, scores, -float("inf"))

                m_ij = tl.max(scores, axis=0)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_new), 0.0)
                p = tl.where(n_mask, tl.exp(scores - m_new), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=0)

                v_base = v_cache_ptr + phys_slots[:, None] * stride_vs + kvh * stride_vh
                v1 = tl.load(
                    v_base + h_offs[None, :] * stride_vd,
                    mask=n_mask[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                v2 = tl.load(
                    v_base + (h_offs[None, :] + half_dim) * stride_vd,
                    mask=n_mask[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)

                acc1 = acc1 * alpha + tl.sum(v1 * p[:, None], axis=0)
                acc2 = acc2 * alpha + tl.sum(v2 * p[:, None], axis=0)
                m_i = m_new

    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    o_base = out_ptr + w * stride_ow + qh * stride_oh
    tl.store(
        o_base + h_offs * stride_od,
        (acc1 / safe_l).to(out_ptr.dtype.element_ty),
        mask=h_mask,
    )
    tl.store(
        o_base + (h_offs + half_dim) * stride_od,
        (acc2 / safe_l).to(out_ptr.dtype.element_ty),
        mask=h_mask,
    )


@triton.jit
def _fused_multi_seg_decode_partial_neox_kernel(
    q_ptr,
    cos_sin_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slots_ptr,
    seg_q_pos_ptr,
    seg_offsets_ptr,
    seg_lens_ptr,
    out_ptr,
    stride_qw,
    stride_qh,
    stride_qd,
    stride_cn,
    stride_cd,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_vs,
    stride_vh,
    stride_vd,
    stride_ow,
    stride_oh,
    stride_od,
    sm_scale: float,
    max_pos: int,
    max_segments: tl.constexpr,
    group_size: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rot: tl.constexpr,
    pass_dim: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_HALF_ROT: tl.constexpr,
    BLOCK_PASS: tl.constexpr,
):
    """Single-kernel multi-segment decode with Partial NeoX RoPE (e.g. Qwen4 d=256, r=64)."""
    w = tl.program_id(0)
    qh = tl.program_id(1)
    kvh = qh // group_size

    r_offs = tl.arange(0, BLOCK_HALF_ROT)
    r_mask = r_offs < half_rot
    p_offs = tl.arange(0, BLOCK_PASS)
    p_mask = p_offs < pass_dim

    q_base = q_ptr + w * stride_qw + qh * stride_qh
    q_r1 = tl.load(q_base + r_offs * stride_qd, mask=r_mask, other=0.0).to(tl.float32)
    q_r2 = tl.load(
        q_base + (r_offs + half_rot) * stride_qd, mask=r_mask, other=0.0
    ).to(tl.float32)
    q_p = tl.load(
        q_base + (p_offs + rotary_dim) * stride_qd, mask=p_mask, other=0.0
    ).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc_r1 = tl.zeros([BLOCK_HALF_ROT], dtype=tl.float32)
    acc_r2 = tl.zeros([BLOCK_HALF_ROT], dtype=tl.float32)
    acc_p = tl.zeros([BLOCK_PASS], dtype=tl.float32)

    for seg in range(0, max_segments):
        flat = w * max_segments + seg
        kv_len = tl.load(seg_lens_ptr + flat).to(tl.int32)
        if kv_len > 0:
            kv_start = tl.load(seg_offsets_ptr + flat).to(tl.int32)
            q_off = tl.load(seg_q_pos_ptr + flat).to(tl.int32)
            is_neg = q_off < 0
            abs_off = tl.where(is_neg, -q_off, q_off)
            abs_off = tl.minimum(abs_off, max_pos - 1)

            c_base = cos_sin_ptr + abs_off * stride_cn
            cos = tl.load(c_base + r_offs * stride_cd, mask=r_mask, other=1.0).to(
                tl.float32
            )
            sin = tl.load(
                c_base + (r_offs + half_rot) * stride_cd, mask=r_mask, other=0.0
            ).to(tl.float32)
            sin = tl.where(is_neg, -sin, sin)

            qr1 = q_r1 * cos - q_r2 * sin
            qr2 = q_r2 * cos + q_r1 * sin

            for block_start in range(0, kv_len, BLOCK_N):
                n_offs = block_start + tl.arange(0, BLOCK_N)
                n_mask = n_offs < kv_len
                phys_slots = tl.load(
                    slots_ptr + kv_start + n_offs, mask=n_mask, other=0
                ).to(tl.int64)

                k_base = k_cache_ptr + phys_slots[:, None] * stride_ks + kvh * stride_kh
                k_r1 = tl.load(
                    k_base + r_offs[None, :] * stride_kd,
                    mask=n_mask[:, None] & r_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                k_r2 = tl.load(
                    k_base + (r_offs[None, :] + half_rot) * stride_kd,
                    mask=n_mask[:, None] & r_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                k_p = tl.load(
                    k_base + (p_offs[None, :] + rotary_dim) * stride_kd,
                    mask=n_mask[:, None] & p_mask[None, :],
                    other=0.0,
                ).to(tl.float32)

                scores = (
                    tl.sum(k_r1 * qr1[None, :], axis=1)
                    + tl.sum(k_r2 * qr2[None, :], axis=1)
                    + tl.sum(k_p * q_p[None, :], axis=1)
                ) * sm_scale
                scores = tl.where(n_mask, scores, -float("inf"))

                m_ij = tl.max(scores, axis=0)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_new), 0.0)
                p = tl.where(n_mask, tl.exp(scores - m_new), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=0)

                v_base = v_cache_ptr + phys_slots[:, None] * stride_vs + kvh * stride_vh
                v_r1 = tl.load(
                    v_base + r_offs[None, :] * stride_vd,
                    mask=n_mask[:, None] & r_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                v_r2 = tl.load(
                    v_base + (r_offs[None, :] + half_rot) * stride_vd,
                    mask=n_mask[:, None] & r_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                v_p = tl.load(
                    v_base + (p_offs[None, :] + rotary_dim) * stride_vd,
                    mask=n_mask[:, None] & p_mask[None, :],
                    other=0.0,
                ).to(tl.float32)

                acc_r1 = acc_r1 * alpha + tl.sum(v_r1 * p[:, None], axis=0)
                acc_r2 = acc_r2 * alpha + tl.sum(v_r2 * p[:, None], axis=0)
                acc_p = acc_p * alpha + tl.sum(v_p * p[:, None], axis=0)
                m_i = m_new

    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    o_base = out_ptr + w * stride_ow + qh * stride_oh
    tl.store(
        o_base + r_offs * stride_od,
        (acc_r1 / safe_l).to(out_ptr.dtype.element_ty),
        mask=r_mask,
    )
    tl.store(
        o_base + (r_offs + half_rot) * stride_od,
        (acc_r2 / safe_l).to(out_ptr.dtype.element_ty),
        mask=r_mask,
    )
    tl.store(
        o_base + (p_offs + rotary_dim) * stride_od,
        (acc_p / safe_l).to(out_ptr.dtype.element_ty),
        mask=p_mask,
    )


def fused_multi_seg_decode(
    q: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    seg_q_pos: torch.Tensor,
    seg_offsets: torch.Tensor,
    seg_lens: torch.Tensor,
    max_segments: int,
    sm_scale: float,
    is_neox_style: bool = True,
    block_n: int = 64,
    rotary_dim: Optional[int] = None,
) -> torch.Tensor:
    """Fused multi-segment decode attention with in-register NeoX Q rotation.

    Supports both full RoPE (``rotary_dim == head_dim``) and partial RoPE
    (``rotary_dim < head_dim``, e.g., Qwen4 ``head_dim=256, rotary_dim=64``).

    Args:
        q: ``[W, Hq, D]`` (RMS-normalized, unrotated!)
        cos_sin_cache: ``[max_pos, rotary_dim]``
        k_cache, v_cache: ``[num_slots, Hkv, D]``
        slots: ``[total_slot_refs]`` int32
        seg_q_pos: ``[W * max_segments]`` int32 (segment-relative Q RoPE offset)
        seg_offsets: ``[W * max_segments]`` int32
        seg_lens: ``[W * max_segments]`` int32 (0 for padded segments)
    """
    w_dim, n_q_heads, head_dim = q.shape
    r_dim = head_dim if rotary_dim is None else int(rotary_dim)
    if _DISABLE_TRITON or not is_neox_style or q.device.type == "cpu":
        # Fallback to unfused 3-step path
        sub_q_row = torch.arange(w_dim, dtype=torch.long, device=q.device).repeat_interleave(
            max_segments
        )
        q_sub_rot = apply_rope_offset(
            q[sub_q_row],
            seg_q_pos,
            cos_sin_cache,
            is_neox_style=is_neox_style,
            rotary_dim=r_dim,
        )
        seg_out, seg_lse = segment_attn_lse(
            q_sub_rot, k_cache, v_cache, slots, seg_offsets, seg_lens, sm_scale, block_n
        )
        return merge_attn_states(
            seg_out.view(w_dim, max_segments, n_q_heads, head_dim),
            seg_lse.view(w_dim, max_segments, n_q_heads),
        )

    n_kv_heads = k_cache.shape[1]
    group_size = n_q_heads // n_kv_heads
    q_c = q.contiguous()
    csc_c = cos_sin_cache.contiguous()
    out = torch.empty_like(q_c)

    if r_dim < head_dim:
        half_rot = r_dim // 2
        pass_dim = head_dim - r_dim
        _fused_multi_seg_decode_partial_neox_kernel[(w_dim, n_q_heads)](
            q_c,
            csc_c,
            k_cache,
            v_cache,
            slots.contiguous(),
            seg_q_pos.contiguous(),
            seg_offsets.contiguous(),
            seg_lens.contiguous(),
            out,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            csc_c.stride(0),
            csc_c.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            sm_scale=float(sm_scale),
            max_pos=csc_c.shape[0],
            max_segments=max_segments,
            group_size=group_size,
            head_dim=head_dim,
            rotary_dim=r_dim,
            half_rot=half_rot,
            pass_dim=pass_dim,
            BLOCK_N=block_n,
            BLOCK_HALF_ROT=triton.next_power_of_2(half_rot),
            BLOCK_PASS=triton.next_power_of_2(pass_dim),
        )
        return out

    half_dim = head_dim // 2
    block_half = triton.next_power_of_2(half_dim)
    _fused_multi_seg_decode_neox_kernel[(w_dim, n_q_heads)](
        q_c,
        csc_c,
        k_cache,
        v_cache,
        slots.contiguous(),
        seg_q_pos.contiguous(),
        seg_offsets.contiguous(),
        seg_lens.contiguous(),
        out,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        csc_c.stride(0),
        csc_c.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        sm_scale=float(sm_scale),
        max_pos=csc_c.shape[0],
        max_segments=max_segments,
        group_size=group_size,
        head_dim=head_dim,
        half_dim=half_dim,
        BLOCK_N=block_n,
        BLOCK_HALF=block_half,
    )
    return out


# ---------------------------------------------------------------------------
# 6. Fused Gated DeltaNet (GDN) single-step decode recurrence
# ---------------------------------------------------------------------------


@triton.jit
def _fused_gdn_decode_recurrence_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    beta_ptr,
    decay_ptr,
    state_ptr,
    out_ptr,
    stride_qw,
    stride_qh,
    stride_qk,
    stride_kw,
    stride_kh,
    stride_kk,
    stride_vw,
    stride_vh,
    stride_vv,
    stride_bw,
    stride_bh,
    stride_dw,
    stride_dh,
    stride_sw,
    stride_sh,
    stride_sv,
    stride_sk,
    stride_ow,
    stride_oh,
    stride_ov,
    d_v: tl.constexpr,
    d_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Single-pass in-place rank-1 GDN decode recurrence.

    Computes for each ``(w, h)``:
      ``S *= decay``
      ``v_hat = S @ k``
      ``S += beta * (v - v_hat) k^T``
      ``out = S @ q``
    with a single HBM read + write of ``S`` (replacing 5 separate kernel launches).
    """
    w = tl.program_id(0)
    h = tl.program_id(1)

    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < d_k

    k_vec = tl.load(k_ptr + w * stride_kw + h * stride_kh + k_offs * stride_kk, mask=k_mask, other=0.0).to(tl.float32)
    q_vec = tl.load(q_ptr + w * stride_qw + h * stride_qh + k_offs * stride_qk, mask=k_mask, other=0.0).to(tl.float32)
    b_val = tl.load(beta_ptr + w * stride_bw + h * stride_bh).to(tl.float32)
    d_val = tl.load(decay_ptr + w * stride_dw + h * stride_dh).to(tl.float32)

    s_base = state_ptr + w * stride_sw + h * stride_sh
    v_base = v_ptr + w * stride_vw + h * stride_vh
    o_base = out_ptr + w * stride_ow + h * stride_oh

    for v_start in range(0, d_v, BLOCK_V):
        v_offs = v_start + tl.arange(0, BLOCK_V)
        v_mask = v_offs < d_v
        mask_2d = v_mask[:, None] & k_mask[None, :]

        s_ptrs = s_base + v_offs[:, None] * stride_sv + k_offs[None, :] * stride_sk
        s_tile = tl.load(s_ptrs, mask=mask_2d, other=0.0).to(tl.float32)
        v_tile = tl.load(v_base + v_offs * stride_vv, mask=v_mask, other=0.0).to(tl.float32)

        s_tile = s_tile * d_val
        v_hat = tl.sum(s_tile * k_vec[None, :], axis=1)
        delta = b_val * (v_tile - v_hat)
        s_tile = s_tile + delta[:, None] * k_vec[None, :]
        out_tile = tl.sum(s_tile * q_vec[None, :], axis=1)

        tl.store(s_ptrs, s_tile, mask=mask_2d)
        tl.store(o_base + v_offs * stride_ov, out_tile, mask=v_mask)


def fused_gdn_decode_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    gdn_state: torch.Tensor,
    block_v: int = 16,
) -> torch.Tensor:
    """Fused in-place GDN single-step decode recurrence.

    Args:
        q, k: ``[W, H_v, d_k]`` float32
        v: ``[W, H_v, d_v]`` float32
        beta, decay: ``[W, H_v]`` float32
        gdn_state: ``[W, H_v, d_v, d_k]`` float32 (mutated in place)

    Returns:
        ``out`` of shape ``[W, H_v, d_v]`` float32.
    """
    if _DISABLE_TRITON or q.device.type == "cpu":
        gdn_state.mul_(decay.to(torch.float32).unsqueeze(-1).unsqueeze(-1))
        kf = k.to(torch.float32)
        vf = v.to(torch.float32)
        v_hat = torch.matmul(gdn_state, kf.unsqueeze(-1)).squeeze(-1)
        delta = beta.to(torch.float32).unsqueeze(-1) * (vf - v_hat)
        gdn_state.add_(delta.unsqueeze(-1) * kf.unsqueeze(-2))
        return torch.matmul(gdn_state, q.to(torch.float32).unsqueeze(-1)).squeeze(-1)

    w_dim, n_h, d_k = q.shape
    d_v = v.shape[-1]
    q_c = q.to(torch.float32).contiguous()
    k_c = k.to(torch.float32).contiguous()
    v_c = v.to(torch.float32).contiguous()
    b_c = beta.to(torch.float32).contiguous()
    d_c = decay.to(torch.float32).contiguous()
    out = torch.empty((w_dim, n_h, d_v), dtype=torch.float32, device=q.device)

    _fused_gdn_decode_recurrence_kernel[(w_dim, n_h)](
        q_c,
        k_c,
        v_c,
        b_c,
        d_c,
        gdn_state,
        out,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        v_c.stride(0),
        v_c.stride(1),
        v_c.stride(2),
        b_c.stride(0),
        b_c.stride(1),
        d_c.stride(0),
        d_c.stride(1),
        gdn_state.stride(0),
        gdn_state.stride(1),
        gdn_state.stride(2),
        gdn_state.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        d_v=d_v,
        d_k=d_k,
        BLOCK_K=triton.next_power_of_2(d_k),
        BLOCK_V=block_v,
    )
    return out


# ---------------------------------------------------------------------------
# 7. Fused multi-step GDN verify/decode recurrence (proven grid=(W, H_v), BV=32)
# ---------------------------------------------------------------------------


@triton.jit
def _fused_gdn_verify_recurrence_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    beta_ptr,
    decay_ptr,
    gdn_state_ptr,
    gdn_hist_ptr,
    out_ptr,
    s_q_w,
    s_q_s,
    s_q_h,
    s_v_w,
    s_v_s,
    s_v_h,
    s_bd_w,
    s_bd_s,
    s_gs_w,
    s_gs_h,
    s_gs_v,
    s_gs_k,
    s_gh_s,
    s_gh_w,
    s_gh_h,
    s_gh_v,
    s_gh_k,
    s_o_w,
    s_o_s,
    s_o_h,
    num_k_heads: tl.constexpr,
    num_v_heads: tl.constexpr,
    d_k: tl.constexpr,
    d_v: tl.constexpr,
    K_VER: tl.constexpr,
    SAVE_HIST: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Multi-step GDN recurrence reading ``q/k`` with GQA indexing (zero repeat_interleave).

    Reads ``gdn_state[w, h_v, v_tile, :]`` ONCE per ``v_start`` tile, advances
    ``K_VER`` rank-1 delta-rule steps in registers, optionally writes
    ``gdn_state_hist[step]``, stores ``out`` directly in model dtype, and writes
    final ``gdn_state`` ONCE.
    """
    w = tl.program_id(0)
    h_v = tl.program_id(1)
    rep: tl.constexpr = num_v_heads // num_k_heads
    h_k = h_v // rep

    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < d_k
    out_dtype = out_ptr.dtype.element_ty

    for v_start in range(0, d_v, BLOCK_V):
        v_offs = v_start + tl.arange(0, BLOCK_V)
        v_mask = v_offs < d_v
        mask_2d = v_mask[:, None] & k_mask[None, :]

        gs_ptrs = (
            gdn_state_ptr
            + w * s_gs_w
            + h_v * s_gs_h
            + v_offs[:, None] * s_gs_v
            + k_offs[None, :] * s_gs_k
        )
        s_tile = tl.load(gs_ptrs, mask=mask_2d, other=0.0).to(tl.float32)

        for step in range(K_VER):
            q_vec = tl.load(q_ptr + w * s_q_w + step * s_q_s + h_k * s_q_h + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            k_vec = tl.load(k_ptr + w * s_q_w + step * s_q_s + h_k * s_q_h + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            v_tile = tl.load(v_ptr + w * s_v_w + step * s_v_s + h_v * s_v_h + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            beta = tl.load(beta_ptr + w * s_bd_w + step * s_bd_s + h_v).to(tl.float32)
            decay = tl.load(decay_ptr + w * s_bd_w + step * s_bd_s + h_v).to(tl.float32)

            s_tile = s_tile * decay
            v_hat = tl.sum(s_tile * k_vec[None, :], axis=1)
            delta = beta * (v_tile - v_hat)
            s_tile = s_tile + delta[:, None] * k_vec[None, :]
            out_tile = tl.sum(s_tile * q_vec[None, :], axis=1)

            tl.store(out_ptr + w * s_o_w + step * s_o_s + h_v * s_o_h + v_offs, out_tile.to(out_dtype), mask=v_mask)
            if SAVE_HIST:
                gh_ptrs = (
                    gdn_hist_ptr
                    + step * s_gh_s
                    + w * s_gh_w
                    + h_v * s_gh_h
                    + v_offs[:, None] * s_gh_v
                    + k_offs[None, :] * s_gh_k
                )
                tl.store(gh_ptrs, s_tile, mask=mask_2d)

        tl.store(gs_ptrs, s_tile, mask=mask_2d)


def fused_gdn_verify_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    gdn_state: torch.Tensor,
    out_dtype: torch.dtype,
    gdn_state_hist: Optional[torch.Tensor] = None,
    block_v: int = 32,
) -> Optional[torch.Tensor]:
    """Fused multi-step GDN recurrence with GQA indexing and optional history snapshots.

    Args:
        q, k: ``[W, K_VER, H_k, d_k]`` float32
        v: ``[W, K_VER, H_v, d_v]`` float32
        beta, decay: ``[W, K_VER, H_v]`` float32
        gdn_state: ``[W, H_v, d_v, d_k]`` float32 (mutated in place)
        gdn_state_hist: optional ``[K_VER, W, H_v, d_v, d_k]`` float32

    Returns:
        ``out`` of shape ``[W, K_VER, H_v, d_v]`` in ``out_dtype``, or ``None``
        when Triton is disabled / on CPU.
    """
    if _DISABLE_TRITON or q.device.type == "cpu":
        return None
    w_dim, k_ver, num_k_heads, d_k = q.shape
    num_v_heads = v.shape[2]
    d_v = v.shape[3]
    save_hist = gdn_state_hist is not None
    gh = gdn_state_hist if save_hist else gdn_state
    out = torch.empty((w_dim, k_ver, num_v_heads, d_v), dtype=out_dtype, device=q.device)
    _fused_gdn_verify_recurrence_kernel[(w_dim, num_v_heads)](
        q,
        k,
        v,
        beta,
        decay,
        gdn_state,
        gh,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        beta.stride(0),
        beta.stride(1),
        gdn_state.stride(0),
        gdn_state.stride(1),
        gdn_state.stride(2),
        gdn_state.stride(3),
        gh.stride(0) if save_hist else 0,
        gh.stride(1) if save_hist else 0,
        gh.stride(2) if save_hist else 0,
        gh.stride(3) if save_hist else 0,
        gh.stride(4) if save_hist else 0,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        d_k=d_k,
        d_v=d_v,
        K_VER=k_ver,
        SAVE_HIST=save_hist,
        BLOCK_K=triton.next_power_of_2(d_k),
        BLOCK_V=block_v,
    )
    return out



