# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/codec_triton/kernels.py in haru-speech 0.1.1.
# The codec implements the VibeVoice acoustic tokenizer architecture (Copyright (c) 2025 Microsoft, MIT License).
"""Triton kernels of a codec block: RMSNorm, causal depthwise conv and MLP, each with a scaled residual.

Within bfloat16 rounding of the PyTorch block: the fused kernel uses the tanh GELU and keeps its hidden activations in float32.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang_omni.models.haru.codec import Block, sessionwise_linear
from sglang_omni.models.haru.codec_triton.kernel_helpers import (
    Params,
    depthwise_taps,
    rmsnorm_rows,
    rnd,
)

# The widest block whose MLP runs inside the fused kernel; wider ones run it in cuBLAS.
FUSED_MAX_CHANNELS = 128


@triton.jit
def gelu(x):
    """Tanh-form GELU of float32 x on the hardware tanh approximation."""
    u = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    th = tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [u], dtype=tl.float32, is_pure=True, pack=1
    )
    return 0.5 * x * (1.0 + th)


@triton.jit
def rmsnorm_kernel(
    x_ptr, w_ptr, out_ptr, R, eps, C: tl.constexpr, BC: tl.constexpr, BR: tl.constexpr
):
    """RMSNorm of the rows of x [R, C]; when BC < C in two passes over BC-channel slices."""
    r = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    m = (r < R)[:, None]
    if BC == C:
        c = tl.arange(0, C)
        x = tl.load(x_ptr + r[:, None] * C + c[None, :], mask=m, other=0.0).to(
            tl.float32
        )
        h = rmsnorm_rows(x, tl.load(w_ptr + c).to(tl.float32), eps, C)
        tl.store(out_ptr + r[:, None] * C + c[None, :], h.to(tl.bfloat16), mask=m)
    else:
        ss = tl.zeros([BR], tl.float32)
        for c0 in range(0, C, BC):
            c = c0 + tl.arange(0, BC)
            x = tl.load(x_ptr + r[:, None] * C + c[None, :], mask=m, other=0.0).to(
                tl.float32
            )
            ss += tl.sum(x * x, axis=1)
        inv = tl.math.rsqrt(ss / C + eps)
        for c0 in range(0, C, BC):
            c = c0 + tl.arange(0, BC)
            x = tl.load(x_ptr + r[:, None] * C + c[None, :], mask=m, other=0.0).to(
                tl.float32
            )
            h = rnd(rnd(x * inv[:, None]) * tl.load(w_ptr + c).to(tl.float32)[None, :])
            tl.store(out_ptr + r[:, None] * C + c[None, :], h.to(tl.bfloat16), mask=m)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dimension of x [B, T, C]."""
    C = x.shape[-1]
    R = x.numel() // C
    out = torch.empty_like(x)
    bc = C if C <= 256 else 128
    br = min(128, max(8, 4096 // bc))
    rmsnorm_kernel[(triton.cdiv(R, br),)](
        x, weight, out, R, eps, C=C, BC=bc, BR=br, num_warps=4
    )
    return out


@triton.jit
def store_new_state(
    x_ptr,
    new_state_ptr,
    b,
    t,
    c,
    t0,
    T,
    C: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
):
    """new_state [B, K-1, C] = the last K-1 frames of x (when T < K-1 the host shifts the older frames)."""
    PAD: tl.constexpr = K - 1
    if t0 + BT > T - PAD:
        j = t - T + PAD
        m = ((t < T) & (j >= 0))[:, None]
        h = tl.load(x_ptr + b * T * C + t[:, None] * C + c[None, :], mask=m, other=0.0)
        tl.store(new_state_ptr + b * PAD * C + j[:, None] * C + c[None, :], h, mask=m)
    else:
        pass


@triton.jit
def block_fused_kernel(
    x_ptr,
    hn_ptr,
    state_ptr,
    new_state_ptr,
    out_ptr,
    dw_w,
    dw_b,
    gamma,
    ffn_norm_w,
    w1t,
    b1,
    w2t,
    b2,
    ffn_gamma,
    T,
    eps,
    next_norm_w,
    hn_next_ptr,
    C: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    NEXT_NORM: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
):
    """A block after its first RMSNorm (hn), with the MLP in BH-wide hidden slices; NEXT_NORM also writes the next block's first RMSNorm."""
    b = tl.program_id(1).to(tl.int64)
    t0 = tl.program_id(0) * BT
    t = t0 + tl.arange(0, BT)
    c = tl.arange(0, C)
    acc = depthwise_taps(hn_ptr, state_ptr, dw_w, b, t, c, t0, T, C, K, BT)
    store_new_state(hn_ptr, new_state_ptr, b, t, c, t0, T, C, K, BT)
    offs = b * T * C + t[:, None] * C + c[None, :]
    m = (t < T)[:, None]
    x0 = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    conv = rnd(acc + tl.load(dw_b + c).to(tl.float32)[None, :])
    x1 = (x0 + rnd(conv * tl.load(gamma + c).to(tl.float32)[None, :])).to(tl.bfloat16)
    a = rmsnorm_rows(
        x1.to(tl.float32), tl.load(ffn_norm_w + c).to(tl.float32), eps, C
    ).to(tl.bfloat16)
    y = tl.zeros([BT, C], tl.float32)
    for h0 in range(0, H, BH):
        n = h0 + tl.arange(0, BH)
        hid = (
            tl.dot(a, tl.load(w1t + c[:, None] * H + n[None, :]))
            + tl.load(b1 + n).to(tl.float32)[None, :]
        )
        y += tl.dot(
            gelu(hid).to(tl.bfloat16), tl.load(w2t + n[:, None] * C + c[None, :])
        )
    y = rnd(y + tl.load(b2 + c).to(tl.float32)[None, :])
    out = (
        x1.to(tl.float32) + rnd(y * tl.load(ffn_gamma + c).to(tl.float32)[None, :])
    ).to(tl.bfloat16)
    tl.store(out_ptr + offs, out, mask=m)
    if NEXT_NORM:
        hn2 = rmsnorm_rows(
            out.to(tl.float32), tl.load(next_norm_w + c).to(tl.float32), eps, C
        )
        tl.store(hn_next_ptr + offs, hn2.to(tl.bfloat16), mask=m)
    else:
        pass


@triton.jit
def mixer_kernel(
    x_ptr,
    hn_ptr,
    state_ptr,
    new_state_ptr,
    out_ptr,
    xn_ptr,
    dw_w,
    dw_b,
    gamma,
    ffn_norm_w,
    T,
    eps,
    C: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
):
    """Mixer half of a block on full-width rows: out = x + gamma * depthwise(hn), and xn = RMSNorm(out)."""
    b = tl.program_id(1).to(tl.int64)
    c = tl.arange(0, C)
    t0 = tl.program_id(0) * BT
    t = t0 + tl.arange(0, BT)
    acc = depthwise_taps(hn_ptr, state_ptr, dw_w, b, t, c, t0, T, C, K, BT)
    store_new_state(hn_ptr, new_state_ptr, b, t, c, t0, T, C, K, BT)
    offs = b * T * C + t[:, None] * C + c[None, :]
    m = (t < T)[:, None]
    x0 = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    conv = rnd(acc + tl.load(dw_b + c).to(tl.float32)[None, :])
    x1 = rnd(x0 + rnd(conv * tl.load(gamma + c).to(tl.float32)[None, :]))
    tl.store(out_ptr + offs, x1.to(tl.bfloat16), mask=m)
    xn = rmsnorm_rows(x1, tl.load(ffn_norm_w + c).to(tl.float32), eps, C)
    tl.store(xn_ptr + offs, xn.to(tl.bfloat16), mask=m)


@triton.jit
def residual_kernel(
    y_ptr,
    x1_ptr,
    gamma,
    out_ptr,
    next_norm_w,
    hn_next_ptr,
    R,
    eps,
    C: tl.constexpr,
    BR: tl.constexpr,
    NEXT_NORM: tl.constexpr,
):
    """End of a wide block on [BR, C] rows: out = x1 + gamma * y; NEXT_NORM also writes the next block's first RMSNorm."""
    r = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    c = tl.arange(0, C)
    offs = r[:, None] * C + c[None, :]
    m = (r < R)[:, None]
    y = tl.load(y_ptr + offs, mask=m, other=0.0).to(tl.float32)
    x1 = tl.load(x1_ptr + offs, mask=m, other=0.0).to(tl.float32)
    out = (x1 + rnd(y * tl.load(gamma + c).to(tl.float32)[None, :])).to(tl.bfloat16)
    tl.store(out_ptr + offs, out, mask=m)
    if NEXT_NORM:
        hn2 = rmsnorm_rows(
            out.to(tl.float32), tl.load(next_norm_w + c).to(tl.float32), eps, C
        )
        tl.store(hn_next_ptr + offs, hn2.to(tl.bfloat16), mask=m)
    else:
        pass


def block_params(module: Block) -> Params:
    """Kernel parameters of a codec block; the MLP weights are stored in the layout its path reads."""

    def w(t: torch.Tensor) -> torch.Tensor:
        return t.detach().to(torch.bfloat16).contiguous()

    p: Params = dict(
        norm_w=w(module.norm.weight),
        eps=float(module.norm.eps),
        dw_w=w(module.conv.weight[:, 0].t()),
        dw_b=w(module.conv.bias),
        gamma=w(module.gamma),
        ffn_norm_w=w(module.ffn_norm.weight),
        b1=w(module.fc1.bias),
        b2=w(module.fc2.bias),
        ffn_gamma=w(module.ffn_gamma),
    )
    if module.gamma.numel() <= FUSED_MAX_CHANNELS:
        p.update(
            w1t=w(module.fc1.weight.t()), w2t=w(module.fc2.weight.t())
        )  # [C, H], [H, C]
    else:
        p.update(w1=w(module.fc1.weight), w2=w(module.fc2.weight))  # [H, C], [C, H]
    return p


def block(
    p: Params,
    x: torch.Tensor,
    state: torch.Tensor,
    new_state: torch.Tensor,
    normed: torch.Tensor | None,
    next_norm: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Block output [B, T, C] of x [B, T, C]; normed is its first RMSNorm when the previous kernel already produced it."""
    B, T, C = x.shape
    K = p["dw_w"].shape[0]
    pad = K - 1
    if T < pad:  # frames older than this chunk that stay in the state
        new_state[:, : pad - T].copy_(state[:, T:])
    else:
        pass
    if normed is None:
        normed = rmsnorm(x, p["norm_w"], p["eps"])
    else:
        pass
    fuse = next_norm is not None
    out = torch.empty_like(x)
    normed_next = torch.empty_like(x) if fuse else out
    norm_w = next_norm if fuse else p["norm_w"]
    if C <= FUSED_MAX_CHANNELS:
        block_fused_kernel[(triton.cdiv(T, 16), B)](
            x,
            normed,
            state,
            new_state,
            out,
            p["dw_w"],
            p["dw_b"],
            p["gamma"],
            p["ffn_norm_w"],
            p["w1t"],
            p["b1"],
            p["w2t"],
            p["b2"],
            p["ffn_gamma"],
            T,
            p["eps"],
            norm_w,
            normed_next,
            C=C,
            H=p["b1"].numel(),
            K=K,
            NEXT_NORM=fuse,
            BT=16,
            BH=128,
            num_warps=8,
            num_stages=2,
        )
        return out, (normed_next if fuse else None)
    else:
        pass
    bt = max(2, 4096 // C)
    warps = 4 if C <= 512 else 8
    x1, xn = torch.empty_like(x), torch.empty_like(x)
    mixer_kernel[(triton.cdiv(T, bt), B)](
        x,
        normed,
        state,
        new_state,
        x1,
        xn,
        p["dw_w"],
        p["dw_b"],
        p["gamma"],
        p["ffn_norm_w"],
        T,
        p["eps"],
        C=C,
        K=K,
        BT=bt,
        num_warps=warps,
    )
    y = sessionwise_linear(
        F.gelu(sessionwise_linear(xn.view(B * T, C), p["w1"], p["b1"], B)),
        p["w2"],
        p["b2"],
        B,
    )
    residual_kernel[(triton.cdiv(B * T, bt),)](
        y,
        x1,
        p["ffn_gamma"],
        out,
        norm_w,
        normed_next,
        B * T,
        p["eps"],
        C=C,
        BR=bt,
        NEXT_NORM=fuse,
        num_warps=warps,
    )
    return out, (normed_next if fuse else None)
