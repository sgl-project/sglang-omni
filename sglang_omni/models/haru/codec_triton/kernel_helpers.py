# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/codec_triton/kernels.py in haru-speech 0.1.1.
# The codec implements the VibeVoice acoustic tokenizer architecture (Copyright (c) 2025 Microsoft, MIT License).
"""Triton helpers shared by the codec kernels, in bfloat16 on frame-major activations [B, T, C]."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

Params = dict[str, torch.Tensor | int | float]


@triton.jit
def rnd(x):
    """Round float32 to bfloat16 and back, where the PyTorch module would store a tensor."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def rmsnorm_rows(x, weight, eps, C: tl.constexpr):
    """x [R, C] float32 -> weight * x * rsqrt(mean(x^2) + eps), rounded like the PyTorch module."""
    ms = tl.sum(x * x, axis=1) / C
    return rnd(rnd(x * tl.math.rsqrt(ms + eps)[:, None]) * weight[None, :])


@triton.jit
def depthwise_taps(
    x_ptr,
    state_ptr,
    w_ptr,
    b,
    t,
    c,
    t0,
    T,
    C: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
):
    """Causal depthwise conv of x [B, T, C] with w [K, C] at frames t and channels c, in float32; frames before the chunk come from state [B, K-1, C]."""
    PAD: tl.constexpr = K - 1
    ptr = x_ptr + b * T * C + t[:, None] * C + c[None, :]
    acc = tl.zeros([BT, c.shape[0]], tl.float32)
    if (t0 >= PAD) & (t0 + BT <= T):
        for k in tl.static_range(K):
            acc += tl.load(w_ptr + k * C + c).to(tl.float32)[None, :] * tl.load(
                ptr + (k - PAD) * C
            ).to(tl.float32)
    else:
        tmask = t < T
        for k in tl.static_range(K):
            p = t + (k - PAD)
            before = p < 0
            h = tl.load(ptr + (k - PAD) * C, mask=(tmask & ~before)[:, None], other=0.0)
            hs = tl.load(
                state_ptr + b * PAD * C + (p + PAD)[:, None] * C + c[None, :],
                mask=(tmask & before)[:, None],
                other=0.0,
            )
            h = tl.where(before[:, None], hs, h)
            acc += tl.load(w_ptr + k * C + c).to(tl.float32)[None, :] * h.to(tl.float32)
    return acc
