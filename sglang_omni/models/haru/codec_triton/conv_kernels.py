# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/codec_triton/kernels.py in haru-speech 0.1.1.
# The codec implements the VibeVoice acoustic tokenizer architecture (Copyright (c) 2025 Microsoft, MIT License).
"""Triton kernels of the codec's dense and transposed causal convs.

Every conv returns its output and, when it could compute it in the same kernel, the first RMSNorm of the block that follows. A transposed conv adds both overlapping frames and the bias before it rounds once, where PyTorch rounds each sum.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.runtime.errors import OutOfResources

from sglang_omni.models.haru.codec import (
    CausalConv1d,
    CausalConvTranspose1d,
    sessionwise_linear,
)
from sglang_omni.models.haru.codec_triton.kernel_helpers import (
    Params,
    depthwise_taps,
    rmsnorm_rows,
)

# Convs with at least this many input channels run as cuBLAS GEMMs.
CUBLAS_MIN_CHANNELS = 1024
# The widest output a conv kernel holds in one tile, as the fused RMSNorm needs.
NORM_MAX_CHANNELS = 256
# Software-pipeline depths of the window GEMM, deepest and fastest first.
WINDOW_STAGES = (3, 2, 1)
FITTING_WINDOW_STAGES: dict[tuple[int | bool, ...], int] = {}


@triton.jit
def stem_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    next_norm_w,
    hn_ptr,
    T,
    eps,
    C_OUT: tl.constexpr,
    K: tl.constexpr,
    NEXT_NORM: tl.constexpr,
    BT: tl.constexpr,
):
    """Stride-1 causal conv of one input channel: x [B, T] -> out [B, T, C_OUT], with state [B, K-1] and w [K, C_OUT]."""
    PAD: tl.constexpr = K - 1
    b = tl.program_id(1).to(tl.int64)
    o = tl.arange(0, C_OUT)
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    tmask = t < T
    acc = tl.zeros([BT, C_OUT], tl.float32)
    for k in tl.static_range(K):
        p = t + (k - PAD)
        before = p < 0
        xv = tl.load(x_ptr + b * T + p, mask=tmask & ~before, other=0.0)
        xs = tl.load(state_ptr + b * PAD + p + PAD, mask=tmask & before, other=0.0)
        xv = tl.where(before, xs, xv).to(tl.float32)
        acc += xv[:, None] * tl.load(w_ptr + k * C_OUT + o).to(tl.float32)[None, :]
    out = (acc + tl.load(b_ptr + o).to(tl.float32)[None, :]).to(tl.bfloat16)
    offs = b * T * C_OUT + t[:, None] * C_OUT + o[None, :]
    tl.store(out_ptr + offs, out, mask=tmask[:, None])
    if NEXT_NORM:
        hn = rmsnorm_rows(
            out.to(tl.float32), tl.load(next_norm_w + o).to(tl.float32), eps, C_OUT
        )
        tl.store(hn_ptr + offs, hn.to(tl.bfloat16), mask=tmask[:, None])
    else:
        pass


@triton.jit
def window_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    next_norm_w,
    hn_ptr,
    T_IN,
    T_OUT,
    eps,
    C_IN: tl.constexpr,
    C_OUT: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    PAD: tl.constexpr,
    NEXT_NORM: tl.constexpr,
    NC: tl.constexpr,
    BT: tl.constexpr,
    BO: tl.constexpr,
    BK: tl.constexpr,
):
    """Strided causal conv as one GEMM over contiguous windows of K input frames, with w [K * C_IN, C_OUT] and state [B, PAD, C_IN].

    The RMSNorm of NEXT_NORM covers groups of NC channels: C_OUT of a conv, C_OUT / stride of a transposed conv.
    """
    KC: tl.constexpr = K * C_IN
    b = tl.program_id(2).to(tl.int64)
    o = tl.program_id(1) * BO + tl.arange(0, BO)
    t0 = tl.program_id(0) * BT
    t = t0 + tl.arange(0, BT)
    tmask = t < T_OUT
    start = t * S - PAD
    xb = x_ptr + b * T_IN * C_IN
    sb = state_ptr + b * PAD * C_IN
    acc = tl.zeros([BT, BO], tl.float32)
    # The fast / masked choice is made once per tile, so that the pipelined reduction loops stay branch-free.
    if (t0 * S >= PAD) & (t0 + BT <= T_OUT):
        for k0 in range(0, KC, BK):
            kk = k0 + tl.arange(0, BK)
            a = tl.load(xb + start[:, None] * C_IN + kk[None, :])
            acc += tl.dot(a, tl.load(w_ptr + kk[:, None] * C_OUT + o[None, :]))
    else:
        for k0 in range(0, KC, BK):
            kk = k0 + tl.arange(0, BK)
            f = start[:, None] + kk[None, :] // C_IN
            i = kk[None, :] % C_IN
            a = tl.load(xb + f * C_IN + i, mask=(f >= 0) & tmask[:, None], other=0.0)
            a_state = tl.load(
                sb + (f + PAD) * C_IN + i, mask=(f < 0) & tmask[:, None], other=0.0
            )
            a = tl.where(f < 0, a_state, a)
            acc += tl.dot(a, tl.load(w_ptr + kk[:, None] * C_OUT + o[None, :]))
    m = tmask[:, None]
    out = (acc + tl.load(b_ptr + o).to(tl.float32)[None, :]).to(tl.bfloat16)
    offs = b * T_OUT * C_OUT + t[:, None] * C_OUT + o[None, :]
    tl.store(out_ptr + offs, out, mask=m)
    if NEXT_NORM:
        if NC == BO:
            hn = rmsnorm_rows(
                out.to(tl.float32),
                tl.load(next_norm_w + o % NC).to(tl.float32),
                eps,
                NC,
            )
        else:  # BO // NC output frames per row
            v = tl.reshape(out.to(tl.float32), [BT * (BO // NC), NC])
            hn = tl.reshape(
                rmsnorm_rows(
                    v, tl.load(next_norm_w + tl.arange(0, NC)).to(tl.float32), eps, NC
                ),
                [BT, BO],
            )
        tl.store(hn_ptr + offs, hn.to(tl.bfloat16), mask=m)
    else:
        pass


def window(
    x: torch.Tensor,
    state: torch.Tensor,
    p: Params,
    out: torch.Tensor,
    norm_w: torch.Tensor,
    normed: torch.Tensor,
    eps: float,
    *,
    K: int,
    S: int,
    NEXT_NORM: bool,
    NC: int,
) -> None:
    """Run window_kernel on x [B, T_in, C_in] into out [B, T_out, C_out], with the deepest pipeline the device's shared memory fits."""
    (B, t_in, c_in), (_, t_out, c_out) = x.shape, out.shape
    bt = 64
    # A fused RMSNorm needs whole groups of NC channels in a tile, and the operand tiles must fit shared memory.
    bo = max(NC, 64) if NEXT_NORM else 64
    bk = next(n for n in (128, 64, 32) if (K * c_in) % n == 0 and n * bo <= 16384)

    launch_key = (x.device.index, c_in, c_out, K, S, NEXT_NORM, NC, bo, bk)
    # Note (Junnan Li): Triton raises OutOfResources while it compiles, before anything runs, and the eager step before a CUDA graph capture settles the depth for the capture.
    if launch_key in FITTING_WINDOW_STAGES:
        candidate_stages = (FITTING_WINDOW_STAGES[launch_key],)
    else:
        candidate_stages = WINDOW_STAGES
    for num_stages in candidate_stages:
        try:
            window_kernel[(triton.cdiv(t_out, bt), triton.cdiv(c_out, bo), B)](
                x,
                state,
                p["w"],
                p["b"],
                out,
                norm_w,
                normed,
                t_in,
                t_out,
                eps,
                C_IN=c_in,
                C_OUT=c_out,
                K=K,
                S=S,
                PAD=K - S,
                NEXT_NORM=NEXT_NORM,
                NC=NC,
                BT=bt,
                BO=bo,
                BK=bk,
                num_warps=8,
                num_stages=num_stages,
            )
        except OutOfResources:
            if num_stages == candidate_stages[-1]:
                raise
            else:
                continue
        FITTING_WINDOW_STAGES[launch_key] = num_stages
        return


@triton.jit
def head_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    T,
    C: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
):
    """Stride-1 causal conv to one output channel: the depthwise taps of w [K, C] summed over channels into out [B, T]."""
    b = tl.program_id(1).to(tl.int64)
    t0 = tl.program_id(0) * BT
    t = t0 + tl.arange(0, BT)
    acc = depthwise_taps(
        x_ptr, state_ptr, w_ptr, b, t, tl.arange(0, C), t0, T, C, K, BT
    )
    out = tl.sum(acc, axis=1) + tl.load(b_ptr).to(tl.float32)
    tl.store(out_ptr + b * T + t, out.to(tl.bfloat16), mask=t < T)


def conv_params(module: CausalConv1d) -> Params:
    """Kernel parameters of a dense causal conv: weights [K * C_in, C_out], transposed for the cuBLAS path."""
    c_out, c_in, kernel = module.weight.shape
    weight = module.weight.detach().to(torch.bfloat16)
    if c_in >= CUBLAS_MIN_CHANNELS:
        w = weight.permute(0, 2, 1).reshape(c_out, kernel * c_in)
    else:
        w = weight.permute(2, 1, 0).reshape(kernel * c_in, c_out)
    return dict(
        w=w.contiguous(),
        b=module.bias.detach().to(torch.bfloat16).contiguous(),
        stride=module.stride,
        kernel=kernel,
        c_in=c_in,
        c_out=c_out,
    )


def keep_context(x: torch.Tensor, state: torch.Tensor, new_state: torch.Tensor) -> None:
    """Write the last frames of state followed by x to new_state."""
    T, pad = x.shape[1], state.shape[1]
    new_state.copy_(
        x[:, T - pad :] if T >= pad else torch.cat([state, x], dim=1)[:, T:]
    )


def conv(
    p: Params,
    x: torch.Tensor,
    state: torch.Tensor,
    new_state: torch.Tensor,
    next_norm: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Conv output [B, T_in / stride, C_out] of x [B, T_in, C_in]; eps belongs to next_norm."""
    B, t_in, c_in = x.shape
    K, S, c_out = p["kernel"], p["stride"], p["c_out"]
    t_out = t_in // S
    keep_context(x, state, new_state)
    if c_in >= CUBLAS_MIN_CHANNELS:
        xp = torch.cat([state, x], dim=1)
        windows = xp.as_strided((B, t_out, K * c_in), (xp.shape[1] * c_in, S * c_in, 1))
        return sessionwise_linear(windows, p["w"], p["b"], B), None
    else:
        pass
    if c_out == 1:
        out = torch.empty(B, t_out, 1, device=x.device, dtype=x.dtype)
        head_kernel[(triton.cdiv(t_out, 64), B)](
            x, state, p["w"], p["b"], out, t_out, C=c_in, K=K, BT=64, num_warps=8
        )
        return out, None
    else:
        pass
    fuse = next_norm is not None and c_out <= NORM_MAX_CHANNELS
    out = torch.empty(B, t_out, c_out, device=x.device, dtype=x.dtype)
    normed = torch.empty_like(out) if fuse else out
    norm_w = next_norm if fuse else p["b"]
    if c_in == 1:
        stem_kernel[(triton.cdiv(t_out, 256), B)](
            x,
            state,
            p["w"],
            p["b"],
            out,
            norm_w,
            normed,
            t_out,
            eps,
            C_OUT=c_out,
            K=K,
            NEXT_NORM=fuse,
            BT=256,
            num_warps=4,
        )
    else:
        window(
            x,
            state,
            p,
            out,
            norm_w,
            normed,
            eps,
            K=K,
            S=S,
            NEXT_NORM=fuse,
            NC=c_out,
        )
    return out, (normed if fuse else None)


def conv_transpose_params(module: CausalConvTranspose1d) -> Params:
    """Kernel parameters of a transposed conv as a conv over the windows (x[t-1], x[t]).

    With kernel 2S, output frame t*S + r is x[t] W[:, :, r] + x[t-1] W[:, :, r + S] + bias, so a window maps to S * C_out outputs ordered (r, channel).
    """
    c_in, c_out, kernel = module.weight.shape
    S = module.stride
    w = module.weight.detach().to(torch.bfloat16).view(c_in, c_out, 2, S)
    w = (
        torch.stack([w[:, :, 1], w[:, :, 0]])
        .permute(0, 1, 3, 2)
        .reshape(2 * c_in, S * c_out)
    )
    if c_in >= CUBLAS_MIN_CHANNELS:
        w = w.t()
    else:
        pass
    return dict(
        w=w.contiguous(),
        b=module.bias.detach().to(torch.bfloat16).repeat(S).contiguous(),
        stride=S,
        c_in=c_in,
        c_out=c_out,
    )


def conv_transpose(
    p: Params,
    x: torch.Tensor,
    state: torch.Tensor,
    new_state: torch.Tensor,
    next_norm: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Transposed conv output [B, T * stride, C_out] of x [B, T, C_in]; state is the last input frame."""
    B, T, c_in = x.shape
    S, c_out = p["stride"], p["c_out"]
    keep_context(x, state, new_state)
    if c_in >= CUBLAS_MIN_CHANNELS:
        xp = torch.cat([state, x], dim=1)
        windows = xp.as_strided((B, T, 2 * c_in), (xp.shape[1] * c_in, c_in, 1))
        return (
            sessionwise_linear(windows, p["w"], p["b"], B).view(B, T * S, c_out),
            None,
        )
    else:
        pass
    fuse = next_norm is not None and c_out <= NORM_MAX_CHANNELS
    out = torch.empty(B, T, S * c_out, device=x.device, dtype=x.dtype)
    normed = torch.empty_like(out) if fuse else out
    window(
        x,
        state,
        p,
        out,
        next_norm if fuse else p["b"],
        normed,
        eps,
        K=2,
        S=1,
        NEXT_NORM=fuse,
        NC=c_out,
    )
    return out.view(B, T * S, c_out), (normed.view(B, T * S, c_out) if fuse else None)
