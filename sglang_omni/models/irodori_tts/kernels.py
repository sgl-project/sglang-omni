# SPDX-License-Identifier: Apache-2.0
"""Fused elementwise kernels for Irodori-TTS on CUDA, each with the PyTorch expression it replaces as fallback.

Every kernel reads its input once and writes its output once, computing in float32 and rounding once; the eager chains they replace round to the storage dtype after every op, so results differ by at most a rounding step. None of them synchronizes with the host, so they are safe under CUDA graph capture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

try:
    from sgl_kernel import fp8_scaled_mm
    from sgl_kernel import gelu_and_mul as sgl_gelu_and_mul
    from sgl_kernel import silu_and_mul as sgl_silu_and_mul
except ImportError:
    fp8_scaled_mm = None
    sgl_gelu_and_mul = None
    sgl_silu_and_mul = None

SNAKE_BLOCK = 1024
ELEMENTWISE_BLOCK = 1024
# note (XXXXRT666): sgl_kernel silu_and_mul and gelu_and_mul load 16-byte vectors per half, so each half must hold a multiple of 8 bf16 values; the speaker encoder's 1996 does not
GATED_ACTIVATION_ALIGNMENT = 16
TWO_PI = 6.283185307179586
FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8_DTYPE).max
# note (XXXXRT666): Ada and later have FP8 tensor cores
FP8_MIN_CAPABILITY = (8, 9)
FP8_SCALE_FLOOR = 1e-12
SNAKE_EPSILON = 1e-9


def use_triton(tensor: torch.Tensor) -> bool:
    return HAS_TRITON and tensor.is_cuda


if HAS_TRITON:
    TRITON_FP8_MAX = tl.constexpr(FP8_MAX)
    TRITON_FP8_SCALE_FLOOR = tl.constexpr(FP8_SCALE_FLOOR)

    @triton.jit
    def store_fp8_row(values, mask, output_ptr, scale_ptr):
        """Store one row in FP8 with its own scale, the row's largest magnitude over the FP8 maximum."""
        largest = tl.max(tl.where(mask, tl.abs(values), 0.0), axis=0)
        scale = tl.maximum(largest, TRITON_FP8_SCALE_FLOOR) / TRITON_FP8_MAX
        quantized = tl.clamp(values / scale, -TRITON_FP8_MAX, TRITON_FP8_MAX)
        tl.store(output_ptr, quantized.to(output_ptr.dtype.element_ty), mask=mask)
        tl.store(scale_ptr, scale)

    @triton.jit
    def sigmoid_gate_fp8_kernel(
        states_ptr,
        gate_ptr,
        output_ptr,
        output_scales_ptr,
        dim,
        gate_row_stride,
        BLOCK: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        columns = tl.arange(0, BLOCK)
        mask = columns < dim
        states = tl.load(states_ptr + token * dim + columns, mask=mask, other=0.0).to(
            tl.float32
        )
        gate = tl.load(
            gate_ptr + token * gate_row_stride + columns, mask=mask, other=0.0
        ).to(tl.float32)
        store_fp8_row(
            states * tl.sigmoid(gate),
            mask,
            output_ptr + token * dim + columns,
            output_scales_ptr + token,
        )

    @triton.jit
    def silu_and_mul_fp8_kernel(
        gate_and_up_ptr,
        output_ptr,
        output_scales_ptr,
        hidden,
        BLOCK: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        columns = tl.arange(0, BLOCK)
        mask = columns < hidden
        source = gate_and_up_ptr + token * 2 * hidden + columns
        gate = tl.load(source, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(source + hidden, mask=mask, other=0.0).to(tl.float32)
        store_fp8_row(
            gate * tl.sigmoid(gate) * up,
            mask,
            output_ptr + token * hidden + columns,
            output_scales_ptr + token,
        )

    @triton.jit
    def modulated_rms_norm_kernel(
        hidden_ptr,
        update_ptr,
        gate_ptr,
        modulation_ptr,
        output_ptr,
        output_scales_ptr,
        token_rows_ptr,
        gate_row_stride,
        gate_offset,
        modulation_row_stride,
        shift_offset,
        scale_offset,
        dim,
        eps,
        HAS_RESIDUAL: tl.constexpr,
        QUANTIZE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        row = tl.load(token_rows_ptr + token).to(tl.int64)
        columns = tl.arange(0, BLOCK)
        mask = columns < dim
        hidden = tl.load(hidden_ptr + token * dim + columns, mask=mask, other=0.0).to(
            tl.float32
        )
        if HAS_RESIDUAL:
            update = tl.load(
                update_ptr + token * dim + columns, mask=mask, other=0.0
            ).to(tl.float32)
            gate = tl.load(
                gate_ptr + row * gate_row_stride + gate_offset + columns,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            # note (XXXXRT666): the sum is rounded to the storage dtype before it is normed, as when the residual add runs on its own
            summed = (hidden + gate * update).to(hidden_ptr.dtype.element_ty)
            tl.store(hidden_ptr + token * dim + columns, summed, mask=mask)
            hidden = summed.to(tl.float32)
        else:
            pass
        inverse_rms = tl.rsqrt(tl.sum(hidden * hidden, axis=0) / dim + eps)
        modulation = modulation_ptr + row * modulation_row_stride + columns
        shift = tl.load(modulation + shift_offset, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(modulation + scale_offset, mask=mask, other=0.0).to(tl.float32)
        output = hidden * inverse_rms * scale + shift
        if QUANTIZE:
            store_fp8_row(
                output,
                mask,
                output_ptr + token * dim + columns,
                output_scales_ptr + token,
            )
        else:
            tl.store(
                output_ptr + token * dim + columns,
                output.to(output_ptr.dtype.element_ty),
                mask=mask,
            )

    @triton.jit
    def query_key_norm_rotary_kernel(
        projection_ptr,
        query_weight_ptr,
        key_weight_ptr,
        cos_ptr,
        sin_ptr,
        query_ptr,
        key_ptr,
        value_ptr,
        token_frames_ptr,
        projection_row_stride,
        key_offset,
        value_offset,
        eps,
        HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_HEADS: tl.constexpr,
        HAS_VALUE: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        frame = tl.load(token_frames_ptr + token).to(tl.int64)
        heads = tl.arange(0, BLOCK_HEADS)[:, None]
        dims = tl.arange(0, HEAD_DIM)[None, :]
        mask = heads < HEADS
        within = heads * HEAD_DIM + dims
        # note (XXXXRT666): rotary pairs are interleaved, so the partner of dim d is d ^ 1
        partner = heads * HEAD_DIM + (dims ^ 1)
        cos = tl.load(
            cos_ptr + frame * HEADS * HEAD_DIM + within, mask=mask, other=0.0
        ).to(tl.float32)
        sin = tl.load(
            sin_ptr + frame * HEADS * HEAD_DIM + within, mask=mask, other=0.0
        ).to(tl.float32)
        source = projection_ptr + token * projection_row_stride
        for which in tl.static_range(2):
            if which == 0:
                states_ptr = source
                weight_ptr = query_weight_ptr
                output_ptr = query_ptr
            else:
                states_ptr = source + key_offset
                weight_ptr = key_weight_ptr
                output_ptr = key_ptr
            states = tl.load(states_ptr + within, mask=mask, other=0.0).to(tl.float32)
            partners = tl.load(states_ptr + partner, mask=mask, other=0.0).to(
                tl.float32
            )
            inverse_rms = tl.rsqrt(tl.sum(states * states, axis=1) / HEAD_DIM + eps)[
                :, None
            ]
            weight = tl.load(weight_ptr + within, mask=mask, other=0.0).to(tl.float32)
            partner_weight = tl.load(weight_ptr + partner, mask=mask, other=0.0).to(
                tl.float32
            )
            normed = states * inverse_rms * weight
            normed_partners = partners * inverse_rms * partner_weight
            rotated = normed * cos + normed_partners * sin
            tl.store(
                output_ptr + token * HEADS * HEAD_DIM + within,
                rotated.to(output_ptr.dtype.element_ty),
                mask=mask,
            )
        if HAS_VALUE:
            values = tl.load(source + value_offset + within, mask=mask, other=0.0)
            tl.store(value_ptr + token * HEADS * HEAD_DIM + within, values, mask=mask)
        else:
            pass

    @triton.jit
    def sigmoid_gate_kernel(
        states_ptr,
        gate_ptr,
        count,
        dim,
        gate_row_stride,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < count
        gate_offsets = (offsets // dim) * gate_row_stride + offsets % dim
        states = tl.load(states_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + gate_offsets, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            states_ptr + offsets,
            (states * tl.sigmoid(gate)).to(states_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def snake_kernel(
        hidden_ptr,
        alpha_ptr,
        output_ptr,
        channels,
        length,
        epsilon,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        positions = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = positions < length
        alpha = tl.load(alpha_ptr + row % channels).to(tl.float32)
        hidden = tl.load(
            hidden_ptr + row * length + positions, mask=mask, other=0.0
        ).to(tl.float32)
        sine = tl.sin(alpha * hidden)
        output = hidden + sine * sine / (alpha + epsilon)
        tl.store(
            output_ptr + row * length + positions,
            output.to(output_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def channels_last_snake_kernel(
        update_ptr,
        residual_ptr,
        bias_ptr,
        alpha_ptr,
        sum_ptr,
        output_ptr,
        count,
        channels,
        epsilon,
        HAS_RESIDUAL: tl.constexpr,
        KEEP_SUM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < count
        channel = offsets % channels
        total = tl.load(update_ptr + offsets, mask=mask, other=0.0).to(
            tl.float32
        ) + tl.load(bias_ptr + channel, mask=mask, other=0.0).to(tl.float32)
        if HAS_RESIDUAL:
            total += tl.load(residual_ptr + offsets, mask=mask, other=0.0).to(
                tl.float32
            )
        else:
            pass
        if KEEP_SUM:
            tl.store(sum_ptr + offsets, total.to(sum_ptr.dtype.element_ty), mask=mask)
        else:
            pass
        alpha = tl.load(alpha_ptr + channel, mask=mask, other=1.0).to(tl.float32)
        sine = tl.sin(alpha * total)
        tl.store(
            output_ptr + offsets,
            (total + sine * sine / (alpha + epsilon)).to(output_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def half_rotary_kernel(
        projection_ptr,
        positions_ptr,
        projection_row_stride,
        log2_theta,
        turn,
        HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_HEADS: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        position = tl.load(positions_ptr + token).to(tl.float32)
        heads = tl.arange(0, BLOCK_HEADS)[:, None]
        pairs = tl.arange(0, HEAD_DIM // 2)[None, :]
        mask = heads < HEADS
        frequency = tl.exp2(pairs.to(tl.float32) * (-2.0 / HEAD_DIM) * log2_theta)
        angle = position * frequency
        # note (XXXXRT666): reduced to one turn first, since the hardware sine and cosine lose accuracy far from zero
        angle = angle - turn * tl.floor(angle / turn + 0.5)
        cos = tl.cos(angle)
        sin = tl.sin(angle)
        first = heads * HEAD_DIM + pairs
        for which in tl.static_range(2):
            states_ptr = (
                projection_ptr
                + token * projection_row_stride
                + which * HEADS * HEAD_DIM
            )
            low = tl.load(states_ptr + first, mask=mask, other=0.0).to(tl.float32)
            high = tl.load(states_ptr + first + HEAD_DIM // 2, mask=mask, other=0.0).to(
                tl.float32
            )
            tl.store(
                states_ptr + first,
                (low * cos - high * sin).to(projection_ptr.dtype.element_ty),
                mask=mask,
            )
            tl.store(
                states_ptr + first + HEAD_DIM // 2,
                (high * cos + low * sin).to(projection_ptr.dtype.element_ty),
                mask=mask,
            )

else:
    pass


@dataclass(frozen=True)
class GatedResidual:
    """A residual update not yet added: hidden += gate * update, the gate being row gate_index of a (R, 6, D) modulation indexed by token_rows."""

    update: torch.Tensor
    modulation: torch.Tensor
    gate_index: int

    def apply(self, hidden_states: torch.Tensor, token_rows: torch.Tensor) -> None:
        hidden_states.addcmul_(
            self.modulation[token_rows.long(), self.gate_index], self.update
        )


def modulated_rms_norm(
    hidden_states: torch.Tensor,
    modulation: torch.Tensor,
    shift_index: int,
    scale_index: int,
    eps: float,
    token_rows: torch.Tensor,
    residual: GatedResidual | None = None,
    quantize: bool = False,
) -> torch.Tensor | Fp8Rows:
    """rms_norm(hidden) * scale + shift for packed (N, D) hidden states, (N,) row indices and a (R, 6, D) modulation slice holding shift and 1 + scale; with quantize, in FP8 rows.

    A residual is first added into hidden_states in place.
    """
    token_count, dim = hidden_states.shape
    if (
        not use_triton(hidden_states)
        or not hidden_states.is_contiguous()
        or not token_rows.is_contiguous()
        or (residual is not None and not residual.update.is_contiguous())
    ):
        rows = token_rows.long()
        if residual is not None:
            residual.apply(hidden_states, rows)
        else:
            pass
        shift = modulation[rows, shift_index]
        scale = modulation[rows, scale_index]
        output = torch.addcmul(
            shift, F.rms_norm(hidden_states, (dim,), None, eps), scale
        )
        return Fp8Rows.quantize(output) if quantize else output
    else:
        pass
    assert modulation.stride(2) == 1
    if residual is None:
        update, gate, gate_offset = hidden_states, modulation, 0
    else:
        assert residual.modulation.stride(2) == 1
        update = residual.update
        gate = residual.modulation
        gate_offset = residual.gate_index * gate.stride(1)
    if quantize:
        output = torch.empty_like(hidden_states, dtype=FP8_DTYPE)
        output_scales = torch.empty(
            token_count, 1, device=hidden_states.device, dtype=torch.float32
        )
    else:
        output = torch.empty_like(hidden_states)
        output_scales = output
    modulated_rms_norm_kernel[(token_count,)](
        hidden_states,
        update,
        gate,
        modulation,
        output,
        output_scales,
        token_rows,
        gate.stride(0),
        gate_offset,
        modulation.stride(0),
        shift_index * modulation.stride(1),
        scale_index * modulation.stride(1),
        dim,
        eps,
        HAS_RESIDUAL=residual is not None,
        QUANTIZE=quantize,
        BLOCK=triton.next_power_of_2(dim),
        num_warps=4,
    )
    return Fp8Rows(output, output_scales) if quantize else output


def query_key_norm_rotary(
    projection: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    token_frames: torch.Tensor,
    key_out: torch.Tensor | None = None,
    value_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head RMS-normed and rotated queries and keys (N, H, D) from a packed (N, 4 * H * D) query/key/value/gate projection; keys go to key_out when given, and the values are copied to value_out when given."""
    token_count = projection.shape[0]
    heads, head_dim = query_weight.shape
    dim = heads * head_dim
    if (
        not use_triton(projection)
        or not projection.is_contiguous()
        or not token_frames.is_contiguous()
        or (key_out is not None and not key_out.is_contiguous())
        or (value_out is not None and not value_out.is_contiguous())
    ):
        head_shape = (token_count, heads, head_dim)
        if value_out is not None:
            value_out.copy_(projection[:, 2 * dim : 3 * dim].reshape(head_shape))
        else:
            pass
        frames = token_frames.long()
        frame_cos = cos[frames]
        frame_sin = sin[frames]
        outputs = []
        for offset, weight in ((0, query_weight), (dim, key_weight)):
            states = projection[:, offset : offset + dim].reshape(head_shape)
            normed = F.rms_norm(states, (head_dim,), None, eps) * weight
            swapped = normed.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)
            outputs.append(torch.addcmul(normed * frame_cos, swapped, frame_sin))
        if key_out is not None:
            key_out.copy_(outputs[1])
            return outputs[0], key_out
        else:
            return outputs[0], outputs[1]
    else:
        pass
    query = projection.new_empty(token_count, heads, head_dim)
    key = torch.empty_like(query) if key_out is None else key_out
    query_key_norm_rotary_kernel[(token_count,)](
        projection,
        query_weight,
        key_weight,
        cos,
        sin,
        query,
        key,
        query if value_out is None else value_out,
        token_frames,
        projection.shape[1],
        dim,
        2 * dim,
        eps,
        HEADS=heads,
        HEAD_DIM=head_dim,
        BLOCK_HEADS=triton.next_power_of_2(heads),
        HAS_VALUE=value_out is not None,
        num_warps=4,
    )
    return query, key


def sigmoid_gate_fp8(
    states: torch.Tensor, projection: torch.Tensor, offset: int
) -> Fp8Rows:
    """states * sigmoid(gate) in FP8 rows, for packed (N, D) states and the gate at columns offset to offset + D of an (N, width) projection."""
    token_count, dim = states.shape
    if (
        not use_triton(states)
        or not states.is_contiguous()
        or not projection.is_contiguous()
    ):
        return Fp8Rows.quantize(
            states * torch.sigmoid(projection[:, offset : offset + dim])
        )
    else:
        pass
    output = torch.empty_like(states, dtype=FP8_DTYPE)
    scales = torch.empty(token_count, 1, device=states.device, dtype=torch.float32)
    sigmoid_gate_fp8_kernel[(token_count,)](
        states,
        projection[:, offset:],
        output,
        scales,
        dim,
        projection.shape[-1],
        BLOCK=triton.next_power_of_2(dim),
        num_warps=4,
    )
    return Fp8Rows(output, scales)


def silu_and_mul_fp8(gate_and_up: torch.Tensor) -> Fp8Rows:
    """silu(gate) * up in FP8 rows, for a packed (N, 2 * hidden) tensor holding gate then up."""
    token_count, width = gate_and_up.shape
    hidden = width // 2
    if not use_triton(gate_and_up) or not gate_and_up.is_contiguous():
        gate, up = gate_and_up.chunk(2, dim=-1)
        return Fp8Rows.quantize(F.silu(gate) * up)
    else:
        pass
    output = gate_and_up.new_empty((token_count, hidden), dtype=FP8_DTYPE)
    scales = torch.empty(token_count, 1, device=gate_and_up.device, dtype=torch.float32)
    silu_and_mul_fp8_kernel[(token_count,)](
        gate_and_up,
        output,
        scales,
        hidden,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=8,
    )
    return Fp8Rows(output, scales)


def sigmoid_gate_(states: torch.Tensor, projection: torch.Tensor, offset: int) -> None:
    """states *= sigmoid(gate) in place, for (B, F, D) states and the gate at columns offset to offset + D of a (B, F, width) projection."""
    dim = states.shape[-1]
    if (
        not use_triton(states)
        or not states.is_contiguous()
        or not projection.is_contiguous()
    ):
        states.mul_(torch.sigmoid(projection[..., offset : offset + dim]))
        return
    else:
        pass
    count = states.numel()
    sigmoid_gate_kernel[(triton.cdiv(count, ELEMENTWISE_BLOCK),)](
        states,
        projection[..., offset:],
        count,
        dim,
        projection.shape[-1],
        BLOCK=ELEMENTWISE_BLOCK,
        num_warps=4,
    )


def silu_and_mul(gate_and_up: torch.Tensor) -> torch.Tensor:
    """silu(gate) * up for a (..., 2 * hidden) tensor holding gate then up."""
    if (
        sgl_silu_and_mul is not None
        and gate_and_up.is_cuda
        and gate_and_up.is_contiguous()
        and gate_and_up.shape[-1] % GATED_ACTIVATION_ALIGNMENT == 0
    ):
        return sgl_silu_and_mul(gate_and_up)
    else:
        gate, up = gate_and_up.chunk(2, dim=-1)
        return F.silu(gate) * up


@dataclass(frozen=True)
class Fp8Weight:
    """A linear weight (N, K) in FP8 with one float32 scale per output channel; weight is the column-major (K, N) view the FP8 GEMM reads, scale is (N, 1)."""

    weight: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def quantize(cls, weight: torch.Tensor) -> Fp8Weight:
        scale = (
            weight.abs().amax(dim=1, keepdim=True).float().clamp_min(FP8_SCALE_FLOOR)
            / FP8_MAX
        )
        quantized = (weight.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
        return cls(quantized.t(), scale)


@dataclass(frozen=True)
class Fp8Rows:
    """Activations (M, K) in FP8 with one float32 scale per row, scales (M, 1)."""

    values: torch.Tensor
    scales: torch.Tensor

    @classmethod
    def quantize(cls, states: torch.Tensor) -> Fp8Rows:
        scales = (
            states.abs().amax(dim=-1, keepdim=True).float().clamp_min(FP8_SCALE_FLOOR)
            / FP8_MAX
        )
        values = (states.float() / scales).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
        return cls(values, scales)


def fp8_supported(device: torch.device) -> bool:
    return (
        fp8_scaled_mm is not None
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) >= FP8_MIN_CAPABILITY
    )


def project(
    states: torch.Tensor | Fp8Rows, weight: torch.Tensor, fp8_weight: Fp8Weight | None
) -> torch.Tensor:
    """states (M, K) times weight (N, K) transposed, in weight's dtype; FP8 rows multiply the FP8 copy of the weight."""
    if isinstance(states, Fp8Rows):
        assert fp8_weight is not None
        return fp8_scaled_mm(
            states.values,
            fp8_weight.weight,
            states.scales,
            fp8_weight.scale,
            weight.dtype,
        )
    else:
        return F.linear(states, weight)


def gelu_and_mul(input_and_gate: torch.Tensor) -> torch.Tensor:
    """gelu(input) * gate, with the exact GELU, for a (..., 2 * hidden) tensor holding input then gate."""
    if (
        sgl_gelu_and_mul is not None
        and input_and_gate.is_cuda
        and input_and_gate.is_contiguous()
        and input_and_gate.shape[-1] % GATED_ACTIVATION_ALIGNMENT == 0
    ):
        return sgl_gelu_and_mul(input_and_gate)
    else:
        states, gate = input_and_gate.chunk(2, dim=-1)
        return F.gelu(states) * gate


def half_rotary_(
    projection: torch.Tensor,
    positions: torch.Tensor,
    heads: int,
    head_dim: int,
    theta: float,
) -> None:
    """Rotate the queries and keys of a packed (N, 3 * heads * head_dim) query/key/value projection in place, pairing each head's first half with its second half."""
    if not use_triton(projection) or projection.stride(-1) != 1:
        exponents = torch.arange(
            0, head_dim, 2, dtype=torch.float32, device=projection.device
        )
        angles = positions.float()[:, None] * theta ** (-exponents / head_dim)
        cos = torch.cat((angles.cos(), angles.cos()), dim=-1)[:, None]
        sin = torch.cat((angles.sin(), angles.sin()), dim=-1)[:, None]
        dim = heads * head_dim
        for offset in (0, dim):
            states = projection[:, offset : offset + dim].unflatten(
                -1, (heads, head_dim)
            )
            low, high = states.float().chunk(2, dim=-1)
            rotated = torch.cat((-high, low), dim=-1)
            states.copy_(states.float() * cos + rotated * sin)
        return
    else:
        pass
    half_rotary_kernel[(projection.shape[0],)](
        projection,
        positions,
        projection.stride(0),
        math.log2(theta),
        TWO_PI,
        HEADS=heads,
        HEAD_DIM=head_dim,
        BLOCK_HEADS=triton.next_power_of_2(heads),
        num_warps=4,
    )


def snake(hidden_states: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """hidden + sin(alpha * hidden)^2 / alpha for (B, C, T) states and a (1, C, 1) alpha."""
    batch_size, channels, length = hidden_states.shape
    if not use_triton(hidden_states) or not hidden_states.is_contiguous():
        return (
            hidden_states
            + (alpha + SNAKE_EPSILON).reciprocal()
            * torch.sin(alpha * hidden_states).square()
        )
    else:
        pass
    output = torch.empty_like(hidden_states)
    snake_kernel[(batch_size * channels, triton.cdiv(length, SNAKE_BLOCK))](
        hidden_states,
        alpha,
        output,
        channels,
        length,
        SNAKE_EPSILON,
        BLOCK=SNAKE_BLOCK,
        num_warps=4,
    )
    return output


def snake_expression(total: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    return (
        total + (alpha + SNAKE_EPSILON).reciprocal() * torch.sin(alpha * total).square()
    )


def launch_channels_last_snake(
    update: torch.Tensor,
    bias: torch.Tensor,
    alpha: torch.Tensor,
    residual: torch.Tensor | None,
    snaked: torch.Tensor,
) -> None:
    """Snake of update + bias (+ residual) into snaked; when snaked is not update, the sum goes into update."""
    count = update.numel()
    channels_last_snake_kernel[(triton.cdiv(count, ELEMENTWISE_BLOCK),)](
        update,
        update if residual is None else residual,
        bias,
        alpha,
        update,
        snaked,
        count,
        update.shape[-1],
        SNAKE_EPSILON,
        HAS_RESIDUAL=residual is not None,
        KEEP_SUM=snaked is not update,
        BLOCK=ELEMENTWISE_BLOCK,
        num_warps=4,
    )


def fused_channels_last(update: torch.Tensor, residual: torch.Tensor | None) -> bool:
    return (
        use_triton(update)
        and update.is_contiguous()
        and (residual is None or residual.is_contiguous())
    )


def channels_last_snake_(
    update: torch.Tensor,
    bias: torch.Tensor,
    alpha: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Snake of update + bias (+ residual), written into update, for (B, T, C) channels-last states and per-channel (C,) bias and alpha."""
    if not fused_channels_last(update, residual):
        total = update + bias if residual is None else update + bias + residual
        return update.copy_(snake_expression(total, alpha))
    else:
        pass
    launch_channels_last_snake(update, bias, alpha, residual, update)
    return update


def channels_last_sum_snake_(
    update: torch.Tensor,
    bias: torch.Tensor,
    alpha: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The sum update + bias (+ residual), written into update, and its Snake as a new tensor."""
    if not fused_channels_last(update, residual):
        update.add_(bias)
        if residual is not None:
            update.add_(residual)
        else:
            pass
        return update, snake_expression(update, alpha)
    else:
        pass
    snaked = torch.empty_like(update)
    launch_channels_last_snake(update, bias, alpha, residual, snaked)
    return update, snaked
