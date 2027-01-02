# SPDX-License-Identifier: Apache-2.0
"""Fused kernels for VoxCPM rotary embeddings and AudioVAE Snake1d."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def snake1d_forward_kernel(
        input_ptr,
        output_ptr,
        alpha_ptr,
        reciprocal_alpha_ptr,
        channel_count,
        frame_count,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_index = tl.program_id(0).to(tl.int64)
        channel_index = row_index % channel_count
        alpha_value = tl.load(alpha_ptr + channel_index).to(tl.float32)
        reciprocal_alpha = tl.load(reciprocal_alpha_ptr + channel_index).to(tl.float32)
        frame_offsets = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        frame_mask = frame_offsets < frame_count
        element_offsets = row_index * frame_count + frame_offsets
        input_values = tl.load(
            input_ptr + element_offsets, mask=frame_mask, other=0.0
        ).to(tl.float32)
        sin_values = tl.sin(input_values * alpha_value)
        output_values = input_values + reciprocal_alpha * (sin_values * sin_values)
        tl.store(output_ptr + element_offsets, output_values, mask=frame_mask)

    @triton.jit
    def causal_rotary_embedding_kernel(
        query_ptr,
        key_ptr,
        position_ptr,
        cos_ptr,
        sin_ptr,
        query_output_ptr,
        key_output_ptr,
        query_token_stride,
        key_token_stride,
        cos_position_stride,
        NUM_HEADS: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_HEAD_DIM: tl.constexpr,
    ):
        token_index = tl.program_id(0)
        head_index = tl.program_id(1)
        position = tl.load(position_ptr + token_index).to(tl.int64)
        dim_offsets = tl.arange(0, HALF_HEAD_DIM)
        cos_row_offset = position * cos_position_stride
        cos_first = tl.load(cos_ptr + cos_row_offset + dim_offsets).to(tl.float32)
        cos_second = tl.load(cos_ptr + cos_row_offset + HALF_HEAD_DIM + dim_offsets).to(
            tl.float32
        )
        sin_first = tl.load(sin_ptr + cos_row_offset + dim_offsets).to(tl.float32)
        sin_second = tl.load(sin_ptr + cos_row_offset + HALF_HEAD_DIM + dim_offsets).to(
            tl.float32
        )

        if head_index < NUM_HEADS:
            local_head = head_index
            input_base = (
                query_ptr + token_index * query_token_stride + local_head * HEAD_DIM
            )
            output_base = (
                query_output_ptr
                + token_index * (NUM_HEADS * HEAD_DIM)
                + local_head * HEAD_DIM
            )
        else:
            local_head = head_index - NUM_HEADS
            input_base = (
                key_ptr + token_index * key_token_stride + local_head * HEAD_DIM
            )
            output_base = (
                key_output_ptr
                + token_index * (NUM_KV_HEADS * HEAD_DIM)
                + local_head * HEAD_DIM
            )

        first_half = tl.load(input_base + dim_offsets).to(tl.float32)
        second_half = tl.load(input_base + HALF_HEAD_DIM + dim_offsets).to(tl.float32)
        rotated_first = first_half * cos_first - second_half * sin_first
        rotated_second = second_half * cos_second + first_half * sin_second
        tl.store(output_base + dim_offsets, rotated_first)
        tl.store(output_base + HALF_HEAD_DIM + dim_offsets, rotated_second)

else:
    pass


def apply_fused_snake1d(
    hidden_states: torch.Tensor,
    alpha_values: torch.Tensor,
    reciprocal_alpha_values: torch.Tensor,
) -> torch.Tensor:
    """Apply fused Snake1d to a batch of channel-first waveforms."""
    contiguous_states = hidden_states.contiguous()
    batch_size, channel_count, frame_count = contiguous_states.shape
    output_states = torch.empty_like(contiguous_states)
    if frame_count <= 256:
        block_size = 256
    elif frame_count <= 512:
        block_size = 512
    else:
        block_size = 1024
    grid = (batch_size * channel_count, triton.cdiv(frame_count, block_size))
    snake1d_forward_kernel[grid](
        contiguous_states,
        output_states,
        alpha_values,
        reciprocal_alpha_values,
        channel_count,
        frame_count,
        BLOCK_SIZE=block_size,
    )
    return output_states


def rotate_npu_query_key(
    query_key: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
) -> torch.Tensor:
    """Rotate all packed Q and K heads in a single BSND operation."""
    length, head_dim = cosine.shape
    heads = query_key.shape[-1] // head_dim
    return torch.ops.npu.npu_rotary_mul(
        query_key.contiguous().view(-1, length, heads, head_dim),
        cosine.to(query_key.dtype).view(1, length, 1, head_dim),
        sine.to(query_key.dtype).view(1, length, 1, head_dim),
    ).view_as(query_key)


def apply_fused_causal_rotary_embedding(
    positions: torch.Tensor,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply LongRoPE to query and key states in a single Triton launch."""
    token_count = positions.numel()
    query_matrix = query_states.reshape(token_count, num_heads * head_dim)
    key_matrix = key_states.reshape(token_count, num_kv_heads * head_dim)
    query_output = torch.empty(
        (token_count, num_heads * head_dim),
        device=query_states.device,
        dtype=query_states.dtype,
    )
    key_output = torch.empty(
        (token_count, num_kv_heads * head_dim),
        device=key_states.device,
        dtype=key_states.dtype,
    )
    flat_positions = positions.reshape(-1).contiguous()
    causal_rotary_embedding_kernel[(token_count, num_heads + num_kv_heads)](
        query_matrix,
        key_matrix,
        flat_positions,
        cos_table,
        sin_table,
        query_output,
        key_output,
        query_matrix.stride(0),
        key_matrix.stride(0),
        cos_table.stride(0),
        NUM_HEADS=num_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        HALF_HEAD_DIM=head_dim // 2,
    )
    return (
        query_output.reshape(query_states.shape),
        key_output.reshape(key_states.shape),
    )


__all__ = [
    "HAS_TRITON",
    "apply_fused_causal_rotary_embedding",
    "apply_fused_snake1d",
    "rotate_npu_query_key",
]
