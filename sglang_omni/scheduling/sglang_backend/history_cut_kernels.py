# SPDX-License-Identifier: Apache-2.0
"""Optional fused Triton kernel that moves a history cut's retained KV rows in place across every layer in a few launches, with no intermediate K/V staging buffer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - depends on runtime image
    triton = None
    tl = None

DTYPE_CODE_BF16 = 0
DTYPE_CODE_FP16 = 1
DTYPE_CODE_FP8_E5M2 = 2
DTYPE_CODE_FP8_E4M3FN = 3
TRITON_CUT_BLOCK_TOKENS = 4
# note (wangzihao): A cut whose first range is short needs many sequential launches; past this count the eager per-layer move is no slower.
MAX_TRITON_CUT_CHUNKS = 64


class LayerKVCache(Protocol):
    size: int
    page_size: int
    start_layer: int
    layer_num: int

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        pass

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        pass


if triton is not None:

    # note (wangzihao): Cut lengths and chunk bounds change with every cut. Left to Triton's default integer specialization they would JIT new variants mid-serving, so only the model's shape is compiled in.
    @triton.jit(
        do_not_specialize=[
            "key_row_stride",
            "value_row_stride",
            "cos_sin_stride",
            "token_offset",
            "num_tokens",
        ]
    )
    def move_and_shift_neox_kv_kernel(
        key_ptrs_ptr,
        value_ptrs_ptr,
        source_slots_ptr,
        target_slots_ptr,
        distances_ptr,
        cos_sin_ptr,
        key_row_stride,
        value_row_stride,
        cos_sin_stride,
        token_offset,
        num_tokens,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        rotary_dim: tl.constexpr,
        block_heads: tl.constexpr,
        block_half_rotary_dim: tl.constexpr,
        block_tail_dim: tl.constexpr,
        block_head_dim: tl.constexpr,
        block_tokens: tl.constexpr,
        dtype_code: tl.constexpr,
    ):
        layer_index = tl.program_id(0)
        token_start = token_offset + tl.program_id(1) * block_tokens
        if dtype_code == 0:
            key_base = tl.load(key_ptrs_ptr + layer_index).to(
                tl.pointer_type(tl.bfloat16)
            )
            value_base = tl.load(value_ptrs_ptr + layer_index).to(
                tl.pointer_type(tl.bfloat16)
            )
        elif dtype_code == 1:
            key_base = tl.load(key_ptrs_ptr + layer_index).to(
                tl.pointer_type(tl.float16)
            )
            value_base = tl.load(value_ptrs_ptr + layer_index).to(
                tl.pointer_type(tl.float16)
            )
        elif dtype_code == 2:
            key_base = tl.load(key_ptrs_ptr + layer_index).to(
                tl.pointer_type(tl.float8e5)
            )
            value_base = tl.load(value_ptrs_ptr + layer_index).to(
                tl.pointer_type(tl.float8e5)
            )
        else:
            key_base = tl.load(key_ptrs_ptr + layer_index).to(
                tl.pointer_type(tl.float8e4nv)
            )
            value_base = tl.load(value_ptrs_ptr + layer_index).to(
                tl.pointer_type(tl.float8e4nv)
            )
        half_rotary_dim = rotary_dim // 2
        head_offsets = tl.arange(0, block_heads)
        rotary_offsets = tl.arange(0, block_half_rotary_dim)
        head_dim_offsets = tl.arange(0, block_head_dim)
        head_mask = head_offsets < num_heads
        cos_sin_mask = rotary_offsets < half_rotary_dim
        rotary_mask = head_mask[:, None] & cos_sin_mask[None, :]
        rotary_tile = head_offsets[:, None] * head_dim + rotary_offsets[None, :]
        row_mask = head_mask[:, None] & (head_dim_offsets < head_dim)[None, :]
        row_tile = head_offsets[:, None] * head_dim + head_dim_offsets[None, :]
        for token_step in range(block_tokens):
            token_index = token_start + token_step
            if token_index < num_tokens:
                source_slot = tl.load(source_slots_ptr + token_index).to(tl.int64)
                target_slot = tl.load(target_slots_ptr + token_index).to(tl.int64)
                distance = tl.load(distances_ptr + token_index).to(tl.int64)
                cos_sin_row = cos_sin_ptr + distance * cos_sin_stride
                cosine = tl.load(
                    cos_sin_row + rotary_offsets, mask=cos_sin_mask, other=0.0
                ).to(tl.float32)
                sine = tl.load(
                    cos_sin_row + half_rotary_dim + rotary_offsets,
                    mask=cos_sin_mask,
                    other=0.0,
                ).to(tl.float32)
                key_source_row = key_base + source_slot * key_row_stride
                key_target_row = key_base + target_slot * key_row_stride
                key_first_half = tl.load(
                    key_source_row + rotary_tile, mask=rotary_mask, other=0.0
                ).to(tl.float32)
                key_second_half = tl.load(
                    key_source_row + half_rotary_dim + rotary_tile,
                    mask=rotary_mask,
                    other=0.0,
                ).to(tl.float32)
                rotated_first_half = (
                    key_first_half * cosine[None, :] + key_second_half * sine[None, :]
                )
                rotated_second_half = (
                    key_second_half * cosine[None, :] - key_first_half * sine[None, :]
                )
                tl.store(
                    key_target_row + rotary_tile,
                    rotated_first_half.to(key_base.dtype.element_ty),
                    mask=rotary_mask,
                )
                tl.store(
                    key_target_row + half_rotary_dim + rotary_tile,
                    rotated_second_half.to(key_base.dtype.element_ty),
                    mask=rotary_mask,
                )
                if block_tail_dim > 0:
                    tail_offsets = tl.arange(0, block_tail_dim)
                    tail_mask = (
                        head_mask[:, None]
                        & (tail_offsets < head_dim - rotary_dim)[None, :]
                    )
                    tail_tile = (
                        head_offsets[:, None] * head_dim
                        + rotary_dim
                        + tail_offsets[None, :]
                    )
                    tl.store(
                        key_target_row + tail_tile,
                        tl.load(key_source_row + tail_tile, mask=tail_mask),
                        mask=tail_mask,
                    )
                else:
                    pass
                tl.store(
                    value_base + target_slot * value_row_stride + row_tile,
                    tl.load(
                        value_base + source_slot * value_row_stride + row_tile,
                        mask=row_mask,
                    ),
                    mask=row_mask,
                )
            else:
                pass

else:
    move_and_shift_neox_kv_kernel = None


@dataclass(frozen=True, kw_only=True)
class TritonKVCutPlan:
    """Per-layer buffer addresses and the shared layout the fused cut kernel is compiled for."""

    device: torch.device
    dtype_code: int
    num_heads: int
    head_dim: int
    rotary_dim: int
    num_layers: int
    key_buffer_addresses: torch.Tensor
    value_buffer_addresses: torch.Tensor
    key_row_stride: int
    value_row_stride: int


def resolve_triton_dtype_code(dtype: torch.dtype, device: torch.device) -> int | None:
    """The kernel's dtype code for a KV cache dtype, or None when Triton cannot store it on this device."""
    if dtype == torch.bfloat16:
        return DTYPE_CODE_BF16
    elif dtype == torch.float16:
        return DTYPE_CODE_FP16
    elif dtype == torch.float8_e5m2:
        return DTYPE_CODE_FP8_E5M2
    elif dtype == torch.float8_e4m3fn:
        # note (wangzihao): Triton rejects fp8e4nv below SM89, so Ampere keeps the eager move.
        if torch.cuda.get_device_capability(device) >= (8, 9):
            return DTYPE_CODE_FP8_E4M3FN
        else:
            return None
    else:
        return None


def prepare_triton_kv_cut(
    kv_cache: LayerKVCache,
    cos_sin_cache: torch.Tensor,
    *,
    rotary_dim: int | None,
    max_shift_distance: int,
) -> TritonKVCutPlan | None:
    """Check that every layer of kv_cache and the RoPE rows up to max_shift_distance fit the fused kernel's raw pointers; None sends the cut to the eager move."""
    if max_shift_distance < 0:
        raise ValueError(
            f"history cut shift distance {max_shift_distance} must not be negative"
        )
    elif triton is None or move_and_shift_neox_kv_kernel is None:
        return None
    else:
        pass
    buffer_pairs = [
        (kv_cache.get_key_buffer(layer_id), kv_cache.get_value_buffer(layer_id))
        for layer_id in range(
            kv_cache.start_layer, kv_cache.start_layer + kv_cache.layer_num
        )
    ]
    # note (wangzihao): CPU, placeholder and test pools may hold no per-layer tensors; they keep the eager move.
    if not buffer_pairs or not all(
        isinstance(buffer, torch.Tensor)
        for buffer_pair in buffer_pairs
        for buffer in buffer_pair
    ):
        return None
    else:
        pass
    first_key_buffer = buffer_pairs[0][0]
    device = first_key_buffer.device
    if device.type != "cuda" or first_key_buffer.dim() != 3:
        return None
    else:
        pass
    dtype_code = resolve_triton_dtype_code(first_key_buffer.dtype, device)
    num_slot_rows, num_heads, head_dim = first_key_buffer.shape
    key_row_stride = first_key_buffer.stride(0)
    value_row_stride = buffer_pairs[0][1].stride(0)
    effective_rotary_dim = head_dim if rotary_dim is None else rotary_dim
    # note (wangzihao): The kernel indexes rows by raw slot and RoPE rows by raw distance, so a row stride below one row's elements or a short cos_sin_cache would write into a neighbouring row or read past the cache.
    if (
        dtype_code is None
        or num_slot_rows != kv_cache.size + kv_cache.page_size
        or key_row_stride < num_heads * head_dim
        or value_row_stride < num_heads * head_dim
        or any(
            buffer.device != device
            or buffer.dtype != first_key_buffer.dtype
            or buffer.shape != first_key_buffer.shape
            or buffer.stride(1) != head_dim
            or buffer.stride(2) != 1
            for buffer_pair in buffer_pairs
            for buffer in buffer_pair
        )
        or any(
            key_buffer.stride(0) != key_row_stride
            or value_buffer.stride(0) != value_row_stride
            for key_buffer, value_buffer in buffer_pairs
        )
        or cos_sin_cache.device != device
        or cos_sin_cache.dim() != 2
        or cos_sin_cache.stride(1) != 1
        or effective_rotary_dim % 2 != 0
        or not 0 < effective_rotary_dim <= head_dim
        or cos_sin_cache.shape[1] != effective_rotary_dim
        or cos_sin_cache.shape[0] <= max_shift_distance
    ):
        return None
    else:
        return TritonKVCutPlan(
            device=device,
            dtype_code=dtype_code,
            num_heads=num_heads,
            head_dim=head_dim,
            rotary_dim=effective_rotary_dim,
            num_layers=len(buffer_pairs),
            key_buffer_addresses=torch.tensor(
                [key_buffer.data_ptr() for key_buffer, _ in buffer_pairs],
                dtype=torch.int64,
                device=device,
            ),
            value_buffer_addresses=torch.tensor(
                [value_buffer.data_ptr() for _, value_buffer in buffer_pairs],
                dtype=torch.int64,
                device=device,
            ),
            key_row_stride=key_row_stride,
            value_row_stride=value_row_stride,
        )


def launch_neox_kv_cut_kernel(
    plan: TritonKVCutPlan,
    grid: tuple[int, int],
    key_buffer_addresses: torch.Tensor,
    value_buffer_addresses: torch.Tensor,
    source_slots: torch.Tensor,
    target_slots: torch.Tensor,
    distances: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    token_offset: int,
    num_tokens: int,
) -> None:
    """Launch on the plan's device with the exact constants warmup compiles, so serving reuses that binary."""
    tail_dim = plan.head_dim - plan.rotary_dim
    with torch.cuda.device(plan.device):
        move_and_shift_neox_kv_kernel[grid](
            key_buffer_addresses,
            value_buffer_addresses,
            source_slots,
            target_slots,
            distances,
            cos_sin_cache,
            plan.key_row_stride,
            plan.value_row_stride,
            cos_sin_cache.stride(0),
            token_offset,
            num_tokens,
            num_heads=plan.num_heads,
            head_dim=plan.head_dim,
            rotary_dim=plan.rotary_dim,
            block_heads=triton.next_power_of_2(plan.num_heads),
            block_half_rotary_dim=triton.next_power_of_2(plan.rotary_dim // 2),
            block_tail_dim=triton.next_power_of_2(tail_dim) if tail_dim > 0 else 0,
            block_head_dim=triton.next_power_of_2(plan.head_dim),
            block_tokens=TRITON_CUT_BLOCK_TOKENS,
            dtype_code=plan.dtype_code,
            # note (wangzihao): Unfused multiply-adds match the eager PyTorch shift bit for bit in bfloat16 and float16; on SM89+ Triton lowers float32 to FP8 through float16, so FP8 keys stay within 1 ULP of it.
            enable_fp_fusion=False,
        )


def try_move_retained_kv_triton(
    kv_cache: LayerKVCache,
    source_slots: torch.Tensor,
    target_slots: torch.Tensor,
    distances: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    rotary_dim: int | None,
    chunk_size: int,
    max_shift_distance: int,
) -> bool:
    """Move and re-encode the retained KV of every layer in fused launches, or return False for the eager move.

    Every distance must lie in [chunk_size, max_shift_distance]; the caller derives both bounds from the cut on the host.
    """
    num_tokens = int(source_slots.numel())
    if (
        source_slots.dim() != 1
        or target_slots.dim() != 1
        or distances.dim() != 1
        or target_slots.numel() != num_tokens
        or distances.numel() != num_tokens
    ):
        raise ValueError(
            "history cut needs 1-D source slots, target slots and distances of one length; got "
            f"{tuple(source_slots.shape)}, {tuple(target_slots.shape)} and {tuple(distances.shape)}"
        )
    elif num_tokens > 0 and chunk_size < 1:
        raise ValueError(f"history cut chunk size {chunk_size} must be positive")
    else:
        pass
    plan = prepare_triton_kv_cut(
        kv_cache,
        cos_sin_cache,
        rotary_dim=rotary_dim,
        max_shift_distance=max_shift_distance,
    )
    if plan is None:
        return False
    elif num_tokens == 0:
        return True
    elif (num_tokens + chunk_size - 1) // chunk_size > MAX_TRITON_CUT_CHUNKS:
        return False
    else:
        pass
    source_slots = source_slots.to(device=plan.device, dtype=torch.int64).contiguous()
    target_slots = target_slots.to(device=plan.device, dtype=torch.int64).contiguous()
    distances = distances.to(device=plan.device, dtype=torch.int64).contiguous()
    # note (wangzihao): Every kept token moves down by at least the first cut range's length, chunk_size, so within one chunk the source and target slots are disjoint and no later chunk reads a slot an earlier chunk wrote; launches in stream order need no K/V staging buffer.
    for start in range(0, num_tokens, chunk_size):
        end = min(start + chunk_size, num_tokens)
        launch_neox_kv_cut_kernel(
            plan,
            (plan.num_layers, triton.cdiv(end - start, TRITON_CUT_BLOCK_TOKENS)),
            plan.key_buffer_addresses,
            plan.value_buffer_addresses,
            source_slots,
            target_slots,
            distances,
            cos_sin_cache,
            start,
            end,
        )
    return True


def warmup_neox_kv_cut_kernel(
    kv_cache: LayerKVCache,
    cos_sin_cache: torch.Tensor,
    *,
    rotary_dim: int | None,
) -> bool:
    """Compile the fused cut kernel for kv_cache with a launch that moves no token; False when the cut stays eager."""
    plan = prepare_triton_kv_cut(
        kv_cache, cos_sin_cache, rotary_dim=rotary_dim, max_shift_distance=0
    )
    if plan is None:
        return False
    else:
        no_slots = torch.zeros((1,), dtype=torch.int64, device=plan.device)
        launch_neox_kv_cut_kernel(
            plan,
            (1, 1),
            plan.key_buffer_addresses[:1],
            plan.value_buffer_addresses[:1],
            no_slots,
            no_slots,
            no_slots,
            cos_sin_cache,
            0,
            0,
        )
        return True


__all__ = [
    "LayerKVCache",
    "TritonKVCutPlan",
    "prepare_triton_kv_cut",
    "resolve_triton_dtype_code",
    "try_move_retained_kv_triton",
    "warmup_neox_kv_cut_kernel",
]
