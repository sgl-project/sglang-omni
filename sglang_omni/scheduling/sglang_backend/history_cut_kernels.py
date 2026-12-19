# SPDX-License-Identifier: Apache-2.0
"""Fused Triton compaction and Neox rotation for retained KV rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from sglang_omni.platforms import current_platform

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
# note (wangzihao): Measured on A100 with MiniCPM-o, a one-token first range (d=1) degraded to O(N) launches.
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


LayerKVBuffers = list[tuple[torch.Tensor, torch.Tensor]]


def layer_kv_buffers(kv_cache: LayerKVCache) -> LayerKVBuffers:
    return [
        (kv_cache.get_key_buffer(layer_id), kv_cache.get_value_buffer(layer_id))
        for layer_id in range(
            kv_cache.start_layer, kv_cache.start_layer + kv_cache.layer_num
        )
    ]


if triton is not None:

    # note (wangzihao): Specializing on chunk bounds would recompile the kernel during serving.
    @triton.jit(
        do_not_specialize=[
            "key_row_stride",
            "value_row_stride",
            "cos_sin_stride",
            "token_offset",
            "token_end",
        ]
    )
    def move_and_shift_neox_kv_kernel(
        key_buffer_addresses: tl.tensor,
        value_buffer_addresses: tl.tensor,
        source_slots: tl.tensor,
        target_slots: tl.tensor,
        distances: tl.tensor,
        cos_sin_cache: tl.tensor,
        key_row_stride: tl.tensor,
        value_row_stride: tl.tensor,
        cos_sin_stride: tl.tensor,
        token_offset: tl.tensor,
        token_end: tl.tensor,
        head_count: tl.constexpr,
        head_dimension: tl.constexpr,
        rotary_dimension: tl.constexpr,
        block_head_count: tl.constexpr,
        block_half_rotary_dimension: tl.constexpr,
        block_tail_dimension: tl.constexpr,
        block_head_dimension: tl.constexpr,
        block_token_count: tl.constexpr,
        dtype_code: tl.constexpr,
    ) -> None:
        layer_index = tl.program_id(0)
        token_start = token_offset + tl.program_id(1) * block_token_count
        if dtype_code == 0:
            key_buffer = tl.load(key_buffer_addresses + layer_index).to(
                tl.pointer_type(tl.bfloat16)
            )
            value_buffer = tl.load(value_buffer_addresses + layer_index).to(
                tl.pointer_type(tl.bfloat16)
            )
        elif dtype_code == 1:
            key_buffer = tl.load(key_buffer_addresses + layer_index).to(
                tl.pointer_type(tl.float16)
            )
            value_buffer = tl.load(value_buffer_addresses + layer_index).to(
                tl.pointer_type(tl.float16)
            )
        elif dtype_code == 2:
            key_buffer = tl.load(key_buffer_addresses + layer_index).to(
                tl.pointer_type(tl.float8e5)
            )
            value_buffer = tl.load(value_buffer_addresses + layer_index).to(
                tl.pointer_type(tl.float8e5)
            )
        else:
            key_buffer = tl.load(key_buffer_addresses + layer_index).to(
                tl.pointer_type(tl.float8e4nv)
            )
            value_buffer = tl.load(value_buffer_addresses + layer_index).to(
                tl.pointer_type(tl.float8e4nv)
            )
        half_rotary_dimension = rotary_dimension // 2
        head_offsets = tl.arange(0, block_head_count)
        rotary_offsets = tl.arange(0, block_half_rotary_dimension)
        head_dimension_offsets = tl.arange(0, block_head_dimension)
        head_mask = head_offsets < head_count
        cos_sin_mask = rotary_offsets < half_rotary_dimension
        rotary_mask = head_mask[:, None] & cos_sin_mask[None, :]
        rotary_tile = head_offsets[:, None] * head_dimension + rotary_offsets[None, :]
        row_mask = (
            head_mask[:, None] & (head_dimension_offsets < head_dimension)[None, :]
        )
        row_tile = (
            head_offsets[:, None] * head_dimension + head_dimension_offsets[None, :]
        )
        for token_step in range(block_token_count):
            token_index = token_start + token_step
            if token_index < token_end:
                source_slot = tl.load(source_slots + token_index).to(tl.int64)
                target_slot = tl.load(target_slots + token_index).to(tl.int64)
                distance = tl.load(distances + token_index).to(tl.int64)
                cos_sin_row = cos_sin_cache + distance * cos_sin_stride
                cosine = tl.load(
                    cos_sin_row + rotary_offsets, mask=cos_sin_mask, other=0.0
                ).to(tl.float32)
                sine = tl.load(
                    cos_sin_row + half_rotary_dimension + rotary_offsets,
                    mask=cos_sin_mask,
                    other=0.0,
                ).to(tl.float32)
                key_source_row = key_buffer + source_slot * key_row_stride
                key_target_row = key_buffer + target_slot * key_row_stride
                key_first_half = tl.load(
                    key_source_row + rotary_tile, mask=rotary_mask, other=0.0
                ).to(tl.float32)
                key_second_half = tl.load(
                    key_source_row + half_rotary_dimension + rotary_tile,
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
                    rotated_first_half.to(key_buffer.dtype.element_ty),
                    mask=rotary_mask,
                )
                tl.store(
                    key_target_row + half_rotary_dimension + rotary_tile,
                    rotated_second_half.to(key_buffer.dtype.element_ty),
                    mask=rotary_mask,
                )
                if block_tail_dimension > 0:
                    tail_offsets = tl.arange(0, block_tail_dimension)
                    tail_mask = (
                        head_mask[:, None]
                        & (tail_offsets < head_dimension - rotary_dimension)[None, :]
                    )
                    tail_tile = (
                        head_offsets[:, None] * head_dimension
                        + rotary_dimension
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
                    value_buffer + target_slot * value_row_stride + row_tile,
                    tl.load(
                        value_buffer + source_slot * value_row_stride + row_tile,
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
    """Per-layer buffer addresses and the shared kernel layout."""

    device: torch.device
    dtype_code: int
    head_count: int
    head_dimension: int
    rotary_dimension: int
    layer_count: int
    key_buffer_addresses: torch.Tensor
    value_buffer_addresses: torch.Tensor
    key_row_stride: int
    value_row_stride: int


def resolve_triton_dtype_code(dtype: torch.dtype, device: torch.device) -> int | None:
    """Return the kernel dtype code when the device supports the required stores."""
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
    buffers: LayerKVBuffers, cos_sin_cache: torch.Tensor
) -> TritonKVCutPlan | None:
    """Accept CUDA layouts the kernel can address with shared, non-overlapping row strides."""
    if not buffers or not current_platform.is_cuda():
        return None
    else:
        first_key_buffer, first_value_buffer = buffers[0]
    device = first_key_buffer.device
    if (
        move_and_shift_neox_kv_kernel is None
        or device.type != "cuda"
        or first_key_buffer.ndim != 3
        or cos_sin_cache.device != device
        or cos_sin_cache.stride(1) != 1
    ):
        return None
    else:
        pass

    dtype_code = resolve_triton_dtype_code(first_key_buffer.dtype, device)
    _, head_count, head_dimension = first_key_buffer.shape
    rotary_dimension = cos_sin_cache.shape[1]
    key_row_stride = first_key_buffer.stride(0)
    value_row_stride = first_value_buffer.stride(0)
    if (
        dtype_code is None
        or min(key_row_stride, value_row_stride) < head_count * head_dimension
        or any(
            buffer.device != device
            or buffer.dtype != first_key_buffer.dtype
            or buffer.shape != first_key_buffer.shape
            or buffer.stride() != (row_stride, head_dimension, 1)
            for keys, values in buffers
            for buffer, row_stride in (
                (keys, key_row_stride),
                (values, value_row_stride),
            )
        )
    ):
        return None
    else:
        return TritonKVCutPlan(
            device=device,
            dtype_code=dtype_code,
            head_count=head_count,
            head_dimension=head_dimension,
            rotary_dimension=rotary_dimension,
            layer_count=len(buffers),
            key_buffer_addresses=torch.tensor(
                [keys.data_ptr() for keys, _ in buffers],
                dtype=torch.int64,
                device=device,
            ),
            value_buffer_addresses=torch.tensor(
                [values.data_ptr() for _, values in buffers],
                dtype=torch.int64,
                device=device,
            ),
            key_row_stride=key_row_stride,
            value_row_stride=value_row_stride,
        )


def launch_neox_kv_cut_kernel(
    plan: TritonKVCutPlan,
    grid: tuple[int, int],
    source_slots: torch.Tensor,
    target_slots: torch.Tensor,
    distances: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    token_offset: int,
    token_end: int,
) -> None:
    """Use the same kernel specialization for warmup and live cuts."""
    tail_dimension = plan.head_dimension - plan.rotary_dimension
    with torch.cuda.device(plan.device):
        move_and_shift_neox_kv_kernel[grid](
            plan.key_buffer_addresses,
            plan.value_buffer_addresses,
            source_slots,
            target_slots,
            distances,
            cos_sin_cache,
            plan.key_row_stride,
            plan.value_row_stride,
            cos_sin_cache.stride(0),
            token_offset,
            token_end,
            head_count=plan.head_count,
            head_dimension=plan.head_dimension,
            rotary_dimension=plan.rotary_dimension,
            block_head_count=triton.next_power_of_2(plan.head_count),
            block_half_rotary_dimension=triton.next_power_of_2(
                plan.rotary_dimension // 2
            ),
            block_tail_dimension=(
                triton.next_power_of_2(tail_dimension) if tail_dimension > 0 else 0
            ),
            block_head_dimension=triton.next_power_of_2(plan.head_dimension),
            block_token_count=TRITON_CUT_BLOCK_TOKENS,
            dtype_code=plan.dtype_code,
            # note (wangzihao): Separate multiply and add match eager rounding before FP8 conversion.
            enable_fp_fusion=False,
        )


def try_move_retained_kv_triton(
    buffers: LayerKVBuffers,
    source_slots: torch.Tensor,
    target_slots: torch.Tensor,
    distances: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    chunk_size: int,
) -> bool:
    """Move prechecked rows with chunk_size <= distance < cos_sin_cache.shape[0]."""
    kept_token_count = source_slots.numel()
    if (
        source_slots.ndim != 1
        or target_slots.shape != source_slots.shape
        or distances.shape != source_slots.shape
    ):
        raise ValueError(
            "history cut needs 1-D source slots, target slots and distances of one length, got "
            f"{tuple(source_slots.shape)}, {tuple(target_slots.shape)} and {tuple(distances.shape)}"
        )
    elif kept_token_count == 0:
        return True
    elif chunk_size < 1:
        raise ValueError(f"history cut chunk size {chunk_size} must be positive")
    elif kept_token_count > MAX_TRITON_CUT_CHUNKS * chunk_size:
        return False
    else:
        plan = prepare_triton_kv_cut(buffers, cos_sin_cache)
    if plan is None:
        return False
    else:
        pass
    source_slots = source_slots.to(device=plan.device, dtype=torch.int64).contiguous()
    target_slots = target_slots.to(device=plan.device, dtype=torch.int64).contiguous()
    distances = distances.to(device=plan.device, dtype=torch.int64).contiguous()
    # note (wangzihao): The minimum shift keeps sources and targets disjoint within each ordered launch.
    for token_offset in range(0, kept_token_count, chunk_size):
        token_end = min(token_offset + chunk_size, kept_token_count)
        launch_neox_kv_cut_kernel(
            plan,
            (
                plan.layer_count,
                triton.cdiv(token_end - token_offset, TRITON_CUT_BLOCK_TOKENS),
            ),
            source_slots,
            target_slots,
            distances,
            cos_sin_cache,
            token_offset,
            token_end,
        )
    return True


def warmup_neox_kv_cut_kernel(
    kv_cache: LayerKVCache, cos_sin_cache: torch.Tensor
) -> bool:
    """Compile the pool's specialization with a zero-token launch."""
    plan = prepare_triton_kv_cut(layer_kv_buffers(kv_cache), cos_sin_cache)
    if plan is None:
        return False
    else:
        no_slots = torch.zeros((1,), dtype=torch.int64, device=plan.device)
        launch_neox_kv_cut_kernel(
            plan, (1, 1), no_slots, no_slots, no_slots, cos_sin_cache, 0, 0
        )
        return True


__all__ = [
    "LayerKVBuffers",
    "LayerKVCache",
    "TritonKVCutPlan",
    "layer_kv_buffers",
    "prepare_triton_kv_cut",
    "resolve_triton_dtype_code",
    "try_move_retained_kv_triton",
    "warmup_neox_kv_cut_kernel",
]
