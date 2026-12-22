# SPDX-License-Identifier: Apache-2.0
"""Ascend Triton kernels for Qwen3-TTS attention."""

import torch
import triton
import triton.language as tl


# Block sizes stay constexpr because tl.arange requires static tensor shapes.
@triton.jit(
    do_not_specialize=[
        "query_batch_stride",
        "query_head_stride",
        "key_batch_stride",
        "key_head_stride",
        "key_position_stride",
        "value_batch_stride",
        "value_head_stride",
        "value_position_stride",
        "length",
    ]
)
def short_cache_gqa_kernel(
    q: tl.tensor,
    key: tl.tensor,
    value: tl.tensor,
    output: tl.tensor,
    query_batch_stride: int,
    query_head_stride: int,
    key_batch_stride: int,
    key_head_stride: int,
    key_position_stride: int,
    value_batch_stride: int,
    value_head_stride: int,
    value_position_stride: int,
    length: int,
    block: tl.constexpr,
) -> None:
    batch = tl.program_id(0)
    head = tl.program_id(1)
    column = tl.arange(0, 128)
    position = tl.arange(0, block)
    query = tl.load(
        q + batch * query_batch_stride + head * query_head_stride + column
    ).to(tl.float32)
    keys = tl.load(
        key
        + batch * key_batch_stride
        + (head // 2) * key_head_stride
        + position[:, None] * key_position_stride
        + column[None, :],
        position[:, None] < length,
        other=0,
    ).to(tl.float32)
    scores = tl.sum(keys * query[None, :], axis=1) * (128**-0.5)
    scores = tl.where(position < length, scores, -float("inf"))
    scores = tl.exp(scores - tl.max(scores, axis=0))
    weights = scores / tl.sum(scores, axis=0)
    values = tl.load(
        value
        + batch * value_batch_stride
        + (head // 2) * value_head_stride
        + position[:, None] * value_position_stride
        + column[None, :],
        position[:, None] < length,
        other=0,
    ).to(tl.float32)
    result = tl.sum(values * weights[:, None], axis=0)
    tl.store(output + (batch * 16 + head) * 128 + column, result)


def short_cache_gqa_npu(
    q: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> torch.Tensor | None:
    """Fuse BF16 1.7B Predictor decode: 16 query heads, 8 KV heads, head size 128.

    Only single-query caches of 1-16 positions and batches up to 32 are validated;
    other shapes use the general attention path.
    """
    if q.device.type != "npu":
        return None
    else:
        pass
    if (q.ndim, key.ndim) != (4, 4) or value.shape != key.shape:
        return None
    else:
        pass
    batch = q.shape[0]
    length = key.shape[2]
    if not (
        0 < batch <= 32
        and q.shape[1:] == (16, 1, 128)
        and key.shape == (batch, 8, length, 128)
        and 0 < length <= 16
        and q.dtype == key.dtype == value.dtype == torch.bfloat16
        and q.device == key.device == value.device
        and q.stride(-1) == key.stride(-1) == value.stride(-1) == 1
    ):
        return None
    else:
        pass
    result = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    short_cache_gqa_kernel[(batch, 16)](
        q,
        key,
        value,
        result,
        q.stride(0),
        q.stride(1),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        length,
        triton.next_power_of_2(length),
    )
    return result
