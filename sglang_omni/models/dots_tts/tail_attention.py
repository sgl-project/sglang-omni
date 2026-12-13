# SPDX-License-Identifier: Apache-2.0
"""Slot-indexed attention over a variable prefix and one short acoustic block."""

from dataclasses import dataclass
from functools import cache

import torch


@dataclass(frozen=True)
class CacheRows:
    slots: torch.Tensor
    starts: torch.Tensor
    live_mask: torch.Tensor
    real_slots: int
    previous_rows: int


def supports_cached_attention(
    device: torch.device, dtype: torch.dtype, head_dims: tuple[int, int], max_rows: int
) -> bool:
    if (
        device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.version.hip is not None
        or dtype not in (torch.float16, torch.bfloat16)
        or any(width not in (16, 32, 64, 128) for width in head_dims)
        or not 0 < max_rows <= 32
        or torch.cuda.get_device_capability(device)[0] < 8
    ):
        return False
    else:
        try:
            import triton

            if triton.__spec__ is None or triton.__spec__.loader is None:
                return False
            else:
                attention_kernel()
        except ImportError:
            return False
        return True


@cache
def attention_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def attend(
        Q,
        K,
        V,
        Keys,
        Values,
        Slots,
        Starts,
        Live,
        Output,
        q_stride: tl.constexpr,
        k_stride: tl.constexpr,
        v_stride: tl.constexpr,
        heads: tl.constexpr,
        width: tl.constexpr,
        scale: tl.constexpr,
        rows: tl.constexpr,
        previous: tl.constexpr,
        real_slots: tl.constexpr,
        capacity: tl.constexpr,
        batch_tile: tl.constexpr,
        tile: tl.constexpr,
        page: tl.constexpr,
    ):
        batch = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        slot = tl.load(Slots + batch).to(tl.int64)
        start = tl.load(Starts + batch).to(tl.int64)
        live = tl.load(Live + batch) & (slot >= 0) & (slot < real_slots)
        live = live & (start >= 0) & (start <= capacity - previous)
        length = tl.where(live, start, 0)
        base = (tl.where(live, slot, 0) * heads + head) * capacity * width
        row = tl.arange(0, tile)
        dim = tl.arange(0, width)
        valid = row[:, None] < rows
        q = tl.load(
            Q
            + batch * q_stride[0]
            + head * q_stride[1]
            + row[:, None] * q_stride[2]
            + dim[None, :],
            valid,
            0.0,
        )
        # Match the eager SDPA block boundaries without materializing its padding.
        # The current block starts at the longest prefix. Skip empty pages in between.
        ids = tl.arange(0, batch_tile)
        starts = tl.load(Starts + ids, ids < tl.num_programs(0), 0)
        active = tl.load(Live + ids, ids < tl.num_programs(0), False)
        longest = tl.max(
            tl.where(
                active & (starts >= 0) & (starts <= capacity - previous), starts, 0
            )
        )
        boundary = longest // page * page
        prefix_pages = tl.cdiv(tl.minimum(length, boundary), page)
        local_pages = tl.cdiv(longest - boundary + rows, page)
        k_base = K + batch * k_stride[0] + head * k_stride[1]
        v_base = V + batch * v_stride[0] + head * v_stride[1]
        maximum = tl.full((tile,), -float("inf"), tl.float32)
        denominator = tl.full((tile,), 0.0, tl.float32)
        numerator = tl.full((tile, width), 0.0, tl.float32)

        for index in range(0, prefix_pages + local_pages):
            offset = tl.where(
                index < prefix_pages,
                index * page,
                boundary + (index - prefix_pages) * page,
            )
            pos = offset + tl.arange(0, page)
            local = pos - longest
            prefix = pos < length
            present = prefix | ((local >= 0) & (local < rows))
            address = base + pos[:, None] * width + dim[None, :]
            k_source = tl.where(
                prefix[:, None],
                Keys + address,
                k_base + local[:, None] * k_stride[2] + dim[None, :],
            )
            v_source = tl.where(
                prefix[:, None],
                Values + address,
                v_base + local[:, None] * v_stride[2] + dim[None, :],
            )
            keys = tl.load(k_source, present[:, None], 0.0)
            values = tl.load(v_source, present[:, None], 0.0)
            allowed = present[None, :] & (
                (row[:, None] >= previous) | (local[None, :] <= row[:, None])
            )
            logits = tl.dot(q, tl.trans(keys)) * scale
            logits = tl.where(allowed, logits, -float("inf"))
            peak = tl.maximum(maximum, tl.max(logits, axis=1))
            rescale = tl.exp(maximum - peak)
            probabilities = tl.exp(logits - peak[:, None])
            denominator = denominator * rescale + tl.sum(probabilities, axis=1)
            numerator = tl.dot(
                probabilities.to(values.dtype), values, numerator * rescale[:, None]
            )
            maximum = peak

        result = numerator / denominator[:, None]
        out = ((batch * rows + row[:, None]) * heads + head) * width + dim[None, :]
        tl.store(Output + out, tl.where(live, result, 0.0), valid)
        write = live & (row[:, None] < previous)
        destination = base + (length + row[:, None]) * width + dim[None, :]
        k = tl.load(k_base + row[:, None] * k_stride[2] + dim[None, :], write, 0.0)
        v = tl.load(v_base + row[:, None] * v_stride[2] + dim[None, :], write, 0.0)
        tl.store(Keys + destination, k, write)
        tl.store(Values + destination, v, write)

    return attend


def cached_block_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_pool: torch.Tensor,
    value_pool: torch.Tensor,
    cache_rows: CacheRows,
) -> torch.Tensor:
    """Return [batch, tokens, heads, width] and append only the causal rows to persistent KV."""
    assert query.ndim == 4 and key.shape == value.shape == query.shape
    batch, heads, rows, width = query.shape
    assert batch > 0 and heads > 0 and 0 < rows <= 32 and width in (16, 32, 64, 128)
    assert query.dtype in (torch.float16, torch.bfloat16)
    for tensor in (query, key, value, key_pool, value_pool):
        assert tensor.device == query.device and tensor.dtype == query.dtype
        assert tensor.stride(-1) == 1
    assert key_pool.ndim == 4 and value_pool.shape == key_pool.shape
    assert key_pool.is_contiguous() and value_pool.is_contiguous()
    assert key_pool.data_ptr() != value_pool.data_ptr()
    slots, pool_heads, capacity, pool_width = key_pool.shape
    assert (heads, width) == (pool_heads, pool_width)
    assert 0 < cache_rows.real_slots <= slots
    assert 0 < cache_rows.previous_rows <= min(rows, capacity)
    for indices in (cache_rows.slots, cache_rows.starts, cache_rows.live_mask):
        assert indices.shape == (batch,) and indices.is_contiguous()
        assert indices.device == query.device
    assert cache_rows.slots.dtype == cache_rows.starts.dtype == torch.long
    assert cache_rows.live_mask.dtype == torch.bool
    if not query.is_cuda:
        raise ValueError("Cached acoustic attention requires CUDA")
    else:
        pass
    output = query.new_empty(batch, rows, heads, width)
    attention_kernel()[(batch, heads)](
        query,
        key,
        value,
        key_pool,
        value_pool,
        cache_rows.slots,
        cache_rows.starts,
        cache_rows.live_mask,
        output,
        query.stride()[:3],
        key.stride()[:3],
        value.stride()[:3],
        heads,
        width,
        width**-0.5,
        rows,
        cache_rows.previous_rows,
        cache_rows.real_slots,
        capacity,
        1 << (batch - 1).bit_length(),
        max(16, 1 << (rows - 1).bit_length()),
        64,
    )
    return output


@cache
def live_state_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def store(
        Pool,
        Updates,
        Slots,
        Live,
        real_slots: tl.constexpr,
        size: tl.constexpr,
        strides: tl.constexpr,
        width: tl.constexpr,
        block: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        slot = tl.load(Slots + row)
        live = tl.load(Live + row) & (slot >= 0) & (slot < real_slots)
        index = tl.program_id(1).to(tl.int64) * block + tl.arange(0, block)
        source = (
            row * strides[0] + index // width * strides[1] + index % width * strides[2]
        )
        values = tl.load(Updates + source, index < size, 0.0)
        tl.store(Pool + slot * size + index, values, live & (index < size))

    return store


def store_live_state(
    pool: torch.Tensor, updates: torch.Tensor, rows: CacheRows
) -> None:
    """Ignore repeated padding slots when writing the window or convolution tail."""
    assert pool.is_contiguous() and pool.ndim == updates.ndim == 3
    assert pool.shape[1:] == updates.shape[1:] and pool.size(0) >= rows.real_slots
    assert updates.size(0) == rows.slots.numel()
    size = pool.size(1) * pool.size(2)
    block = 512
    live_state_kernel()[(updates.size(0), (size + block - 1) // block)](
        pool,
        updates,
        rows.slots,
        rows.live_mask,
        rows.real_slots,
        size,
        updates.stride(),
        pool.size(2),
        block,
    )
