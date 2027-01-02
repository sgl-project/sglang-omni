# SPDX-License-Identifier: Apache-2.0
"""Slot-indexed attention over a variable prefix and one short acoustic block."""

from dataclasses import dataclass
from functools import cache

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

TRITON_DEVICE_TYPES = frozenset({"cuda", "xpu"})


@dataclass(frozen=True)
class CacheRows:
    slots: torch.Tensor
    starts: torch.Tensor
    live_mask: torch.Tensor
    real_slots: int
    commit_tokens: int


def supports_cached_attention(
    device: torch.device,
    dtype: torch.dtype,
    head_dims: tuple[int, int],
    max_query_tokens: int,
) -> bool:
    if (
        device.type not in TRITON_DEVICE_TYPES
        or not torch.get_device_module(device).is_available()
        or torch.version.hip is not None
        or dtype not in (torch.float16, torch.bfloat16)
        or any(head_dim not in (16, 32, 64, 128) for head_dim in head_dims)
        or not 0 < max_query_tokens <= 32
        or (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8)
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
def rotary_kernel():
    assert triton is not None and tl is not None

    @triton.jit
    def rotate_query_key(
        Q,
        K,
        Cos,
        Sin,
        OutQ,
        OutK,
        pairs,
        heads: tl.constexpr,
        rows: tl.constexpr,
        width: tl.constexpr,
        block: tl.constexpr,
    ):
        index = tl.program_id(0) * block + tl.arange(0, block)
        valid = index < pairs
        half: tl.constexpr = width // 2
        token = index // half
        lane = index % half
        offset = token * width + lane
        angle = (token // (heads * rows) * rows + token % rows) * width + lane
        if tl.program_id(1) == 0:
            source, target = Q, OutQ
        else:
            source, target = K, OutK
        left = tl.load(source + offset, valid, 0.0).to(tl.float32)
        right = tl.load(source + offset + half, valid, 0.0).to(tl.float32)
        first = left * tl.load(Cos + angle, valid, 0.0) - right * tl.load(
            Sin + angle, valid, 0.0
        )
        second = right * tl.load(Cos + angle + half, valid, 0.0) + left * tl.load(
            Sin + angle + half, valid, 0.0
        )
        tl.store(target + offset, first, valid)
        tl.store(target + offset + half, second, valid)

    return rotate_query_key


def rotate_cached_query_key(
    query: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate contiguous normalized Q and K using per-request FP32 angles."""
    assert query.ndim == 4
    batch, heads, rows, width = query.shape
    assert key.shape == query.shape
    assert width % 2 == 0
    assert query.is_contiguous() and key.is_contiguous()
    assert cos.dtype == sin.dtype == torch.float32
    assert cos.is_contiguous() and sin.is_contiguous()
    assert cos.shape == sin.shape == (batch, rows, width)
    pairs = query.numel() // 2
    block = 256
    output_query = torch.empty_like(query)
    output_key = torch.empty_like(key)
    # note (0xtoward): Eager RoPE rounds both FP32 products before adding them.
    rotary_kernel()[((pairs + block - 1) // block, 2)](
        query,
        key,
        cos,
        sin,
        output_query,
        output_key,
        pairs,
        heads,
        rows,
        width,
        block,
        enable_fp_fusion=False,
    )
    return output_query, output_key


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
        head_dim: tl.constexpr,
        scale: tl.constexpr,
        query_tokens: tl.constexpr,
        commit_tokens: tl.constexpr,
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
        live = live & (start >= 0) & (start <= capacity - commit_tokens)
        length = tl.where(live, start, 0)
        base = (tl.where(live, slot, 0) * heads + head) * capacity * head_dim
        row = tl.arange(0, tile)
        dim = tl.arange(0, head_dim)
        valid = row[:, None] < query_tokens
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
                active & (starts >= 0) & (starts <= capacity - commit_tokens), starts, 0
            )
        )
        boundary = longest // page * page
        prefix_pages = tl.cdiv(tl.minimum(length, boundary), page)
        local_pages = tl.cdiv(longest - boundary + query_tokens, page)
        k_base = K + batch * k_stride[0] + head * k_stride[1]
        v_base = V + batch * v_stride[0] + head * v_stride[1]
        maximum = tl.full((tile,), -float("inf"), tl.float32)
        denominator = tl.full((tile,), 0.0, tl.float32)
        numerator = tl.full((tile, head_dim), 0.0, tl.float32)

        for index in range(0, prefix_pages + local_pages):
            offset = tl.where(
                index < prefix_pages,
                index * page,
                boundary + (index - prefix_pages) * page,
            )
            pos = offset + tl.arange(0, page)
            local = pos - longest
            prefix = pos < length
            present = prefix | ((local >= 0) & (local < query_tokens))
            address = base + pos[:, None] * head_dim + dim[None, :]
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
                (row[:, None] >= commit_tokens) | (local[None, :] <= row[:, None])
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
        out = ((batch * query_tokens + row[:, None]) * heads + head) * head_dim + dim[
            None, :
        ]
        tl.store(Output + out, tl.where(live, result, 0.0), valid)
        write = live & (row[:, None] < commit_tokens)
        destination = base + (length + row[:, None]) * head_dim + dim[None, :]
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
    """Return [batch, tokens, heads, head_dim] and append only the causal query_tokens to persistent KV."""
    assert query.ndim == 4 and key.shape == value.shape == query.shape
    batch, heads, query_tokens, head_dim = query.shape
    assert (
        batch > 0
        and heads > 0
        and 0 < query_tokens <= 32
        and head_dim in (16, 32, 64, 128)
    )
    assert query.dtype in (torch.float16, torch.bfloat16)
    for tensor in (query, key, value, key_pool, value_pool):
        assert tensor.device == query.device and tensor.dtype == query.dtype
        assert tensor.stride(-1) == 1
    assert key_pool.ndim == 4 and value_pool.shape == key_pool.shape
    assert key_pool.is_contiguous() and value_pool.is_contiguous()
    assert key_pool.data_ptr() != value_pool.data_ptr()
    slots, pool_heads, capacity, pool_head_dim = key_pool.shape
    assert (heads, head_dim) == (pool_heads, pool_head_dim)
    assert 0 < cache_rows.real_slots <= slots
    assert 0 < cache_rows.commit_tokens <= min(query_tokens, capacity)
    for indices in (cache_rows.slots, cache_rows.starts, cache_rows.live_mask):
        assert indices.shape == (batch,) and indices.is_contiguous()
        assert indices.device == query.device
    assert cache_rows.slots.dtype == cache_rows.starts.dtype == torch.long
    assert cache_rows.live_mask.dtype == torch.bool
    if query.device.type not in TRITON_DEVICE_TYPES:
        raise ValueError("Cached acoustic attention requires CUDA or XPU")
    else:
        pass
    output = query.new_empty(batch, query_tokens, heads, head_dim)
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
        head_dim,
        head_dim**-0.5,
        query_tokens,
        cache_rows.commit_tokens,
        cache_rows.real_slots,
        capacity,
        1 << (batch - 1).bit_length(),
        max(16, 1 << (query_tokens - 1).bit_length()),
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
