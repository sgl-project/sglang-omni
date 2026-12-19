# SPDX-License-Identifier: Apache-2.0
"""FlashAttention for every Irodori-TTS attention layer: FA3 on the GPUs the sgl-fa3 wheel supports, FA4 on SM100-class and SM120 GPUs, PyTorch attention with an equivalent mask elsewhere.

The diffusion transformer reads keys and values through page tables of one-token pages (PagedContext); the text backbones and the latent encoders run their rows packed back to back (VarlenLayout).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sglang.kernels.ops.attention.flash_attention import (
    flash_attn_varlen_func as fa3_varlen,
)
from sglang.kernels.ops.attention.flash_attention import (
    flash_attn_with_kvcache as fa3_paged,
)
from torch import nn
from transformers import AttentionInterface

from sglang_omni.platforms import current_platform

# note (XXXXRT666): the FA4 kernels load cutlass at import, which only the CUDA build installs
if current_platform.is_cuda():
    from sglang.kernels.ops.attention import (
        flash_attention_v4,
        flash_attention_v4_sm120,
    )

    try:
        from sgl_fa3 import get_scheduler_metadata as fa3_scheduler_metadata
    except ImportError:
        fa3_scheduler_metadata = None
else:
    flash_attention_v4 = None
    flash_attention_v4_sm120 = None
    fa3_scheduler_metadata = None

FLASH_DTYPES = (torch.float16, torch.bfloat16)
# note (XXXXRT666): FA4's generic kernels cover SM100, SM103 and SM110; SM120 has its own
FA4_MAJORS = (10, 11)
FA4_SM120_MAJOR = 12
# note (XXXXRT666): FA4 compiles each split-KV layout it picks by shape separately (about a second each on RTX 5090); one split keeps every shape on one compiled kernel at the same speed. FA3 is compiled ahead of time and keeps its own choice
FA3_SPLITS = 0
FA4_SPLITS = 1
# note (XXXXRT666): the name the packed attention is registered under with transformers, for the ModernBERT backbones
PACKED_TEXT_ATTENTION = "irodori_packed"


@dataclass(frozen=True)
class FlashKernels:
    """One device's FlashAttention entry points; both take the flash_attn keyword arguments."""

    name: str
    varlen: Callable[..., torch.Tensor]
    paged: Callable[..., torch.Tensor]
    num_splits: int
    scheduler_metadata: Callable[..., torch.Tensor] | None = None


@functools.cache
def device_flash_kernels(device: torch.device) -> FlashKernels | None:
    if device.type != "cuda":
        return None
    elif current_platform.supports_paged_fa3(device):
        return FlashKernels(
            name="FA3",
            varlen=fa3_varlen,
            paged=fa3_paged,
            num_splits=FA3_SPLITS,
            scheduler_metadata=fa3_scheduler_metadata,
        )
    elif (
        flash_attention_v4 is None
        or not flash_attention_v4.is_flash_attention_v4_available()
    ):
        return None
    else:
        major = torch.cuda.get_device_capability(device)[0]
    if major == FA4_SM120_MAJOR:
        return FlashKernels(
            name="FA4",
            varlen=flash_attention_v4_sm120.flash_attn_varlen_func,
            paged=flash_attention_v4_sm120.flash_attn_with_kvcache,
            num_splits=FA4_SPLITS,
        )
    elif major in FA4_MAJORS:
        return FlashKernels(
            name="FA4",
            varlen=flash_attention_v4.flash_attn_varlen_func,
            paged=flash_attention_v4.flash_attn_with_kvcache,
            num_splits=FA4_SPLITS,
        )
    else:
        return None


def flash_kernels(device: torch.device, dtype: torch.dtype) -> FlashKernels | None:
    """The FlashAttention kernels for a device, or None when it has none or the dtype is not half precision."""
    if dtype in FLASH_DTYPES:
        return device_flash_kernels(device)
    else:
        return None


def device_tensor(
    values: object, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """A host array on the device without waiting for the stream: a plain copy from pageable memory synchronizes it."""
    tensor = torch.as_tensor(values, dtype=dtype)
    if device.type == "cuda":
        return tensor.pin_memory().to(device, non_blocking=True)
    else:
        return tensor.to(device)


@dataclass(kw_only=True)
class PagedContext:
    """The keys and values each row attends to, as one-token pages of a pool over packed target tokens.

    The pool holds every block's condition tokens in persistent spans, then a scratch region of packed target-frame pages starting at frames_start that each block overwrites before attending. page_tables (layers, R, pages) lists a row's valid target frames and the condition tokens its branch keeps; page_counts (R,) is how many entries of a row are used; query_starts (R + 1,) holds the packed query offsets; token_rows and token_frames (N,) map each packed token to its row and its frame within the row; token_positions (N,) is its rotary position, the frame plus the length of a continuation's preceding audio.
    """

    key_pool: torch.Tensor
    value_pool: torch.Tensor
    page_tables: torch.Tensor
    page_counts: torch.Tensor
    query_starts: torch.Tensor
    token_rows: torch.Tensor
    token_frames: torch.Tensor
    token_positions: torch.Tensor
    max_query_length: int
    frames_start: int
    kernels: FlashKernels | None
    scheduler_metadata: torch.Tensor | None = None


def build_scheduler_metadata(
    context: PagedContext, heads: int, head_dim: int, dtype: torch.dtype
) -> torch.Tensor | None:
    """Precompute FA3 scheduler metadata shared across all transformer layers for a layout."""
    kernels = context.kernels
    if kernels is None or kernels.scheduler_metadata is None:
        return None
    else:
        return kernels.scheduler_metadata(
            batch_size=context.page_counts.shape[0],
            max_seqlen_q=context.max_query_length,
            max_seqlen_k=context.page_tables.shape[2],
            num_heads=heads,
            num_heads_k=heads,
            headdim=head_dim,
            cache_seqlens=context.page_counts,
            qkv_dtype=dtype,
            cu_seqlens_q=context.query_starts,
            page_size=1,
            causal=False,
            num_splits=kernels.num_splits,
        )


def paged_attention(
    queries: torch.Tensor, context: PagedContext, layer: int
) -> torch.Tensor:
    """Attention of packed queries (N, H, D) over each row's pages; returns (N, H * D)."""
    token_count, heads, head_dim = queries.shape
    kernels = context.kernels
    if kernels is None:
        return paged_attention_reference(queries, context, layer)
    elif context.scheduler_metadata is not None:
        return kernels.paged(
            q=queries,
            k_cache=context.key_pool,
            v_cache=context.value_pool,
            cache_seqlens=context.page_counts,
            page_table=context.page_tables[layer],
            cu_seqlens_q=context.query_starts,
            max_seqlen_q=context.max_query_length,
            causal=False,
            scheduler_metadata=context.scheduler_metadata,
            num_splits=kernels.num_splits,
        ).view(token_count, heads * head_dim)
    else:
        return kernels.paged(
            q=queries,
            k_cache=context.key_pool,
            v_cache=context.value_pool,
            cache_seqlens=context.page_counts,
            page_table=context.page_tables[layer],
            cu_seqlens_q=context.query_starts,
            max_seqlen_q=context.max_query_length,
            causal=False,
            num_splits=kernels.num_splits,
        ).view(token_count, heads * head_dim)


def paged_attention_reference(
    queries: torch.Tensor, context: PagedContext, layer: int
) -> torch.Tensor:
    """What the paged FlashAttention call computes: gather each row's pages and attend with a padding mask."""
    token_count, heads, head_dim = queries.shape
    rows = context.page_counts.shape[0]
    pages = context.page_tables[layer].long()
    keys = context.key_pool[pages, 0]
    values = context.value_pool[pages, 0]
    width = pages.shape[1]
    token_rows = context.token_rows.long()
    token_frames = context.token_frames.long()
    padded_queries = queries.new_zeros(rows, context.max_query_length, heads, head_dim)
    padded_queries[token_rows, token_frames] = queries
    positions = torch.arange(width, device=pages.device)[None]
    allowed = positions < context.page_counts[:, None]
    has_keys = allowed.any(dim=1, keepdim=True)
    # note (XXXXRT666): keep empty padding rows finite in softmax so dummy outputs cannot inject NaN
    safe_mask = allowed | ((positions == 0) & ~has_keys)
    attended = F.scaled_dot_product_attention(
        padded_queries.transpose(1, 2),
        keys.transpose(1, 2),
        values.transpose(1, 2),
        attn_mask=safe_mask[:, None, None, :],
    ).transpose(1, 2)
    attended = attended * has_keys[:, :, None, None].to(attended.dtype)
    return attended[token_rows, token_frames].reshape(token_count, heads * head_dim)


@dataclass(frozen=True)
class VarlenLayout:
    """The valid prefixes of a right-padded (B, width) batch packed back to back.

    token_index (N,) is each packed token's place in the flattened batch, positions (N,) its place in its row, cu_seqlens (B + 1,) where each row starts.
    """

    token_index: torch.Tensor
    positions: torch.Tensor
    cu_seqlens: torch.Tensor
    max_length: int
    width: int


def varlen_layout(lengths: list[int], width: int, device: torch.device) -> VarlenLayout:
    """Layout of rows with the given valid lengths, built on the host so nothing waits for the device."""
    row_lengths = np.asarray(lengths, dtype=np.int64)
    starts = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(row_lengths, out=starts[1:])
    positions = np.arange(starts[-1], dtype=np.int64) - np.repeat(
        starts[:-1], row_lengths
    )
    rows = np.repeat(np.arange(len(lengths), dtype=np.int64), row_lengths)
    return VarlenLayout(
        token_index=device_tensor(rows * width + positions, torch.long, device),
        positions=device_tensor(positions, torch.long, device),
        cu_seqlens=device_tensor(starts, torch.int32, device),
        max_length=int(row_lengths.max(initial=0)),
        width=width,
    )


def pack_rows(padded: torch.Tensor, layout: VarlenLayout) -> torch.Tensor:
    """(B, width, ...) to the packed (N, ...) valid tokens."""
    return padded.flatten(0, 1)[layout.token_index]


def unpack_rows(
    packed: torch.Tensor, layout: VarlenLayout, batch_size: int
) -> torch.Tensor:
    """Packed (N, ...) tokens back to (B, width, ...), zero at padding."""
    padded = packed.new_zeros(batch_size * layout.width, *packed.shape[1:])
    padded[layout.token_index] = packed
    return padded.view(batch_size, layout.width, *packed.shape[1:])


def varlen_attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    layout: VarlenLayout,
    window: int | None,
    scale: float | None,
) -> torch.Tensor:
    """Bidirectional attention of packed (N, H, D) tokens within their rows; with a window, a token sees keys at most that many positions away."""
    kernels = flash_kernels(queries.device, queries.dtype)
    if kernels is not None:
        return kernels.varlen(
            q=queries,
            k=keys,
            v=values,
            cu_seqlens_q=layout.cu_seqlens,
            cu_seqlens_k=layout.cu_seqlens,
            max_seqlen_q=layout.max_length,
            max_seqlen_k=layout.max_length,
            softmax_scale=scale,
            causal=False,
            window_size=(-1, -1) if window is None else (window, window),
            num_splits=kernels.num_splits,
        )
    else:
        return varlen_attention_reference(queries, keys, values, layout, window, scale)


def varlen_attention_reference(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    layout: VarlenLayout,
    window: int | None,
    scale: float | None,
) -> torch.Tensor:
    """What the varlen FlashAttention call computes, as one masked attention over all packed tokens."""
    rows = layout.token_index // layout.width
    allowed = rows[:, None] == rows[None, :]
    if window is not None:
        distance = (layout.positions[:, None] - layout.positions[None, :]).abs()
        allowed = allowed & (distance <= window)
    else:
        pass
    attended = F.scaled_dot_product_attention(
        queries.transpose(0, 1)[None],
        keys.transpose(0, 1)[None],
        values.transpose(0, 1)[None],
        attn_mask=allowed[None, None],
        scale=scale,
    )
    return attended[0].transpose(0, 1)


def packed_text_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float | None = None,
    sliding_window: int | None = None,
    varlen: VarlenLayout | None = None,
    **kwargs: object,
) -> tuple[torch.Tensor, None]:
    """A transformers attention function for a backbone run on one packed sequence: query, key and value (1, H, N, D), rows from varlen; returns (1, N, H, D)."""
    assert varlen is not None, "the packed text attention needs the rows' layout"
    # note (XXXXRT666): transformers passes ModernBERT's half window plus one, since flash attention windows are inclusive
    window = None if sliding_window is None else sliding_window - 1
    attended = varlen_attention(
        query[0].transpose(0, 1),
        key[0].transpose(0, 1),
        value[0].transpose(0, 1),
        varlen,
        window,
        scaling,
    )
    return attended[None], None


AttentionInterface.register(PACKED_TEXT_ATTENTION, packed_text_attention)
