# SPDX-License-Identifier: Apache-2.0
"""Opt-in SDPA value computation over scheduler-owned VoxCPM KV."""

import torch
import torch.nn.functional as functional
import triton
import triton.language as tl
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from torch import nn

from sglang_omni.models.voxcpm_common.fixed_order_attention import (
    V1_SPLIT_TOKENS,
    V15_SPLIT_TOKENS,
    fixed_order_decode,
)
from sglang_omni.models.voxcpm_common.tiled_attention import tiled_attention

V1_FOLDED_HISTORY_TOKENS = 64


@triton.jit
def gather_kv_kernel(
    keys,
    values,
    mapping,
    valid,
    output_keys,
    output_values,
    physical_slots,
    capacity: tl.constexpr,
    heads: tl.constexpr,
    width: tl.constexpr,
    block_tokens: tl.constexpr,
):
    row_head = tl.program_id(1)
    tokens = tl.program_id(0) * block_tokens + tl.arange(0, block_tokens)
    channels = tl.arange(0, width)
    positions = (row_head // heads) * capacity + tokens
    active = tl.load(valid + positions, tokens < capacity, other=0).to(tl.int1)
    slots = tl.load(mapping + positions, active, other=0).to(tl.int64)
    active = active & (slots >= 0) & (slots < physical_slots)
    source = (slots[:, None] * heads + row_head % heads) * width + channels[None, :]
    target = (row_head.to(tl.int64) * capacity + tokens[:, None]) * width + channels[
        None, :
    ]
    k = tl.load(keys + source, active[:, None], other=0)
    v = tl.load(values + source, active[:, None], other=0)
    tl.store(output_keys + target, k, tokens[:, None] < capacity)
    tl.store(output_values + target, v, tokens[:, None] < capacity)


def flash_attention(
    query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, *, is_causal: bool
) -> torch.Tensor:
    """Select Flash per call without changing other workers' SDPA policy."""
    return torch.ops.aten._scaled_dot_product_flash_attention(  # noqa: leading-underscore  # Per-call backend selection.
        query, keys, values, is_causal=is_causal
    )[
        0
    ]


def request_local_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    use_public_sdpa: bool = False,
    use_native_gqa: bool = False,
) -> torch.Tensor:
    """Evaluate one request without changing process-wide backend flags."""
    if (
        use_public_sdpa
        and not use_native_gqa
        and query.is_cuda
        and query.dtype == torch.bfloat16
        and not is_causal
        and query.ndim == keys.ndim == 4
        and keys.shape == values.shape
        and query.size(0) == keys.size(0)
        and query.size(-2) == 1
        and query.size(1) > keys.size(1) > 0
        and query.size(1) % keys.size(1) == 0
        and attention_mask is not None
        and attention_mask.shape == (query.size(0), 1, 1, keys.size(-2))
    ):
        # Heads sharing one KV history and mask can avoid the unstable single-query reduction.
        grouped_query = query.reshape(query.size(0), keys.size(1), -1, query.size(-1))
        return functional.scaled_dot_product_attention(
            grouped_query, keys, values, attn_mask=attention_mask
        ).reshape_as(query)
    elif use_public_sdpa:
        return functional.scaled_dot_product_attention(
            query.contiguous(),
            keys.contiguous(),
            values.contiguous(),
            attn_mask=attention_mask,
            is_causal=is_causal,
            enable_gqa=True,
        )
    else:
        pass
    additive_mask = (
        torch.zeros_like(attention_mask, dtype=query.dtype).masked_fill(
            ~attention_mask, float("-inf")
        )
        if attention_mask is not None
        else None
    )
    return torch.ops.aten._scaled_dot_product_attention_math(  # noqa: leading-underscore  # Explicit ATen backend contract avoids process-wide dispatch flags.
        query.contiguous(),
        keys.contiguous(),
        values.contiguous(),
        attn_mask=additive_mask,
        is_causal=is_causal,
        enable_gqa=True,
    )[
        0
    ]


class VoxCPMNumericalAttention(nn.Module):
    """Keep native KV ownership while evaluating attention through SDPA."""

    def __init__(
        self,
        *,
        request_to_token: torch.Tensor,
        kv_pool: MHATokenToKVPool,
        layer_id: int,
        capacity: int,
        query_heads: int,
        kv_heads: int,
        head_width: int,
        request_local_numerics: bool = False,
        use_public_sdpa: bool = False,
        use_native_gqa: bool = False,
        use_striped_decode: bool = False,
        rotate_mass_panels: bool = False,
        use_tiled_attention: bool = False,
        use_flash_prefill: bool = False,
        use_fixed_order_decode: bool = False,
        use_bounded_fold: bool = False,
    ) -> None:
        super().__init__()
        if capacity < 1 or capacity > request_to_token.shape[1]:
            raise ValueError(
                "VoxCPM numerical context exceeds native request mapping capacity"
            )
        else:
            pass
        self.request_to_token = request_to_token
        self.kv_pool = kv_pool
        self.use_public_sdpa = use_public_sdpa
        self.use_native_gqa = use_native_gqa
        self.use_striped_decode = use_striped_decode
        self.rotate_mass_panels = rotate_mass_panels
        self.use_tiled_attention = use_tiled_attention
        self.use_flash_prefill = use_flash_prefill
        self.use_fixed_order_decode = use_fixed_order_decode
        self.use_bounded_fold = use_bounded_fold
        self.layer_id = layer_id
        self.capacity = capacity
        self.query_heads = query_heads
        self.kv_heads = kv_heads
        self.head_width = head_width
        self.request_local_numerics = request_local_numerics
        self.positions = torch.arange(capacity, device=request_to_token.device)

    def forward(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_decode():
            batch_size = query.shape[0]
            physical_keys, physical_values = self.kv_pool.get_kv_buffer(self.layer_id)
            lengths = forward_batch.seq_lens
            if self.use_native_gqa:
                torch._assert_async(  # noqa: leading-underscore  # Keep validation on device during graph replay.
                    ((lengths >= 0) & (lengths <= self.capacity)).all(),
                    "Invalid VoxCPM decode length for the KV capacity",
                )
            else:
                pass
            valid = self.positions[None, :] < lengths[:, None]
            mapping = self.request_to_token[:, : self.capacity].index_select(
                0, forward_batch.req_pool_indices.long()
            )
            if (
                query.is_cuda
                and query.dtype == torch.bfloat16
                and self.head_width in (64, 128)
                and physical_keys.dtype == physical_values.dtype == query.dtype
                and physical_keys.is_contiguous()
                and physical_values.is_contiguous()
                and batch_size > 0
            ):
                assert mapping.dtype in (torch.int32, torch.int64)
                assert mapping.shape == valid.shape == (batch_size, self.capacity)
                assert mapping.is_contiguous() and valid.is_contiguous()
                assert physical_keys.shape == physical_values.shape
                assert physical_keys.shape[1:] == (self.kv_heads, self.head_width)
                torch._assert_async(  # noqa: leading-underscore  # Validate slots without synchronizing CUDA graph capture.
                    (
                        ~valid | ((mapping >= 0) & (mapping < physical_keys.size(0)))
                    ).all(),
                    "Invalid VoxCPM KV slot",
                )
                shaped_keys = physical_keys.new_empty(
                    (batch_size, self.kv_heads, self.capacity, self.head_width)
                )
                shaped_values = torch.empty_like(shaped_keys)
                block_tokens = 16
                gather_kv_kernel[
                    (
                        triton.cdiv(self.capacity, block_tokens),
                        batch_size * self.kv_heads,
                    )
                ](
                    physical_keys,
                    physical_values,
                    mapping,
                    valid,
                    shaped_keys,
                    shaped_values,
                    physical_keys.size(0),
                    self.capacity,
                    self.kv_heads,
                    self.head_width,
                    block_tokens,
                )
            else:
                mapping = torch.where(valid, mapping.long(), 0).reshape(-1)
                cache_shape = (
                    batch_size,
                    self.capacity,
                    self.kv_heads,
                    self.head_width,
                )
                shaped_keys = (
                    physical_keys.index_select(0, mapping)
                    .reshape(cache_shape)
                    .transpose(1, 2)
                    .contiguous()
                )
                shaped_values = (
                    physical_values.index_select(0, mapping)
                    .reshape(cache_shape)
                    .transpose(1, 2)
                    .contiguous()
                )
                invalid = ~valid[:, None, :, None]
                shaped_keys.masked_fill_(invalid, 0)
                shaped_values.masked_fill_(invalid, 0)
            shaped_query = query.reshape(
                batch_size, self.query_heads, 1, self.head_width
            )
            if self.use_bounded_fold and query.dtype == torch.bfloat16:
                # Select per row on device so replay can cross the short-history boundary.
                lengths = forward_batch.seq_lens
                short_history = lengths <= V1_FOLDED_HISTORY_TOKENS
                folded = request_local_attention(
                    shaped_query,
                    shaped_keys[:, :, :V1_FOLDED_HISTORY_TOKENS].contiguous(),
                    shaped_values[:, :, :V1_FOLDED_HISTORY_TOKENS].contiguous(),
                    attention_mask=valid[
                        :, None, None, :V1_FOLDED_HISTORY_TOKENS
                    ].contiguous(),
                    use_public_sdpa=True,
                )
                ordered = fixed_order_decode(
                    shaped_query.contiguous(),
                    shaped_keys,
                    shaped_values,
                    lengths.masked_fill(short_history, 0),
                    split_tokens=V1_SPLIT_TOKENS,
                )
                output = torch.where(
                    short_history[:, None, None, None], folded, ordered
                )
            elif (
                self.use_fixed_order_decode or self.use_striped_decode
            ) and query.dtype == torch.bfloat16:
                output = fixed_order_decode(
                    shaped_query.contiguous(),
                    shaped_keys,
                    shaped_values,
                    forward_batch.seq_lens.contiguous(),
                    split_tokens=(
                        V1_SPLIT_TOKENS if self.use_striped_decode else V15_SPLIT_TOKENS
                    ),
                    use_striped_decode=self.use_striped_decode,
                    rotate_mass_panels=self.rotate_mass_panels,
                )
            elif self.request_local_numerics:
                output = torch.cat(
                    [
                        request_local_attention(
                            shaped_query[row_index : row_index + 1],
                            shaped_keys[row_index : row_index + 1],
                            shaped_values[row_index : row_index + 1],
                            use_public_sdpa=self.use_public_sdpa,
                            use_native_gqa=self.use_native_gqa,
                            attention_mask=valid[
                                row_index : row_index + 1, None, None, :
                            ],
                        )
                        for row_index in range(batch_size)
                    ],
                    dim=0,
                )
            else:
                output = functional.scaled_dot_product_attention(
                    shaped_query,
                    shaped_keys,
                    shaped_values,
                    attn_mask=valid[:, None, None, :],
                    enable_gqa=True,
                )
            return output.reshape_as(query)
        elif forward_batch.forward_mode.is_extend():
            lengths = forward_batch.extend_seq_lens_cpu
            prefixes = forward_batch.extend_prefix_lens_cpu
            assert lengths is not None and prefixes is not None
            if any(prefix != 0 for prefix in prefixes):
                raise ValueError(
                    "VoxCPM numerical attention requires full prompt prefill"
                )
            else:
                pass
            outputs: list[torch.Tensor] = []
            offset = 0
            for length in lengths:
                end = offset + length
                shaped_query = (
                    query[offset:end]
                    .reshape(1, length, self.query_heads, self.head_width)
                    .transpose(1, 2)
                    .contiguous()
                )
                shaped_keys = (
                    keys[offset:end]
                    .reshape(1, length, self.kv_heads, self.head_width)
                    .transpose(1, 2)
                    .contiguous()
                )
                shaped_values = (
                    values[offset:end]
                    .reshape(1, length, self.kv_heads, self.head_width)
                    .transpose(1, 2)
                    .contiguous()
                )
                if self.use_tiled_attention:
                    output = tiled_attention(
                        shaped_query, shaped_keys, shaped_values, is_causal=True
                    )
                elif self.use_flash_prefill:
                    output = flash_attention(
                        shaped_query, shaped_keys, shaped_values, is_causal=True
                    )
                else:
                    output = functional.scaled_dot_product_attention(
                        shaped_query,
                        shaped_keys,
                        shaped_values,
                        is_causal=True,
                        enable_gqa=True,
                    )
                outputs.append(output.transpose(1, 2).reshape(length, -1))
                offset = end
            assert offset == query.shape[0]
            return torch.cat(outputs, dim=0)
        else:
            raise ValueError("VoxCPM numerical attention requires extend or decode")
