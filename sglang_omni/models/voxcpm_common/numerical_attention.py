# SPDX-License-Identifier: Apache-2.0
"""Opt-in SDPA value computation over scheduler-owned VoxCPM KV."""

import torch
import torch.nn.functional as functional
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from torch import nn


def request_local_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Select math attention without changing process-wide backend flags."""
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
            valid = self.positions[None, :] < forward_batch.seq_lens[:, None]
            mapping = self.request_to_token[:, : self.capacity].index_select(
                0, forward_batch.req_pool_indices.long()
            )
            mapping = torch.where(valid, mapping.long(), 0)
            gathered_keys = physical_keys.index_select(0, mapping.reshape(-1))
            gathered_values = physical_values.index_select(0, mapping.reshape(-1))
            shaped_keys = (
                gathered_keys.reshape(
                    batch_size, self.capacity, self.kv_heads, self.head_width
                )
                .transpose(1, 2)
                .contiguous()
            )
            shaped_values = (
                gathered_values.reshape(
                    batch_size, self.capacity, self.kv_heads, self.head_width
                )
                .transpose(1, 2)
                .contiguous()
            )
            shaped_keys = shaped_keys.masked_fill(~valid[:, None, :, None], 0)
            shaped_values = shaped_values.masked_fill(~valid[:, None, :, None], 0)
            shaped_query = query.reshape(
                batch_size, self.query_heads, 1, self.head_width
            )
            if self.request_local_numerics:
                output = torch.cat(
                    [
                        request_local_attention(
                            shaped_query[row_index : row_index + 1],
                            shaped_keys[row_index : row_index + 1],
                            shaped_values[row_index : row_index + 1],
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
