# SPDX-License-Identifier: Apache-2.0
"""Device-length attention for the MiniCPM-o Talker decode graph."""

import logging
import os

import torch
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.platforms import current_platform

logger = logging.getLogger(__name__)

# note (GitWJW): The 12-head Talker uses two page partitions on the 24-Cube chip.
TALKER_HEADS = 12
HEAD_DIM = 64
PAGE_SIZE = 128
CONTEXT_LENGTH = 4097
PAGE_COUNT = (CONTEXT_LENGTH + PAGE_SIZE - 1) // PAGE_SIZE

if current_platform.is_npu():
    try:
        from sgl_kernel_npu.operators.attention import paged_mtp_attention_decode
    except ImportError:
        paged_mtp_attention_decode = None
    try:
        from sglang_omni.models.minicpm_o.components.npu_talker_fused import (
            fused_attention,
        )
    except ImportError:
        fused_attention = None
else:
    paged_mtp_attention_decode = None
    fused_attention = None


class TalkerPagedAttention:
    """Share the graph's live page table, KV pool and lengths across decoder layers."""

    def __init__(self, backend: AttentionBackend, batch_size: int) -> None:
        if paged_mtp_attention_decode is None:
            raise RuntimeError(
                "Talker decode without host lengths requires paged_mtp_attention_decode "
                "from sgl-kernel-npu. Remove the Talker override for "
                "SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS to use FIA."
            )
        else:
            pass
        self.token_to_kv_pool = backend.token_to_kv_pool
        self.req_to_token_pool = backend.req_to_token_pool
        self.page_size = backend.page_size
        self.max_context_len = backend.max_context_len
        self.block_tables = backend.forward_metadata.block_tables[:batch_size]
        self.sequence_lengths = backend.forward_metadata.seq_lens[:batch_size].int()
        self.use_fused_attention = (
            fused_attention is not None
            and self.sequence_lengths.device.type == "npu"
            and os.getenv("SGLANG_OMNI_NPU_TALKER_FUSED_ATTENTION") == "1"
            and batch_size == 1
            and self.page_size == PAGE_SIZE
            and self.max_context_len == CONTEXT_LENGTH
            and self.sequence_lengths.shape == (1,)
            and self.sequence_lengths.is_contiguous()
            and self.block_tables.device == self.sequence_lengths.device
            and self.block_tables.shape == (1, PAGE_COUNT)
            and self.block_tables.dtype == torch.int32
            and self.block_tables.stride(1) == 1
            and torch.npu.get_device_name(self.sequence_lengths.device)
            == "Ascend910_9382"
        )
        self.cumulative_query_lengths = torch.arange(
            batch_size + 1, device=self.sequence_lengths.device, dtype=torch.int32
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ) -> torch.Tensor:
        token_to_kv_pool = self.token_to_kv_pool
        if save_kv_cache:
            token_to_kv_pool.set_kv_buffer(
                layer, KVWriteLoc(forward_batch.out_cache_loc), k, v
            )
        else:
            pass
        query_head_count = layer.tp_q_head_num
        head_size = layer.qk_head_dim
        kv_hidden_size = layer.tp_k_head_num * head_size
        # note (GitWJW): Regular decode lengths already include the single query in each row.
        query = q.reshape(-1, query_head_count, head_size).contiguous()
        keys = token_to_kv_pool.get_key_buffer(layer.layer_id).view(
            -1, self.page_size, kv_hidden_size
        )
        values = token_to_kv_pool.get_value_buffer(layer.layer_id).view(
            -1, self.page_size, kv_hidden_size
        )
        if (
            self.use_fused_attention
            and fused_attention is not None
            and query_head_count == layer.tp_k_head_num == TALKER_HEADS
            and head_size == HEAD_DIM
            and layer.scaling == HEAD_DIM**-0.5
            and query.shape[0] == 1
            and query.device
            == keys.device
            == values.device
            == self.sequence_lengths.device
            and keys.shape == values.shape
            and query.dtype == keys.dtype == values.dtype == torch.bfloat16
            and keys.is_contiguous()
            and values.is_contiguous()
            # note (GitWJW): The page offsets use signed int32 arithmetic.
            and keys.numel() < 2**31
        ):
            if layer.layer_id == 0:
                logger.info("Ascend Talker fused single-row attention")
            else:
                pass
            return fused_attention(
                query, keys, values, self.sequence_lengths, self.block_tables
            ).view(-1, query_head_count * head_size)
        else:
            pass
        attention_output = paged_mtp_attention_decode(
            query=query,
            k_cache=keys,
            v_cache=values,
            seq_lens=self.sequence_lengths,
            cu_q_lens=self.cumulative_query_lengths,
            block_tables=self.block_tables,
            page_size=self.page_size,
            num_q_heads=query_head_count,
            num_kv_heads=layer.tp_k_head_num,
            head_dim=head_size,
            gamma=1,
            softmax_scale=layer.scaling,
            max_kv_len=self.max_context_len,
        )
        return attention_output.view(-1, query_head_count * head_size)
