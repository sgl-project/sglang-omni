# SPDX-License-Identifier: Apache-2.0
"""Device-length attention for the MiniCPM-o Talker decode graph."""

import torch
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.platforms import current_platform

if current_platform.is_npu():
    try:
        from sgl_kernel_npu.operators.attention import paged_mtp_attention_decode
    except ImportError:
        paged_mtp_attention_decode = None
else:
    paged_mtp_attention_decode = None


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
        attention_output = paged_mtp_attention_decode(
            query=q.reshape(-1, query_head_count, head_size).contiguous(),
            k_cache=token_to_kv_pool.get_key_buffer(layer.layer_id).view(
                -1, self.page_size, kv_hidden_size
            ),
            v_cache=token_to_kv_pool.get_value_buffer(layer.layer_id).view(
                -1, self.page_size, kv_hidden_size
            ),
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
