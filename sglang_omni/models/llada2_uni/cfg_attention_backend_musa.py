# SPDX-License-Identifier: Apache-2.0
"""Paged FA3 attention for LLaDA2-Uni CFG on MUSA."""

from __future__ import annotations

import torch
from sglang.srt import server_args
from sglang.srt.hardware_backend.musa.attention.flashattention_backend import (
    MusaFlashAttentionBackend,
)
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode


class LLaDA2CFGMusaAttnBackend(MusaFlashAttentionBackend):
    cfg_replay_batch: ForwardBatch | None = None
    local_padding: list[tuple[int, int, int]]
    replay_padding_cpu: torch.Tensor

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        self.local_padding = []
        if not forward_batch.forward_mode.is_dllm_extend() or not any(
            forward_batch.dllm_left_pad_lens_cpu
        ):
            super().init_forward_metadata(forward_batch)
            return
        else:
            pass
        query_offset = 0
        padding_lengths = []
        for pad_length, prefix_length, query_length in zip(
            forward_batch.dllm_left_pad_lens_cpu,
            forward_batch.extend_prefix_lens_cpu,
            forward_batch.extend_seq_lens_cpu,
            strict=True,
        ):
            # note (Ying Zhou): FA3 needs one key even for all-pad blocks whose outputs are replaced by V.
            padding_lengths.append(min(pad_length, prefix_length + query_length - 1))
            if pad_length > prefix_length:
                local_length = min(pad_length - prefix_length, query_length)
                self.local_padding.append((query_offset, local_length, query_length))
            else:
                pass
            query_offset += query_length
        super().init_forward_metadata(
            forward_batch,
            cache_leftpad=torch.tensor(
                padding_lengths, dtype=torch.int32, device=self.device
            ),
        )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        super().init_cuda_graph_state(max_bs, max_num_tokens)
        self.replay_padding_cpu = torch.zeros(max_bs, dtype=torch.int32, device="cpu")

    def requires_eager_metadata_for(self, forward_mode: ForwardMode) -> bool:
        # note (Ying Zhou): The model graph consumes padding from the live host batch on every replay.
        return forward_mode.is_dllm_extend() or super().requires_eager_metadata_for(
            forward_mode
        )

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ) -> None:
        self.local_padding = []
        if in_capture:
            left_padding = torch.zeros(
                forward_batch.batch_size, dtype=torch.int32, device=self.device
            )
        else:
            left_padding = self.replay_padding_cpu[: forward_batch.batch_size]
            left_padding.zero_()
            if self.cfg_replay_batch is not None:
                padding_lengths = self.cfg_replay_batch.dllm_left_pad_lens_cpu
                left_padding.numpy()[: len(padding_lengths)] = padding_lengths
            else:
                pass
        super().init_forward_metadata_out_graph(
            forward_batch, in_capture, cache_leftpad=left_padding
        )

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ) -> torch.Tensor:
        result = super().forward_extend(
            q,
            k,
            v,
            layer,
            forward_batch,
            save_kv_cache,
            return_lse=bool(self.local_padding),
        )
        if not self.local_padding:
            return result
        else:
            output, logsumexp = result

        # note (Ying Zhou): Only padding queries see their own masked key in addition to the valid keys.
        groups = layer.tp_q_head_num // layer.tp_k_head_num
        for query_offset, local_length, query_length in self.local_padding:
            rows = slice(query_offset, query_offset + local_length)
            values = v[rows].reshape(
                local_length, layer.tp_v_head_num, 1, layer.v_head_dim
            )
            target = output[rows].view(
                local_length, layer.tp_v_head_num, groups, layer.v_head_dim
            )
            if local_length == query_length:
                target.copy_(values)
            else:
                queries = q[rows].reshape(
                    local_length, layer.tp_k_head_num, groups, layer.head_dim
                )
                keys = k[rows].reshape(
                    local_length, layer.tp_k_head_num, 1, layer.head_dim
                )
                scores = (queries.float() * keys.float()).sum(-1) * layer.scaling
                if layer.logit_cap:
                    scores = layer.logit_cap * torch.tanh(scores / layer.logit_cap)
                else:
                    pass
                weight = torch.sigmoid(
                    scores - logsumexp[rows].view_as(scores)
                ).unsqueeze(-1)
                target.copy_(torch.lerp(target.float(), values.float(), weight))
        return output


def register_llada2_cfg_musa_backend(backend_name: str) -> None:
    ATTENTION_BACKENDS[backend_name] = LLaDA2CFGMusaAttnBackend
    if backend_name not in server_args.ATTENTION_BACKEND_CHOICES:
        server_args.add_attention_backend_choices([backend_name])
    else:
        pass
