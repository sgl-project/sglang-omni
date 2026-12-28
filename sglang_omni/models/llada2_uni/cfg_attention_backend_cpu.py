# SPDX-License-Identifier: Apache-2.0
"""Torch-native attention backend for LLaDA2 CFG DLLM on CPU.

FlashInfer is unavailable on CPU, and no stock CPU backend supports DLLM
extend, which needs bidirectional attention inside the block and left-pad
masking for image-edit CFG.
"""

from __future__ import annotations

import torch
from sglang.srt import server_args
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from torch.nn.functional import scaled_dot_product_attention

CFG_CPU_ATTENTION_BACKEND = "llada2_uni_cfg_torch_native"


def build_left_pad_mask(
    left_pad_len: int, prefix_len: int, query_len: int, device: torch.device
) -> torch.Tensor | None:
    """Mask of shape [query_len, prefix_len + query_len]; None if nothing is padded."""
    if left_pad_len == 0:
        return None
    else:
        pass
    mask = torch.ones(
        (query_len, prefix_len + query_len), dtype=torch.bool, device=device
    )
    mask[:, :left_pad_len] = False
    # Pad queries still need one valid key so softmax stays finite.
    local_pad_len = min(max(left_pad_len - prefix_len, 0), query_len)
    pad_indices = torch.arange(local_pad_len, device=device)
    mask[pad_indices, prefix_len + pad_indices] = True
    return mask


class LLaDA2CFGTorchNativeAttnBackend(TorchNativeAttnBackend):
    """Non-causal block attention over the full KV prefix with CFG left-pad masking."""

    def __init__(self, model_runner: ModelRunner) -> None:
        super().__init__(model_runner)
        self.left_pad_lens: tuple[int, ...] = ()

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        super().init_forward_metadata(forward_batch)
        if forward_batch.forward_mode.is_dllm_extend():
            self.left_pad_lens = tuple(forward_batch.dllm_left_pad_lens_cpu)
        else:
            self.left_pad_lens = ()

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ) -> torch.Tensor:
        if not forward_batch.forward_mode.is_dllm_extend():
            return super().forward_extend(
                q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache
            )
        else:
            pass

        if save_kv_cache and k is not None and v is not None:
            self.token_to_kv_pool.set_kv_buffer(  # noqa: leading-underscore  # SGLang API
                layer,
                KVWriteLoc.for_layer(
                    forward_batch,
                    layer,
                    window_locs=window_write_locs(
                        self.runner_ids, self.swa_out_cache_loc
                    ),
                ),
                k,
                v,
            )
        else:
            pass

        query = q.contiguous().view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        output = query.new_empty(
            (query.shape[0], layer.tp_q_head_num, layer.v_head_dim)
        )
        k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        req_to_token = self.req_to_token_pool.req_to_token
        use_gqa = layer.tp_q_head_num != layer.tp_k_head_num
        left_pad_lens = self.left_pad_lens or (0,) * len(
            forward_batch.extend_seq_lens_cpu
        )

        start = 0
        for idx, (prefix_len, query_len) in enumerate(
            zip(
                forward_batch.extend_prefix_lens_cpu,
                forward_batch.extend_seq_lens_cpu,
                strict=True,
            )
        ):
            end = start + query_len
            token_locs = req_to_token[
                forward_batch.req_pool_indices[idx], : prefix_len + query_len
            ]
            per_req_query = query[start:end].movedim(0, 1)
            per_req_key = k_cache[token_locs].movedim(0, 1).to(query.dtype)
            per_req_value = v_cache[token_locs].movedim(0, 1).to(query.dtype)
            attention_mask = build_left_pad_mask(
                left_pad_lens[idx], prefix_len, query_len, query.device
            )
            per_req_output = scaled_dot_product_attention(
                per_req_query.unsqueeze(0),
                per_req_key.unsqueeze(0),
                per_req_value.unsqueeze(0),
                attn_mask=attention_mask,
                enable_gqa=use_gqa,
                scale=layer.scaling,
            )
            output[start:end] = per_req_output.squeeze(0).movedim(1, 0)
            start = end
        return output.view(-1, layer.tp_q_head_num * layer.v_head_dim)


def register_llada2_cfg_torch_native_backend() -> None:
    def _create_backend(runner: ModelRunner) -> LLaDA2CFGTorchNativeAttnBackend:
        if runner.use_mla_backend:
            raise ValueError("LLaDA2 CFG attention does not use an MLA backend")
        else:
            pass
        return LLaDA2CFGTorchNativeAttnBackend(runner)

    ATTENTION_BACKENDS[CFG_CPU_ATTENTION_BACKEND] = _create_backend
    if CFG_CPU_ATTENTION_BACKEND not in server_args.ATTENTION_BACKEND_CHOICES:
        server_args.add_attention_backend_choices([CFG_CPU_ATTENTION_BACKEND])
    else:
        pass
