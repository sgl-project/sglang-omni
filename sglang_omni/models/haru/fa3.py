# SPDX-License-Identifier: Apache-2.0
"""Pin the Haru FA3 decode reduction before CUDA graph capture."""

import torch
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.model_executor.model_runner import ModelRunner


def enable_single_split_fa3_decode(model_runner: ModelRunner) -> None:
    if model_runner.decode_attention_backend_str != "fa3":
        raise ValueError("Haru single-split decode requires the FA3 decode backend")
    else:
        pass

    for attention_backend in (
        model_runner.attn_backend,
        *model_runner.decode_attn_backend_group,
    ):
        if isinstance(attention_backend, HybridLinearAttnBackend):
            attention_backend = attention_backend.full_attn_backend
        else:
            pass
        if isinstance(attention_backend, HybridAttnBackend):
            attention_backend = attention_backend.decode_backend
        else:
            pass
        if not isinstance(attention_backend, FlashAttentionBackend):
            raise ValueError("Haru single-split decode needs an accessible FA3 backend")
        else:
            pin_fa3_decode_splits(attention_backend)


def pin_fa3_decode_splits(attention_backend: FlashAttentionBackend) -> None:
    # FA3 builds decode metadata from num_splits, which the prefill path also reads.
    compute_scheduler_metadata = (
        attention_backend._compute_scheduler_metadata
    )  # noqa: leading-underscore - SGLang decode hook

    def compute_single_split_metadata(
        batch_size: int,
        max_seq_len_k: int,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
    ) -> torch.Tensor | None:
        prefill_splits = attention_backend.num_splits
        attention_backend.num_splits = 1
        try:
            return compute_scheduler_metadata(
                batch_size, max_seq_len_k, cache_seqlens, cu_seqlens_q
            )
        finally:
            attention_backend.num_splits = prefill_splits

    attention_backend.decode_num_splits = 1
    attention_backend._compute_scheduler_metadata = (
        compute_single_split_metadata  # noqa: leading-underscore - SGLang decode hook
    )
