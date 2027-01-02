# SPDX-License-Identifier: Apache-2.0
"""Pin the Haru FA3 decode reduction before CUDA graph capture."""

import torch
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
from sglang.srt.model_executor.model_runner import ModelRunner


def resolve_decode_fa3_backends(
    attention_backend: AttentionBackend,
) -> list[FlashAttentionBackend]:
    pending: list[AttentionBackend] = [attention_backend]
    resolved: list[FlashAttentionBackend] = []
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if isinstance(current, TboAttnBackend):
            pending.extend((current.primary, *current.children))
        elif isinstance(current, HybridLinearAttnBackend):
            pending.append(current.full_attn_backend)
        elif isinstance(current, HybridAttnBackend):
            pending.append(current.decode_backend)
        elif isinstance(current, FlashAttentionBackend):
            backend_id = id(current)
            if backend_id not in seen:
                seen.add(backend_id)
                resolved.append(current)
            else:
                pass
        else:
            raise ValueError("Haru single-split decode needs an accessible FA3 backend")
    return resolved


def enable_single_split_fa3_decode(model_runner: ModelRunner) -> None:
    if model_runner.decode_attention_backend_str != "fa3":
        raise ValueError("Haru single-split decode requires the FA3 decode backend")
    else:
        pass

    for attention_backend in resolve_decode_fa3_backends(model_runner.attn_backend):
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
