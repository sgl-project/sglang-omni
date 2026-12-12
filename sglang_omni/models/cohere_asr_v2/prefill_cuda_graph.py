# SPDX-License-Identifier: Apache-2.0
"""Breakable prefill CUDA graphs for the Cohere ASR v2 decoder.

The graph holds the decoder body between attention calls; each self- and
cross-attention call runs eagerly with the live batch's metadata. The model's
outer forward also runs eagerly at replay, so it still writes each new
request's cross-attention keys and values, whose length varies per request,
before the captured body replays.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    SharedReadEnds,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from typing_extensions import Unpack

from sglang_omni.model_runner.whisper_prefill_cuda_graph_runner import (
    PrefillReplayKwargs,
)

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

    from sglang_omni.models.cohere_asr_v2.sglang_model import (
        CohereAsrV2ForConditionalGeneration,
    )
else:
    pass


def prefill_graph_attention_layers(
    model: CohereAsrV2ForConditionalGeneration,
) -> list[RadixAttention]:
    """Every decoder attention layer, in layer id order: self-attention, then cross-attention.

    SGLang's layer discovery finds neither, so the model runner registers all of them.
    """
    layers = model.decoder.layers
    return [layer.self_attention.attn for layer in layers] + [
        layer.cross_attention.attn for layer in layers
    ]


class CohereAsrV2PrefillCudaGraphRunner(PrefillCudaGraphRunner):
    """Carry the encoder-decoder fields SGLang's generic runner leaves off its batches."""

    def __init__(self, model_runner: "ModelRunner") -> None:
        # note (0xjeffro): the eager attention breaks look layers up by
        # layer_id, and cross-attention ids follow the self-attention ones.
        layer_ids = [
            None if layer is None else layer.layer_id
            for layer in model_runner.attention_layers
        ]
        if layer_ids != list(range(len(layer_ids))):
            raise RuntimeError(
                "Cohere ASR v2 prefill graphs need every decoder attention layer "
                f"indexed by its layer id, got {layer_ids}"
            )
        else:
            pass
        super().__init__(model_runner)

    def capture_prepare(self, num_tokens: int) -> tuple[ForwardBatch, AttentionBackend]:
        forward_batch, attn_backend = super().capture_prepare(num_tokens)
        # The captured body reads the cross-attention cache but never writes it.
        encoder_lens_cpu = [1] * forward_batch.batch_size
        forward_batch.encoder_lens = torch.tensor(
            encoder_lens_cpu, dtype=torch.int64, device=self.device
        )
        forward_batch.encoder_lens_cpu = encoder_lens_cpu
        forward_batch.encoder_cached = [True] * forward_batch.batch_size
        forward_batch.encoder_out_cache_loc = None
        return forward_batch, attn_backend

    def load_batch(
        self,
        forward_batch: ForwardBatch,
        **kwargs: Unpack[PrefillReplayKwargs],
    ) -> tuple[ForwardBatch, SharedReadEnds]:
        static_forward_batch, shared_read_ends = super().load_batch(
            forward_batch, **kwargs
        )
        # The eager outer forward caches the uncached requests' encoder states
        # from these before the captured body replays.
        static_forward_batch.encoder_lens_cpu = forward_batch.encoder_lens_cpu
        static_forward_batch.encoder_cached = forward_batch.encoder_cached
        static_forward_batch.encoder_out_cache_loc = forward_batch.encoder_out_cache_loc
        return static_forward_batch, shared_read_ends


__all__ = ["CohereAsrV2PrefillCudaGraphRunner", "prefill_graph_attention_layers"]
