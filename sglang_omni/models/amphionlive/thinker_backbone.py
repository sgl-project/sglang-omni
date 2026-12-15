# SPDX-License-Identifier: Apache-2.0
"""AmphionLive Qwen backbones and model registration."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.srt.models.qwen3_5_text import Qwen3_5ForCausalLM
from sglang.srt.models.registry import ModelRegistry
from transformers import PretrainedConfig

AMPHIONLIVE_QWEN35_ARCH = "AmphionLiveQwen35ForCausalLM"
AMPHIONLIVE_QWEN3_ARCH = "AmphionLiveQwen3ForCausalLM"
DUPLEX_HEAD_WEIGHT_PREFIXES: tuple[str, ...] = (
    "audio_proj.",
    "audio_yield_head.",
    "control_embedding.",
    "control_head.",
    "fusion.",
)


HYBRID_DECODE_GRAPH_BUFFER_SLOTS = 64


def is_duplex_head_weight_name(weight_name: str) -> bool:
    """Return whether a safetensors weight key belongs to duplex_heads.safetensors."""
    return weight_name.startswith(DUPLEX_HEAD_WEIGHT_PREFIXES)


class DecodeEmbeddingBufferMixin:
    """Share the static decode embedding buffer used during CUDA graph capture and replay."""

    hybrid_backbone: bool = False

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.pending_decode_embeds: torch.Tensor | None = None
        self.decode_embeds_buffer: torch.Tensor | None = None

    def validate_prefill(
        self,
        input_embeds_are_projected: bool | None,
        omni_prefill_rids: list[str] | tuple[str, ...] | None,
    ) -> None:
        if input_embeds_are_projected is False:
            raise ValueError(f"{type(self).__name__} expects projected input_embeds")
        elif omni_prefill_rids is not None and not omni_prefill_rids:
            raise ValueError("omni_prefill_rids cannot be empty when provided")
        else:
            pass

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str] | None:
        def backbone_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for name, weight in weights:
                if is_duplex_head_weight_name(name):
                    continue
                elif self.hybrid_backbone and name.startswith("model.language_model."):
                    yield name.replace("model.language_model.", "model.", 1), weight
                else:
                    yield name, weight

        loaded_parameter_names = super().load_weights(backbone_weights())
        if self.hybrid_backbone and (
            loaded_parameter_names is None
            or "model.embed_tokens.weight" not in loaded_parameter_names
        ):
            raise RuntimeError(
                f"{type(self).__name__} failed to load model.embed_tokens.weight"
            )
        else:
            self.ensure_decode_embeds_buffer(HYBRID_DECODE_GRAPH_BUFFER_SLOTS)
            return loaded_parameter_names if self.hybrid_backbone else None

    def ensure_decode_embeds_buffer(self, max_batch_size: int) -> torch.Tensor:
        """Allocate or reuse the static GPU decode embedding buffer for CUDA graphs."""
        embedding_weight = self.get_input_embeddings().weight
        target_slots = max(1, int(max_batch_size))
        if (
            self.decode_embeds_buffer is None
            or self.decode_embeds_buffer.shape[0] < target_slots
            or self.decode_embeds_buffer.device != embedding_weight.device
            or self.decode_embeds_buffer.dtype != embedding_weight.dtype
        ):
            self.decode_embeds_buffer = torch.zeros(
                (target_slots, int(embedding_weight.shape[1])),
                dtype=embedding_weight.dtype,
                device=embedding_weight.device,
            )
        else:
            pass
        return self.decode_embeds_buffer

    def set_decode_input_embeds(self, decode_embeds: torch.Tensor | None) -> None:
        if decode_embeds is None:
            self.pending_decode_embeds = None
        elif (
            self.decode_embeds_buffer is not None
            and decode_embeds.shape[0] <= self.decode_embeds_buffer.shape[0]
            and decode_embeds.device == self.decode_embeds_buffer.device
        ):
            self.decode_embeds_buffer[: decode_embeds.shape[0]].copy_(
                decode_embeds.to(dtype=self.decode_embeds_buffer.dtype)
            )
            self.pending_decode_embeds = self.decode_embeds_buffer
        else:
            self.pending_decode_embeds = decode_embeds

    def select_input_embeddings(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if not forward_batch.forward_mode.is_decode():
            return input_embeds
        elif (
            self.decode_embeds_buffer is not None
            and input_ids.shape[0] <= self.decode_embeds_buffer.shape[0]
            and (
                self.pending_decode_embeds is self.decode_embeds_buffer
                or self.pending_decode_embeds is None
            )
        ):
            return self.decode_embeds_buffer[: input_ids.shape[0]]
        elif self.pending_decode_embeds is not None:
            return self.pending_decode_embeds[: input_ids.shape[0]]
        else:
            return input_embeds


class AmphionLiveQwen35ForCausalLM(DecodeEmbeddingBufferMixin, Qwen3_5ForCausalLM):
    """SGLang Qwen3.5 hybrid backbone accepting projected prefill and decode embeddings."""

    hybrid_backbone: bool = True

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors: PPProxyTensors | None = None,
        input_embeds_are_projected: bool | None = None,
        omni_prefill_rids: list[str] | tuple[str, ...] | None = None,
    ) -> LogitsProcessorOutput | torch.Tensor | PPProxyTensors:
        """Run one SGLang step; extra prefill keywords satisfy SGLModelRunner contract."""
        self.validate_prefill(input_embeds_are_projected, omni_prefill_rids)
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            input_embeds=self.select_input_embeddings(
                input_ids, forward_batch, input_embeds
            ),
            pp_proxy_tensors=pp_proxy_tensors,
        )


class AmphionLiveQwen3ForCausalLM(DecodeEmbeddingBufferMixin, Qwen3ForCausalLM):
    """SGLang Qwen3 full-attention backbone accepting projected prefill and decode embeddings."""

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        get_embedding: bool = False,
        pp_proxy_tensors: PPProxyTensors | None = None,
        input_embeds_are_projected: bool | None = None,
        omni_prefill_rids: list[str] | tuple[str, ...] | None = None,
    ) -> LogitsProcessorOutput | torch.Tensor:
        """Run one SGLang step; extra prefill keywords satisfy SGLModelRunner's contract."""
        self.validate_prefill(input_embeds_are_projected, omni_prefill_rids)
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            input_embeds=self.select_input_embeddings(
                input_ids, forward_batch, input_embeds
            ),
            get_embedding=get_embedding,
            pp_proxy_tensors=pp_proxy_tensors,
        )


AmphionLiveBackboneModel = AmphionLiveQwen35ForCausalLM | AmphionLiveQwen3ForCausalLM


def register_amphionlive_models() -> None:
    """Register Qwen3.5 and Qwen3 AmphionLive Thinker wrappers in SGLang ModelRegistry."""
    ModelRegistry.models[AMPHIONLIVE_QWEN35_ARCH] = AmphionLiveQwen35ForCausalLM
    ModelRegistry.models[AMPHIONLIVE_QWEN3_ARCH] = AmphionLiveQwen3ForCausalLM
