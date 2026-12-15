# SPDX-License-Identifier: Apache-2.0
"""Language-only thinker models for Index-Translate-Omni.

The multimodal encoders run in their own stages and their embeddings arrive
as precomputed_embeddings on the request's multimodal items. These model
classes only load language weights and splice those embeddings into the
prompt before the text forward pass.

The weight loader also contains a compatibility shim for compressed-tensors
checkpoints that quantize a module SGLang 1.0.0 builds as an unquantized
linear, notably the Qwen3.5 MoE shared-expert gate.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from pathlib import Path

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.managers.mm_utils import prepare_mm_inputs
from sglang.srt.managers.schedule_batch import MultimodalDataItem
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.models.qwen3_5_text import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM
from transformers import PretrainedConfig

from sglang_omni.models.index_translate.omni.audio_input_rows import (
    AudioInputRows,
    load_audio_input_rows,
)

FP8_WEIGHT_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def concatenate_precomputed_embeddings(
    items: list[MultimodalDataItem],
) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    for item in items:
        value = item.precomputed_embeddings
        if value is None:
            value = item.feature
        else:
            pass
        if not isinstance(value, torch.Tensor):
            raise ValueError(
                "Index-Omni thinker requires precomputed multimodal embeddings"
            )
        else:
            pass
        outputs.append(value)
    if not outputs:
        raise ValueError("Index-Omni thinker received no multimodal items")
    elif len(outputs) == 1:
        return outputs[0]
    else:
        return torch.cat(outputs, dim=0)


def dequantize_unquantized_fp8_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    model_parameters: Mapping[str, torch.Tensor],
) -> list[tuple[str, torch.Tensor]]:
    """Dequantize FP8 checkpoint weights for unquantized SGLang parameters.

    SGLang 1.0.0 builds the Qwen3.5 MoE shared-expert gate as a plain
    torch.nn.Linear and therefore has no weight_scale parameter for it. The
    35B-FP8 compressed-tensors export quantizes that gate, so the default
    loader would copy the raw FP8 weight into BF16 and skip its weight_scale.
    This shim pairs direct unquantized target parameters with their checkpoint
    weight scales and dequantizes the weight before loading. It is data-driven
    and does not hard-code module names or layer counts.
    """
    materialized = list(weights)
    scale_by_prefix: dict[str, torch.Tensor] = {}
    for name, tensor in materialized:
        if name.endswith(".weight_scale"):
            scale_by_prefix[name[: -len(".weight_scale")]] = tensor
        else:
            pass
    dequantized_by_name: dict[str, torch.Tensor] = {}
    consumed_scale_prefixes: set[str] = set()
    for name, tensor in materialized:
        if not name.endswith(".weight"):
            continue
        else:
            pass
        prefix = name[: -len(".weight")]
        target = model_parameters.get(name)
        if target is None:
            continue
        else:
            pass
        has_model_scale = any(
            f"{prefix}{suffix}" in model_parameters
            for suffix in (".weight_scale", ".weight_scale_inv", ".input_scale")
        )
        if has_model_scale:
            continue
        else:
            pass
        if tensor.dtype not in FP8_WEIGHT_DTYPES:
            continue
        else:
            pass
        scale = scale_by_prefix.get(prefix)
        if scale is None:
            raise ValueError(
                f"FP8 checkpoint weight {name!r} targets an unquantized SGLang "
                "parameter but has no matching weight_scale"
            )
        else:
            pass
        if scale.numel() != 1:
            if scale.shape != (tensor.shape[0], 1):
                raise ValueError(
                    f"unsupported weight_scale shape {tuple(scale.shape)} for "
                    f"unquantized FP8 checkpoint weight {name!r} with shape "
                    f"{tuple(tensor.shape)}"
                )
            else:
                pass
        else:
            pass
        dequantized_by_name[name] = (
            tensor.to(torch.float32) * scale.to(torch.float32)
        ).to(target.dtype)
        consumed_scale_prefixes.add(prefix)
    output: list[tuple[str, torch.Tensor]] = []
    for name, tensor in materialized:
        if name in dequantized_by_name:
            output.append((name, dequantized_by_name[name]))
        elif name.endswith(".weight_scale"):
            prefix = name[: -len(".weight_scale")]
            if prefix in consumed_scale_prefixes:
                continue
            else:
                output.append((name, tensor))
        else:
            output.append((name, tensor))
    return output


class IndexOmniThinkerMixin:
    """Shared embedding injection and language weight loading for thinkers."""

    def install_audio_input_rows(self) -> None:
        self.audio_input_rows: AudioInputRows | None = load_audio_input_rows(
            Path(self.config.name_or_path),
            self.get_input_embeddings(),
        )

    def get_image_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        return concatenate_precomputed_embeddings(items)

    def get_audio_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        return concatenate_precomputed_embeddings(items)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors: PPProxyTensors | None = None,
        get_embedding: bool = False,
        **kwargs: object,
    ) -> LogitsProcessorOutput | torch.Tensor:
        del kwargs
        if forward_batch.mrope_positions is not None:
            positions = forward_batch.mrope_positions
        else:
            pass
        # Official 9B audio generation replaces source rows for audio control tokens.
        if self.audio_input_rows is not None and forward_batch.contains_audio_inputs():
            audio_rows_context = self.audio_input_rows.audio_context()
        else:
            audio_rows_context = nullcontext()
        with audio_rows_context:
            prepared_embeds = prepare_mm_inputs(
                input_ids,
                forward_batch,
                self,
                {},
                multimodal_model=self,
            )
            if prepared_embeds is not None:
                input_embeds = prepared_embeds
            else:
                pass
            hidden_states = self.model(
                input_ids,
                positions,
                forward_batch,
                input_embeds,
                pp_proxy_tensors=pp_proxy_tensors,
            )
        if not self.pp_group.is_last_rank:
            return hidden_states
        else:
            pass
        aux_hidden_states = None
        if isinstance(hidden_states, tuple):
            hidden_states, aux_hidden_states = hidden_states
        else:
            pass
        if get_embedding and self.pooler is not None:
            return self.pooler(hidden_states, forward_batch)
        else:
            pass
        return self.logits_processor(
            input_ids,
            hidden_states,
            self.lm_head,
            forward_batch,
            aux_hidden_states,
        )

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        normalized: list[tuple[str, torch.Tensor]] = []
        for name, loaded_weight in weights:
            if name.startswith("model.language_model."):
                name = "model." + name[len("model.language_model.") :]
            elif name.startswith("language_model."):
                name = "model." + name[len("language_model.") :]
            else:
                pass
            if name.startswith(
                ("model.visual.", "visual.", "audio_model.", "connector.")
            ):
                continue
            else:
                pass
            normalized.append((name, loaded_weight))
        model_parameters = dict(self.named_parameters())
        normalized = dequantize_unquantized_fp8_weights(
            normalized,
            model_parameters,
        )
        return super().load_weights(normalized)


class IndexOmniThinkerForCausalLM(IndexOmniThinkerMixin, Qwen3_5ForCausalLM):
    """Dense Qwen3.5 language-only thinker for 2B/9B checkpoints."""

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.install_audio_input_rows()


class IndexOmniMoeThinkerForCausalLM(IndexOmniThinkerMixin, Qwen3_5MoeForCausalLM):
    """Qwen3.5-A3B MoE language-only thinker for 35B checkpoints."""

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.install_audio_input_rows()


EntryClass = [IndexOmniThinkerForCausalLM, IndexOmniMoeThinkerForCausalLM]

__all__ = [
    "IndexOmniMoeThinkerForCausalLM",
    "IndexOmniThinkerForCausalLM",
    "IndexOmniThinkerMixin",
    "concatenate_precomputed_embeddings",
    "dequantize_unquantized_fp8_weights",
]
