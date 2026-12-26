# SPDX-License-Identifier: Apache-2.0
"""Load the language-only part of the native Qwen3.5 checkpoints."""

from collections.abc import Iterable

import torch
from sglang.srt.configs.qwen3_5 import Qwen3_5Config
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.models.qwen3_5_text import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM
from transformers import PretrainedConfig


def language_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    for name, weight in weights:
        if name.startswith("model.language_model."):
            yield "model." + name.removeprefix("model.language_model."), weight
        elif name == "lm_head.weight":
            yield name, weight
        else:
            continue


def dequantize_shared_expert_gates(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """SGLang keeps this one-row gate as an unquantized linear, so an FP8 gate needs its scale applied."""
    waiting: dict[str, torch.Tensor] = {}
    for name, weight in weights:
        module, _, kind = name.rpartition(".")
        if not module.endswith(".shared_expert_gate") or (
            kind == "weight" and weight.dtype != torch.float8_e4m3fn
        ):
            yield name, weight
        elif module in waiting:
            yield f"{module}.weight", waiting.pop(module).float() * weight.float()
        else:
            waiting[module] = weight
    if waiting:
        raise ValueError(f"FP8 gates without a weight scale: {sorted(waiting)}")
    else:
        pass


class IndexTranslateDense(Qwen3_5ForCausalLM):
    """The 2B and FP8 releases use the conditional-generation namespace."""

    def __init__(
        self,
        config: Qwen3_5Config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config.text_config, quant_config, prefix)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(language_weights(weights))


class IndexTranslateMoe(Qwen3_5MoeForCausalLM):
    """The BF16 35B release has a text configuration, the FP8 one a multimodal configuration."""

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config.get_text_config(), quant_config, prefix)

    @classmethod
    def get_model_config_for_expert_location(
        cls, config: PretrainedConfig
    ) -> ModelConfigForExpertLocation:
        return super().get_model_config_for_expert_location(config.get_text_config())

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(
            dequantize_shared_expert_gates(language_weights(weights))
        )
