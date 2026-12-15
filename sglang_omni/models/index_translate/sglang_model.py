# SPDX-License-Identifier: Apache-2.0
"""Load the language-only part of the native Qwen3.5 checkpoints."""

from collections.abc import Iterable

import torch
from sglang.srt.configs.qwen3_5 import Qwen3_5Config
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.models.qwen3_5_text import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM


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


class IndexTranslateDense(Qwen3_5ForCausalLM):
    """The 2B releases use the conditional-generation namespace."""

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
    """The 35B text configuration retains conditional-generation keys."""

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(language_weights(weights))
