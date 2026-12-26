# SPDX-License-Identifier: Apache-2.0
"""The language half of LLaVA-OneVision-2.5 on SGLang's hybrid Qwen3.5 text model."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.models.qwen3_5_text import Qwen3_5ForCausalLM

from sglang_omni.models.llava_onevision2_5.hf_config import LlavaOnevision25Config

# note (Yanchuan): the checkpoint keeps these under self_attn, and SGLang keeps them on the layer itself.
SELF_ATTENTION_MODULE_NAMES = ("qkv_proj", "o_proj", "q_norm", "k_norm")


class LlavaOnevision25LanguageModel(Qwen3_5ForCausalLM):
    # note (Yanchuan): an online update may carry some of the weights only, and load_weights can tell only after it wrote them.
    weight_update_blocked_reason: str = (
        "LLaVA-OneVision-2.5 weight updates are disabled because its language model loads as a whole; restart the worker with new weights"
    )

    def __init__(
        self,
        config: LlavaOnevision25Config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config.text_config, quant_config, prefix)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load every weight but the vision ones, and refuse a checkpoint that does not fill this model exactly."""
        received_names: set[str] = set()

        def language_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for checkpoint_name, weight in weights:
                if checkpoint_name.startswith("model.visual."):
                    continue
                else:
                    received_names.add(checkpoint_name)
                    yield checkpoint_name.replace(
                        "model.language_model.", "model.", 1
                    ), weight

        loaded_names = super().load_weights(language_weights())
        # note (Yanchuan): the base class only logs an unknown weight, and counts a fused weight as loaded when any of its parts arrived.
        expected_names: set[str] = set()
        for parameter_name, _ in self.named_parameters():
            checkpoint_name = parameter_name.replace(
                "model.", "model.language_model.", 1
            )
            module_name = parameter_name.split(".")[-2]
            if module_name in SELF_ATTENTION_MODULE_NAMES:
                parent_name = "self_attn."
            else:
                parent_name = ""
            expected_names.update(
                checkpoint_name.replace(module_name, parent_name + part_name)
                for part_name in self.packed_modules_mapping.get(
                    module_name, [module_name]
                )
            )
        missing_names = sorted(expected_names - received_names)
        unexpected_names = sorted(received_names - expected_names)
        if missing_names or unexpected_names:
            raise RuntimeError(
                f"the checkpoint does not match the LLaVA-OneVision-2.5 language model: missing weights {missing_names}, unexpected weights {unexpected_names}"
            )
        else:
            return loaded_names


EntryClass = LlavaOnevision25LanguageModel
