# SPDX-License-Identifier: Apache-2.0
"""SGLang model, config and processor of LLaDA3.0-Live, registered from SGLang-Omni."""


def register_llada_live():
    from sglang.srt.managers.multimodal_processor import PROCESSOR_MAPPING
    from sglang.srt.models.registry import ModelRegistry
    from transformers import AutoConfig

    from sglang_omni.models.llada3_live.sglang_ext.configs.llada_live import (
        LLaDA3LiveConfig,
    )
    from sglang_omni.models.llada3_live.sglang_ext.models.llada_live import (
        LLaDA3LiveForConditionalGeneration,
    )
    from sglang_omni.models.llada3_live.sglang_ext.multimodal.processors.llada_live import (
        LLaDA3LiveMultimodalProcessor,
    )

    AutoConfig.register(LLaDA3LiveConfig.model_type, LLaDA3LiveConfig, exist_ok=True)
    ModelRegistry.models[LLaDA3LiveForConditionalGeneration.__name__] = (
        LLaDA3LiveForConditionalGeneration
    )
    PROCESSOR_MAPPING[LLaDA3LiveForConditionalGeneration] = (
        LLaDA3LiveMultimodalProcessor
    )
