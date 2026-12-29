# SPDX-License-Identifier: Apache-2.0
"""LLaDA-Live audio encoder + native BailingMoeV3 configuration."""

from copy import deepcopy

from transformers import PretrainedConfig
from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang_omni.models.llada3_live.sglang_ext.configs.llada_live_contract import validate_llada_live_contract


class LLaDA3LiveConfig(BailingHybridConfig):
    model_type = "llada3_live"

    def __init__(self, thinker_config=None, audio_token_id=3, **kwargs):
        # Transformers constructs an empty config during serialization.
        text, audio_config = {}, {}
        if thinker_config is not None:
            validate_llada_live_contract(
                dict(
                    kwargs,
                    model_type=self.model_type,
                    thinker_config=thinker_config,
                    audio_token_id=audio_token_id,
                )
            )
            text = deepcopy(thinker_config["text_config"])
            audio_config = thinker_config["audio_config"]
            spec = text.pop("self_spec_config")
            text["kda_clover_bidirectional_preview"] = spec.pop("bidirectional_preview")
            text["clover_config"] = spec
        kwargs.pop("auto_map", None)
        for key in ("model_type", "architectures", "auto_map"):
            text.pop(key, None)
        # The hybrid cache/MLA and Clover workers read the root configuration.
        # Derive it from the text configuration rather than a second set of defaults.
        flat = dict(kwargs)
        flat.update(text)
        flat["architectures"] = kwargs.get(
            "architectures", ["LLaDA3LiveForConditionalGeneration"]
        )
        super().__init__(**flat)
        self.text_config = BailingHybridConfig(**text)
        self.audio_config = PretrainedConfig(**(audio_config or {}))
        self.audio_token_id = audio_token_id

    def get_text_config(self, **kwargs):
        # Transformers validates token IDs inside PretrainedConfig.__init__,
        # before the nested config is assigned. The root already contains the
        # same text fields at that point, so it is a valid construction fallback.
        return getattr(self, "text_config", self)
