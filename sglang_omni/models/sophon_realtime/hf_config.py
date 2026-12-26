# SPDX-License-Identifier: Apache-2.0
"""Config types that the DuplexJev thinker checkpoint names, which Transformers does not ship.

The checkpoint is an Ultravox config (model_type ultravox) whose audio_config is the Qwen3-ASR encoder (model_type qwen3_asr_encoder_portable) and whose text_config is Qwen3, or Qwen3.5 (model_type qwen3_5_text, the hybrid Gated DeltaNet backbone of Sophon-Realtime v2). A vision_config adds the Qwen3.5 vision tower.
"""

from __future__ import annotations

from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig
from sglang.srt.configs.qwen3_omni import Qwen3OmniMoeAudioEncoderConfig
from transformers import AutoConfig, PretrainedConfig, Qwen3Config
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

AUDIO_MODEL_TYPE = "qwen3_asr_encoder_portable"
MODEL_TYPE = "ultravox"
AUDIO_TOKEN_INDEX = 151669
HYBRID_TEXT_MODEL_TYPE = Qwen3_5TextConfig.model_type


class SophonAudioEncoderConfig(Qwen3OmniMoeAudioEncoderConfig):
    model_type = AUDIO_MODEL_TYPE


def without_model_type(values: dict[str, object]) -> dict[str, object]:
    return {name: value for name, value in values.items() if name != "model_type"}


def text_config_from(values: dict[str, object]) -> Qwen3Config | Qwen3_5TextConfig:
    """The language model's config; a Qwen3.5 text config makes SGLang allocate the hybrid (Gated DeltaNet) state."""
    if values.get("model_type") == HYBRID_TEXT_MODEL_TYPE:
        return Qwen3_5TextConfig(**without_model_type(values))
    else:
        return Qwen3Config(**without_model_type(values))


class DuplexJevConfig(PretrainedConfig):
    model_type = MODEL_TYPE
    sub_configs = {"audio_config": SophonAudioEncoderConfig, "text_config": Qwen3Config}

    def __init__(
        self,
        audio_config: dict[str, object] | SophonAudioEncoderConfig | None = None,
        text_config: dict[str, object] | Qwen3Config | Qwen3_5TextConfig | None = None,
        audio_token_index: int = AUDIO_TOKEN_INDEX,
        hidden_size: int = 4096,
        stack_factor: int = 2,
        projector_act: str = "swiglu",
        projector_ln_mid: bool = True,
        audio_full_length: bool = False,
        vision_config: dict[str, object] | None = None,
        image_token_id: int | None = None,
        vision_start_token_id: int | None = None,
        vision_weights: str | None = None,
        **kwargs: object,
    ) -> None:
        if isinstance(audio_config, dict):
            self.audio_config = SophonAudioEncoderConfig(
                **without_model_type(audio_config)
            )
        elif audio_config is None:
            self.audio_config = SophonAudioEncoderConfig()
        else:
            self.audio_config = audio_config
        if isinstance(text_config, dict):
            self.text_config = text_config_from(text_config)
        elif text_config is None:
            self.text_config = Qwen3Config()
        else:
            self.text_config = text_config
        self.audio_token_index = audio_token_index
        self.hidden_size = hidden_size
        self.stack_factor = stack_factor
        self.projector_act = projector_act
        self.projector_ln_mid = projector_ln_mid
        self.audio_full_length = audio_full_length
        # note (BKtensor): Sophon-Realtime v2 ships its vision tower beside the thinker (vision/); the thinker stage passes its config and weights file in.
        self.vision_config = vision_config
        self.image_token_id = image_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_weights = vision_weights
        super().__init__(**kwargs)

    def get_text_config(
        self, decoder: bool | None = None, encoder: bool | None = None
    ) -> Qwen3Config | Qwen3_5TextConfig:
        """The language model's config, whichever side is asked for: the audio tower has no text config."""
        return self.text_config


def register_sophon_realtime_hf_config() -> None:
    if AUDIO_MODEL_TYPE not in CONFIG_MAPPING:
        AutoConfig.register(AUDIO_MODEL_TYPE, SophonAudioEncoderConfig)
    else:
        pass
    if MODEL_TYPE not in CONFIG_MAPPING:
        AutoConfig.register(MODEL_TYPE, DuplexJevConfig)
    else:
        pass
