# SPDX-License-Identifier: Apache-2.0
"""LLaVA-OneVision-2.5 checkpoint configuration, registered so AutoConfig needs no remote code."""

# note (Yanchuan): this file must not postpone its annotations, because strict could then not read the types and would check nothing.
from typing import Literal

from huggingface_hub.dataclasses import strict
from sglang.srt.configs.qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig
from transformers import AutoConfig, PretrainedConfig, PreTrainedTokenizerBase

from sglang_omni.utils.json import JsonValue

IMAGE_TOKEN_ID = 248056
VIDEO_TOKEN_ID = 248057
VISION_START_TOKEN_ID = 248053
VISION_END_TOKEN_ID = 248054
SILENCE_TOKEN_ID = 248077
RESPONSE_TOKEN_ID = 248078
STOP_TOKEN_IDS = (248046, 248044)
SPATIAL_MERGE_SIZE = 3


@strict
class OnevisionEncoderConfig(PretrainedConfig):
    """A setting with a single possible value names one that the encoder does not implement otherwise; any other value is refused."""

    model_type = "onevision_encoder"

    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_channels: int = 3
    patch_size: int = 16
    spatial_merge_size: int = SPATIAL_MERGE_SIZE
    out_hidden_size: int = 2560
    layer_norm_eps: float | int = 1e-6
    rope_theta: float | int = 10000.0
    use_head: Literal[False] = False
    frame_windows_size: Literal[1] = 1
    temporal_patch_size: Literal[1] = 1
    hidden_act: Literal["gelu"] = "gelu"
    layer_norm_type: Literal["layer_norm"] = "layer_norm"


class LlavaOnevision25Config(Qwen3_5Config):
    """Qwen3.5 with another vision encoder and other token ids."""

    model_type = "llava_onevision2_5"
    sub_configs = {
        "text_config": Qwen3_5TextConfig,
        "vision_config": OnevisionEncoderConfig,
    }

    def __init__(
        self,
        text_config: Qwen3_5TextConfig | dict[str, JsonValue] | None = None,
        vision_config: OnevisionEncoderConfig | dict[str, JsonValue] | None = None,
        image_token_id: int = IMAGE_TOKEN_ID,
        video_token_id: int = VIDEO_TOKEN_ID,
        vision_start_token_id: int = VISION_START_TOKEN_ID,
        vision_end_token_id: int = VISION_END_TOKEN_ID,
        **kwargs: JsonValue,
    ) -> None:
        # note (Yanchuan): the parent builds a sub-config from a dict or from nothing, and drops one that is an object.
        text_config, vision_config = (
            (
                sub_config.to_dict()
                if isinstance(sub_config, PretrainedConfig)
                else sub_config
            )
            for sub_config in (text_config, vision_config)
        )
        super().__init__(
            text_config=text_config,
            vision_config=vision_config,
            image_token_id=image_token_id,
            video_token_id=video_token_id,
            vision_start_token_id=vision_start_token_id,
            vision_end_token_id=vision_end_token_id,
            **kwargs,
        )


def register_llava_onevision25_hf_config() -> None:
    """Register both config types before SGLang loads ModelConfig."""
    AutoConfig.register("onevision_encoder", OnevisionEncoderConfig, exist_ok=True)
    AutoConfig.register("llava_onevision2_5", LlavaOnevision25Config, exist_ok=True)


def check_special_tokens(tokenizer: PreTrainedTokenizerBase) -> None:
    """Refuse a tokenizer whose control tokens do not have the ids the model was trained with."""
    for token, token_id in (
        ("<|image_pad|>", IMAGE_TOKEN_ID),
        ("<|video_pad|>", VIDEO_TOKEN_ID),
        ("<|vision_start|>", VISION_START_TOKEN_ID),
        ("<|vision_end|>", VISION_END_TOKEN_ID),
        ("<silence>", SILENCE_TOKEN_ID),
        ("<response>", RESPONSE_TOKEN_ID),
        ("<|im_end|>", STOP_TOKEN_IDS[0]),
        ("<|endoftext|>", STOP_TOKEN_IDS[1]),
    ):
        found_token_id = tokenizer.convert_tokens_to_ids(token)
        if found_token_id != token_id:
            raise ValueError(
                f"tokenizer maps {token} to {found_token_id}, but the model expects {token_id}"
            )
        else:
            pass
