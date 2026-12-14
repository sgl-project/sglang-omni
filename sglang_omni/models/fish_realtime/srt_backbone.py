# SPDX-License-Identifier: Apache-2.0
"""Serve the Fish Thinker text backbone with native SGLang straight from the original checkpoint.

The checkpoint differs from a native Qwen3.5 MoE text checkpoint only in its nested config and weight names, so both are mapped in memory. The sglang.srt.plugins entry point loads this module in every SGLang process, and it registers nothing unless FISH_THINKER_SRT_INMEMORY is set.
"""

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path

import sglang.srt.configs.model_config as model_config
import sglang.srt.hf_transformers as hf_transformers
import sglang.srt.hf_transformers.config as hf_config
import torch
from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig
from sglang.srt.models.qwen3_5_text import Qwen3_5MoeForCausalLM
from sglang.srt.models.registry import ModelRegistry
from transformers import AutoConfig, PretrainedConfig

from sglang_omni.models.fishaudio_drama3.text_config import (
    checked_text_config,
    fish_text_kwargs,
)

# note (wenyao): create_scheduler sets this before sglang.Engine spawns the scheduler, which inherits the environment.
ACTIVATION_ENV = "FISH_THINKER_SRT_INMEMORY"
FISH_MODEL_TYPE = "fish_omni"
FISH_TEXT_MODEL_TYPE = "fish_omni_text"
NATIVE_TEXT_MODEL_TYPE = Qwen3_5MoeTextConfig.model_type
NATIVE_TEXT_ARCH = "Qwen3_5MoeForCausalLM"
LANGUAGE_MODEL_PREFIX = "model.language_model."
AUDIO_ENCODER_PREFIX = "audio_encoder."
MTP_PREFIX = "mtp."
FISH_TOP_LEVEL_FIELDS = frozenset(
    {
        "audio_encoder_config",
        "audio_decoder_config",
        "audio_pad_token_id",
        "semantic_start_token_id",
        "semantic_end_token_id",
        "fish_schema_version",
        "fish_audio_frontend",
        "transformers_version",
        "model_type",
        "architectures",
    }
)
NATIVE_GET_CONFIG = hf_config.get_config


class FishThinkerBackboneConfig(Qwen3_5MoeTextConfig):
    """The fish_omni Thinker config, presented to SGLang as a native qwen3_5_moe_text config."""

    model_type = FISH_MODEL_TYPE
    # note (wenyao): an empty base_config_key keeps transformers from passing only the nested text_config to this class.
    base_config_key = ""

    def __init__(
        self, text_config: Mapping[str, object] | None = None, **kwargs: object
    ) -> None:
        if text_config is None:
            kwargs.pop("model_type", None)
            super().__init__(**kwargs)
        else:
            declared_type = text_config.get("model_type")
            if declared_type == FISH_TEXT_MODEL_TYPE:
                text_kwargs = fish_text_kwargs(text_config)
            elif declared_type == NATIVE_TEXT_MODEL_TYPE:
                text_kwargs = {
                    name: value
                    for name, value in text_config.items()
                    if name != "model_type"
                }
            else:
                raise ValueError(
                    f"text_config.model_type={declared_type!r}; expected "
                    f"{FISH_TEXT_MODEL_TYPE!r} or {NATIVE_TEXT_MODEL_TYPE!r}"
                )
            checked_text_config(dict(text_kwargs))
            text_kwargs.pop("mtp_num_hidden_layers", None)
            top_level = {
                name: value
                for name, value in kwargs.items()
                if name not in FISH_TOP_LEVEL_FIELDS
            }
            # note (wenyao): Fish repeats eos and pad in both scopes, and the top-level values win.
            super().__init__(**{**text_kwargs, **top_level})
        self.model_type = NATIVE_TEXT_MODEL_TYPE
        self.architectures = [NATIVE_TEXT_ARCH]
        if self.dtype is None:
            self.dtype = torch.bfloat16
        else:
            pass


def remap_fish_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Rename the text weights to native names and drop the audio encoder and MTP weights."""
    for name, weight in weights:
        if name.startswith((AUDIO_ENCODER_PREFIX, MTP_PREFIX)):
            continue
        elif name.startswith(LANGUAGE_MODEL_PREFIX):
            yield "model." + name.removeprefix(LANGUAGE_MODEL_PREFIX), weight
        else:
            yield name, weight


class FishThinkerForCausalLM(Qwen3_5MoeForCausalLM):
    """Native Qwen3.5 MoE backbone that reads the original Fish weight names."""

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(remap_fish_weights(weights))


def is_fish_thinker_dir(model: str) -> bool:
    config_path = Path(model) / "config.json"
    if not config_path.is_file():
        return False
    else:
        pass
    try:
        checkpoint_config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        checkpoint_config.get("model_type") == FISH_MODEL_TYPE
        and checkpoint_config.get("audio_decoder_config") is None
        and isinstance(checkpoint_config.get("audio_encoder_config"), Mapping)
        and isinstance(checkpoint_config.get("text_config"), Mapping)
    )


def fish_get_config(
    model: str,
    trust_remote_code: bool,
    revision: str | None = None,
    model_override_args: dict[str, object] | None = None,
    model_config_parser: str = "auto",
    **kwargs: object,
) -> PretrainedConfig:
    """Rebuild a Fish Thinker config from its config.json, which the native parser reduces to text_config."""
    config = NATIVE_GET_CONFIG(
        model,
        trust_remote_code,
        revision=revision,
        model_override_args=model_override_args,
        model_config_parser=model_config_parser,
        **kwargs,
    )
    if not is_fish_thinker_dir(model):
        return config
    else:
        pass
    checkpoint_config = json.loads((Path(model) / "config.json").read_text("utf-8"))
    rebuilt = FishThinkerBackboneConfig.from_dict(checkpoint_config)
    for name, value in (model_override_args or {}).items():
        setattr(rebuilt, name, value)
    return rebuilt


def register_backbone() -> None:
    AutoConfig.register(FISH_MODEL_TYPE, FishThinkerBackboneConfig, exist_ok=True)
    # note (wenyao): the Thinker process serves only this backbone, so the renaming subclass can replace the native class.
    ModelRegistry.models[NATIVE_TEXT_ARCH] = FishThinkerForCausalLM
    for module in (hf_config, hf_transformers, model_config):
        module.get_config = fish_get_config


def enable_inmemory_fish_backbone() -> None:
    """Activate in-memory loading for this process and the SGLang processes it spawns."""
    os.environ[ACTIVATION_ENV] = "1"
    register_backbone()


def register_fish_thinker_backbone() -> None:
    """SGLang general-plugin entry point, run early in every SGLang process."""
    if os.environ.get(ACTIVATION_ENV):
        register_backbone()
    else:
        pass
