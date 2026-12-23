# SPDX-License-Identifier: Apache-2.0
"""Transformers config adapters for official VoxCPM checkpoints."""

from __future__ import annotations

from typing import ClassVar

from transformers import AutoConfig, PretrainedConfig

from sglang_omni.utils.json import JsonValue


def config_object(
    value: JsonValue | PretrainedConfig,
) -> JsonValue | PretrainedConfig | list[PretrainedConfig | JsonValue]:
    if isinstance(value, dict):
        return PretrainedConfig.from_dict(
            {key: config_object(item) for key, item in value.items()}
        )
    else:
        pass
    if isinstance(value, list):
        return [config_object(item) for item in value]
    else:
        pass
    return value


class VoxCPMConfigBase(PretrainedConfig):
    architectures: list[str] | None = None
    architecture: str | None = None
    default_architecture: ClassVar[str] = ""

    def __init__(self, **kwargs: JsonValue | PretrainedConfig) -> None:
        raw_architectures = kwargs.pop("architectures", None)
        raw_architecture = kwargs.pop("architecture", None)
        lm_config = kwargs.get("lm_config")
        if isinstance(lm_config, dict):
            for field_name in (
                "hidden_size",
                "num_attention_heads",
                "num_key_value_heads",
                "num_hidden_layers",
                "max_position_embeddings",
                "vocab_size",
                "rms_norm_eps",
                "rope_theta",
            ):
                if field_name in lm_config:
                    kwargs.setdefault(field_name, lm_config[field_name])
                else:
                    pass
            kwargs.setdefault(
                "head_dim",
                lm_config.get(
                    "kv_channels",
                    int(lm_config["hidden_size"])
                    // int(lm_config["num_attention_heads"]),
                ),
            )
        else:
            pass
        if isinstance(lm_config, dict) and "residual_lm_num_layers" in kwargs:
            kwargs["num_hidden_layers"] = int(lm_config["num_hidden_layers"]) + int(
                kwargs["residual_lm_num_layers"]
            )
        else:
            pass
        nested = {key: config_object(value) for key, value in kwargs.items()}
        super().__init__(**nested)
        self.architecture = raw_architecture or self.model_type
        self.architectures = list(raw_architectures or [self.default_architecture])

    @classmethod
    def from_dict(
        cls, config_dict: dict[str, JsonValue], **kwargs: JsonValue
    ) -> PretrainedConfig | tuple[PretrainedConfig, dict[str, JsonValue]]:
        values = dict(config_dict)
        values.setdefault("architectures", [cls.default_architecture])
        lm_config = values.get("lm_config")
        if isinstance(lm_config, dict):
            for field_name in (
                "hidden_size",
                "num_attention_heads",
                "num_key_value_heads",
                "num_hidden_layers",
                "max_position_embeddings",
                "vocab_size",
                "rms_norm_eps",
                "rope_theta",
            ):
                if field_name in lm_config:
                    values.setdefault(field_name, lm_config[field_name])
                else:
                    pass
            values.setdefault(
                "head_dim",
                lm_config.get(
                    "kv_channels",
                    int(lm_config["hidden_size"])
                    // int(lm_config["num_attention_heads"]),
                ),
            )
        else:
            pass
        if isinstance(lm_config, dict) and "residual_lm_num_layers" in values:
            values["num_hidden_layers"] = int(lm_config["num_hidden_layers"]) + int(
                values["residual_lm_num_layers"]
            )
        else:
            pass
        return super().from_dict(values, **kwargs)


class VoxCPMConfig(VoxCPMConfigBase):
    model_type = "voxcpm"
    default_architecture = "VoxCPMSGLangModel"


class VoxCPM2Config(VoxCPMConfigBase):
    model_type = "voxcpm2"
    default_architecture = "VoxCPM2SGLangModel"


def register_voxcpm_configs() -> None:
    for model_type, config_cls in (
        ("voxcpm", VoxCPMConfig),
        ("voxcpm2", VoxCPM2Config),
    ):
        try:
            AutoConfig.register(model_type, config_cls)
        except ValueError:
            # Idempotent in worker processes and compatible with an upstream
            # Transformers release that may learn the same model type.
            pass


__all__ = ["VoxCPM2Config", "VoxCPMConfig", "register_voxcpm_configs"]
