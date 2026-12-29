# SPDX-License-Identifier: Apache-2.0
"""Expose the flat MiniCPM-o checkpoint config as a text-backbone config."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import yaml
from transformers import AutoConfig, PretrainedConfig
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

try:
    from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig
except ImportError:
    Qwen3_5MoeTextConfig = None

QWEN3_BACKBONE = "qwen3"
QWEN3_5_MOE_BACKBONE = "qwen3_5_moe_text"
FULL_ATTENTION_LAYER = "full_attention"

OMNI_ONLY_CONFIG_KEYS = (
    "vision_config",
    "audio_config",
    "tts_config",
    "slice_config",
    "auto_map",
)


class MiniCPMOConfig(PretrainedConfig):
    model_type = "minicpmo"

    # note(justkyriecai): AutoConfig reads config.json itself and hands the directory to from_dict as name_or_path; a direct from_pretrained goes through get_config_dict instead, so both hooks expand a Realtime-Venus stub.
    @classmethod
    def get_config_dict(
        cls, pretrained_model_name_or_path: str | os.PathLike, **kwargs: object
    ) -> tuple[dict[str, object], dict[str, object]]:
        config_dict, remaining_kwargs = super().get_config_dict(
            pretrained_model_name_or_path, **kwargs
        )
        return (
            expand_venus_manifest(config_dict, Path(pretrained_model_name_or_path)),
            remaining_kwargs,
        )

    @classmethod
    def from_dict(
        cls, config_dict: dict[str, object], **kwargs: object
    ) -> "MiniCPMOConfig":
        if "venus_config_ref" in config_dict:
            config_dict = expand_venus_manifest(
                config_dict, Path(str(kwargs["name_or_path"]))
            )
        else:
            pass
        return super().from_dict(config_dict, **kwargs)

    def get_text_config(self, decoder: bool = False) -> PretrainedConfig:
        """Return the only text backbone, independent of the HF decoder selector."""
        # note (MayDomine): HF validates token ids before loading backbone fields.
        if getattr(self, "attention_bias", None) is not False:
            return self
        else:
            pass
        return derive_text_config(self)


class RealtimeVenusOmniConfig(MiniCPMOConfig):
    """Realtime-Venus-Omni is MiniCPM-o 4.5 fine-tuned under its own architecture name."""

    model_type = "realtime_venus_omni"


def expand_venus_manifest(
    config_dict: dict[str, object], model_directory: Path
) -> dict[str, object]:
    """Return the full hf_config when config.json is a Realtime-Venus stub, else the dict unchanged.

    A Venus download keeps one config.yaml beside its model directories; each config.json only carries a venus_config_ref naming that manifest and its SHA-256.
    """
    reference = config_dict.get("venus_config_ref")
    if reference is None:
        return config_dict
    else:
        pass
    manifest_path = model_directory.parent / "config.yaml"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{model_directory} is a Realtime-Venus checkpoint but {manifest_path} is missing; "
            "download it with the repository's download_models.py, which keeps config.yaml beside the model directory"
        )
    else:
        pass
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != reference["sha256"]:
        raise ValueError(
            f"{manifest_path} does not match the SHA-256 pinned by {model_directory / 'config.json'}; re-download the checkpoint"
        )
    else:
        pass
    manifest = yaml.safe_load(manifest_bytes)
    return manifest["models"][reference["model"]]["hf_config"]


def is_qwen3_5_moe_backbone(config: PretrainedConfig) -> bool:
    """Whether the flat config declares the Qwen3.5 MoE text backbone."""
    return getattr(config, "text_model_type", None) == QWEN3_5_MOE_BACKBONE


def load_checkpoint_config(checkpoint_dir: str | os.PathLike):
    """Load a checkpoint config from a local directory or a Hugging Face repo id.

    A local directory without a config.json returns None; a hub repo id resolves
    through the Hugging Face cache or download.
    """
    register_minicpm_o_hf_config()
    path = Path(checkpoint_dir)
    if path.is_dir():
        if not (path / "config.json").is_file():
            return None
        else:
            pass
        return AutoConfig.from_pretrained(str(path), local_files_only=True)
    else:
        pass
    if path.exists() or path.is_absolute() or "/" not in str(checkpoint_dir):
        return None
    else:
        pass
    return AutoConfig.from_pretrained(str(checkpoint_dir))


def checkpoint_uses_hybrid_backbone(checkpoint_dir: str | os.PathLike) -> bool:
    """Whether a checkpoint declares the hybrid linear-attention text backbone."""
    config = load_checkpoint_config(checkpoint_dir)
    if config is None:
        return False
    else:
        pass
    return is_qwen3_5_moe_backbone(config)


def full_attention_interval(layer_types: object) -> int | None:
    """Return the N whose every Nth layer is full attention, or None when the layout differs.

    The checkpoint lists layer types per layer; the generation engine expects the interval instead.
    """
    if not isinstance(layer_types, (list, tuple)) or not layer_types:
        return None
    else:
        pass
    full_layers = [
        index for index, kind in enumerate(layer_types) if kind == FULL_ATTENTION_LAYER
    ]
    if not full_layers:
        return None
    else:
        pass
    for interval in range(1, len(layer_types) + 1):
        if [
            index for index in range(len(layer_types)) if (index + 1) % interval == 0
        ] == full_layers:
            return interval
        else:
            pass
    return None


def text_config_dict(config: PretrainedConfig) -> dict[str, object]:
    """Return the flat config fields that describe the text backbone."""
    data = config.to_dict()
    for key in OMNI_ONLY_CONFIG_KEYS:
        data.pop(key, None)
    if is_qwen3_5_moe_backbone(config):
        data["model_type"] = QWEN3_5_MOE_BACKBONE
        data["architectures"] = ["Qwen3_5MoeForCausalLM"]
        interval = full_attention_interval(getattr(config, "layer_types", None))
        if interval is not None:
            data["full_attention_interval"] = interval
        else:
            pass
    else:
        data["model_type"] = QWEN3_BACKBONE
        data["architectures"] = ["Qwen3ForCausalLM"]
    return data


def hybrid_text_config(config: PretrainedConfig) -> PretrainedConfig:
    """Return the hybrid text config with the engine's class, because registration checks that type."""
    fields = text_config_dict(config)
    if Qwen3_5MoeTextConfig is None:
        return PretrainedConfig.from_dict(fields)
    else:
        pass
    return Qwen3_5MoeTextConfig(**fields)


def derive_text_config(config: PretrainedConfig) -> PretrainedConfig:
    """Build the text backbone config from the flat MiniCPM-o config."""
    if is_qwen3_5_moe_backbone(config):
        return hybrid_text_config(config)
    elif getattr(config, "attention_bias", None) is not False:
        raise NotImplementedError(
            "MiniCPM-o backbone dispatch: only attention_bias=false (Qwen3 "
            "dense, version 4.5) or a qwen3_5_moe_text checkpoint is supported"
        )
    else:
        pass
    return Qwen3Config.from_dict(text_config_dict(config))


def register_minicpm_o_hf_config() -> None:
    """Register the shim so AutoConfig resolves minicpmo and realtime-venus without remote code."""
    AutoConfig.register("minicpmo", MiniCPMOConfig, exist_ok=True)
    AutoConfig.register("realtime_venus_omni", RealtimeVenusOmniConfig, exist_ok=True)
