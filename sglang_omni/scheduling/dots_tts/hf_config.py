# SPDX-License-Identifier: Apache-2.0
"""HuggingFace config adapter for dots.tts checkpoints."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from safetensors import safe_open
from transformers import AutoConfig, PretrainedConfig, Qwen2Config

DOTS_TTS_MODEL_ARCH_OVERRIDE = "DotsTTSForConditionalGeneration"

dots_tts_hf_config_registered = False

# note (yutong): AmphionLive ships dots.tts as a shared base directory plus a fine-tuned core.
SPLIT_BASE_DIRNAME = "dots_base"
SPLIT_CORE_FILENAME = "dots_core.safetensors"
EMBED_TOKENS_WEIGHT_NAME = "llm.model.embed_tokens.weight"


@dataclass(frozen=True)
class DotsTTSCheckpointPaths:
    """Files of a standalone dots.tts checkpoint or of its split AmphionLive layout."""

    base_dir: Path
    core_weights_path: Path | None
    latent_stats_path: Path
    vocoder_weights_path: Path
    speaker_weights_path: Path
    vocab_size_override: int | None


def resolve_dots_tts_checkpoint_paths(
    checkpoint_dir: str | Path,
) -> DotsTTSCheckpointPaths:
    """Locate the base directory and the optional core weights of a dots.tts checkpoint."""
    root = Path(checkpoint_dir)
    if (root / SPLIT_BASE_DIRNAME).is_dir():
        base_dir = (root / SPLIT_BASE_DIRNAME).resolve()
    else:
        base_dir = root.resolve()
    core_path = root / SPLIT_CORE_FILENAME
    core_weights_path = core_path if core_path.is_file() else None
    vocab_size_override: int | None = None
    if core_weights_path is not None:
        core_vocab_size = 0
        with safe_open(core_weights_path, framework="pt", device="cpu") as reader:
            if EMBED_TOKENS_WEIGHT_NAME in reader.keys():
                core_vocab_size = int(
                    reader.get_slice(EMBED_TOKENS_WEIGHT_NAME).get_shape()[0]
                )
            else:
                pass
        base_llm_config = json.loads(
            (base_dir / "llm_config.json").read_text(encoding="utf-8")
        )
        base_vocab_size = int(base_llm_config.get("vocab_size", 0))
        if core_vocab_size > base_vocab_size:
            vocab_size_override = core_vocab_size
        else:
            pass
    else:
        pass
    return DotsTTSCheckpointPaths(
        base_dir=base_dir,
        core_weights_path=core_weights_path,
        latent_stats_path=base_dir / "latent_stats.pt",
        vocoder_weights_path=base_dir / "vocoder.safetensors",
        speaker_weights_path=base_dir / "speaker_encoder.safetensors",
        vocab_size_override=vocab_size_override,
    )


class DotsTTSConfig(PretrainedConfig):
    """Top-level dots.tts config with its Qwen2 config attached in memory."""

    model_type = "dots_tts"
    sub_configs = {"llm_config": Qwen2Config}

    def __init__(
        self,
        llm_config: Qwen2Config | dict[str, object] | None = None,
        dots_tts_config: Mapping[str, object] | None = None,
        allow_short_embed_padding: bool = False,
        **kwargs: object,
    ) -> None:
        if isinstance(llm_config, dict):
            llm_config = Qwen2Config(**llm_config)
        else:
            pass
        self.allow_short_embed_padding = allow_short_embed_padding
        self.llm_config = llm_config
        self.dots_tts_config = dict(dots_tts_config or {})
        super().__init__(**kwargs)

    @classmethod
    def from_dict(
        cls, config_dict: Mapping[str, object], **kwargs: object
    ) -> "DotsTTSConfig":
        merged = dict(config_dict)
        if "llm_config" not in merged:
            checkpoint_dir = kwargs.get("name_or_path")
            if not isinstance(checkpoint_dir, (str, Path)) or not checkpoint_dir:
                raise ValueError("dots.tts config requires a checkpoint path")
            else:
                pass
            root = Path(checkpoint_dir)
            split_base = root / SPLIT_BASE_DIRNAME
            base_dir = split_base.resolve() if split_base.is_dir() else root.resolve()
            llm_path = base_dir / "llm_config.json"
            merged["llm_config"] = json.loads(llm_path.read_text(encoding="utf-8"))
        else:
            pass
        merged.setdefault("dots_tts_config", dict(config_dict))
        return super().from_dict(merged, **kwargs)


def register_dots_tts_hf_config() -> None:
    """Register the local dots.tts config before SGLang loads ModelConfig."""

    global dots_tts_hf_config_registered
    if dots_tts_hf_config_registered:
        return
    else:
        pass

    AutoConfig.register("dots_tts", DotsTTSConfig, exist_ok=True)
    dots_tts_hf_config_registered = True


__all__ = [
    "DOTS_TTS_MODEL_ARCH_OVERRIDE",
    "DotsTTSCheckpointPaths",
    "DotsTTSConfig",
    "register_dots_tts_hf_config",
    "resolve_dots_tts_checkpoint_paths",
]
