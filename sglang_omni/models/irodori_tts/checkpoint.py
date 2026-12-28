# SPDX-License-Identifier: Apache-2.0
"""Irodori-TTS v5 checkpoints: the model config in the safetensors header, the bundled tokenizer and the codec repository."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from safetensors import safe_open

from sglang_omni.utils.hf import (
    IRODORI_CONFIG_METADATA_KEY,
    IRODORI_TEXT_ENCODER_METADATA_KEY,
    IRODORI_V5_CONFIG_KEYS,
)

TOKENIZER_DIRECTORY = "tokenizer"
# note (XXXXRT666): the fast decoder's file holds the codec encoder, bit-identical to the DACVAE one, beside a decoder that writes 24 kHz audio; one 140 MB file serves encoding and decoding. Aratako/Semantic-DACVAE-Japanese-32dim gives the DACVAE decoder at 48 kHz
DEFAULT_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder"
# note (XXXXRT666): the original's fallback reference cap when a checkpoint stores none
DEFAULT_MAX_REFERENCE_SECONDS = 30.0

FlowParameterization = Literal["rf_velocity", "meanflow"]
TextEncoderConfig = Mapping[str, object]


@dataclass(frozen=True, kw_only=True)
class IrodoriConfig:
    """The model fields of a v5 checkpoint header and the limits it was trained with."""

    flow_parameterization: FlowParameterization
    latent_dim: int
    model_dim: int
    num_layers: int
    num_heads: int
    mlp_ratio: float
    text_dim: int
    caption_dim: int
    speaker_dim: int
    speaker_layers: int
    speaker_heads: int
    speaker_mlp_ratio: float
    speaker_patch_size: int
    prefix_dim: int
    prefix_layers: int
    prefix_heads: int
    prefix_mlp_ratio: float
    prefix_patch_size: int
    timestep_embed_dim: int
    adaln_rank: int
    norm_eps: float
    text_vocab_size: int
    text_special_tokens: tuple[str, ...]
    text_add_bos: bool
    pretrained_projector_hidden_ratio: float
    use_duration_predictor: bool
    duration_hidden_dim: int
    duration_layers: int
    max_text_tokens: int
    max_voice_tokens: int
    max_style_tokens: int
    max_reference_seconds: float
    max_clip_frames: int
    max_prefix_frames: int
    min_frames: int

    @property
    def is_meanflow(self) -> bool:
        return self.flow_parameterization == "meanflow"


def integer_field(config: Mapping[str, object], name: str) -> int:
    value = config[name]
    assert isinstance(value, int) and not isinstance(value, bool), name
    return value


def float_field(config: Mapping[str, object], name: str) -> float:
    value = config[name]
    assert isinstance(value, int | float) and not isinstance(value, bool), name
    return float(value)


def parse_config(config: Mapping[str, object]) -> IrodoriConfig:
    """The v5 model config of a checkpoint header; v4.1 and older are rejected."""
    missing = [name for name in IRODORI_V5_CONFIG_KEYS if name not in config]
    if missing:
        raise ValueError(
            f"Irodori-TTS checkpoint is not a v5 model (missing {', '.join(missing)}); only v5 checkpoints are supported"
        )
    else:
        pass
    flow_parameterization = str(config.get("flow_parameterization", "rf_velocity"))
    if flow_parameterization not in ("rf_velocity", "meanflow"):
        raise ValueError(
            f"Irodori-TTS checkpoint has an unknown flow_parameterization {flow_parameterization!r}"
        )
    else:
        pass
    special_tokens = config.get("text_special_tokens") or ()
    assert isinstance(special_tokens, list | tuple)
    sampling = config.get("sampling") or {}
    assert isinstance(sampling, Mapping)
    reference_seconds = config.get("ref_max_seconds")
    max_reference_seconds = (
        float(reference_seconds)
        if isinstance(reference_seconds, int | float) and reference_seconds > 0
        else DEFAULT_MAX_REFERENCE_SECONDS
    )
    return IrodoriConfig(
        flow_parameterization=flow_parameterization,
        latent_dim=integer_field(config, "latent_dim"),
        model_dim=integer_field(config, "model_dim"),
        num_layers=integer_field(config, "num_layers"),
        num_heads=integer_field(config, "num_heads"),
        mlp_ratio=float_field(config, "mlp_ratio"),
        text_dim=integer_field(config, "text_dim"),
        caption_dim=integer_field(config, "caption_dim"),
        speaker_dim=integer_field(config, "speaker_dim"),
        speaker_layers=integer_field(config, "speaker_layers"),
        speaker_heads=integer_field(config, "speaker_heads"),
        speaker_mlp_ratio=float_field(config, "speaker_mlp_ratio"),
        speaker_patch_size=integer_field(config, "speaker_patch_size"),
        prefix_dim=integer_field(config, "prefix_dim"),
        prefix_layers=integer_field(config, "prefix_layers"),
        prefix_heads=integer_field(config, "prefix_heads"),
        prefix_mlp_ratio=float_field(config, "prefix_mlp_ratio"),
        prefix_patch_size=integer_field(config, "prefix_patch_size"),
        timestep_embed_dim=integer_field(config, "timestep_embed_dim"),
        adaln_rank=integer_field(config, "adaln_rank"),
        norm_eps=float_field(config, "norm_eps"),
        text_vocab_size=integer_field(config, "text_vocab_size"),
        text_special_tokens=tuple(str(token) for token in special_tokens),
        text_add_bos=bool(config.get("text_add_bos", True)),
        pretrained_projector_hidden_ratio=float_field(
            config, "pretrained_projector_hidden_ratio"
        ),
        use_duration_predictor=bool(config.get("use_duration_predictor", False)),
        duration_hidden_dim=integer_field(config, "duration_hidden_dim"),
        duration_layers=integer_field(config, "duration_layers"),
        max_text_tokens=int(config.get("max_text_len", 1024)),
        max_voice_tokens=int(config.get("max_voice_len", 256)),
        max_style_tokens=int(config.get("max_style_len", 256)),
        max_reference_seconds=max_reference_seconds,
        max_clip_frames=int(sampling.get("max_clip_frames", 1500)),
        max_prefix_frames=int(sampling.get("max_prefix_frames", 1500)),
        min_frames=int(sampling.get("min_frames", 25)),
    )


def read_header(model_file: Path) -> tuple[IrodoriConfig, TextEncoderConfig]:
    """The model config and the text backbone's transformers config of a local checkpoint."""
    with safe_open(str(model_file), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
    if IRODORI_CONFIG_METADATA_KEY not in metadata:
        raise ValueError(f"{model_file} has no Irodori-TTS config in its header")
    else:
        pass
    config = json.loads(metadata[IRODORI_CONFIG_METADATA_KEY])
    text_encoder_config = json.loads(metadata[IRODORI_TEXT_ENCODER_METADATA_KEY])
    assert isinstance(config, dict) and isinstance(text_encoder_config, dict)
    return parse_config(config), text_encoder_config
