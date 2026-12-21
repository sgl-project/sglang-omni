# SPDX-License-Identifier: Apache-2.0
"""A tiny random Irodori-TTS v5 model and header for CPU tests."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from sglang_omni.models.irodori_tts.checkpoint import IrodoriConfig, parse_config
from sglang_omni.models.irodori_tts.model import IrodoriModel
from sglang_omni.utils.hf import (
    IRODORI_CONFIG_METADATA_KEY,
    IRODORI_MODEL_FILE,
    IRODORI_TEXT_ENCODER_METADATA_KEY,
)

SPECIAL_TOKENS = ["<whisper>", "</whisper>"]
VOCAB_SIZE = 60


def tiny_config_fields(flow_parameterization: str = "rf_velocity") -> dict[str, object]:
    return {
        "flow_parameterization": flow_parameterization,
        "latent_dim": 4,
        "model_dim": 32,
        "num_layers": 2,
        "num_heads": 4,
        "mlp_ratio": 2.0,
        "text_dim": 16,
        "caption_dim": 16,
        "speaker_dim": 16,
        "speaker_layers": 1,
        "speaker_heads": 2,
        "speaker_mlp_ratio": 2.0,
        "speaker_patch_size": 2,
        "prefix_dim": 16,
        "prefix_layers": 1,
        "prefix_heads": 2,
        "prefix_mlp_ratio": 2.0,
        "prefix_patch_size": 2,
        "timestep_embed_dim": 16,
        "adaln_rank": 4,
        "norm_eps": 1e-6,
        "text_vocab_size": VOCAB_SIZE,
        "text_special_tokens": SPECIAL_TOKENS,
        "pretrained_projector_hidden_ratio": 1.0,
        "use_duration_predictor": True,
        "duration_hidden_dim": 16,
        "duration_layers": 1,
        "sampling": {"max_clip_frames": 64},
    }


def tiny_text_encoder_config() -> dict[str, object]:
    return {
        "model_type": "modernbert",
        "vocab_size": VOCAB_SIZE + len(SPECIAL_TOKENS),
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "max_position_embeddings": 128,
        "global_attn_every_n_layers": 1,
        "local_attention": 16,
        "pad_token_id": 3,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "cls_token_id": 1,
        "sep_token_id": 2,
    }


def tiny_model(
    flow_parameterization: str = "rf_velocity", seed: int = 0
) -> IrodoriModel:
    torch.manual_seed(seed)
    config = parse_config(tiny_config_fields(flow_parameterization))
    model = IrodoriModel(config, tiny_text_encoder_config()).eval()
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    model.fuse()
    return model


def tiny_parsed_config() -> IrodoriConfig:
    return parse_config(tiny_config_fields())


def write_header_only_checkpoint(directory: Path, fields: dict[str, object]) -> Path:
    """A model.safetensors holding one tensor and the given config in its header."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / IRODORI_MODEL_FILE
    save_file(
        {"in_proj.weight": torch.zeros(1)},
        str(path),
        metadata={
            IRODORI_CONFIG_METADATA_KEY: json.dumps(fields),
            IRODORI_TEXT_ENCODER_METADATA_KEY: json.dumps(tiny_text_encoder_config()),
        },
    )
    return path
