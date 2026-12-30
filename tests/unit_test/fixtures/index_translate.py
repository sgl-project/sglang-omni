# SPDX-License-Identifier: Apache-2.0
"""Tiny Index-Translate audio package for frontend tests."""

from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeAudioEncoderConfig,
)


def write_audio_package(root: Path) -> Qwen3OmniMoeAudioEncoder:
    torch.manual_seed(2026)
    config = Qwen3OmniMoeAudioEncoderConfig(
        d_model=256,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=512,
        downsample_hidden_size=16,
        output_dim=64,
    )
    (root / "audio_config.json").write_text(config.to_json_string(use_diff=False))
    reference = Qwen3OmniMoeAudioEncoder(config).eval()
    save_file(reference.state_dict(), root / "audio_tower.safetensors")
    save_file({"proj.weight": torch.eye(64)}, root / "connector.safetensors")
    return reference
