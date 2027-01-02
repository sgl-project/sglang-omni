# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import torch

from sglang_omni.models.cohere_asr_v2.alignment import (
    CohereAsrV2AlignmentHead,
    CohereAsrV2MaskedGroupNorm,
)
from sglang_omni.models.cohere_asr_v2.configuration_cohere_asr_v2 import (
    CohereAsrV2Config,
)


def full_config() -> CohereAsrV2Config:
    config_path = (
        Path(__file__).parents[2] / "fixtures" / "cohere_asr_v2_full_config.json"
    )
    return CohereAsrV2Config.from_dict(json.loads(config_path.read_text()))


def test_alignment_head_shapes_for_full_size_checkpoint():
    head = CohereAsrV2AlignmentHead(full_config())
    hidden_states = tuple(torch.randn(1, 38, 1280) for _ in range(49))
    features = torch.randn(1, 300, 128)
    attention_mask = torch.ones(1, 300, dtype=torch.bool)

    word_timestamp_logits, word_boundary_logits = head(
        hidden_states, features, attention_mask
    )

    assert word_timestamp_logits.shape == (1, 38, 14965)
    assert word_boundary_logits.shape == (1, 300, 2)


def test_vllm_alignment_config_is_normalized():
    config_path = (
        Path(__file__).parents[2] / "fixtures" / "cohere_asr_v2_vllm_config.json"
    )
    config = CohereAsrV2Config.from_dict(json.loads(config_path.read_text()))

    assert config.alignment_head_config["word_timestamp_layer"] == 8
    assert config.alignment_head_config["word_boundary_layer"] == 24
    assert config.alignment_head_config["vocab_size"] == 14965
    assert config.alignment_head_config["hidden_size"] == 256


def test_masked_group_norm_zeroes_padding():
    norm = CohereAsrV2MaskedGroupNorm(num_groups=1, num_channels=4)
    hidden_states = torch.randn(1, 4, 3)
    padding_mask = torch.tensor([[[True, True, False]] * 4])

    output = norm(hidden_states, padding_mask=padding_mask)

    assert torch.isfinite(output).all()
    assert torch.equal(output[..., 2], torch.zeros_like(output[..., 2]))
