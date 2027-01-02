# SPDX-License-Identifier: Apache-2.0
"""Step-Audio-2-mini convolution context and checkpoint coverage."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from sglang_omni.models.step_audio2.config import (
    SPEECH_FACTORY,
    TEXT_FACTORY,
    StepAudio2PipelineConfig,
)
from sglang_omni.models.step_audio2.encoder import AudioConfig, AudioTower, MelFrontend
from sglang_omni.models.step_audio2.stages import load_audio_tower


@pytest.fixture
def audio_config() -> AudioConfig:
    return AudioConfig(
        n_mels=128,
        n_audio_ctx=128,
        n_audio_state=16,
        n_audio_head=2,
        n_audio_layer=1,
        n_codebook_size=4096,
        llm_dim=24,
        kernel_size=3,
        adapter_stride=2,
    )


def test_convolution_padding_does_not_become_audio_tokens(
    audio_config: AudioConfig,
) -> None:
    frontend = MelFrontend(audio_config.n_mels)
    encoder = AudioTower(audio_config)
    for samples, expected_tokens in [(16000, 13), (16640, 13), (17120, 14)]:
        features = frontend(torch.zeros(samples))
        embeddings = encoder(features)
        assert embeddings.shape == (1, expected_tokens, audio_config.llm_dim)
        assert embeddings.isfinite().all()


def test_encoder_and_adapter_in_different_shards(
    tmp_path: Path, audio_config: AudioConfig
) -> None:
    tower = AudioTower(audio_config).bfloat16()
    features = torch.randn(1, audio_config.n_mels, 102).bfloat16()
    for index, component in enumerate(("encoder", "adapter")):
        weights = {
            name: tensor
            for name, tensor in tower.state_dict().items()
            if name.startswith(component + ".")
        }
        weights["model.embed_tokens.weight"] = torch.randn(2, 3)
        save_file(weights, tmp_path / f"model-{index}.safetensors")
    loaded = load_audio_tower(tmp_path, audio_config, torch.device("cpu"))
    torch.testing.assert_close(tower(features), loaded(features))


def test_voice_reference_selects_speech_only_when_requested() -> None:
    stages = StepAudio2PipelineConfig(model_path="example").stages
    speech = stages[0].model_dump()
    speech["factory"]["voice_reference"] = "voice.wav"
    configured = StepAudio2PipelineConfig(model_path="example", stages=[speech])
    assert configured.stages[0].factory_path == SPEECH_FACTORY
    assert stages[0].factory_path == TEXT_FACTORY
