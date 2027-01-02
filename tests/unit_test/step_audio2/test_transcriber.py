# SPDX-License-Identifier: Apache-2.0
"""Step-Audio-2-mini convolution context and checkpoint coverage."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from sglang_omni.models.step_audio2.config import (
    SPEECH_FACTORY,
    TEXT_FACTORY,
    StepAudio2PipelineConfig,
)
from sglang_omni.models.step_audio2.encoder import AudioConfig, AudioTower, MelFrontend
from sglang_omni.models.step_audio2.stages import StepAudio2Executor, load_audio_tower
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.serve.openai_errors import generation_error_status_code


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


@pytest.fixture
def executor(monkeypatch: pytest.MonkeyPatch) -> StepAudio2Executor:
    model = StepAudio2Executor.__new__(StepAudio2Executor)
    model.device = torch.device("cpu")
    model.decoder = Mock()
    model.decoder.config.max_position_embeddings = 4096
    model.decoder.generate.return_value = torch.tensor([[7, 8]])
    model.stop_ids = [8]
    model.tokenizer = Mock()
    model.tokenizer.decode.return_value = "hello"
    model.speech = Mock(sample_rate=24000, return_value=torch.zeros(2400))
    prompt = torch.zeros(1, 2, 4)
    monkeypatch.setattr(model, "text_embeddings", Mock(return_value=prompt))
    monkeypatch.setattr(model, "audio_embeddings", Mock(return_value=prompt))
    return model


def test_streamed_speech_cannot_silently_drop_text(
    executor: StepAudio2Executor,
) -> None:
    """A single waveform result dropped the text from mixed streaming replies."""
    request = OmniRequest(
        inputs=[{"role": "user", "content": "hello"}],
        params={"stream": True},
        metadata={"output_modalities": ["text", "audio"]},
    )
    payload = StagePayload("chat", request, {})
    with pytest.raises(ValueError, match="stream") as error:
        executor(payload)
    assert generation_error_status_code(error.value) == 400
    request.params["stream"] = False
    result = executor(payload).data
    assert result["text"] == "hello" and result["audio_waveform"]


def test_transcription_forwards_repetition_penalty(
    executor: StepAudio2Executor,
) -> None:
    """The transcription endpoint accepted a penalty but generated with 1.0."""
    request = OmniRequest(
        inputs={"audio_bytes": bytes(1600), "content_type": "audio/basic"},
        params={"repetition_penalty": 1.2},
    )
    executor(StagePayload("asr", request, {}))
    assert executor.decoder.generate.call_args.kwargs["repetition_penalty"] == 1.2
