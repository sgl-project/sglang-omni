# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from sglang_omni.models.minicpm_o.config import (
    MiniCPMOPipelineConfig,
    MiniCPMOSpeechPipelineConfig,
)
from sglang_omni.models.qwen3_omni.config import Qwen3OmniPipelineConfig
from sglang_omni.models.whisper_asr.config import WhisperASRPipelineConfig
from sglang_omni.models.zonos3.config import Zonos3PipelineConfig


def test_chat_request_capabilities_follow_the_model() -> None:
    minicpm_o = MiniCPMOPipelineConfig(model_path="x")
    qwen3_omni = Qwen3OmniPipelineConfig(model_path="x")
    zonos3 = Zonos3PipelineConfig(model_path="x")

    assert minicpm_o.supports_beam_search() is True
    assert minicpm_o.supports_chat_logprobs() is False
    assert MiniCPMOSpeechPipelineConfig(model_path="x").supports_beam_search() is True
    assert qwen3_omni.supports_beam_search() is False
    assert qwen3_omni.supports_chat_logprobs() is False
    assert WhisperASRPipelineConfig(model_path="x").supports_beam_search() is True
    assert zonos3.supports_beam_search() is False
    assert zonos3.supports_chat_logprobs() is True
