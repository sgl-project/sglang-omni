# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from sglang_omni.models.minicpm_o.config import MiniCPMOPipelineConfig
from sglang_omni.models.qwen3_omni.config import Qwen3OmniPipelineConfig
from sglang_omni.models.zonos3.config import Zonos3PipelineConfig


def test_chat_request_capabilities_follow_the_model() -> None:
    minicpm_o = MiniCPMOPipelineConfig(model_path="x")
    qwen3_omni = Qwen3OmniPipelineConfig(model_path="x")
    zonos3 = Zonos3PipelineConfig(model_path="x")

    assert minicpm_o.supports_beam_search() is True
    assert minicpm_o.supports_chat_logprobs() is False
    assert qwen3_omni.supports_beam_search() is False
    assert qwen3_omni.supports_chat_logprobs() is False
    assert zonos3.supports_beam_search() is False
    assert zonos3.supports_chat_logprobs() is True
