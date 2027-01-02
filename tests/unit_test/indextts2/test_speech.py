# SPDX-License-Identifier: Apache-2.0
"""Check checkpoint discovery and speech API lowering for IndexTTS-2."""

import base64
import io
import wave
from pathlib import Path

import pytest
import torch

from sglang_omni.client import Client
from sglang_omni.config.manager import resolve_config_cls_for_model_path
from sglang_omni.models.indextts2.config import IndexTTS2PipelineConfig
from sglang_omni.models.indextts2.reference import speech_inputs
from sglang_omni.models.indextts2.request import IndexTTS2SpeechRequestValidator
from sglang_omni.proto.request import StagePayload
from sglang_omni.serve.speech_errors import SpeechAPIError

MODEL = "IndexTeam/IndexTTS-2"


def test_checkpoint_resolution(tmp_path: Path) -> None:
    (tmp_path / "qwen0.6bemo4-merge").mkdir()
    for filename in (
        "config.yaml",
        "gpt.pth",
        "s2mel.pth",
        "bpe.model",
        "qwen0.6bemo4-merge/config.json",
    ):
        (tmp_path / filename).touch()
    for model_path in (MODEL, str(tmp_path)):
        assert resolve_config_cls_for_model_path(model_path) is IndexTTS2PipelineConfig


@pytest.fixture
def validator() -> IndexTTS2SpeechRequestValidator:
    pipeline = IndexTTS2PipelineConfig(model_path=MODEL)
    return IndexTTS2SpeechRequestValidator(
        default_model=MODEL,
        required_speech_reference_count=pipeline.required_speech_reference_count,
        supported_speech_fields=pipeline.supported_speech_fields,
    )


def test_untranscribed_reference(validator: IndexTTS2SpeechRequestValidator) -> None:
    reference = io.BytesIO()
    with wave.open(reference, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x40" * 16000)
    request = validator.parse_request(
        {
            "input": "Hello!",
            "ref_audio": "data:audio/wav;base64,"
            + base64.b64encode(reference.getvalue()).decode(),
        }
    )
    lowered = Client.build_omni_request(validator.build_generate_request(request))
    payload = StagePayload(request_id="example", request=lowered, data={})
    text, waveform, sample_rate = speech_inputs(payload)
    assert text == "Hello!"
    assert sample_rate == 16000
    torch.testing.assert_close(waveform, torch.full((16000,), 0.5))


def test_reject_missing_reference(validator: IndexTTS2SpeechRequestValidator) -> None:
    with pytest.raises(SpeechAPIError, match="exactly one"):
        validator.parse_generation_request({"input": "Hello!"})
