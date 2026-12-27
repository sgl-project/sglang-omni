# SPDX-License-Identifier: Apache-2.0
"""Speech reference grouping at the Zonos3 API boundary."""

import base64
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sglang_omni.models.zonos3.config import Zonos3PipelineConfig
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.speech_errors import SpeechAPIError
from sglang_omni.serve.speech_service import SpeechRequestValidator
from sglang_omni.utils.imports import import_string
from tests.unit_test.fixtures.speech_fakes import FixedSpeechClient

REFERENCE_AUDIO = base64.b64encode(b"RIFF").decode()


@pytest.fixture
def chat_service(tmp_path: Path) -> SpeechRequestValidator:
    model_directory = tmp_path / "lm" / "zonos3"
    model_directory.mkdir(parents=True)
    (model_directory / "params.json").write_text('{"model": {"chat_format": "v1"}}')
    with patch("torch.cuda.is_available", return_value=False):
        pipeline = Zonos3PipelineConfig(model_path=str(tmp_path))
    factory = pipeline.speech_request_validator_factory
    validator = import_string(factory) if factory else SpeechRequestValidator
    assert isinstance(validator, type) and issubclass(validator, SpeechRequestValidator)
    return validator(default_model="tts")


def test_grouped_speech_references(chat_service: SpeechRequestValidator) -> None:
    """Two clips of the same voice reached the prompt as different speakers."""
    references = [
        {"data": REFERENCE_AUDIO, "speaker": 1},
        {"data": REFERENCE_AUDIO, "speaker": 1},
        {"data": REFERENCE_AUDIO},
    ]
    prepared = chat_service.parse_generation_request(
        {"input": "Hello", "references": references}
    )
    first, second, third = prepared.reference_descriptors
    assert first["speaker"] == second["speaker"] == 1
    assert "speaker" not in third


def test_batch_speaker_override(chat_service: SpeechRequestValidator) -> None:
    """Batch defaults and item overrides lost their speaker numbers during merging."""
    batch = chat_service.parse_batch_request(
        {
            "references": [{"data": REFERENCE_AUDIO, "speaker": 16}],
            "items": [
                {"input": "First"},
                {
                    "input": "Second",
                    "references": [{"data": REFERENCE_AUDIO, "speaker": 2}],
                },
            ],
        }
    )
    for index, speaker in enumerate([16, 2]):
        request = chat_service.build_batch_item_request(
            batch, batch.items[index], index=index
        )
        prepared = chat_service.prepare_generation_request(request)
        assert prepared.reference_descriptors[0]["speaker"] == speaker


def test_websocket_speaker_reference(chat_service: SpeechRequestValidator) -> None:
    """Converting a session config to a sentence lost its reference speaker."""
    backend = FixedSpeechClient(np.zeros(160, dtype=np.float32))
    client = TestClient(
        create_app(
            backend, model_name="tts", speech_request_validator_cls=type(chat_service)
        )
    )
    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(
            {
                "type": "session.config",
                "stream_audio": False,
                "response_format": "pcm",
                "references": [{"data": REFERENCE_AUDIO, "speaker": 5}],
            }
        )
        assert websocket.receive_json()["type"] == "session.configured"
        websocket.send_json({"type": "input.text", "text": "Hello."})
        assert websocket.receive_json()["type"] == "audio.start"
        assert websocket.receive_bytes()
        assert websocket.receive_json()["type"] == "audio.done"
    prompt = backend.requests[0].prompt
    assert isinstance(prompt, dict)
    assert prompt["references"][0]["speaker"] == 5


@pytest.mark.parametrize("speaker", [True, "1", 1.0, 0, 17])
def test_invalid_reference_speaker(
    chat_service: SpeechRequestValidator, speaker: bool | str | float | int
) -> None:
    """Invalid speaker numbers silently fell back to positional assignment."""
    with pytest.raises(SpeechAPIError, match=r"references\.0\.speaker"):
        chat_service.parse_raw_request(
            {"input": "Hello", "references": [{"speaker": speaker}]}
        )
