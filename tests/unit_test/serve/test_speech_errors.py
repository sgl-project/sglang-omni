# SPDX-License-Identifier: Apache-2.0
"""Speech API error mapping helpers."""

from __future__ import annotations

import pytest

from sglang_omni.admission import QueueFullError
from sglang_omni.serve.speech_errors import speech_generation_error


@pytest.mark.parametrize(
    "exc",
    [QueueFullError(), RuntimeError(QueueFullError.MESSAGE)],
)
def test_speech_generation_error_maps_queue_full_to_503(exc: BaseException) -> None:
    err = speech_generation_error(exc)
    assert err.status_code == 503
    assert QueueFullError.MESSAGE in err.message


@pytest.mark.parametrize(
    "message",
    [
        "Request requires more tokens than the thinker KV cache can hold",
        "Request req-1 exceeds the maximum number of tokens: 8193 > 8192",
        "Request req-1 requires too many SWA KV tokens for decode preallocation",
        "speech input must be nonempty text",
    ],
)
def test_speech_generation_error_maps_context_rejection_to_400(
    message: str,
) -> None:
    err = speech_generation_error(RuntimeError(message))

    assert err.status_code == 400
    assert err.error_type == "BadRequestError"
    assert err.code == 400
    assert err.message == message


def test_speech_generation_error_does_not_match_unrelated_token_message() -> None:
    err = speech_generation_error(
        RuntimeError(
            "kernel assertion: Request req-1 exceeds the maximum number of "
            "tokens: temporary buffer"
        )
    )

    assert err.status_code == 500
    assert err.error_type == "server_error"


@pytest.mark.parametrize(
    ("message", "status", "error_type"),
    [
        ("MiniCPM-o ref_audio must be inline audio bytes", 400, "BadRequestError"),
        (
            "MiniCPM-o speaker reference needs at least 720 samples after resampling to 16 kHz",
            400,
            "BadRequestError",
        ),
        ("Invalid base64 audio data URI", 400, "BadRequestError"),
        ("speech prompt must end at the TTS boundary", 500, "server_error"),
    ],
)
def test_speech_conditioning_errors_preserve_caller_and_model_faults(
    message: str, status: int, error_type: str
) -> None:
    error = speech_generation_error(RuntimeError(message))
    assert error.status_code == status
    assert error.error_type == error_type and error.message == message


@pytest.mark.parametrize("params", [{}, {"nfe": 1}, {"gen_seconds": -1}])
def test_auk_validation_reaches_http_as_bad_request(params, caplog):
    from fastapi.testclient import TestClient

    from sglang_omni.client.client import Client
    from sglang_omni.client.types import ClientError
    from sglang_omni.models.auk.hf_config import AuKRuntimeConfig
    from sglang_omni.models.auk.request_builders import build_auk_state
    from sglang_omni.proto import StagePayload
    from sglang_omni.serve import create_app

    class PreprocessingClient:
        async def speech(self, request, *, request_id, **kwargs):
            payload = StagePayload(
                request_id=request_id,
                request=Client.build_omni_request(request),
                data={},
            )
            try:
                build_auk_state(payload, AuKRuntimeConfig(model_path="unused"))
            except ValueError as error:
                raise ClientError(str(error)) from error
            raise AssertionError("invalid request reached generation")

    client = TestClient(create_app(PreprocessingClient(), model_name="tencent/AuK"))
    response = client.post(
        "/v1/audio/speech",
        json={
            "input": "Hello.",
            "stage_params": {"auk_engine": params},
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "BadRequestError"
    assert "AuK" in response.json()["error"]["message"]
    assert not any(record.exc_info for record in caplog.records)


@pytest.mark.parametrize(
    ("overrides", "speech_enabled", "template", "message", "status"),
    [
        ({}, False, "<|tts_bos|>", "speech pipeline", 400),
        ({"input": "<|tts_bos|>"}, True, "<|tts_bos|>", "no speakable tokens", 400),
        ({}, True, "Hello.", "TTS boundary", 500),
    ],
)
def test_minicpmo_speech_validation_reaches_http(
    overrides, speech_enabled, template, message, status, caplog
) -> None:
    from fastapi.testclient import TestClient
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from sglang_omni.client.client import Client
    from sglang_omni.models.minicpm_o.components.preprocessor import (
        MiniCPMOPreprocessor,
    )
    from sglang_omni.proto import StagePayload
    from sglang_omni.serve.openai_api import create_app

    token_ids = {"Hello.": 0, "<|tts_bos|>": 1, "<|tts_eos|>": 2}
    preprocessor = object.__new__(MiniCPMOPreprocessor)
    preprocessor.speech_enabled = speech_enabled
    preprocessor.tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(token_ids, unk_token="Hello.")),
        chat_template=template,
    )

    class PreprocessingCoordinator:
        async def submit(self, request_id, request):
            payload = StagePayload(request_id=request_id, request=request, data={})
            try:
                await preprocessor.preprocess_request(payload)
            except ValueError as error:
                raise QueueFullError.from_message(str(error)) from error
            raise AssertionError("invalid request reached generation")

        async def stream(self, request_id, request):
            yield await self.submit(request_id, request)

        async def abort(self, request_id) -> bool:
            return False

    http = TestClient(
        create_app(
            Client(PreprocessingCoordinator()), model_name="openbmb/MiniCPM-o-4_5"
        )
    )
    response = http.post("/v1/audio/speech", json={"input": "Hello.", **overrides})
    error = response.json()["error"]
    assert response.status_code == status
    assert error["type"] == ("BadRequestError" if status == 400 else "server_error")
    assert error["code"] == (400 if status == 400 else None)
    assert message in error["message"]
    assert any(record.exc_info for record in caplog.records) == (status == 500)


@pytest.mark.parametrize(
    ("overrides", "expected_content_type"),
    [
        ({"stream": True, "response_format": "wav"}, "audio/wav"),
        ({"stream_format": "sse"}, "text/event-stream"),
    ],
)
def test_minicpmo_speech_streaming_reaches_http(
    overrides: dict[str, object], expected_content_type: str
) -> None:
    from fastapi.testclient import TestClient
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from sglang_omni.client.client import Client
    from sglang_omni.models.minicpm_o.components.preprocessor import (
        MiniCPMOPreprocessor,
    )
    from sglang_omni.proto import CompleteMessage, StagePayload, StreamMessage
    from sglang_omni.serve.openai_api import create_app

    token_ids = {"Hello.": 0, "<|tts_bos|>": 1, "<|tts_eos|>": 2}
    preprocessor = object.__new__(MiniCPMOPreprocessor)
    preprocessor.speech_enabled = True
    preprocessor.tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(token_ids, unk_token="Hello.")),
        chat_template="<|tts_bos|>",
    )

    class StreamingCoordinator:
        async def stream(self, request_id, request):
            payload = StagePayload(request_id=request_id, request=request, data={})
            await preprocessor.preprocess_request(payload)
            yield StreamMessage(
                request_id=request_id,
                from_stage="code2wav",
                chunk={"audio_data": [0.0] * 480, "sample_rate": 24000},
                modality="audio",
            )
            yield CompleteMessage(
                request_id=request_id,
                from_stage="code2wav",
                success=True,
                result={
                    "type": "audio_stream_done",
                    "finish_reason": "stop",
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "speech_input_tokens": 1,
                    "speech_output_tokens": 1,
                },
            )

        async def abort(self, request_id) -> bool:
            return False

    http = TestClient(
        create_app(Client(StreamingCoordinator()), model_name="openbmb/MiniCPM-o-4_5")
    )
    response = http.post("/v1/audio/speech", json={"input": "Hello.", **overrides})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(expected_content_type)
    assert len(response.content) > 0
