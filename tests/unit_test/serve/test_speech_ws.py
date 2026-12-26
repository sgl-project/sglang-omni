from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect, WebSocketState

from sglang_omni.client import GenerateChunk
from sglang_omni.client.audio import encode_audio, encode_pcm
from sglang_omni.client.client import Client
from sglang_omni.client.types import GenerateRequest, SpeechResult
from sglang_omni.config import CustomVoiceConfig
from sglang_omni.models.firered_tts3.speech_validation import (
    FireRedTTS3SpeechRequestValidator,
)
from sglang_omni.models.minicpm_o.speech_validation import MiniCPMOSpeechValidator
from sglang_omni.serve import create_app
from sglang_omni.serve import speech_ws as speech_ws_module
from sglang_omni.serve.protocol import SpeechStreamSessionConfig
from sglang_omni.serve.speech_errors import SpeechAPIError
from sglang_omni.serve.speech_service import (
    MAX_SPEECH_INPUT_CHARS,
    SpeechRequestValidator,
)
from sglang_omni.serve.speech_ws import (
    MAX_BUFFERED_RECEIVE_MESSAGES_DURING_GENERATION,
    MAX_TEXT_MESSAGE_BYTES,
    SpeechWebSocketSession,
)
from tests.unit_test.fixtures.speech_fakes import FixedSpeechClient

# SPDX-License-Identifier: Apache-2.0


CONTEXT_LENGTH_ERROR = (
    "Requested token count exceeds the model's maximum context length"
)


class StreamingSpeechClient:
    def __init__(self, *, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self.generated_prompts: list[str] = []
        self.speech_prompts: list[str] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def generate(self, request: Any, request_id: str | None = None):
        self.generated_prompts.append(request.prompt)
        yield GenerateChunk(
            request_id=request_id or "speech-ws",
            modality="audio",
            audio_data=[0.0, 0.1, -0.1, 0.0],
            sample_rate=self.sample_rate,
            finish_reason="stop",
        )

    async def speech(
        self,
        request: Any,
        *,
        request_id: str,
        response_format: str = "wav",
        output_sample_rate: int | None = None,
        speed: float = 1.0,
        allow_format_fallback: bool = True,
    ) -> SpeechResult:
        del request_id, speed, allow_format_fallback
        self.speech_prompts.append(request.prompt)
        return SpeechResult(
            audio_bytes=b"RIFF",
            mime_type=f"audio/{response_format}",
            format=response_format,
            sample_rate=self.sample_rate,
        )

    async def abort(self, request_id: str) -> None:
        del request_id


class BlockingStreamingSpeechClient:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.aborted: list[str] = []

    async def generate(self, request: Any, request_id: str | None = None):
        del request
        self.started.set()
        await asyncio.Future()
        yield GenerateChunk(request_id=request_id or "speech-ws")

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class BlockingSpeechClient:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.aborted: list[str] = []

    async def speech(
        self,
        request: Any,
        *,
        request_id: str,
        response_format: str = "wav",
        output_sample_rate: int | None = None,
        speed: float = 1.0,
        allow_format_fallback: bool = True,
    ) -> SpeechResult:
        del request, request_id, response_format, speed, allow_format_fallback
        self.started.set()
        await asyncio.Future()
        return SpeechResult(audio_bytes=b"", mime_type="audio/wav", format="wav")

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class ReleasableSpeechClient:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.aborted: list[str] = []

    async def speech(
        self,
        request: Any,
        *,
        request_id: str,
        response_format: str = "wav",
        output_sample_rate: int | None = None,
        speed: float = 1.0,
        allow_format_fallback: bool = True,
    ) -> SpeechResult:
        del request, request_id, response_format, speed, allow_format_fallback
        self.started.set()
        await self.release.wait()
        return SpeechResult(audio_bytes=b"RIFF", mime_type="audio/wav", format="wav")

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class TwoChunkStreamingSpeechClient:
    def __init__(self) -> None:
        self.aborted: list[str] = []

    async def generate(self, request: Any, request_id: str | None = None):
        del request
        yield GenerateChunk(
            request_id=request_id or "speech-ws",
            modality="audio",
            audio_data=[0.0, 0.1, -0.1, 0.0],
            sample_rate=24000,
        )
        yield GenerateChunk(
            request_id=request_id or "speech-ws",
            modality="audio",
            audio_data=[0.0, 0.0],
            sample_rate=24000,
            finish_reason="stop",
        )

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class PausingStreamingSpeechClient:
    def __init__(self) -> None:
        self.aborted: list[str] = []

    async def generate(self, request: Any, request_id: str | None = None):
        del request
        yield GenerateChunk(
            request_id=request_id or "speech-ws",
            modality="audio",
            audio_data=[0.0, 0.1, -0.1, 0.0],
            sample_rate=24000,
        )
        await asyncio.Future()
        yield GenerateChunk(request_id=request_id or "speech-ws")

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class InvalidAudioStreamingSpeechClient:
    def __init__(self) -> None:
        self.aborted: list[str] = []

    async def generate(self, request: Any, request_id: str | None = None):
        del request
        yield GenerateChunk(
            request_id=request_id or "speech-ws",
            modality="audio",
            audio_data=object(),
            sample_rate=24000,
        )

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class ContextRejectingStreamingSpeechClient:
    def __init__(self) -> None:
        self.aborted: list[str] = []

    async def generate(self, request: Any, request_id: str | None = None):
        del request, request_id
        raise RuntimeError(CONTEXT_LENGTH_ERROR)
        yield

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class CountingSpeechRequestValidator(SpeechRequestValidator):
    def __init__(self) -> None:
        super().__init__(default_model="tts")
        self.prepare_count = 0

    def prepare_generation_request(self, request: Any) -> Any:
        self.prepare_count += 1
        return super().prepare_generation_request(request)


class CompletedSpeechClient:
    def __init__(self) -> None:
        self.aborted: list[str] = []

    async def speech(
        self,
        request: Any,
        *,
        request_id: str,
        response_format: str = "wav",
        output_sample_rate: int | None = None,
        speed: float = 1.0,
        allow_format_fallback: bool = True,
    ) -> SpeechResult:
        del request, request_id, response_format, speed, allow_format_fallback
        return SpeechResult(audio_bytes=b"RIFF", mime_type="audio/wav", format="wav")

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


def session_config(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": "session.config",
        "model": "tts",
        "voice": "default",
    }
    payload.update(overrides)
    return payload


class RecordingWebSocket:
    def __init__(
        self,
        *,
        fail_bytes: bool = False,
        receive_messages: list[dict[str, Any]] | None = None,
        receive_after_bytes: int = 0,
    ) -> None:
        self.fail_bytes = fail_bytes
        self.receive_messages = list(receive_messages or [])
        self.receive_after_bytes = receive_after_bytes
        self.application_state = WebSocketState.CONNECTED
        self.client_state = WebSocketState.CONNECTED
        self.close_count = 0
        self.sent_text: list[dict[str, Any]] = []
        self.sent_bytes: list[bytes] = []

    async def send_text(self, payload: str) -> None:
        self.sent_text.append(json.loads(payload))

    async def send_bytes(self, payload: bytes) -> None:
        if self.fail_bytes:
            self.application_state = WebSocketState.DISCONNECTED
            self.client_state = WebSocketState.DISCONNECTED
            raise RuntimeError("client disconnected")
        self.sent_bytes.append(payload)

    async def receive(self) -> dict[str, Any]:
        while self.receive_after_bytes > len(self.sent_bytes):
            await asyncio.sleep(0)
        if self.receive_messages:
            message = self.receive_messages.pop(0)
            if message.get("type") == "websocket.disconnect":
                self.application_state = WebSocketState.DISCONNECTED
                self.client_state = WebSocketState.DISCONNECTED
            return message
        await asyncio.Future()
        raise AssertionError("unreachable")

    async def close(self) -> None:
        self.close_count += 1
        self.application_state = WebSocketState.DISCONNECTED
        self.client_state = WebSocketState.DISCONNECTED


def test_speech_websocket_streams_sentences_as_binary_frames() -> None:
    client_impl = StreamingSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(
            {
                "type": "session.config",
                "session": {
                    "response_format": "pcm",
                    "stream_audio": True,
                    "split_granularity": "sentence",
                },
            }
        )
        configured = websocket.receive_json()
        assert configured["type"] == "session.configured"

        websocket.send_json({"type": "input.text", "text": "Hello. Second"})
        first_start = websocket.receive_json()
        first_audio = websocket.receive_bytes()
        first_done = websocket.receive_json()

        assert first_start["type"] == "audio.start"
        assert first_start["sentence_text"] == "Hello."
        assert first_audio
        assert first_done["type"] == "audio.done"
        assert first_done["error"] is False

        websocket.send_json({"type": "input.done"})
        second_start = websocket.receive_json()
        second_audio = websocket.receive_bytes()
        second_done = websocket.receive_json()
        session_done = websocket.receive_json()

        assert second_start["sentence_text"] == "Second"
        assert second_audio
        assert second_done["error"] is False
        assert session_done["type"] == "session.done"
        assert session_done["total_sentences"] == 2

    assert client_impl.generated_prompts == ["Hello.", "Second"]


def test_speech_websocket_commit_flushes_segments_without_closing() -> None:
    client_impl = StreamingSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(session_config(response_format="pcm", stream_audio=True))
        assert websocket.receive_json()["type"] == "session.configured"

        websocket.send_json({"type": "input.text", "text": "First segment."})
        websocket.send_json({"type": "input.commit"})
        assert websocket.receive_json()["type"] == "audio.start"
        assert websocket.receive_bytes()
        assert websocket.receive_json()["type"] == "audio.done"
        first_commit = websocket.receive_json()

        assert first_commit["type"] == "input.committed"
        assert first_commit["segment_index"] == 0
        assert first_commit["segment_sentences"] == 1
        assert first_commit["total_sentences"] == 1

        websocket.send_json({"type": "input.text", "text": "Second segment"})
        websocket.send_json({"type": "input.commit"})
        assert websocket.receive_json()["type"] == "audio.start"
        assert websocket.receive_bytes()
        assert websocket.receive_json()["type"] == "audio.done"
        second_commit = websocket.receive_json()

        assert second_commit["type"] == "input.committed"
        assert second_commit["segment_index"] == 1
        assert second_commit["segment_sentences"] == 1
        assert second_commit["total_sentences"] == 2

        websocket.send_json({"type": "input.commit"})
        empty_commit = websocket.receive_json()
        assert empty_commit["type"] == "input.committed"
        assert empty_commit["segment_index"] == 2
        assert empty_commit["segment_sentences"] == 0
        assert empty_commit["total_sentences"] == 2

        websocket.send_json({"type": "input.done"})
        session_done = websocket.receive_json()
        assert session_done["type"] == "session.done"
        assert session_done["total_sentences"] == 2

    assert client_impl.generated_prompts == ["First segment.", "Second segment"]


@pytest.mark.asyncio
async def test_custom_voice_websocket_uses_shared_config() -> None:
    config = CustomVoiceConfig(speakers=("speaker",), task_type="CustomVoice")
    service = SpeechRequestValidator(default_model="tts", custom_voice_config=config)
    client = StreamingSpeechClient()
    session = SpeechWebSocketSession(
        RecordingWebSocket(), client=client, speech_service=service
    )
    with pytest.raises(SpeechAPIError) as exc:
        await session.parse_config(
            {
                "type": "session.config",
                "response_format": "pcm",
                "voice": "missing",
            }
        )
    assert exc.value.param == "voice"
    config = await session.parse_config(
        {
            "type": "session.config",
            "response_format": "pcm",
            "speaker": "SPEAKER",
        }
    )
    assert config.voice == "SPEAKER"
    assert config.task_type is None
    assert session.config_prepared_request.reference_descriptors == []
    assert not client.generated_prompts and not client.speech_prompts


def test_speech_websocket_config_uses_served_model_and_default_voice() -> None:
    async def run() -> None:
        speech_service = SpeechRequestValidator(default_model="served-model")
        session = SpeechWebSocketSession(
            RecordingWebSocket(),
            client=StreamingSpeechClient(),
            speech_service=speech_service,
        )

        config = await session.parse_config(
            {"type": "session.config", "response_format": "pcm"}
        )
        prepared = session.config_prepared_request

        assert config.model is None
        assert config.voice == "default"
        assert prepared is not None
        generate_request = speech_service.build_generate_request(
            prepared.request,
            validate=False,
            reference_descriptors=prepared.reference_descriptors,
        )
        assert generate_request.model == "served-model"
        assert isinstance(generate_request.metadata["tts_params"], dict)
        assert generate_request.metadata["tts_params"]["voice"] == "default"

    asyncio.run(run())


@pytest.mark.asyncio
async def test_websocket_preserves_voxcpm_sentence_controls() -> None:
    """Session parsing silently discarded generation controls accepted by HTTP."""
    service = SpeechRequestValidator(default_model="voxcpm2")
    session = SpeechWebSocketSession(
        RecordingWebSocket(), client=StreamingSpeechClient(), speech_service=service
    )
    controls = dict(
        cfg_value=0, inference_timesteps=4, min_len=0, streaming_prefix_len=2
    )
    config = await session.parse_config(session_config(**controls))
    request = session.speech_request_from_config(config, "Hello.", stream=True)
    generation = service.build_generate_request(request)
    assert controls.items() <= generation.metadata["tts_params"].items()


WS_SUPPORTED_SPEECH_FIELDS = frozenset(
    {"model", "voice", "response_format", "stream_audio", "split_granularity"}
)


@pytest.mark.parametrize(
    ("fields", "path"),
    [
        ({"input": "not a session field"}, "input"),
        ({"seed": 0}, "seed"),
    ],
)
def test_supported_speech_fields_refuse_session_config_fields(
    fields: dict[str, object], path: str
) -> None:
    client = TestClient(
        create_app(
            StreamingSpeechClient(),
            model_name="tts",
            supported_speech_fields=WS_SUPPORTED_SPEECH_FIELDS,
        )
    )

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(session_config(response_format="pcm", **fields))
        event = websocket.receive_json()

    assert event["type"] == "error"
    assert event["param"] == path


@pytest.mark.parametrize(
    ("outer_fields", "path"),
    [
        ({"infill": None}, "infill"),
        ({"response_format": "pcm"}, "response_format"),
    ],
    ids=["unknown-null", "misplaced-config-field"],
)
def test_supported_speech_fields_refuse_fields_beside_a_nested_session(
    outer_fields: dict[str, object], path: str
) -> None:
    client = TestClient(
        create_app(
            StreamingSpeechClient(),
            model_name="tts",
            supported_speech_fields=WS_SUPPORTED_SPEECH_FIELDS,
        )
    )

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(
            {
                "type": "session.config",
                "session": {"response_format": "pcm"},
                **outer_fields,
            }
        )
        event = websocket.receive_json()

    assert event["type"] == "error"
    assert event["param"] == path


@pytest.mark.parametrize(
    "message",
    [
        {"type": "session.config", "session": {"response_format": "pcm"}},
        {"type": "session.config", "session": None, "response_format": "pcm"},
        session_config(response_format="pcm"),
    ],
    ids=["nested", "flat-with-null-session", "flat"],
)
def test_supported_speech_fields_accept_nested_and_flat_session_configs(
    message: dict[str, object],
) -> None:
    client = TestClient(
        create_app(
            StreamingSpeechClient(),
            model_name="tts",
            supported_speech_fields=WS_SUPPORTED_SPEECH_FIELDS,
        )
    )

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(message)
        assert websocket.receive_json()["type"] == "session.configured"


def test_session_config_without_a_supported_set_ignores_fields_beside_a_session() -> (
    None
):
    client = TestClient(create_app(StreamingSpeechClient(), model_name="tts"))

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(
            {
                "type": "session.config",
                "session": {"response_format": "pcm"},
                "infill": None,
                "seed": 0,
            }
        )
        assert websocket.receive_json()["type"] == "session.configured"


def test_supported_speech_fields_check_only_what_the_client_sent() -> None:
    """Each sentence request carries input, stream and speed, which the client
    never sent, so the supported set need not list them."""
    client = TestClient(
        create_app(
            StreamingSpeechClient(),
            model_name="tts",
            supported_speech_fields=WS_SUPPORTED_SPEECH_FIELDS,
        )
    )

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(session_config(response_format="pcm", stream_audio=True))
        assert websocket.receive_json()["type"] == "session.configured"
        websocket.send_json({"type": "input.text", "text": "Hello."})
        websocket.send_json({"type": "input.done"})
        assert websocket.receive_json()["type"] == "audio.start"
        assert websocket.receive_bytes()
        assert websocket.receive_json()["error"] is False
        assert websocket.receive_json()["type"] == "session.done"


def test_speech_websocket_rejects_missing_initial_config() -> None:
    client = TestClient(create_app(StreamingSpeechClient(), model_name="tts"))

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json({"type": "input.text", "text": "hello"})
        event = websocket.receive_json()

    assert event["type"] == "error"
    assert event["param"] == "type"


def test_speech_websocket_rejects_binary_client_frames() -> None:
    client = TestClient(create_app(StreamingSpeechClient(), model_name="tts"))

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(session_config(response_format="pcm"))
        assert websocket.receive_json()["type"] == "session.configured"

        websocket.send_bytes(b"not-json-text")
        event = websocket.receive_json()
        assert event["type"] == "error"
        assert "text frames" in event["message"]

        websocket.send_json({"type": "input.done"})
        assert websocket.receive_json()["type"] == "session.done"


def test_speech_websocket_supports_non_streaming_sentence_frames() -> None:
    client_impl = StreamingSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(
            {
                "type": "session.config",
                "model": "tts",
                "voice": "default",
                "response_format": "wav",
                "stream_audio": False,
            }
        )
        assert websocket.receive_json()["type"] == "session.configured"

        websocket.send_json({"type": "input.text", "text": "Hello."})
        assert websocket.receive_json()["type"] == "audio.start"
        assert websocket.receive_bytes() == b"RIFF"
        assert websocket.receive_json()["type"] == "audio.done"
        websocket.send_json({"type": "input.done"})
        assert websocket.receive_json()["type"] == "session.done"

    assert client_impl.speech_prompts == ["Hello."]


def test_speech_websocket_stream_audio_defaults_to_non_streaming() -> None:
    client_impl = StreamingSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(session_config(response_format="wav"))
        configured = websocket.receive_json()
        assert configured["type"] == "session.configured"
        assert configured["stream_audio"] is False

        websocket.send_json({"type": "input.text", "text": "Hello."})
        assert websocket.receive_json()["type"] == "audio.start"
        assert websocket.receive_bytes() == b"RIFF"
        assert websocket.receive_json()["type"] == "audio.done"

    assert client_impl.speech_prompts == ["Hello."]


def test_speech_websocket_unknown_message_type_is_recoverable() -> None:
    client = TestClient(create_app(StreamingSpeechClient(), model_name="tts"))

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(session_config(response_format="pcm"))
        assert websocket.receive_json()["type"] == "session.configured"
        websocket.send_json({"type": "unexpected"})
        event = websocket.receive_json()
        assert event["type"] == "error"
        assert event["param"] == "type"
        websocket.send_json({"type": "input.done"})
        assert websocket.receive_json()["type"] == "session.done"


@pytest.mark.parametrize(
    ("field_name", "value"),
    [("stream_audio", "true"), ("speed", "1.2")],
)
def test_speech_websocket_rejects_stringified_config_types(
    field_name: str, value: str
) -> None:
    client = TestClient(create_app(StreamingSpeechClient(), model_name="tts"))

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(
            {
                "type": "session.config",
                "model": "tts",
                "voice": "default",
                field_name: value,
                "response_format": "pcm",
            }
        )
        event = websocket.receive_json()

    assert event["type"] == "error"
    assert event["param"] == field_name


@pytest.mark.parametrize(
    ("field_name", "value"),
    [("token_count", 0), ("duration_tokens", 0)],
)
def test_speech_websocket_rejects_non_positive_duration_fields(
    field_name: str, value: int
) -> None:
    client = TestClient(create_app(StreamingSpeechClient(), model_name="tts"))

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(
            {
                "type": "session.config",
                "model": "tts",
                "voice": "default",
                field_name: value,
                "response_format": "pcm",
            }
        )
        event = websocket.receive_json()

    assert event["type"] == "error"
    assert event["param"] == field_name


def test_speech_websocket_streaming_accepts_speed() -> None:
    client = TestClient(create_app(StreamingSpeechClient(), model_name="tts"))

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(
            {
                "type": "session.config",
                "model": "tts",
                "voice": "default",
                "stream_audio": True,
                "response_format": "pcm",
                "speed": 1.1,
            }
        )
        configured = websocket.receive_json()
        assert configured["type"] == "session.configured"


@pytest.mark.asyncio
@pytest.mark.parametrize("is_streaming_audio", [True, False])
@pytest.mark.parametrize("is_native_speed", [True, False])
async def test_speech_websocket_encodes_native_speed_only_once(
    monkeypatch: pytest.MonkeyPatch, is_streaming_audio: bool, is_native_speed: bool
) -> None:
    """Native acoustic editing must not be slowed again in either output path."""
    client = Client(coordinator=Mock())
    waveform = np.linspace(-0.5, 0.5, 24000, dtype=np.float32)

    async def generate(
        request: GenerateRequest, request_id: str | None = None
    ) -> AsyncIterator[GenerateChunk]:
        yield GenerateChunk(
            request_id=request_id or "speech-ws",
            modality="audio",
            audio_data=waveform,
            sample_rate=24000,
            finish_reason="stop",
        )

    monkeypatch.setattr(client, "generate", generate)
    validator_type = (
        FireRedTTS3SpeechRequestValidator if is_native_speed else SpeechRequestValidator
    )
    websocket = RecordingWebSocket()
    session = SpeechWebSocketSession(
        websocket, client=client, speech_service=validator_type(default_model="tts")
    )
    session.config = SpeechStreamSessionConfig(
        model="tts", response_format="pcm", stream_audio=is_streaming_audio, speed=0.8
    )
    if is_streaming_audio:
        await session.stream_sentence_audio(
            "Hello.", request_id="speech-ws", sentence_index=0
        )
    else:
        await session.send_sentence_audio(
            "Hello.", request_id="speech-ws", sentence_index=0
        )
    sample_count = sum(len(chunk) for chunk in websocket.sent_bytes) // 2
    assert sample_count == (24000 if is_native_speed else 30000)


def test_speech_websocket_default_config_leaves_sampling_fields_unset() -> None:
    async def run() -> None:
        speech_service = SpeechRequestValidator(default_model="tts")
        websocket = RecordingWebSocket()
        session = SpeechWebSocketSession(
            websocket,
            client=StreamingSpeechClient(),
            speech_service=speech_service,
        )

        session.config = await session.parse_config(
            {
                "type": "session.config",
                "model": "tts",
                "voice": "default",
                "stream_audio": True,
                "response_format": "pcm",
            }
        )
        request = session.speech_request_from_config(sentence="Hello.", stream=True)
        gen_req = speech_service.build_generate_request(
            request,
            validate=False,
            reference_descriptors=session.config_reference_descriptors(),
            uploaded_voice=session.config_uploaded_voice(),
        )

        params = Client.build_omni_request(gen_req).params
        assert not {
            "temperature",
            "top_p",
            "top_k",
            "repetition_penalty",
            "seed",
        } & set(params)

    asyncio.run(run())


def test_speech_websocket_teardown_skips_close_after_application_close() -> None:
    async def run() -> None:
        websocket = RecordingWebSocket()
        websocket.application_state = WebSocketState.DISCONNECTED
        websocket.client_state = WebSocketState.CONNECTED
        session = SpeechWebSocketSession(
            websocket,
            client=CompletedSpeechClient(),
            speech_service=SpeechRequestValidator(default_model="tts"),
        )

        await session.teardown()

        assert session.closed is True
        assert websocket.close_count == 0

    asyncio.run(run())


def test_speech_websocket_passes_the_set_sampling_fields() -> None:
    async def run() -> None:
        speech_service = SpeechRequestValidator(default_model="tts")
        websocket = RecordingWebSocket()
        session = SpeechWebSocketSession(
            websocket,
            client=StreamingSpeechClient(),
            speech_service=speech_service,
        )

        session.config = await session.parse_config(
            {
                "type": "session.config",
                "model": "tts",
                "voice": "default",
                "stream_audio": True,
                "response_format": "pcm",
                "temperature": 0.7,
                "top_k": 20,
                "prepend_silence": False,
                "condition_buckets": {"loudness": 3},
                "condition_values": {"fmax": 6000.0},
            }
        )
        request = session.speech_request_from_config(sentence="Hello.", stream=True)
        gen_req = speech_service.build_generate_request(
            request,
            validate=False,
            reference_descriptors=session.config_reference_descriptors(),
            uploaded_voice=session.config_uploaded_voice(),
        )

        params = Client.build_omni_request(gen_req).params
        assert params["temperature"] == 0.7
        assert params["top_k"] == 20
        assert not {"top_p", "repetition_penalty", "seed"} & set(params)
        # The session config once dropped the prompt fields.
        tts_params = gen_req.metadata["tts_params"]
        assert tts_params["prepend_silence"] is False
        assert tts_params["condition_buckets"] == {"loudness": 3}
        assert tts_params["condition_values"] == {"fmax": 6000.0}

    asyncio.run(run())


def test_speech_websocket_rejects_oversized_sentence_before_generation() -> None:
    client_impl = StreamingSpeechClient()
    client = TestClient(create_app(client_impl, model_name="tts"))

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(session_config(response_format="pcm"))
        assert websocket.receive_json()["type"] == "session.configured"
        websocket.send_json(
            {
                "type": "input.text",
                "text": "x" * (MAX_SPEECH_INPUT_CHARS + 1) + ".",
            }
        )
        error = websocket.receive_json()
        done = websocket.receive_json()

    assert error["type"] == "error"
    assert error["param"] == "input"
    assert done["type"] == "audio.done"
    assert done["error"] is True
    assert client_impl.generated_prompts == []


def test_speech_websocket_stream_start_uses_chunk_sample_rate() -> None:
    client = TestClient(
        create_app(StreamingSpeechClient(sample_rate=44100), model_name="tts")
    )

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(
            {
                "type": "session.config",
                "model": "tts",
                "voice": "default",
                "stream_audio": True,
                "response_format": "pcm",
            }
        )
        assert websocket.receive_json()["type"] == "session.configured"
        websocket.send_json({"type": "input.text", "text": "Hello."})
        start = websocket.receive_json()

    assert start["type"] == "audio.start"
    assert start["sample_rate"] == 44100


def test_speech_websocket_non_streaming_start_uses_result_sample_rate() -> None:
    client = TestClient(
        create_app(StreamingSpeechClient(sample_rate=44100), model_name="tts")
    )

    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(session_config(response_format="pcm"))
        assert websocket.receive_json()["type"] == "session.configured"
        websocket.send_json({"type": "input.text", "text": "Hello."})
        start = websocket.receive_json()

    assert start["type"] == "audio.start"
    assert start["sample_rate"] == 44100


def test_speech_websocket_parent_cancellation_cleans_generation_tasks() -> None:
    async def run() -> None:
        client_impl = BlockingStreamingSpeechClient()
        websocket = RecordingWebSocket()
        session = SpeechWebSocketSession(
            websocket,
            client=client_impl,
            speech_service=SpeechRequestValidator(default_model="tts"),
        )
        session.config = SpeechStreamSessionConfig(stream_audio=True)
        before_tasks = asyncio.all_tasks()

        task = asyncio.create_task(session.generate_sentence("Hello."))
        await client_impl.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)

        leaked_tasks = [
            pending_task
            for pending_task in asyncio.all_tasks()
            if pending_task not in before_tasks and not pending_task.done()
        ]
        assert leaked_tasks == []
        assert client_impl.aborted == [f"{session.session_id}-0"]
        assert session.active_request_id is None

    asyncio.run(run())


def test_speech_websocket_send_failure_aborts_active_stream() -> None:
    async def run() -> None:
        client_impl = TwoChunkStreamingSpeechClient()
        websocket = RecordingWebSocket(fail_bytes=True)
        session = SpeechWebSocketSession(
            websocket,
            client=client_impl,
            speech_service=SpeechRequestValidator(default_model="tts"),
        )
        session.config = SpeechStreamSessionConfig(stream_audio=True)

        with pytest.raises(WebSocketDisconnect):
            await session.generate_sentence("Hello.")

        assert client_impl.aborted == [f"{session.session_id}-0"]
        assert session.active_request_id is None

    asyncio.run(run())


def test_speech_websocket_stream_exception_aborts_active_request() -> None:
    async def run() -> None:
        client_impl = InvalidAudioStreamingSpeechClient()
        websocket = RecordingWebSocket()
        session = SpeechWebSocketSession(
            websocket,
            client=client_impl,
            speech_service=SpeechRequestValidator(default_model="tts"),
        )
        session.config = SpeechStreamSessionConfig(stream_audio=True)

        await session.generate_sentence("Hello.")

        assert client_impl.aborted == [f"{session.session_id}-0"]
        assert websocket.sent_text[-2]["type"] == "error"
        assert websocket.sent_text[-1]["type"] == "audio.done"
        assert websocket.sent_text[-1]["error"] is True
        assert session.active_request_id is None

    asyncio.run(run())


def test_speech_websocket_context_rejection_is_bad_request() -> None:
    async def run() -> None:
        client_impl = ContextRejectingStreamingSpeechClient()
        websocket = RecordingWebSocket()
        session = SpeechWebSocketSession(
            websocket,
            client=client_impl,
            speech_service=SpeechRequestValidator(default_model="tts"),
        )
        session.config = SpeechStreamSessionConfig(stream_audio=True)

        await session.generate_sentence("Hello.")

        error = websocket.sent_text[-2]
        assert error == {
            "type": "error",
            "message": CONTEXT_LENGTH_ERROR,
            "error_type": "BadRequestError",
            "code": 400,
        }
        assert client_impl.aborted == [f"{session.session_id}-0"]

    asyncio.run(run())


def test_speech_websocket_client_disconnect_skips_error_and_done_sends() -> None:
    async def run() -> None:
        client_impl = InvalidAudioStreamingSpeechClient()
        websocket = RecordingWebSocket()
        websocket.client_state = WebSocketState.DISCONNECTED
        session = SpeechWebSocketSession(
            websocket,
            client=client_impl,
            speech_service=SpeechRequestValidator(default_model="tts"),
        )
        session.config = SpeechStreamSessionConfig(stream_audio=True)

        await session.generate_sentence("Hello.")

        assert client_impl.aborted == [f"{session.session_id}-0"]
        assert websocket.sent_text == []
        assert session.active_request_id is None

    asyncio.run(run())


def test_speech_websocket_completed_send_failure_does_not_abort() -> None:
    async def run() -> None:
        client_impl = CompletedSpeechClient()
        websocket = RecordingWebSocket(fail_bytes=True)
        session = SpeechWebSocketSession(
            websocket,
            client=client_impl,
            speech_service=SpeechRequestValidator(default_model="tts"),
        )
        session.config = SpeechStreamSessionConfig(stream_audio=False)

        with pytest.raises(WebSocketDisconnect):
            await session.generate_sentence("Hello.")

        assert client_impl.aborted == []
        assert session.active_request_id is None

    asyncio.run(run())


def test_speech_websocket_peer_disconnect_aborts_blocked_speech() -> None:
    async def run() -> None:
        client_impl = BlockingSpeechClient()
        websocket = RecordingWebSocket(
            receive_messages=[{"type": "websocket.disconnect"}]
        )
        session = SpeechWebSocketSession(
            websocket,
            client=client_impl,
            speech_service=SpeechRequestValidator(default_model="tts"),
        )
        session.config = SpeechStreamSessionConfig(stream_audio=False)

        with pytest.raises(WebSocketDisconnect):
            await session.generate_sentence("Hello.")

        assert client_impl.aborted == [f"{session.session_id}-0"]
        assert session.active_request_id is None

    asyncio.run(run())


def test_speech_websocket_reuses_prepared_session_references() -> None:
    async def run() -> None:
        client_impl = StreamingSpeechClient()
        speech_service = CountingSpeechRequestValidator()
        websocket = RecordingWebSocket()
        session = SpeechWebSocketSession(
            websocket,
            client=client_impl,
            speech_service=speech_service,
        )

        session.config = await session.parse_config(
            {
                "type": "session.config",
                "model": "tts",
                "voice": "default",
                "stream_audio": True,
                "response_format": "pcm",
            }
        )
        await session.generate_sentence("First.")
        await session.generate_sentence("Second.")

        assert speech_service.prepare_count == 1
        assert client_impl.generated_prompts == ["First.", "Second."]

    asyncio.run(run())


def test_speech_websocket_disconnect_watch_preserves_client_frames() -> None:
    async def run() -> None:
        client_impl = ReleasableSpeechClient()
        queued_message = {
            "type": "websocket.receive",
            "text": json.dumps({"type": "input.done"}),
        }
        websocket = RecordingWebSocket(receive_messages=[queued_message])
        session = SpeechWebSocketSession(
            websocket,
            client=client_impl,
            speech_service=SpeechRequestValidator(default_model="tts"),
        )
        session.config = SpeechStreamSessionConfig(stream_audio=False)

        task = asyncio.create_task(session.generate_sentence("Hello."))
        await client_impl.started.wait()
        await asyncio.wait_for(wait_for_buffered_receive(session), timeout=1.0)
        client_impl.release.set()
        await task

        raw = await session.receive_text_frame(
            timeout_s=0.01,
            max_bytes=MAX_TEXT_MESSAGE_BYTES,
            message_kind="text",
        )

        assert json.loads(raw)["type"] == "input.done"
        assert client_impl.aborted == []

    asyncio.run(run())


def test_speech_websocket_disconnect_watch_aborts_on_buffer_overflow() -> None:
    async def run() -> None:
        client_impl = PausingStreamingSpeechClient()
        websocket = RecordingWebSocket(
            receive_messages=[
                {
                    "type": "websocket.receive",
                    "text": json.dumps({"type": "input.text", "text": str(index)}),
                }
                for index in range(MAX_BUFFERED_RECEIVE_MESSAGES_DURING_GENERATION + 1)
            ],
            receive_after_bytes=1,
        )
        session = SpeechWebSocketSession(
            websocket,
            client=client_impl,
            speech_service=SpeechRequestValidator(default_model="tts"),
        )
        session.config = SpeechStreamSessionConfig(stream_audio=True)

        with pytest.raises(WebSocketDisconnect):
            await session.generate_sentence("Hello.")

        assert (
            len(session.buffered_receive_messages)
            == MAX_BUFFERED_RECEIVE_MESSAGES_DURING_GENERATION
        )
        assert client_impl.aborted == [f"{session.session_id}-0"]
        assert session.active_request_id is None
        assert session.closed is True

    asyncio.run(run())


def test_speech_websocket_disconnect_watch_rejects_oversized_buffered_frame() -> None:
    async def run() -> None:
        client_impl = PausingStreamingSpeechClient()
        websocket = RecordingWebSocket(
            receive_messages=[
                {
                    "type": "websocket.receive",
                    "text": "x" * (MAX_TEXT_MESSAGE_BYTES + 1),
                }
            ],
            receive_after_bytes=1,
        )
        session = SpeechWebSocketSession(
            websocket,
            client=client_impl,
            speech_service=SpeechRequestValidator(default_model="tts"),
        )
        session.config = SpeechStreamSessionConfig(stream_audio=True)

        with pytest.raises(WebSocketDisconnect):
            await session.generate_sentence("Hello.")

        assert len(session.buffered_receive_messages) == 0
        assert session.buffered_receive_message_bytes == 0
        assert client_impl.aborted == [f"{session.session_id}-0"]
        assert session.active_request_id is None
        assert session.closed is True

    asyncio.run(run())


def test_speech_websocket_disconnect_watch_aborts_on_buffered_byte_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        first_message = json.dumps({"type": "input.text", "text": "queued"})
        byte_cap = len(first_message) + 1
        monkeypatch.setattr(
            speech_ws_module,
            "MAX_BUFFERED_RECEIVE_BYTES_DURING_GENERATION",
            byte_cap,
        )
        client_impl = PausingStreamingSpeechClient()
        websocket = RecordingWebSocket(
            receive_messages=[
                {"type": "websocket.receive", "text": first_message},
                {
                    "type": "websocket.receive",
                    "text": json.dumps({"type": "input.text", "text": "overflow"}),
                },
            ],
            receive_after_bytes=1,
        )
        session = SpeechWebSocketSession(
            websocket,
            client=client_impl,
            speech_service=SpeechRequestValidator(default_model="tts"),
        )
        session.config = SpeechStreamSessionConfig(stream_audio=True)

        with pytest.raises(WebSocketDisconnect):
            await session.generate_sentence("Hello.")

        assert len(session.buffered_receive_messages) == 1
        assert session.buffered_receive_message_bytes == len(first_message)
        assert session.buffered_receive_message_bytes <= byte_cap
        assert client_impl.aborted == [f"{session.session_id}-0"]
        assert session.active_request_id is None
        assert session.closed is True

    asyncio.run(run())


async def wait_for_buffered_receive(session: SpeechWebSocketSession) -> None:
    while not session.buffered_receive_messages:
        await asyncio.sleep(0)


@pytest.mark.parametrize(
    ("sample_rate", "stream_audio", "speed"),
    [(8000, False, 1.0), (44100, True, 1.0), (36000, True, 1.5)],
)
def test_speech_websocket_resamples_audio_and_reports_output_rate(
    sample_rate: int, stream_audio: bool, speed: float
) -> None:
    """At 1.5x, 24 kHz samples play at 36 kHz without any interpolation."""
    audio = np.linspace(-0.5, 0.5, 4801, dtype=np.float32)
    validator = MiniCPMOSpeechValidator if speed != 1.0 else SpeechRequestValidator
    client = TestClient(
        create_app(
            FixedSpeechClient(audio),
            model_name="tts",
            speech_request_validator_cls=validator,
        )
    )
    audio_bytes = bytearray()
    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(
            session_config(
                response_format="pcm",
                stream_audio=stream_audio,
                sample_rate=sample_rate,
                speed=speed,
            )
        )
        assert websocket.receive_json()["type"] == "session.configured"
        websocket.send_json({"type": "input.text", "text": "Hello."})
        start = websocket.receive_json()
        assert start["type"] == "audio.start"
        assert start["sample_rate"] == sample_rate
        while True:
            message = websocket.receive()
            if "bytes" in message:
                audio_bytes.extend(message["bytes"])
            else:
                done = json.loads(message["text"])
                assert done["type"] == "audio.done" and done["error"] is False
                assert done["total_bytes"] == len(audio_bytes)
                break
    expected_pcm = (
        encode_pcm(audio, sample_rate)
        if speed != 1.0
        else encode_audio(
            audio, response_format="pcm", output_sample_rate=sample_rate
        ).audio_bytes
    )
    assert audio_bytes == expected_pcm
    assert len(audio_bytes) == round(audio.size * sample_rate / (24000 * speed)) * 2


def test_minicpmo_ws_rejects_invalid_stage_ref_audio_during_session_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MiniCPM-o session.config rejects non-inline, unreadable, and zero-frame references before session.configured."""
    import io
    import wave

    import sglang_omni.utils.audio as audio_utils

    valid_wav = encode_audio(
        np.zeros(480, dtype=np.float32), response_format="wav", output_sample_rate=24000
    ).audio_bytes
    valid_uri = "data:audio/wav;base64," + base64.b64encode(valid_wav).decode("ascii")
    client = TestClient(
        create_app(
            FixedSpeechClient(np.zeros(480, dtype=np.float32)),
            model_name="minicpm-o",
            speech_request_validator_cls=MiniCPMOSpeechValidator,
        )
    )
    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(
            session_config(
                response_format="pcm",
                stream_audio=True,
                ref_audio=valid_uri,
                stage_params={"code2wav": {"ref_audio": "/etc/passwd"}},
            )
        )
        reply = websocket.receive_json()
        assert reply["type"] == "error"
        assert reply["code"] == 400
        assert "inline audio bytes" in reply["message"]
    bad_audio_uri = "data:audio/wav;base64," + base64.b64encode(
        b"not-audio-bytes"
    ).decode("ascii")
    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(
            session_config(
                response_format="pcm",
                stream_audio=True,
                ref_audio=bad_audio_uri,
            )
        )
        reply = websocket.receive_json()
        assert reply["type"] == "error"
        assert reply["code"] == 400

    # Zero-frame header-only WAV decodes to 0 samples under the SoundFile fallback and must be rejected.
    header_only = io.BytesIO()
    with wave.open(header_only, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(24000)
        wav_file.writeframes(b"")
    empty_wav_uri = "data:audio/wav;base64," + base64.b64encode(
        header_only.getvalue()
    ).decode("ascii")
    monkeypatch.setattr(audio_utils, "check_torchcodec_ready", lambda: False)
    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(
            session_config(
                response_format="pcm",
                stream_audio=True,
                ref_audio=empty_wav_uri,
            )
        )
        reply = websocket.receive_json()
        assert reply["type"] == "error"
        assert reply["code"] == 400
        assert "at least 720 samples" in reply["message"]


def test_minicpmo_ws_continuous_speed_interpolates_and_flushes_multi_chunk_pcm() -> (
    None
):
    """Streaming speed=1.5 at 24 kHz matches whole-signal continuous resampling across uneven cuts and final flush."""
    import soxr

    t = np.arange(9600, dtype=np.float32) / 24000.0
    full_audio = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    cut_sizes = (1373, 2117, 3001, 3109)
    assert sum(cut_sizes) == len(full_audio)
    offsets = np.cumsum((0, *cut_sizes))
    chunks = [full_audio[offsets[i] : offsets[i + 1]] for i in range(len(cut_sizes))]
    ref_resampler = soxr.ResampleStream(
        round(24000 * 1.5), 24000, num_channels=1, dtype="float32"
    )
    ref_float = np.concatenate(
        [
            ref_resampler.resample_chunk(full_audio, last=False),
            ref_resampler.resample_chunk(np.empty(0, dtype=np.float32), last=True),
        ]
    )
    ref_pcm = np.round(np.clip(ref_float, -1.0, 1.0) * 32767.0).astype("<i2")

    class MultiChunkSpeechClient:
        async def generate(
            self, request: object, *, request_id: str | None = None
        ) -> AsyncIterator[GenerateChunk]:
            del request, request_id
            for part in chunks:
                yield GenerateChunk(
                    request_id="ws-interp",
                    audio_data=part,
                    sample_rate=24000,
                    modality="audio",
                )
            yield GenerateChunk(
                request_id="ws-interp",
                finish_reason="stop",
                modality="audio",
            )

        async def abort(self, request_id: str) -> None:
            del request_id

    client = TestClient(
        create_app(
            MultiChunkSpeechClient(),
            model_name="minicpm-o",
            speech_request_validator_cls=MiniCPMOSpeechValidator,
        )
    )
    audio_bytes = bytearray()
    binary_frames = 0
    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(
            session_config(
                response_format="pcm",
                stream_audio=True,
                sample_rate=24000,
                speed=1.5,
            )
        )
        assert websocket.receive_json()["type"] == "session.configured"
        websocket.send_json({"type": "input.text", "text": "Hello world."})
        start = websocket.receive_json()
        assert start["type"] == "audio.start" and start["sample_rate"] == 24000
        while True:
            message = websocket.receive()
            if "bytes" in message:
                binary_frames += 1
                audio_bytes.extend(message["bytes"])
            else:
                done = json.loads(message["text"])
                assert done["type"] == "audio.done" and done["error"] is False
                assert done["total_bytes"] == len(audio_bytes)
                break
    assert binary_frames >= 2
    samples = np.frombuffer(audio_bytes, dtype="<i2")
    assert len(samples) == len(ref_pcm)
    assert np.max(np.abs(samples)) > 1000
    max_diff = int(np.max(np.abs(samples.astype(np.int32) - ref_pcm.astype(np.int32))))
    assert (
        max_diff <= 2
    ), f"uneven continuous stream diverged from whole-signal ref: max_diff={max_diff}"

    from sglang_omni.models.minicpm_o.config import MiniCPMOSpeechPipelineConfig
    from sglang_omni.utils import import_string

    assert (
        import_string(MiniCPMOSpeechPipelineConfig.speech_request_validator_factory)
        is MiniCPMOSpeechValidator
    )
