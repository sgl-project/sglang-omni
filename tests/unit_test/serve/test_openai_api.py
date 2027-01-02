# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import struct
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.types import Message

from sglang_omni.admission import QueueFullError
from sglang_omni.client import Client, ClientError, GenerateChunk
from sglang_omni.client.audio import encode_audio, encode_pcm
from sglang_omni.client.client import StreamedStopTrimmer, extract_inputs
from sglang_omni.client.types import (
    CompletionResult,
    GenerateRequest,
    TranscriptHypothesis,
    UsageInfo,
)
from sglang_omni.config import ResolvedAudioChunking
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.proto import CompleteMessage, OmniRequest, StreamMessage
from sglang_omni.scheduling.types import SpecTokensDetailsDict
from sglang_omni.serve import create_app, transcriptions
from sglang_omni.serve.openai_api import (
    ServerStatus,
    _ClosableStreamingResponse,
    await_speech_response,
    build_chat_generate_request,
    chat_non_stream,
    chat_stream,
    speech_audio_response,
)
from sglang_omni.serve.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    CreateSpeechRequest,
    SpeechStreamOutcome,
    TranscriptionHypothesis,
)
from sglang_omni.serve.speech_service import SpeechRequestValidator
from sglang_omni.serve.speech_stream_outcomes import SpeechStreamOutcomes
from sglang_omni.serve.speech_streaming import SpeechAudioStream
from sglang_omni.serve.speech_to_text import complete_speech_to_text_request
from sglang_omni.serve.transcription_adapters.whisper_asr import WhisperASRAdapter
from sglang_omni.serve.transcription_chunking import ChunkPlan, ChunkSpan
from sglang_omni.serve.transcriptions import (
    _first_transcription_chunk,
    _transcription_stream,
    build_transcription_generate_request,
    transcribe_audio_chunks,
)
from tests.unit_test.fixtures.pipeline_fakes import RecordingCoordinatorControlPlane
from tests.unit_test.fixtures.speech_fakes import FixedSpeechClient

MODEL_FAMILIES = {"qwen3-omni": "code2wav"}


def test_chat_api_client_preserves_ordered_media_and_turns() -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Before"},
                {"type": "image_url", "image_url": {"url": "first.png"}},
                {"type": "text", "text": "After"},
            ],
        },
        {"role": "assistant", "content": "First answer."},
        {
            "role": "user",
            "content": [
                {"type": "audio_url", "audio_url": {"url": "second.wav"}},
                {"type": "text", "text": "Second question."},
            ],
        },
    ]
    request = ChatCompletionRequest(model="minicpm-o", messages=messages)
    client_request = build_chat_generate_request(request)
    assert extract_inputs(client_request) == messages


@pytest.mark.parametrize("input_style", ["inline", "top-level"])
def test_live_chat_frontend_transcribes_audio(input_style: str) -> None:
    api_url = os.environ.get("OMNI_PARITY_API_URL")
    fixture_path = os.environ.get("OMNI_PARITY_MANIFEST")
    if not api_url or not fixture_path:
        pytest.skip(
            "Set OMNI_PARITY_API_URL and OMNI_PARITY_MANIFEST for live correctness checks"
        )
    else:
        manifest = json.loads(Path(fixture_path).read_text())
    sample = next(
        sample for sample in manifest["samples"] if sample["id"] == "asr_zh-0000"
    )
    request = {
        "model": "omni",
        "messages": sample["messages"],
        "temperature": 0,
        "max_tokens": 256,
        "modalities": ["text"],
    }
    if input_style == "top-level":
        content = sample["messages"][0]["content"]
        request["messages"] = [{"role": "user", "content": content[0]["text"]}]
        request["audios"] = [content[1]["audio_url"]["url"]]
    else:
        pass
    response = httpx.post(api_url + "/v1/chat/completions", json=request, timeout=120)
    response.raise_for_status()
    transcript = response.json()["choices"][0]["message"]["content"]
    assert sample["answer"].rstrip("。") in transcript


class FaultInjectingCoordinator(Coordinator):
    """Inject a model-stage failure through the real Coordinator/Client path."""

    def __init__(
        self,
        terminal_stage: str,
        error: str = "cuda out of memory",
        *,
        partial_output: bool = True,
    ) -> None:
        super().__init__(
            completion_endpoint="inproc://complete",
            abort_endpoint="inproc://abort",
            entry_stage="preprocess",
            terminal_stages=[terminal_stage],
        )
        self.control_plane = RecordingCoordinatorControlPlane()
        self.terminal_stage = terminal_stage
        self.error = error
        self.partial_output = partial_output
        self.register_stage("preprocess", "inproc://preprocess")

    async def submit_request(
        self,
        request_id: str,
        request: OmniRequest | Any,
        *,
        stream_queue: asyncio.Queue[CompleteMessage | StreamMessage] | None = None,
    ) -> None:
        await super().submit_request(
            request_id,
            request,
            stream_queue=stream_queue,
        )
        if not isinstance(request, OmniRequest):
            request = OmniRequest(inputs=request)
        if self.partial_output and bool(request.params.get("stream", False)):
            await self.handle_stream(self.partial_stream_message(request_id, request))
        else:
            pass
        await self.handle_completion(
            CompleteMessage(
                request_id=request_id,
                from_stage=self.terminal_stage,
                success=False,
                error=self.error,
            )
        )

    def partial_stream_message(
        self, request_id: str, request: OmniRequest
    ) -> StreamMessage:
        if "tts_params" in request.metadata:
            chunk = {
                "audio_data": [0.0, 0.1],
                "sample_rate": 24000,
                "modality": "audio",
            }
            modality = "audio"
        else:
            chunk = {"text": "partial", "modality": "text"}
            modality = "text"
        return StreamMessage(
            request_id=request_id,
            from_stage=self.terminal_stage,
            chunk=chunk,
            stage_name=self.terminal_stage,
            modality=modality,
        )


def fault_client(
    model_name: str,
    error: str = "cuda out of memory",
    *,
    partial_output: bool = True,
) -> Client:
    return Client(
        FaultInjectingCoordinator(
            MODEL_FAMILIES[model_name], error=error, partial_output=partial_output
        )
    )


class SuccessfulSpeechClient:
    def __init__(
        self,
        *,
        sample_rate: int = 24000,
        finish_reason: str = "stop",
        spec_tokens_details: SpecTokensDetailsDict | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.finish_reason = finish_reason
        self.spec_tokens_details = spec_tokens_details
        self.generate_requests: list[GenerateRequest] = []
        self.speech_requests: list[GenerateRequest] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def generate(self, request: Any, request_id: str | None = None):
        self.generate_requests.append(request)
        yield GenerateChunk(
            request_id=request_id or "speech-1",
            modality="audio",
            audio_data=[0.0, 0.1, -0.1, 0.0],
            sample_rate=self.sample_rate,
            finish_reason="stop",
        )

    async def speech(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        response_format: str = "wav",
        output_sample_rate: int | None = None,
        speed: float = 1.0,
        allow_format_fallback: bool = True,
    ):
        from sglang_omni.client.types import SpeechResult

        del request_id, speed, allow_format_fallback
        self.speech_requests.append(request)
        return SpeechResult(
            audio_bytes=b"RIFF",
            mime_type=f"audio/{response_format}",
            format=response_format,
            usage=UsageInfo(
                prompt_tokens=5,
                completion_tokens=2,
                total_tokens=7,
            ),
            spec_tokens_details=self.spec_tokens_details,
            finish_reason=self.finish_reason,
        )


class EmptyStreamingSpeechClient:
    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def generate(self, request: Any, request_id: str | None = None):
        del request
        yield GenerateChunk(
            request_id=request_id or "speech-1",
            modality="audio",
            audio_data=None,
            sample_rate=24000,
            finish_reason="stop",
        )


class FailingSpeechGenerateClient:
    def __init__(self, error: str) -> None:
        self.error = error

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def generate(self, request: Any, request_id: str | None = None):
        del request, request_id
        raise RuntimeError(self.error)
        yield

    async def speech(
        self,
        request: Any,
        *,
        request_id: str,
        response_format: str = "wav",
        output_sample_rate: int | None = None,
        speed: float = 1.0,
        allow_format_fallback: bool = True,
    ):
        del request, request_id, response_format, speed, allow_format_fallback
        raise ClientError(self.error)

    async def abort(self, request_id: str) -> None:
        del request_id


class EmptyDeltaStreamingSpeechClient:
    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def generate(self, request: Any, request_id: str | None = None):
        del request
        yield GenerateChunk(
            request_id=request_id or "speech-1",
            modality="audio",
            audio_data=[],
            sample_rate=24000,
            finish_reason=None,
        )
        yield GenerateChunk(
            request_id=request_id or "speech-1",
            modality="audio",
            audio_data=None,
            sample_rate=24000,
            finish_reason="stop",
        )


class TerminalChunkStreamingSpeechClient:
    def __init__(
        self, *, spec_tokens_details: SpecTokensDetailsDict | None = None
    ) -> None:
        self.spec_tokens_details = spec_tokens_details

    def health(self) -> dict[str, bool]:
        return {"running": True}

    async def generate(
        self, request: GenerateRequest, request_id: str | None = None
    ) -> AsyncIterator[GenerateChunk]:
        yield GenerateChunk(
            request_id=request_id or "speech-1",
            modality="audio",
            audio_data=[0.0, 0.1, -0.1, 0.0],
            sample_rate=24000,
            finish_reason=None,
        )
        yield GenerateChunk(
            request_id=request_id or "speech-1",
            modality="audio",
            audio_data=None,
            sample_rate=24000,
            finish_reason="length",
            usage=UsageInfo(prompt_tokens=7, completion_tokens=120),
            spec_tokens_details=self.spec_tokens_details,
        )


class PrefetchedBlockingStreamingSpeechClient:
    def __init__(self) -> None:
        self.aborted: list[str] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def generate(self, request: Any, request_id: str | None = None):
        del request
        yield GenerateChunk(
            request_id=request_id or "speech-1",
            modality="audio",
            audio_data=[0.0, 0.1, -0.1, 0.0],
            sample_rate=24000,
            finish_reason=None,
        )
        await asyncio.Future()

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class BlockingFirstAudioStreamingSpeechClient:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.aborted: list[str] = []

    async def generate(self, request: Any, request_id: str | None = None):
        del request, request_id
        self.started.set()
        await asyncio.Future()
        yield GenerateChunk(request_id="speech-1")

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class ScriptedStreamingSpeechClient:
    def __init__(self, chunks: list[GenerateChunk | RuntimeError | ValueError]) -> None:
        self.chunks = chunks
        self.aborted: list[str] = []
        self.closed = False

    async def generate(
        self, request: GenerateRequest, request_id: str | None = None
    ) -> AsyncIterator[GenerateChunk]:
        try:
            for chunk in self.chunks:
                if isinstance(chunk, (RuntimeError, ValueError)):
                    raise chunk
                else:
                    yield chunk
        finally:
            self.closed = True

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class BlockingNonStreamingSpeechClient:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.aborted: list[str] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def speech(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        response_format: str = "wav",
        output_sample_rate: int | None = None,
        speed: float = 1.0,
        allow_format_fallback: bool = True,
    ):
        del request, request_id, response_format, speed, allow_format_fallback
        self.started.set()
        await asyncio.Future()

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class BlockingCompletionClient:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.aborted: list[str] = []

    async def completion(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ) -> None:
        self.started.set()
        await asyncio.Future()

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class DisconnectingRequest:
    def __init__(self) -> None:
        self.disconnected = asyncio.Event()

    async def is_disconnected(self) -> bool:
        return self.disconnected.is_set()


class ConnectedRequest:
    async def is_disconnected(self) -> bool:
        return False


class SuccessfulTranscriptionClient:
    def __init__(
        self, *, spec_tokens_details: SpecTokensDetailsDict | None = None
    ) -> None:
        self.requests: list[GenerateRequest] = []
        self.spec_tokens_details = spec_tokens_details

    def health(self) -> dict[str, Any]:
        return {"running": True}

    def assign_replica_bindings(self, request_id: str) -> dict[str, int] | None:
        del request_id
        return None

    async def completion(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ):
        from sglang_omni.client.types import CompletionResult

        del request_id, audio_format
        self.requests.append(request)
        return CompletionResult(
            request_id="transcription-1",
            text="hello world",
            spec_tokens_details=self.spec_tokens_details,
        )

    async def generate(
        self,
        request: GenerateRequest,
        request_id: str | None = None,
    ):
        del request_id
        self.requests.append(request)
        yield GenerateChunk(request_id="transcription-1", text="hello ")
        yield GenerateChunk(request_id="transcription-1", text="world")
        yield GenerateChunk(
            request_id="transcription-1",
            text="hello world",
            finish_reason="stop",
            spec_tokens_details=self.spec_tokens_details,
        )


class ChunkRecordingTranscriptionClient:
    """Records (request_id, request) pairs; can fail one chunk by index.

    Texts derive from the chunk index parsed out of the request id, so the
    "joined in span order" assertions hold however chunks are scheduled.
    """

    def __init__(
        self,
        *,
        fail_chunk: int | None = None,
        fail_message: str = "cuda out of memory",
    ) -> None:
        self.requests: list[tuple[str, GenerateRequest]] = []
        self.aborted: list[str] = []
        self.fail_chunk = fail_chunk
        self.fail_message = fail_message

    def health(self) -> dict[str, Any]:
        return {"running": True}

    @staticmethod
    def chunk_index(request_id: str) -> int | None:
        if "-chunk-" not in request_id:
            return None
        return int(request_id.rsplit("-chunk-", 1)[-1])

    async def completion(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ):
        from sglang_omni.client import ClientError
        from sglang_omni.client.types import CompletionResult

        del audio_format
        arrival = len(self.requests)
        self.requests.append((request_id, request))
        index = self.chunk_index(request_id)
        if index is None:
            index = arrival
        if self.fail_chunk is not None and index == self.fail_chunk:
            raise ClientError(self.fail_message)
        return CompletionResult(request_id=request_id, text=f"part{index}")

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class FailingTranscriptionClient:
    def __init__(self, message: str, exc_type: type[Exception] | None = None) -> None:
        self.message = message
        self.exc_type = exc_type

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def completion(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ):
        from sglang_omni.client import ClientError

        del request, request_id, audio_format
        raise (self.exc_type or ClientError)(self.message)

    async def generate(
        self,
        request: GenerateRequest,
        request_id: str | None = None,
    ):
        from sglang_omni.client import ClientError

        del request, request_id
        raise (self.exc_type or ClientError)(self.message)
        yield  # unreachable, makes this an async generator


class IdentityTranscriptionAdapter:
    def postprocess_text(self, text: str) -> str:
        return text


class BlockingAbortControlPlane(RecordingCoordinatorControlPlane):
    def __init__(self) -> None:
        super().__init__()
        self.abort_started = asyncio.Event()
        self.release_abort = asyncio.Event()
        self.abort_cancelled = False

    async def broadcast_abort(self, msg: Any) -> None:
        self.aborts.append(msg)
        self.abort_started.set()
        try:
            await self.release_abort.wait()
        except asyncio.CancelledError:
            self.abort_cancelled = True
            raise


def streaming_client(
    control_plane: RecordingCoordinatorControlPlane | None = None,
) -> tuple[Client, Coordinator, RecordingCoordinatorControlPlane]:
    coordinator = Coordinator(
        "inproc://complete",
        "inproc://abort",
        entry_stage="preprocess",
        terminal_stages=["decode"],
    )
    control_plane = control_plane or RecordingCoordinatorControlPlane()
    coordinator.control_plane = control_plane
    coordinator.register_stage("preprocess", "inproc://preprocess")
    return Client(coordinator), coordinator, control_plane


def http_scope(*, path: str, spec_version: str) -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "server": ("testserver", 80),
        "client": ("testclient", 50000),
    }


class AdminClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any], list[str] | None, float]] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def model_info(
        self,
        *,
        stages: list[str] | None = None,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        self.calls.append(("model_info", {}, stages, timeout_s))
        return {
            "success": True,
            "message": "ok",
            "results": [
                {
                    "stage": "decode",
                    "success": True,
                    "message": "ok",
                    "data": {
                        "model_path": "/tmp/current-model",
                        "load_format": "safetensors",
                        "weight_version": "v1",
                    },
                }
            ],
        }

    async def pause_generation(
        self,
        payload: dict[str, Any] | None = None,
        *,
        stages: list[str] | None = None,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        self.calls.append(("pause_generation", payload or {}, stages, timeout_s))
        return {"success": True, "message": "ok", "results": []}

    async def continue_generation(
        self,
        payload: dict[str, Any] | None = None,
        *,
        stages: list[str] | None = None,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        self.calls.append(("continue_generation", payload or {}, stages, timeout_s))
        return {"success": True, "message": "ok", "results": []}

    async def update_weights_from_disk(
        self,
        payload: dict[str, Any],
        *,
        stages: list[str] | None = None,
        timeout_s: float = 120.0,
    ) -> dict[str, Any]:
        self.calls.append(("update_weights_from_disk", payload, stages, timeout_s))
        return {"success": True, "message": "ok", "results": []}

    async def init_weights_update_group(
        self,
        payload: dict[str, Any],
        *,
        stages: list[str] | None = None,
        timeout_s: float = 300.0,
    ) -> dict[str, Any]:
        self.calls.append(("init_weights_update_group", payload, stages, timeout_s))
        return {"success": True, "message": "ok", "results": []}

    async def destroy_weights_update_group(
        self,
        payload: dict[str, Any],
        *,
        stages: list[str] | None = None,
        timeout_s: float = 300.0,
    ) -> dict[str, Any]:
        self.calls.append(("destroy_weights_update_group", payload, stages, timeout_s))
        return {"success": True, "message": "ok", "results": []}

    async def update_weights_from_distributed(
        self,
        payload: dict[str, Any],
        *,
        stages: list[str] | None = None,
        timeout_s: float = 300.0,
    ) -> dict[str, Any]:
        self.calls.append(
            ("update_weights_from_distributed", payload, stages, timeout_s)
        )
        return {"success": True, "message": "ok", "results": []}

    async def admin(
        self,
        action: str,
        payload: dict[str, Any] | None = None,
        *,
        stages: list[str] | None = None,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        self.calls.append((action, payload or {}, stages, timeout_s))
        return {"success": True, "message": "ok", "results": []}

    async def weights_checker(
        self,
        payload: dict[str, Any] | None = None,
        *,
        stages: list[str] | None = None,
        timeout_s: float = 120.0,
    ) -> dict[str, Any]:
        self.calls.append(("weights_checker", payload or {}, stages, timeout_s))
        return {"success": True, "message": "ok", "results": []}


def test_invalid_stage_seed_is_a_bad_request() -> None:
    """A non-integer stage seed used to surface as a server failure."""
    client = TestClient(create_app(fault_client("qwen3-omni"), model_name="qwen3-omni"))
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "stage_sampling": {"thinker": {"seed": False}},
        },
    )
    assert response.status_code == 400
    assert "seed must be an integer" in response.json()["detail"]


def test_non_streaming_http_faults_return_500() -> None:
    client = TestClient(create_app(fault_client("qwen3-omni"), model_name="qwen3-omni"))

    chat_resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen3-omni",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
        },
    )
    assert chat_resp.status_code == 500
    assert "cuda out of memory" in chat_resp.json()["detail"]

    speech_resp = client.post(
        "/v1/audio/speech",
        json={
            "model": "qwen3-omni",
            "input": "hello",
            "voice": "default",
            "stream": False,
            "response_format": "wav",
        },
    )
    assert speech_resp.status_code == 500
    assert speech_resp.json()["error"]["type"] == "server_error"
    assert "cuda out of memory" in speech_resp.json()["error"]["message"]


@pytest.mark.parametrize("endpoint", ["/v1/chat/completions", "/generate"])
def test_non_streaming_queue_full_returns_503(endpoint: str) -> None:
    client = TestClient(
        create_app(
            fault_client("qwen3-omni", QueueFullError.MESSAGE),
            model_name="qwen3-omni",
        )
    )

    response = client.post(
        endpoint, json={"messages": [{"role": "user", "content": "hello"}]}
    )

    assert response.status_code == 503
    assert response.json()["detail"] == QueueFullError.MESSAGE


@pytest.mark.parametrize(
    ("error", "error_type", "code"),
    [
        (QueueFullError.MESSAGE, "server_error", 503),
        (
            "Zonos3 request: top_logprobs must be an integer in [0, 100]",
            "invalid_request_error",
            400,
        ),
        (
            "Media URL returned HTTP 404: https://example.com/missing.png",
            "invalid_request_error",
            400,
        ),
        ("cuda out of memory", "server_error", 500),
    ],
)
def test_chat_stream_failure_before_output_reports_error_before_done_sentinel(
    error: str, error_type: str, code: int, caplog: pytest.LogCaptureFixture
) -> None:
    client = TestClient(
        create_app(
            fault_client("qwen3-omni", error, partial_output=False),
            model_name="qwen3-omni",
        )
    )

    with caplog.at_level(logging.WARNING, logger="sglang_omni.serve.openai_api"):
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hello"}], "stream": True},
        )

    assert response.status_code == 200
    events = [
        line.removeprefix("data: ")
        for line in response.iter_lines()
        if line.startswith("data: ")
    ]
    assert json.loads(events[0]) == {
        "error": {"message": error, "type": error_type, "code": code}
    }
    assert events[1:] == ["[DONE]"]
    assert any(record.exc_info for record in caplog.records) == (code == 500)


@pytest.mark.parametrize(
    ("invalid_fields", "field"),
    [
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_tokens": -1}, "max_tokens"),
        ({"max_completion_tokens": 0}, "max_completion_tokens"),
    ],
)
def test_chat_rejects_invalid_envelope_before_generation(
    invalid_fields: dict[str, int | list[str]], field: str
) -> None:
    client = TestClient(create_app(fault_client("qwen3-omni"), model_name="qwen3-omni"))

    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], **invalid_fields},
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


@pytest.mark.parametrize(
    ("invalid_fields", "expected_detail"),
    [
        ({"num_beams": 2, "temperature": 0.7}, "needs temperature 0"),
        ({"beam_width": 2, "logprobs": True}, "does not support logprobs"),
        ({"num_beams": 2, "stream": True}, "returns final text only"),
        ({"num_beams": 2, "stop": ["</s>"]}, "does not support stop strings"),
    ],
)
def test_chat_rejects_unsupported_beam_options_with_400(
    invalid_fields: dict[str, object], expected_detail: str
) -> None:
    client = TestClient(create_app(fault_client("qwen3-omni"), model_name="qwen3-omni"))

    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], **invalid_fields},
    )

    assert response.status_code == 400
    assert expected_detail in response.json()["detail"]


@pytest.mark.parametrize(
    ("body", "expected_detail"),
    [
        (
            {"prompt": "hi", "sampling_params": {"beam_width": 2}},
            "does not support logprobs",
        ),
        (
            {
                "prompt": "hi",
                "return_logprob": False,
                "sampling_params": {"beam_width": 2, "stop": ["</s>"]},
            },
            "does not support stop strings",
        ),
        (
            {
                "prompt": "hi",
                "return_logprob": False,
                "sampling_params": {"beam_width": 2, "temperature": 0.5},
            },
            "needs temperature 0",
        ),
    ],
)
def test_generate_rejects_unsupported_beam_options_with_400(
    body: dict[str, object], expected_detail: str
) -> None:
    client = TestClient(create_app(fault_client("qwen3-omni"), model_name="qwen3-omni"))

    response = client.post("/generate", json=body)

    assert response.status_code == 400
    assert expected_detail in response.json()["detail"]


@pytest.mark.parametrize(
    ("media", "expected_status"),
    [
        ({}, 422),
        ({"audios": []}, 422),
        ({"audios": ["caller.wav"]}, 500),
        ({"images": ["image.png"]}, 500),
        ({"videos": ["clip.mp4"]}, 500),
    ],
)
def test_chat_empty_messages_need_top_level_media(
    media: dict[str, list[str]], expected_status: int
) -> None:
    client = TestClient(create_app(fault_client("qwen3-omni"), model_name="qwen3-omni"))

    response = client.post("/v1/chat/completions", json={"messages": [], **media})

    assert response.status_code == expected_status
    if expected_status == 422:
        assert "messages must not be empty" in response.json()["detail"][0]["msg"]
    else:
        assert "cuda out of memory" in response.json()["detail"]


def test_speech_stream_admission_reject_returns_503_without_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = TestClient(
        create_app(
            FailingSpeechGenerateClient(QueueFullError.MESSAGE),
            model_name="s2-pro",
        )
    )

    with caplog.at_level(logging.WARNING, logger="sglang_omni.serve.openai_api"):
        response = client.post(
            "/v1/audio/speech",
            json={
                "model": "s2-pro",
                "input": "hello",
                "voice": "default",
                "stream": True,
                "response_format": "pcm",
            },
        )

    assert response.status_code == 503
    assert QueueFullError.MESSAGE in response.json()["error"]["message"]
    assert any(
        rec.levelno == logging.WARNING and "Rejecting speech request" in rec.message
        for rec in caplog.records
    )
    assert not any(rec.exc_info for rec in caplog.records)


@pytest.mark.parametrize("stream", [False, True])
def test_speech_context_rejection_returns_400_without_traceback(
    stream: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    message = "Requested token count exceeds the model's maximum context length"
    client = TestClient(
        create_app(FailingSpeechGenerateClient(message), model_name="s2-pro")
    )

    with caplog.at_level(logging.WARNING, logger="sglang_omni.serve.openai_api"):
        response = client.post(
            "/v1/audio/speech",
            json={
                "model": "s2-pro",
                "input": "hello",
                "voice": "default",
                "stream": stream,
                "response_format": "pcm" if stream else "wav",
            },
        )

    assert response.status_code == 400
    assert response.json()["error"] == {
        "message": message,
        "type": "BadRequestError",
        "param": None,
        "code": 400,
    }
    assert any(
        rec.levelno == logging.WARNING and "Rejecting speech request" in rec.message
        for rec in caplog.records
    )
    assert not any(rec.exc_info for rec in caplog.records)


def test_speech_endpoint_rejects_invalid_request_with_openai_error() -> None:
    client = TestClient(create_app(SuccessfulSpeechClient(), model_name="tts"))

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "tts",
            "input": "hello",
            "voice": "default",
            "stream": True,
            "response_format": "mp3",
        },
    )

    assert response.status_code == 400
    assert response.json() == {
        "error": {
            "message": "Streaming requires response_format='pcm' or 'wav'",
            "type": "BadRequestError",
            "param": "response_format",
            "code": 400,
        }
    }


def test_speech_endpoint_returns_binary_audio() -> None:
    speech_client = SuccessfulSpeechClient(finish_reason="length")
    client = TestClient(create_app(speech_client, model_name="tts"))

    response = client.post(
        "/v1/audio/speech",
        json={"input": "hello"},
    )

    assert response.status_code == 200
    assert response.content == b"RIFF"
    assert response.headers["content-type"] == "audio/wav"
    assert response.headers["x-finish-reason"] == "length"
    assert response.headers["x-prompt-tokens"] == "5"
    assert response.headers["x-completion-tokens"] == "2"
    assert response.headers["x-sglang-omni-input-tokens"] == "5"
    assert response.headers["x-sglang-omni-output-tokens"] == "2"
    assert response.headers["x-sglang-omni-total-tokens"] == "7"
    assert response.headers["x-request-id"].startswith("speech-")
    assert speech_client.speech_requests[0].model == "tts"
    assert isinstance(speech_client.speech_requests[0].metadata["tts_params"], dict)
    assert speech_client.speech_requests[0].metadata["tts_params"]["voice"] == "default"


def test_create_app_passes_model_specific_speech_input_limit() -> None:
    app = create_app(
        SuccessfulSpeechClient(),
        model_name="moss-tts",
        max_speech_input_chars=None,
    )

    assert app.state.speech_service.max_speech_input_chars is None


def test_health_reports_starting_until_the_launcher_marks_the_server_up() -> None:
    client, coordinator, _ = streaming_client()
    app = create_app(client)
    http_client = TestClient(app)

    coordinator.running = True
    app.state.server_status = ServerStatus.STARTING
    starting = http_client.get("/health")
    app.state.server_status = ServerStatus.UP
    healthy = http_client.get("/health")
    coordinator.running = False
    stopped = http_client.get("/health")

    assert (starting.status_code, starting.json()["status"]) == (503, "starting")
    assert (healthy.status_code, healthy.json()["status"]) == (200, "healthy")
    assert (stopped.status_code, stopped.json()["status"]) == (503, "unhealthy")


@pytest.mark.parametrize("stream", [False, True])
def test_speech_endpoint_accepts_seedtts_reference_payload_without_voice(
    stream: bool,
) -> None:
    speech_client = SuccessfulSpeechClient()
    client = TestClient(create_app(speech_client, model_name="served-model"))
    ref_audio = base64.b64encode(b"RIFF").decode("ascii")

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "seedtts",
            "input": "hello",
            "ref_audio": f"data:audio/wav;base64,{ref_audio}",
            "ref_text": "reference transcript",
            "response_format": "pcm" if stream else "wav",
            "stream": stream,
        },
    )

    assert response.status_code == 200
    request = (
        speech_client.generate_requests[0]
        if stream
        else speech_client.speech_requests[0]
    )
    assert request.model == "seedtts"
    assert isinstance(request.metadata["tts_params"], dict)
    assert request.metadata["tts_params"]["voice"] == "default"


def test_speech_endpoint_accepts_sdk_shaped_binary_request() -> None:
    speech_client = SuccessfulSpeechClient()
    client = TestClient(create_app(speech_client, model_name="default-tts"))

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "tts-1",
            "voice": "alloy",
            "input": "hello from an SDK-shaped request",
            "response_format": "wav",
        },
    )

    assert response.status_code == 200
    assert response.content == b"RIFF"
    assert response.headers["content-type"] == "audio/wav"
    assert (
        response.headers["content-disposition"] == 'attachment; filename="speech.wav"'
    )
    assert speech_client.speech_requests[0].model == "tts-1"
    assert isinstance(speech_client.speech_requests[0].metadata["tts_params"], dict)
    assert speech_client.speech_requests[0].metadata["tts_params"]["voice"] == "alloy"


def test_speech_endpoint_rejects_invalid_json_with_openai_error() -> None:
    client = TestClient(create_app(SuccessfulSpeechClient(), model_name="tts"))

    response = client.post(
        "/v1/audio/speech",
        content=b"{",
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "BadRequestError"
    assert response.json()["error"]["code"] == 400


def test_speech_endpoint_stream_without_audio_returns_error() -> None:
    client = TestClient(create_app(EmptyStreamingSpeechClient(), model_name="tts"))

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "tts",
            "input": "hello",
            "voice": "default",
            "stream": True,
            "response_format": "pcm",
        },
    )

    assert response.status_code == 500
    assert response.json()["error"]["type"] == "server_error"
    assert "No audio output generated" in response.json()["error"]["message"]


def test_speech_endpoint_stream_empty_delta_is_not_success() -> None:
    client = TestClient(create_app(EmptyDeltaStreamingSpeechClient(), model_name="tts"))

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "tts",
            "input": "hello",
            "voice": "default",
            "stream": True,
            "response_format": "pcm",
        },
    )

    assert response.status_code == 500
    assert response.json()["error"]["type"] == "server_error"
    assert "No audio output generated" in response.json()["error"]["message"]


def test_admin_routes_forward_to_client() -> None:
    admin = AdminClient()
    client = TestClient(create_app(admin, model_name="qwen3-omni"))

    info = client.get("/model_info")
    pause = client.post(
        "/pause_generation",
        json={"mode": "in_place", "stages": ["decode"], "timeout_s": 5},
    )
    update = client.post(
        "/update_weights_from_disk",
        json={
            "model_path": "/tmp/new-model",
            "load_format": "safetensors",
            "weight_version": "v2",
            "abort_all_requests": True,
        },
    )
    checksum = client.post("/weights_checker", json={"action": "checksum"})

    assert info.status_code == 200
    assert info.json()["weight_version"] == "v1"
    assert info.json()["model_path"] == "/tmp/current-model"
    assert info.json()["load_format"] == "safetensors"
    assert info.json()["stages"][0]["stage"] == "decode"
    assert pause.status_code == 200
    assert update.status_code == 200
    assert checksum.status_code == 200
    assert admin.calls == [
        ("model_info", {}, None, 30.0),
        ("pause_generation", {"mode": "in_place"}, ["decode"], 5),
        (
            "update_weights_from_disk",
            {
                "model_path": "/tmp/new-model",
                "load_format": "safetensors",
                "abort_all_requests": True,
                "weight_version": "v2",
                "is_async": False,
                "torch_empty_cache": False,
                "keep_pause": False,
                "recapture_cuda_graph": False,
                "token_step": 0,
                "flush_cache": True,
            },
            None,
            120.0,
        ),
        ("weights_checker", {"action": "checksum"}, None, 120.0),
    ]


def test_chat_stream_failure_reports_error_before_done_sentinel() -> None:
    chunks: list[str] = []
    client = fault_client("qwen3-omni")
    req = ChatCompletionRequest(
        model="qwen3-omni",
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
    )

    async def drive() -> None:
        async for chunk in chat_stream(
            client=client,
            gen_req=GenerateRequest(model="qwen3-omni", prompt="hello", stream=True),
            request_id="req-1",
            response_id="chatcmpl-req-1",
            created=0,
            model="qwen3-omni",
            req=req,
            audio_format="wav",
        ):
            chunks.append(chunk)

    asyncio.run(drive())

    assert chunks
    assert chunks[-1] == "data: [DONE]\n\n"
    assert json.loads(chunks[-2][6:])["error"] == {
        "message": "cuda out of memory",
        "type": "server_error",
        "code": 500,
    }


class TextDeltaCoordinator:
    """Answer chat with fixed text: whole when buffered, as deltas when streamed.

    A None delta is an audio chunk that finishes the audio.
    """

    def __init__(
        self,
        deltas: list[str | None],
        spec_tokens_details: SpecTokensDetailsDict | None = None,
        text_logprobs: list[dict[str, object]] | None = None,
    ) -> None:
        self.deltas = deltas
        self.spec_tokens_details = spec_tokens_details
        self.text_logprobs = text_logprobs

    async def submit(self, request_id: str, omni_request: OmniRequest) -> object:
        text = "".join(delta for delta in self.deltas if delta is not None)
        return {
            "text": text,
            "finish_reason": "stop",
            "spec_tokens_details": self.spec_tokens_details,
            "text_logprobs": self.text_logprobs,
        }

    async def stream(
        self, request_id: str, omni_request: OmniRequest
    ) -> AsyncIterator[StreamMessage]:
        for index, delta in enumerate(self.deltas):
            modality = "audio" if delta is None else "text"
            chunk: dict[str, object] = {"modality": modality}
            if delta is not None:
                chunk["text"] = delta
            else:
                pass
            if delta is None or index == len(self.deltas) - 1:
                chunk["finish_reason"] = "stop"
                chunk["spec_tokens_details"] = self.spec_tokens_details
            else:
                pass
            yield StreamMessage(
                request_id=request_id,
                from_stage="decode",
                chunk=chunk,
                stage_name="decode",
                modality=modality,
            )


SPEC_TOKENS_DETAILS: SpecTokensDetailsDict = {
    "spec_accept_rate": 0.5,
    "spec_accept_length": 2.5,
    "spec_num_correct_drafts": 3,
    "spec_num_proposed_drafts": 6,
    "spec_verify_ct": 2,
    "spec_correct_drafts_histogram": [0, 1, 1],
}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("return_spec_tokens_details", [False, True])
def test_chat_returns_spec_tokens_details_only_when_requested(
    stream: bool, return_spec_tokens_details: bool
) -> None:
    coordinator = TextDeltaCoordinator(["1, 2", ", 3"], SPEC_TOKENS_DETAILS)
    app = create_app(Client(coordinator), model_name="qwen3-omni")
    body = {
        "messages": [{"role": "user", "content": "count"}],
        "stream": stream,
        "return_spec_tokens_details": return_spec_tokens_details,
    }

    response = TestClient(app).post("/v1/chat/completions", json=body)

    assert response.status_code == 200
    if stream:
        events = [
            json.loads(line.removeprefix("data: "))
            for line in response.iter_lines()
            if line and line != "data: [DONE]"
        ]
        sglext_events = [event["sglext"] for event in events if "sglext" in event]
        sglext = sglext_events[0] if sglext_events else None
        assert len(sglext_events) <= 1
    else:
        sglext = response.json().get("sglext", None)
    expected = (
        {"spec_tokens_details": SPEC_TOKENS_DETAILS}
        if return_spec_tokens_details
        else None
    )
    assert sglext == expected


@pytest.mark.parametrize(
    ("return_spec_tokens_details", "enable_speech_sse_named_events"),
    [(False, False), (True, False), (True, True)],
)
def test_speech_returns_spec_tokens_details_only_when_requested(
    return_spec_tokens_details: bool,
    enable_speech_sse_named_events: bool,
) -> None:
    body = {
        "input": "hello",
        "return_spec_tokens_details": return_spec_tokens_details,
    }
    buffered = TestClient(
        create_app(
            SuccessfulSpeechClient(spec_tokens_details=SPEC_TOKENS_DETAILS),
            model_name="tts",
        )
    ).post("/v1/audio/speech", json=body)
    streaming_client = TestClient(
        create_app(
            TerminalChunkStreamingSpeechClient(spec_tokens_details=SPEC_TOKENS_DETAILS),
            model_name="tts",
            enable_speech_sse_named_events=enable_speech_sse_named_events,
        )
    )
    sse = streaming_client.post(
        "/v1/audio/speech",
        json={**body, "stream": True, "response_format": "pcm", "stream_format": "sse"},
    )
    pcm = streaming_client.post(
        "/v1/audio/speech",
        json={**body, "stream": True, "response_format": "pcm"},
    )
    outcome = streaming_client.get(
        f"/v1/audio/speech/{pcm.headers['x-sglang-omni-speech-id']}"
    )

    assert buffered.status_code == sse.status_code == pcm.status_code == 200
    assert outcome.status_code == 200
    done_event = parse_speech_sse_events(sse.text, enable_speech_sse_named_events)[-1]
    assert done_event["type"] == "speech.audio.done"
    if return_spec_tokens_details:
        assert buffered.headers["x-sglang-omni-spec-accept-length"] == "2.5"
        assert buffered.headers["x-sglang-omni-spec-accept-rate"] == "0.5"
        assert buffered.headers["x-sglang-omni-spec-num-correct-drafts"] == "3"
        assert buffered.headers["x-sglang-omni-spec-num-proposed-drafts"] == "6"
        assert buffered.headers["x-sglang-omni-spec-verify-ct"] == "2"
        expected = {"spec_tokens_details": SPEC_TOKENS_DETAILS}
        assert done_event["sglext"] == expected
        assert outcome.json()["sglext"] == expected
    else:
        assert not any(
            name.startswith("x-sglang-omni-spec-") for name in buffered.headers
        )
        assert "sglext" not in done_event
        assert "sglext" not in outcome.json()


def test_spec_tokens_details_without_a_rate_omit_the_rate_fields() -> None:
    details: SpecTokensDetailsDict = {
        "spec_accept_length": 2.5,
        "spec_num_correct_drafts": 3,
        "spec_verify_ct": 2,
        "spec_correct_drafts_histogram": [0, 1, 1],
    }
    chat = TestClient(
        create_app(
            Client(TextDeltaCoordinator(["1, 2", ", 3"], details)),
            model_name="qwen3-omni",
        )
    ).post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "count"}],
            "return_spec_tokens_details": True,
        },
    )
    speech = TestClient(
        create_app(
            SuccessfulSpeechClient(spec_tokens_details=details), model_name="tts"
        )
    ).post(
        "/v1/audio/speech",
        json={"input": "hello", "return_spec_tokens_details": True},
    )

    assert chat.json()["sglext"] == {"spec_tokens_details": details}
    assert speech.headers["x-sglang-omni-spec-accept-length"] == "2.5"
    assert "x-sglang-omni-spec-accept-rate" not in speech.headers
    assert "x-sglang-omni-spec-num-proposed-drafts" not in speech.headers


def test_responses_without_sglext_serialize_with_exclude_none() -> None:
    chat = ChatCompletionResponse(id="chat-1", created=0, model="m", choices=[])
    outcome = SpeechStreamOutcome(request_id="speech-1", finish_reason="stop")

    assert "sglext" not in chat.model_dump(exclude_none=True)
    assert "sglext" not in outcome.model_dump(exclude_none=True)


def test_chat_returns_token_logprobs_in_message_order() -> None:
    entries = [
        {
            "token": token,
            "logprob": -0.1,
            "top_logprobs": [{"token": token, "logprob": -0.1}],
        }
        for token in ("Hello", "!", "")
    ]
    coordinator = TextDeltaCoordinator(["Hello", "!"], text_logprobs=entries)
    app = create_app(Client(coordinator), model_name="tts")
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Say hello"}],
            "stage_params": {"preprocessing": {"top_logprobs": 1}},
        },
    )

    assert response.status_code == 200
    choice = response.json()["choices"][0]
    assert choice["message"]["content"] == "Hello!"
    assert choice["logprobs"] == {"content": entries}


def test_chat_answer_excludes_the_matched_stop_string() -> None:
    coordinator = TextDeltaCoordinator(["1, 2", ", 3"])
    app = create_app(Client(coordinator), model_name="qwen3-omni")
    body = {"messages": [{"role": "user", "content": "count"}], "stop": [", 3"]}

    response = TestClient(app).post("/v1/chat/completions", json=body)

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "1, 2"
    assert response.json()["choices"][0].get("logprobs") is None


@pytest.mark.parametrize(
    ("deltas", "stop", "expected"),
    [
        pytest.param(["1, 2", ", 3"], [", 3"], "1, 2", id="whole"),
        pytest.param(["a", "\n", "b\n", "\nc"], ["\n\n"], "a\nb", id="across-deltas"),
        pytest.param(["a", "\n"], ["\n\n"], "a\n", id="never-completed"),
        pytest.param(["a", "\n", None, "\nb"], ["\n\n"], "a", id="audio-ends-mid-stop"),
        pytest.param(["a", "\n", None], ["\n\n"], "a\n", id="text-never-ends"),
    ],
)
def test_chat_stream_never_sends_a_stop_string(
    deltas: list[str | None], stop: list[str], expected: str
) -> None:
    app = create_app(Client(TextDeltaCoordinator(deltas)), model_name="qwen3-omni")
    body = {
        "messages": [{"role": "user", "content": "count"}],
        "stop": stop,
        "stream": True,
    }

    response = TestClient(app).post("/v1/chat/completions", json=body)
    events = [
        json.loads(line[len("data: ") :])
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    content = [
        choice["delta"]["content"]
        for event in events
        for choice in event["choices"]
        if choice["delta"].get("content")
    ]

    assert "".join(content) == expected
    assert events[-1]["choices"][0]["finish_reason"] == "stop"


class MultiTerminalStreamCoordinator:
    """Emit ordered text and audio terminal completions through the real Client stream."""

    def __init__(
        self,
        terminal_chunks: list[dict[str, object]],
    ) -> None:
        self.terminal_chunks = terminal_chunks

    async def stream(
        self, request_id: str, omni_request: OmniRequest
    ) -> AsyncIterator[StreamMessage | CompleteMessage]:
        yield StreamMessage(
            request_id=request_id,
            from_stage="decode",
            chunk={"text": "Once upon a time", "modality": "text"},
            stage_name="decode",
            modality="text",
        )
        yield StreamMessage(
            request_id=request_id,
            from_stage="code2wav",
            chunk={
                "audio_data": [0.0, 0.1, -0.1, 0.0],
                "sample_rate": 24000,
                "modality": "audio",
            },
            stage_name="code2wav",
            modality="audio",
        )
        for terminal_chunk in self.terminal_chunks:
            stage_name = str(terminal_chunk.get("stage_name", "decode"))
            yield CompleteMessage(
                request_id=request_id,
                from_stage=stage_name,
                success=True,
                result=dict(terminal_chunk),
            )


@pytest.mark.parametrize(
    ("modalities", "terminal_chunks", "expected_finish_reason", "expected_usage"),
    [
        pytest.param(
            ["text", "audio"],
            [
                {
                    "stage_name": "decode",
                    "modality": "text",
                    "finish_reason": "length",
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 12,
                        "total_tokens": 22,
                    },
                },
                {
                    "stage_name": "code2wav",
                    "modality": "audio",
                    "sample_rate": 24000,
                },
            ],
            "length",
            {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22},
            id="audio-finishes-after-truncated-text",
        ),
        pytest.param(
            ["text", "audio"],
            [
                {
                    "stage_name": "decode",
                    "modality": "text",
                    "finish_reason": "length",
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 12,
                        "total_tokens": 22,
                    },
                },
                {
                    "stage_name": "code2wav",
                    "modality": "audio",
                    "sample_rate": 24000,
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 50,
                        "total_tokens": 50,
                    },
                },
            ],
            "length",
            {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22},
            id="audio-with-usage-finishes-after-truncated-text",
        ),
        pytest.param(
            ["text", "audio"],
            [
                {
                    "stage_name": "code2wav",
                    "modality": "audio",
                    "sample_rate": 24000,
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 50,
                        "total_tokens": 50,
                    },
                },
                {
                    "stage_name": "decode",
                    "modality": "text",
                    "finish_reason": "length",
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 12,
                        "total_tokens": 22,
                    },
                },
            ],
            "length",
            {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22},
            id="text-finishes-after-audio-replaces-usage",
        ),
        pytest.param(
            ["text", "audio"],
            [
                {
                    "stage_name": "code2wav",
                    "modality": "audio",
                    "sample_rate": 24000,
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 50,
                        "total_tokens": 50,
                    },
                },
                {
                    "stage_name": "decode",
                    "modality": "text",
                    "finish_reason": "length",
                },
            ],
            "length",
            None,
            id="text-finishes-after-audio-without-usage-clears-audio-usage",
        ),
        pytest.param(
            ["audio"],
            [
                {
                    "stage_name": "code2wav",
                    "modality": "audio",
                    "finish_reason": "length",
                    "sample_rate": 24000,
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 50,
                        "total_tokens": 50,
                    },
                },
            ],
            "length",
            {"prompt_tokens": 0, "completion_tokens": 50, "total_tokens": 50},
            id="audio-only-stream-keeps-audio-finish-metadata",
        ),
        pytest.param(
            ["text", "audio"],
            [
                {
                    "stage_name": "code2wav",
                    "modality": "audio",
                    "finish_reason": "stop",
                    "sample_rate": 24000,
                },
            ],
            "stop",
            None,
            id="fallback-to-audio-when-text-terminal-absent",
        ),
    ],
)
def test_chat_stream_preserves_text_terminal_finish_reason_and_usage(
    modalities: list[str],
    terminal_chunks: list[dict[str, object]],
    expected_finish_reason: str,
    expected_usage: dict[str, int] | None,
) -> None:
    app = create_app(
        Client(MultiTerminalStreamCoordinator(terminal_chunks)),
        model_name="minicpm-o",
    )
    body = {
        "messages": [{"role": "user", "content": "Tell me a story"}],
        "modalities": modalities,
        "max_tokens": 12,
        "stream": True,
    }

    response = TestClient(app).post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    events = [
        json.loads(line[len("data: ") :])
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    finish_event = events[-1]
    assert finish_event["choices"][0]["finish_reason"] == expected_finish_reason
    assert finish_event.get("usage") == expected_usage


def test_stream_stop_check_is_bounded_by_the_held_text() -> None:
    class CountingStop(str):
        prefixes = 0

        def __getitem__(self, key: object) -> str:
            CountingStop.prefixes += 1
            return super().__getitem__(key)

    trimmer = StreamedStopTrimmer(stop=[CountingStop("x" * 10_000)])
    deltas = ["ab", "cd", "ef"]

    released = "".join(trimmer.push(delta) for delta in deltas) + trimmer.finish()

    assert released == "abcdef"
    assert CountingStop.prefixes <= sum(len(delta) for delta in deltas)


def test_chat_asgi_send_failure_aborts_backend_and_cleans_state() -> None:
    async def run() -> None:
        client, coordinator, control_plane = streaming_client()
        request_id = "req-asgi-disconnect"
        request = ChatCompletionRequest(
            model="qwen3-omni",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
        )
        response = _ClosableStreamingResponse(
            chat_stream(
                client=client,
                gen_req=GenerateRequest(
                    model="qwen3-omni", prompt="hello", stream=True
                ),
                request_id=request_id,
                response_id=f"chatcmpl-{request_id}",
                created=0,
                model="qwen3-omni",
                req=request,
                audio_format="wav",
            ),
            media_type="text/event-stream",
        )

        body_ready = asyncio.Event()

        async def send(message: dict[str, Any]) -> None:
            if message["type"] != "http.response.body":
                return
            body_ready.set()
            raise RuntimeError("client vanished during body send")

        async def receive() -> dict[str, Any]:
            await asyncio.Event().wait()
            return {"type": "http.disconnect"}

        scope = http_scope(path="/v1/chat/completions", spec_version="2.4")
        response_task = asyncio.create_task(response(scope, receive, send))
        for _ in range(100):
            if request_id in coordinator.stream_queues:
                break
            await asyncio.sleep(0)
        await coordinator.handle_stream(
            StreamMessage(
                request_id=request_id,
                from_stage="decode",
                chunk={"text": "hello", "modality": "text"},
                modality="text",
            )
        )

        await body_ready.wait()
        with pytest.raises(RuntimeError, match="client vanished during body send"):
            await response_task
        assert [msg.request_id for msg in control_plane.aborts] == [request_id]
        assert request_id not in coordinator.requests
        assert request_id not in coordinator.stream_queues
        assert request_id not in coordinator.completion_futures

    asyncio.run(run())


def test_chat_asgi_receive_disconnect_aborts_backend_and_cleans_state() -> None:
    async def run() -> None:
        blocking_control_plane = BlockingAbortControlPlane()
        client, coordinator, control_plane = streaming_client(blocking_control_plane)
        request_id = "req-asgi-receive-disconnect"
        request = ChatCompletionRequest(
            model="qwen3-omni",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
        )
        response = _ClosableStreamingResponse(
            chat_stream(
                client=client,
                gen_req=GenerateRequest(
                    model="qwen3-omni", prompt="hello", stream=True
                ),
                request_id=request_id,
                response_id=f"chatcmpl-{request_id}",
                created=0,
                model="qwen3-omni",
                req=request,
                audio_format="wav",
            ),
            media_type="text/event-stream",
        )

        first_body_sent = asyncio.Event()
        disconnected = asyncio.Event()

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.body" and message.get("body"):
                first_body_sent.set()

        async def receive() -> dict[str, Any]:
            await disconnected.wait()
            return {"type": "http.disconnect"}

        response_task = asyncio.create_task(
            response(
                http_scope(
                    path="/v1/chat/completions",
                    spec_version="2.3",
                ),
                receive,
                send,
            )
        )
        for _ in range(100):
            if request_id in coordinator.stream_queues:
                break
            await asyncio.sleep(0)
        await coordinator.handle_stream(
            StreamMessage(
                request_id=request_id,
                from_stage="decode",
                chunk={"text": "hello", "modality": "text"},
                modality="text",
            )
        )

        await first_body_sent.wait()
        disconnected.set()
        await blocking_control_plane.abort_started.wait()
        await asyncio.wait_for(response_task, timeout=1)

        assert [msg.request_id for msg in control_plane.aborts] == [request_id]
        assert blocking_control_plane.abort_cancelled is False
        abort_task = coordinator.abort_tasks[request_id]
        assert request_id in coordinator.requests
        assert request_id not in coordinator.stream_queues
        assert request_id not in coordinator.completion_futures

        blocking_control_plane.release_abort.set()
        assert await asyncio.wait_for(asyncio.shield(abort_task), timeout=1) is True
        await asyncio.sleep(0)

        assert request_id not in coordinator.requests
        assert request_id not in coordinator.stream_queues
        assert request_id not in coordinator.completion_futures
        assert request_id not in coordinator.abort_tasks

    asyncio.run(run())


def test_chat_asgi_task_cancellation_aborts_backend_and_stays_cancelled() -> None:
    async def run() -> None:
        client, coordinator, control_plane = streaming_client()
        request_id = "req-asgi-cancelled"
        request = ChatCompletionRequest(
            model="qwen3-omni",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
        )
        response = _ClosableStreamingResponse(
            chat_stream(
                client=client,
                gen_req=GenerateRequest(
                    model="qwen3-omni", prompt="hello", stream=True
                ),
                request_id=request_id,
                response_id=f"chatcmpl-{request_id}",
                created=0,
                model="qwen3-omni",
                req=request,
                audio_format="wav",
            ),
            media_type="text/event-stream",
        )

        async def send(message: dict[str, Any]) -> None:
            return

        async def receive() -> dict[str, Any]:
            await asyncio.Event().wait()
            return {"type": "http.disconnect"}

        response_task = asyncio.create_task(
            response(
                http_scope(
                    path="/v1/chat/completions",
                    spec_version="2.4",
                ),
                receive,
                send,
            )
        )
        for _ in range(100):
            if request_id in coordinator.stream_queues:
                break
            await asyncio.sleep(0)

        response_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await response_task

        assert [msg.request_id for msg in control_plane.aborts] == [request_id]
        assert request_id not in coordinator.requests
        assert request_id not in coordinator.stream_queues
        assert request_id not in coordinator.completion_futures

    asyncio.run(run())


def test_client_completion_stream_close_reaches_coordinator_owner() -> None:
    async def run() -> None:
        client, coordinator, control_plane = streaming_client()
        request_id = "req-client-close"
        stream = client.completion_stream(
            GenerateRequest(model="qwen3-omni", prompt="hello", stream=True),
            request_id=request_id,
        )
        first_chunk = asyncio.create_task(anext(stream))
        for _ in range(100):
            if request_id in coordinator.stream_queues:
                break
            await asyncio.sleep(0)
        await coordinator.handle_stream(
            StreamMessage(
                request_id=request_id,
                from_stage="decode",
                chunk={"text": "hello", "modality": "text"},
                modality="text",
            )
        )
        await first_chunk
        await stream.aclose()

        assert [msg.request_id for msg in control_plane.aborts] == [request_id]
        assert request_id not in coordinator.requests
        assert request_id not in coordinator.stream_queues
        assert request_id not in coordinator.completion_futures

    asyncio.run(run())


def test_transcription_stream_close_reaches_coordinator_owner() -> None:
    async def run() -> None:
        client, coordinator, control_plane = streaming_client()
        request_id = "req-transcription-close"
        stream = _transcription_stream(
            client.generate(
                GenerateRequest(model="whisper", prompt="hello", stream=True),
                request_id=request_id,
            ),
            first_chunk=None,
            request_id=request_id,
            adapter=IdentityTranscriptionAdapter(),
            duration_s=1.0,
        )
        first_event = asyncio.create_task(anext(stream))
        for _ in range(100):
            if request_id in coordinator.stream_queues:
                break
            await asyncio.sleep(0)
        await coordinator.handle_stream(
            StreamMessage(
                request_id=request_id,
                from_stage="decode",
                chunk={"text": "hello", "modality": "text"},
                modality="text",
            )
        )
        await first_event
        await stream.aclose()

        assert [msg.request_id for msg in control_plane.aborts] == [request_id]
        assert request_id not in coordinator.requests
        assert request_id not in coordinator.stream_queues
        assert request_id not in coordinator.completion_futures

    asyncio.run(run())


@pytest.mark.parametrize(
    "sampling_fields",
    [{}, {"temperature": None, "top_p": None, "top_k": None, "seed": None}],
)
def test_chat_request_leaves_unset_sampling_fields_out_of_params(
    sampling_fields: dict[str, None],
) -> None:
    req = ChatCompletionRequest(
        model="qwen3-omni",
        messages=[{"role": "user", "content": "hello"}],
        **sampling_fields,
    )

    params = Client.build_omni_request(build_chat_generate_request(req)).params

    assert not {
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
        "presence_penalty",
        "seed",
    } & set(params)


@pytest.mark.parametrize("use_audio_in_video", [True, False])
@pytest.mark.parametrize(
    ("content", "videos"),
    [
        ("hello", ["clip.mp4"]),
        ([{"type": "video_url", "video_url": {"url": "clip.mp4"}}], None),
    ],
)
def test_chat_request_forwards_video_options(
    content: str | list[dict[str, object]],
    videos: list[str] | None,
    use_audio_in_video: bool,
) -> None:
    req = ChatCompletionRequest(
        model="qwen3-omni",
        messages=[{"role": "user", "content": content}],
        videos=videos,
        use_audio_in_video=use_audio_in_video,
        video_fps=4.0,
        video_max_frames=8,
    )

    inputs = extract_inputs(build_chat_generate_request(req))

    assert inputs["use_audio_in_video"] is use_audio_in_video
    assert inputs["video_fps"] == 4.0
    assert inputs["video_max_frames"] == 8


def test_chat_request_forwards_mm_processor_kwargs() -> None:
    req = ChatCompletionRequest(
        model="MiniCPM-o-5.5",
        messages=[{"role": "user", "content": "hello"}],
        mm_processor_kwargs={"max_slice_nums": 1, "use_image_id": False},
    )

    omni_request = Client.build_omni_request(build_chat_generate_request(req))

    assert omni_request.metadata["mm_processor_kwargs"] == {
        "max_slice_nums": 1,
        "use_image_id": False,
    }


def test_chat_request_keeps_every_set_sampling_value() -> None:
    req = ChatCompletionRequest(
        model="qwen3-omni",
        messages=[{"role": "user", "content": "hello"}],
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.5,
        seed=7,
    )

    params = Client.build_omni_request(build_chat_generate_request(req)).params

    assert {
        name: params[name]
        for name in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "seed",
        )
    } == {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.5,
        "seed": 7,
    }


def test_chat_request_ignores_undeclared_fields() -> None:
    req = ChatCompletionRequest(
        model="qwen3-omni",
        messages=[{"role": "user", "content": "hello"}],
        speaker="Aiden",
        max_new_tokens=5,
    )

    params = Client.build_omni_request(build_chat_generate_request(req)).params

    assert "speaker" not in params
    assert "max_new_tokens" not in params


@pytest.mark.parametrize("response_format", [None, "wav", "pcm"])
def test_speech_stream_defaults_to_audio_with_wav_or_pcm(
    response_format: Literal["wav", "pcm"] | None,
) -> None:
    """Audio streaming defaults to WAV and honors explicit WAV or PCM."""
    client = TestClient(
        create_app(SuccessfulSpeechClient(), model_name="higgs-audio-v2")
    )

    payload = {
        "model": "higgs-audio-v2",
        "input": "hello",
        "voice": "default",
        "stream": True,
    }
    if response_format is not None:
        payload["response_format"] = response_format
    else:
        pass
    response = client.post(
        "/v1/audio/speech", json=payload, headers={"x-request-id": "caller-1"}
    )

    selected_format = response_format or "wav"
    expected = encode_pcm([0.0, 0.1, -0.1, 0.0], sample_rate=24000)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(f"audio/{selected_format}")
    assert response.headers["x-sample-rate"] == "24000"
    assert response.headers["x-channels"] == "1"
    assert response.headers["x-bit-depth"] == "16"
    if selected_format == "wav":
        assert struct.unpack("<4sI4s4sIHHIIHH4sI", response.content[:44]) == (
            b"RIFF",
            0xFFFFFFFF,
            b"WAVE",
            b"fmt ",
            16,
            1,
            1,
            24000,
            48000,
            2,
            16,
            b"data",
            0xFFFFFFFF,
        )
        assert response.content[44:] == expected
    else:
        assert response.content == expected
    outcome_id = response.headers["x-sglang-omni-speech-id"]
    assert client.get(f"/v1/audio/speech/{outcome_id}").json() == {
        "request_id": outcome_id,
        "finish_reason": "stop",
        "usage": None,
    }
    assert client.get("/v1/audio/speech/speech-unknown").status_code == 404


def test_speech_outcome_identity_is_independent_of_reused_correlation_ids() -> None:
    client = TestClient(
        create_app(TerminalChunkStreamingSpeechClient(), model_name="s2-pro")
    )
    outcome_ids: set[str] = set()
    for _ in range(2):
        response = client.post(
            "/v1/audio/speech",
            json={"input": "hello", "stream": True, "response_format": "pcm"},
            headers={"x-request-id": "trace/a"},
        )
        assert response.status_code == 200
        outcome_id = response.headers["x-sglang-omni-speech-id"]
        outcome_ids.add(outcome_id)
        outcome = client.get(f"/v1/audio/speech/{outcome_id}")
        assert outcome.status_code == 200
        assert outcome.json()["request_id"] == outcome_id
        assert outcome.json()["finish_reason"] == "length"
    assert len(outcome_ids) == 2


def test_speech_stream_keeps_pcm16_samples_and_only_appends_the_terminal_tail() -> None:
    stream = SpeechAudioStream(output_sample_rate=None, speed=1.0)
    prefix = struct.pack("<hhh", -32768, 1, 32767)
    middle = struct.pack("<hh", 0, -1)
    tail = struct.pack("<h", 12345)
    for packet in (prefix, middle):
        assert stream.push(GenerateChunk(request_id="r", audio_data=packet)) == packet
    terminal = GenerateChunk(
        request_id="r", audio_data=prefix + middle + tail, finish_reason="stop"
    )
    assert stream.push(terminal) == tail
    assert stream.emitted_samples == 6
    assert stream.push(terminal) is None
    assert stream.finish() is None


def test_speech_stream_rejects_an_incomplete_pcm16_sample() -> None:
    stream = SpeechAudioStream(output_sample_rate=None, speed=1.0)
    with pytest.raises(ValueError, match="Incomplete PCM16"):
        stream.push(GenerateChunk(request_id="r", audio_data=b"\x01"))


def test_speech_stream_headers_use_chunk_sample_rate() -> None:
    client = TestClient(
        create_app(SuccessfulSpeechClient(sample_rate=44100), model_name="s2-pro")
    )

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "s2-pro",
            "input": "hello",
            "voice": "default",
            "stream": True,
            "response_format": "wav",
        },
    )

    expected = encode_pcm([0.0, 0.1, -0.1, 0.0], sample_rate=44100)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/wav")
    assert response.headers["x-sample-rate"] == "44100"
    assert response.headers["x-channels"] == "1"
    assert response.headers["x-bit-depth"] == "16"
    assert response.content[:4] == b"RIFF"
    assert struct.unpack("<I", response.content[24:28]) == (44100,)
    assert response.content[44:] == expected


@pytest.mark.parametrize("response_format", ["wav", "pcm"])
def test_speech_stream_records_terminal_state_from_a_later_chunk(
    response_format: Literal["wav", "pcm"],
) -> None:
    client = TestClient(
        create_app(TerminalChunkStreamingSpeechClient(), model_name="s2-pro")
    )

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "s2-pro",
            "input": "hello",
            "voice": "default",
            "stream": True,
            "response_format": response_format,
        },
    )
    assert response.status_code == 200
    expected_audio = encode_pcm([0.0, 0.1, -0.1, 0.0], sample_rate=24000)
    if response_format == "wav":
        assert response.content[:4] == b"RIFF"
        assert response.content[44:] == expected_audio
    else:
        assert response.content == expected_audio

    outcome = client.get(
        f"/v1/audio/speech/{response.headers['x-sglang-omni-speech-id']}"
    )
    assert outcome.status_code == 200
    assert outcome.json()["finish_reason"] == "length"
    assert outcome.json()["usage"]["completion_tokens"] == 120


def test_store_evicts_the_oldest_outcome_past_max_entries() -> None:
    outcomes = SpeechStreamOutcomes(max_entries=1)
    outcomes.record("speech-1", "stop", None, None)
    outcomes.record("speech-2", "length", UsageInfo(completion_tokens=120), None)

    assert outcomes.get("speech-1") is None
    newest = outcomes.get("speech-2")
    assert newest is not None
    assert newest.finish_reason == "length"
    assert newest.usage is not None and newest.usage.completion_tokens == 120


@pytest.mark.parametrize("response_format", ["wav", "pcm"])
def test_raw_audio_send_failure_aborts_inner_speech_stream(
    response_format: Literal["wav", "pcm"],
) -> None:
    """A disconnect while sending the WAV header must release generation."""

    async def drive() -> None:
        client = PrefetchedBlockingStreamingSpeechClient()
        speech_stream_outcomes = SpeechStreamOutcomes(max_entries=8)
        response = await speech_audio_response(
            request=ConnectedRequest(),
            client=client,
            gen_req=GenerateRequest(model="s2-pro", prompt="hello", stream=True),
            request_id="req-1",
            speed=1.0,
            response_format=response_format,
            speech_stream_outcomes=speech_stream_outcomes,
            stream_format="audio",
            enable_speech_sse_named_events=False,
            return_spec_tokens_details=False,
        )

        async def receive() -> Message:
            await asyncio.Event().wait()
            return {"type": "http.disconnect"}

        async def send(message: Message) -> None:
            if message["type"] == "http.response.body" and message.get("body"):
                if response_format == "wav":
                    assert message["body"][:4] == b"RIFF"
                    assert len(message["body"]) == 44
                else:
                    assert message["body"] == encode_pcm([0.0, 0.1, -0.1, 0.0], 24000)
                raise RuntimeError("client disconnected during audio send")
            else:
                pass

        with pytest.raises(RuntimeError, match="client disconnected during audio send"):
            await response(
                http_scope(path="/v1/audio/speech", spec_version="2.4"),
                receive,
                send,
            )
        assert client.aborted == ["req-1"]
        assert speech_stream_outcomes.get("req-1") is None

    asyncio.run(drive())


def test_raw_pcm_response_disconnect_before_first_chunk_aborts_request() -> None:
    async def drive() -> None:
        client = BlockingFirstAudioStreamingSpeechClient()
        request = DisconnectingRequest()
        task = asyncio.create_task(
            speech_audio_response(
                request=request,
                client=client,
                gen_req=GenerateRequest(model="s2-pro", prompt="hello", stream=True),
                request_id="req-1",
                speed=1.0,
                output_sample_rate=None,
                speech_stream_outcomes=SpeechStreamOutcomes(max_entries=8),
                stream_format="audio",
                enable_speech_sse_named_events=False,
                return_spec_tokens_details=False,
            )
        )
        await client.started.wait()
        request.disconnected.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert client.aborted == ["req-1"]

    asyncio.run(drive())


def test_sse_speech_response_close_aborts_inner_speech_stream() -> None:
    async def drive() -> None:
        client = PrefetchedBlockingStreamingSpeechClient()
        response = await speech_audio_response(
            request=ConnectedRequest(),
            client=client,
            gen_req=GenerateRequest(model="s2-pro", prompt="hello", stream=True),
            request_id="req-1",
            speed=1.0,
            output_sample_rate=None,
            stream_format="sse",
            response_format="pcm",
            speech_stream_outcomes=SpeechStreamOutcomes(max_entries=8),
            enable_speech_sse_named_events=False,
            return_spec_tokens_details=False,
        )
        body = response.body_iterator
        assert (await anext(body)).startswith("data: ")
        await body.aclose()
        assert client.aborted == ["req-1"]

    asyncio.run(drive())


def parse_speech_sse_events(
    response_text: str, enable_speech_sse_named_events: bool
) -> list[dict[str, object]]:
    events = []
    for event_block in response_text.strip().split("\n\n"):
        frame_lines = event_block.splitlines()
        data_line = frame_lines[-1]
        assert data_line.startswith("data: ")
        event = json.loads(data_line.removeprefix("data: "))
        if enable_speech_sse_named_events:
            assert frame_lines == [f"event: {event['type']}", data_line]
        else:
            assert frame_lines == [data_line]
        events.append(event)
    return events


@pytest.mark.parametrize(
    (
        "response_format",
        "usage_first",
        "usage_kind",
        "finish_reason",
        "enable_speech_sse_named_events",
    ),
    [
        (None, False, "speech", "length", False),
        ("wav", True, "pipeline", "stop", False),
        ("pcm", False, "missing", "unknown", False),
        ("pcm", False, "zero", "stop", False),
        ("wav", True, "pipeline", "stop", True),
    ],
)
def test_speech_sse_preserves_audio_and_reports_terminal_usage(
    response_format: Literal["wav", "pcm"] | None,
    usage_first: bool,
    usage_kind: Literal["speech", "pipeline", "missing", "zero"],
    finish_reason: Literal["stop", "length", "unknown"],
    enable_speech_sse_named_events: bool,
) -> None:
    """SSE preserves audio, terminal state, and absent or explicitly zero usage."""
    usage = UsageInfo(prompt_tokens=3, completion_tokens=2, total_tokens=5)
    if usage_kind == "speech":
        usage.speech_input_tokens = 7
        usage.speech_output_tokens = 11
        expected_usage = {"input_tokens": 7, "output_tokens": 11, "total_tokens": 18}
    elif usage_kind == "pipeline":
        expected_usage = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    elif usage_kind == "zero":
        usage.speech_input_tokens = 0
        usage.speech_output_tokens = 0
        expected_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    else:
        usage = None
        expected_usage = None
    audio_samples = [[0.0, 0.1] * 1200, [-0.1, 0.0] * 2400]
    chunks = [
        GenerateChunk(
            request_id="speech-contract",
            modality="audio",
            audio_data=samples,
            sample_rate=24000,
        )
        for samples in audio_samples
    ]
    if usage is not None:
        usage_chunk = GenerateChunk(
            request_id="speech-contract",
            modality="audio",
            usage=usage,
            spec_tokens_details=SPEC_TOKENS_DETAILS if usage_kind == "speech" else None,
        )
        if usage_first:
            chunks.insert(0, usage_chunk)
        else:
            chunks.append(usage_chunk)
    else:
        pass
    chunks.append(
        GenerateChunk(
            request_id="speech-contract",
            modality="audio",
            finish_reason=None if finish_reason == "unknown" else "stop",
            model_finish_reason="length" if finish_reason == "length" else None,
        )
    )
    speech_client = ScriptedStreamingSpeechClient(chunks)
    client = TestClient(
        create_app(
            speech_client,
            model_name="tts",
            enable_speech_sse_named_events=enable_speech_sse_named_events,
        )
    )
    request_body = {
        "input": "hello",
        "stream_format": "sse",
        "return_spec_tokens_details": usage_kind == "speech",
    }
    if response_format is not None:
        request_body["response_format"] = response_format
    else:
        pass

    response = client.post("/v1/audio/speech", json=request_body)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-sample-rate"] == "24000"
    assert response.headers["x-channels"] == "1"
    assert response.headers["x-bit-depth"] == "16"
    events = parse_speech_sse_events(response.text, enable_speech_sse_named_events)
    selected_format = response_format or "wav"
    delta_events = events[:-1]
    for event in delta_events:
        assert event["type"] == "speech.audio.delta"
        assert event["response_format"] == selected_format
    audio_bytes = b"".join(base64.b64decode(event["audio"]) for event in delta_events)
    if selected_format == "wav":
        wav_header = audio_bytes[:44]
        audio_bytes = audio_bytes[44:]
        assert len(wav_header) == 44
        assert wav_header[:4] == b"RIFF"
        assert struct.unpack("<I", wav_header[4:8]) == (0xFFFFFFFF,)
        assert wav_header[8:16] == b"WAVEfmt "
        assert struct.unpack("<HHIIHH", wav_header[20:36]) == (
            1,
            1,
            24000,
            48000,
            2,
            16,
        )
        assert wav_header[36:40] == b"data"
        assert struct.unpack("<I", wav_header[40:44]) == (0xFFFFFFFF,)
    else:
        pass
    assert audio_bytes == b"".join(
        encode_pcm(samples, 24000) for samples in audio_samples
    )
    assert events[-1]["type"] == "speech.audio.done"
    assert events[-1]["duration"] == pytest.approx(0.3)
    assert events[-1]["finish_reason"] == finish_reason
    assert events[-1]["usage"] == expected_usage
    if usage_kind == "speech":
        assert events[-1]["sglext"] == {"spec_tokens_details": SPEC_TOKENS_DETAILS}
    else:
        assert "sglext" not in events[-1]
    assert "[DONE]" not in response.text
    assert "x-sglang-omni-speech-id" not in response.headers
    assert speech_client.closed is True
    assert speech_client.aborted == []


@pytest.mark.parametrize(
    ("response_format", "speed", "expected_samples", "expected_duration_seconds"),
    [("wav", 0.25, 19200, 0.8), ("pcm", 4.0, 1200, 0.05)],
)
def test_speech_sse_speed_changes_audio_length_and_duration(
    response_format: Literal["wav", "pcm"],
    speed: float,
    expected_samples: int,
    expected_duration_seconds: float,
) -> None:
    """SSE duration describes the speed-adjusted PCM and excludes the WAV header."""
    speech_client = ScriptedStreamingSpeechClient(
        [
            GenerateChunk(
                request_id="speech-speed",
                modality="audio",
                audio_data=[0.1] * 4800,
                sample_rate=24000,
                finish_reason="stop",
            )
        ]
    )
    client = TestClient(create_app(speech_client, model_name="tts"))

    response = client.post(
        "/v1/audio/speech",
        json={
            "input": "hello",
            "stream_format": "sse",
            "response_format": response_format,
            "speed": speed,
        },
    )

    assert response.status_code == 200
    assert response.headers["x-sample-rate"] == "24000"
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.iter_lines()
        if line.startswith("data: ")
    ]
    audio_bytes = b"".join(base64.b64decode(event["audio"]) for event in events[:-1])
    if response_format == "wav":
        assert audio_bytes[:4] == b"RIFF"
        audio_bytes = audio_bytes[44:]
    else:
        pass
    assert len(audio_bytes) == expected_samples * 2
    assert audio_bytes == encode_pcm([0.1] * expected_samples, 24000)
    assert events[-1]["type"] == "speech.audio.done"
    assert events[-1]["duration"] == pytest.approx(expected_duration_seconds)
    assert events[-1]["finish_reason"] == "stop"
    assert events[-1]["usage"] is None


@pytest.mark.parametrize(
    (
        "failure",
        "has_partial_audio",
        "expected_message",
        "expected_error_type",
        "expected_status_code",
        "expected_error_code",
        "enable_speech_sse_named_events",
        "expected_error_event_type",
    ),
    [
        (
            "before-audio",
            False,
            "vocoder failed",
            "server_error",
            500,
            None,
            False,
            "error",
        ),
        (
            "empty-audio",
            False,
            "No audio output generated",
            "server_error",
            500,
            None,
            False,
            "error",
        ),
        (
            "after-audio",
            True,
            "vocoder failed",
            "server_error",
            200,
            500,
            False,
            "error",
        ),
        (
            "sample-rate-change",
            True,
            "sample rate changed",
            "server_error",
            200,
            500,
            False,
            "error",
        ),
        (
            "after-audio",
            True,
            "vocoder failed",
            "server_error",
            200,
            500,
            True,
            "speech.audio.error",
        ),
        (
            "sample-rate-change",
            True,
            "sample rate changed",
            "server_error",
            200,
            500,
            True,
            "speech.audio.error",
        ),
        (
            "invalid-input",
            False,
            "Unsupported Qwen3-TTS CustomVoice speaker 'unknown'",
            "BadRequestError",
            400,
            400,
            False,
            "error",
        ),
        (
            "queue-full",
            False,
            QueueFullError.MESSAGE,
            "server_error",
            503,
            None,
            False,
            "error",
        ),
    ],
)
def test_speech_sse_generation_errors_preserve_http_and_stream_contracts(
    failure: Literal[
        "before-audio",
        "empty-audio",
        "after-audio",
        "sample-rate-change",
        "invalid-input",
        "queue-full",
    ],
    has_partial_audio: bool,
    expected_message: str,
    expected_error_type: Literal["BadRequestError", "server_error"],
    expected_status_code: int,
    expected_error_code: int | None,
    enable_speech_sse_named_events: bool,
    expected_error_event_type: Literal["error", "speech.audio.error"],
) -> None:
    """Failures retain HTTP errors before audio and terminal events after audio."""
    first_chunk = GenerateChunk(
        request_id="speech-contract",
        modality="audio",
        audio_data=[0.0, 0.1],
        sample_rate=24000,
    )
    if failure == "before-audio":
        chunks = [RuntimeError("vocoder failed")]
    elif failure == "invalid-input":
        chunks = [ValueError("Unsupported Qwen3-TTS CustomVoice speaker 'unknown'")]
    elif failure == "queue-full":
        chunks = [QueueFullError("backend overloaded")]
    elif failure == "empty-audio":
        chunks = [
            GenerateChunk(
                request_id="speech-contract",
                modality="audio",
                audio_data=[],
                sample_rate=24000,
                finish_reason="stop",
            )
        ]
    elif failure == "after-audio":
        chunks = [first_chunk, RuntimeError("vocoder failed")]
    else:
        chunks = [
            first_chunk,
            GenerateChunk(
                request_id="speech-contract",
                modality="audio",
                audio_data=[0.2],
                sample_rate=44100,
            ),
        ]
    speech_client = ScriptedStreamingSpeechClient(chunks)
    client = TestClient(
        create_app(
            speech_client,
            model_name="tts",
            enable_speech_sse_named_events=enable_speech_sse_named_events,
        )
    )

    response = client.post(
        "/v1/audio/speech",
        json={
            "input": "hello",
            "stream": True,
            "stream_format": "sse",
            "response_format": "pcm",
        },
    )

    assert response.status_code == expected_status_code
    if has_partial_audio:
        assert response.headers["content-type"].startswith("text/event-stream")
        events = parse_speech_sse_events(response.text, enable_speech_sse_named_events)
        assert [event["type"] for event in events] == [
            "speech.audio.delta",
            expected_error_event_type,
        ]
        assert base64.b64decode(events[0]["audio"]) == encode_pcm([0.0, 0.1], 24000)
        error = events[-1]["error"]
        assert error["partial_audio"] is True
        assert error["action"] == "discard"
    else:
        assert response.headers["content-type"] == "application/json"
        error = response.json()["error"]
    assert expected_message in error["message"]
    assert error["type"] == expected_error_type
    assert error["param"] is None
    assert error["code"] == expected_error_code
    assert "[DONE]" not in response.text
    assert speech_client.closed is True
    assert len(speech_client.aborted) == (0 if failure == "empty-audio" else 1)


@pytest.mark.parametrize("disconnect_after_audio", [False, True])
def test_speech_sse_disconnect_aborts_generation(
    disconnect_after_audio: bool,
) -> None:
    """Disconnects before or after audio must release the active request."""

    async def drive() -> None:
        if disconnect_after_audio:
            speech_client = PrefetchedBlockingStreamingSpeechClient()
        else:
            speech_client = BlockingFirstAudioStreamingSpeechClient()
        application = create_app(speech_client, model_name="tts")
        request_bytes = json.dumps(
            {
                "input": "hello",
                "stream": True,
                "stream_format": "sse",
                "response_format": "pcm",
            }
        ).encode()
        request_received = False
        response_started = asyncio.Event()
        audio_sent = asyncio.Event()
        disconnected = asyncio.Event()
        response_bodies: list[bytes] = []

        async def receive() -> Message:
            nonlocal request_received
            if not request_received:
                request_received = True
                return {
                    "type": "http.request",
                    "body": request_bytes,
                    "more_body": False,
                }
            else:
                await disconnected.wait()
                return {"type": "http.disconnect"}

        async def send(message: Message) -> None:
            if message["type"] == "http.response.start":
                assert message["status"] == 200
                response_started.set()
            elif message["type"] == "http.response.body" and message.get("body"):
                response_bodies.append(message["body"])
                audio_sent.set()
            else:
                pass

        scope = http_scope(path="/v1/audio/speech", spec_version="2.3")
        scope["headers"] = [(b"content-type", b"application/json")]
        response_task = asyncio.create_task(application(scope, receive, send))
        if disconnect_after_audio:
            await response_started.wait()
            await audio_sent.wait()
            disconnected.set()
            await response_task
        else:
            await speech_client.started.wait()
            disconnected.set()
            with pytest.raises(asyncio.CancelledError):
                await response_task
            assert not response_started.is_set()

        assert len(speech_client.aborted) == 1
        assert b"speech.audio.done" not in b"".join(response_bodies)
        assert b'"type": "error"' not in b"".join(response_bodies)

    asyncio.run(drive())


def test_raw_pcm_speech_request_defers_initial_chunk_to_model() -> None:
    req = CreateSpeechRequest(
        input="hello",
        stream=True,
        response_format="pcm",
    )

    gen_req = SpeechRequestValidator(
        default_model="higgs-audio-v2"
    ).build_generate_request(req)

    assert "initial_codec_chunk_frames" not in gen_req.extra_params


def test_raw_pcm_speech_request_respects_explicit_initial_zero() -> None:
    req = CreateSpeechRequest(
        input="hello",
        stream=True,
        response_format="pcm",
        initial_codec_chunk_frames=0,
    )

    gen_req = SpeechRequestValidator(
        default_model="higgs-audio-v2"
    ).build_generate_request(req)

    assert gen_req.extra_params["initial_codec_chunk_frames"] == 0


def test_speech_response_disconnect_aborts_active_request() -> None:
    async def drive() -> None:
        client = BlockingNonStreamingSpeechClient()
        request = DisconnectingRequest()
        task = asyncio.create_task(
            await_speech_response(
                request=request,
                client=client,
                gen_req=GenerateRequest(model="s2-pro", prompt="hello"),
                request_id="req-1",
                response_format="wav",
                speed=1.0,
                output_sample_rate=None,
            )
        )
        await client.started.wait()
        request.disconnected.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert client.aborted == ["req-1"]

    asyncio.run(drive())


def test_buffered_chat_aborts_its_request_on_client_disconnect() -> None:
    async def drive() -> None:
        client = BlockingCompletionClient()
        request = DisconnectingRequest()
        task = asyncio.create_task(
            chat_non_stream(
                request=request,
                client=client,
                gen_req=GenerateRequest(model="qwen3-omni", prompt="hello"),
                request_id="req-1",
                response_id="chatcmpl-req-1",
                created=0,
                model="qwen3-omni",
                req=ChatCompletionRequest(
                    messages=[{"role": "user", "content": "hello"}]
                ),
                audio_format="wav",
            )
        )
        await client.started.wait()
        request.disconnected.set()
        with pytest.raises(HTTPException, match="Client disconnected"):
            await task
        assert client.aborted == ["req-1"]

    asyncio.run(drive())


def test_speech_to_text_completion_aborts_its_request_on_client_disconnect() -> None:
    async def drive() -> None:
        client = BlockingCompletionClient()
        request = DisconnectingRequest()
        task = asyncio.create_task(
            complete_speech_to_text_request(
                request,
                client,
                GenerateRequest(model="moss-td", prompt="hello"),
                request_id="transcription-1",
                error_log_message="Error transcribing audio for request %s",
            )
        )
        await client.started.wait()
        request.disconnected.set()
        with pytest.raises(HTTPException, match="Client disconnected"):
            await task
        assert client.aborted == ["transcription-1"]

    asyncio.run(drive())


@pytest.mark.parametrize("stream", [False, True])
def test_supported_speech_fields_refuse_an_unknown_field_before_generation(
    stream: bool,
) -> None:
    client_impl = SuccessfulSpeechClient()
    client = TestClient(
        create_app(
            client_impl,
            model_name="tts",
            supported_speech_fields=frozenset(
                {"model", "input", "voice", "response_format", "stream"}
            ),
        )
    )

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "tts",
            "input": "hello",
            "stream": stream,
            "response_format": "pcm" if stream else "wav",
            "stage_sampling": {},
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "stage_sampling"
    assert client_impl.generate_requests == []
    assert client_impl.speech_requests == []


def test_speech_request_passes_only_the_set_sampling_fields() -> None:
    req = CreateSpeechRequest(
        input="hello",
        temperature=0.8,
        top_k=30,
        seed=123,
    )

    gen_req = SpeechRequestValidator(default_model="qwen3-tts").build_generate_request(
        req
    )
    params = Client.build_omni_request(gen_req).params

    assert params["temperature"] == 0.8
    assert params["top_k"] == 30
    assert params["seed"] == 123
    assert not {"top_p", "min_p", "repetition_penalty"} & set(params)


def test_speech_request_passes_streaming_control_fields() -> None:
    req = CreateSpeechRequest(
        input="hello",
        initial_codec_chunk_frames=8,
        x_vector_only_mode=True,
        response_format="pcm",
        stream=True,
    )

    gen_req = SpeechRequestValidator(default_model="qwen3-tts").build_generate_request(
        req
    )
    tts_params = gen_req.metadata["tts_params"]

    assert isinstance(tts_params, dict)
    assert tts_params["initial_codec_chunk_frames"] == 8
    assert tts_params["x_vector_only_mode"] is True
    assert tts_params["response_format"] == "pcm"
    assert gen_req.extra_params == {"initial_codec_chunk_frames": 8}


def test_transcription_request_builds_asr_generate_request() -> None:
    gen_req = build_transcription_generate_request(
        audio_bytes=b"RIFF",
        filename="sample.wav",
        content_type="audio/wav",
        model="openai/whisper-large-v3",
        language="en",
        prompt=None,
        temperature=None,
    )

    assert gen_req.model == "openai/whisper-large-v3"
    assert gen_req.prompt == {
        "audio_bytes": b"RIFF",
        "filename": "sample.wav",
        "content_type": "audio/wav",
    }
    assert gen_req.extra_params == {
        "task": "transcribe",
        "language": "en",
    }
    assert gen_req.sampling.temperature == 0.0
    omni_req = Client.build_omni_request(gen_req)
    assert omni_req.params["temperature"] == 0.0
    assert "repetition_penalty" not in omni_req.params
    assert gen_req.metadata == {"task": "asr"}
    assert gen_req.output_modalities == ["text"]
    assert gen_req.stream is False


def test_transcription_request_preserves_explicit_empty_language() -> None:
    gen_req = build_transcription_generate_request(
        audio_bytes=b"RIFF",
        filename="sample.wav",
        content_type="audio/wav",
        model="Qwen/Qwen3-ASR-1.7B",
        language="",
        prompt=None,
        temperature=None,
    )

    assert gen_req.extra_params["language"] == ""
    omni_req = Client.build_omni_request(gen_req)
    assert omni_req.params["language"] == ""


def test_transcription_request_passes_explicit_temperature() -> None:
    gen_req = build_transcription_generate_request(
        audio_bytes=b"RIFF",
        filename="sample.wav",
        content_type="audio/wav",
        model="openai/whisper-large-v3",
        language="en",
        prompt=None,
        temperature=0.7,
    )

    assert gen_req.sampling.temperature == 0.7
    omni_req = Client.build_omni_request(gen_req)
    assert omni_req.params["temperature"] == 0.7


def test_transcription_request_passes_explicit_max_new_tokens() -> None:
    gen_req = build_transcription_generate_request(
        audio_bytes=b"RIFF",
        filename="sample.wav",
        content_type="audio/wav",
        model="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        language="en",
        prompt=None,
        temperature=None,
        max_new_tokens=4096,
    )

    assert gen_req.model == "OpenMOSS-Team/MOSS-Transcribe-Diarize"
    assert gen_req.sampling.max_new_tokens == 4096
    omni_req = Client.build_omni_request(gen_req)
    assert omni_req.params["max_new_tokens"] == 4096


def wav_upload(duration_s: float, sample_rate: int = 16000) -> bytes:
    """Loud float32 WAV of the given duration."""
    import numpy as np

    from sglang_omni.serve.transcription_chunking import encode_wav

    rng = np.random.default_rng(0)
    samples = int(duration_s * sample_rate)
    return encode_wav(rng.uniform(-0.5, 0.5, samples).astype(np.float32), sample_rate)


def chunking_app(
    transcription_client: Any,
    *,
    max_total_audio_s: float | None = None,
    max_native_clip_s: float | None = None,
    architectures: list[str] | None = None,
    max_concurrent_long_audio_requests: int = 4,
):
    from sglang_omni.config import ResolvedAudioChunking

    policy = ResolvedAudioChunking(
        allow_audio_chunking=True,
        max_audio_clip_s=1.0,
        max_native_clip_s=max_native_clip_s,
        max_total_audio_s=max_total_audio_s,
        min_tail_s=0.5,
        max_concurrent_chunks=8,
        max_concurrent_long_audio_requests=max_concurrent_long_audio_requests,
        condition_on_previous_text=False,
    )
    return create_app(
        transcription_client,
        model_name="asr",
        architectures=architectures,
        audio_chunking=policy,
    )


def chunking_test_client(
    transcription_client: Any,
    *,
    max_total_audio_s: float | None = None,
    max_native_clip_s: float | None = None,
    architectures: list[str] | None = None,
) -> TestClient:
    return TestClient(
        chunking_app(
            transcription_client,
            max_total_audio_s=max_total_audio_s,
            max_native_clip_s=max_native_clip_s,
            architectures=architectures,
        )
    )


class GatedTranscriptionClient:
    """completion() parks every chunk until the test opens the gate."""

    def __init__(self) -> None:
        self.gate = asyncio.Event()
        self.started = asyncio.Event()
        self.requests: list[str] = []
        self.aborted: list[str] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def completion(self, request, *, request_id: str, **kwargs):
        from sglang_omni.client.types import CompletionResult

        self.requests.append(request_id)
        self.started.set()
        await self.gate.wait()
        index = request_id.rsplit("-chunk-", 1)[-1]
        return CompletionResult(request_id=request_id, text=f"part{index}")

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


def asgi_client(app):
    import httpx

    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://asr"
    )


async def post_transcription(client, upload: bytes, name: str = "long.wav"):
    return await client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr"},
        files={"file": (name, upload, "audio/wav")},
    )


def test_long_audio_past_the_admission_cap_is_rejected_before_decoding(
    monkeypatch,
) -> None:
    # Note (Jeffro): One admitted upload holds the only slot; the next long
    # upload must get 503 without ever decoding (the slot is what bounds
    # resident waveforms), and short uploads must not be gated at all.
    from sglang_omni.serve import transcriptions

    decodes: list[int] = []
    real_plan = transcriptions.plan_audio_chunks

    def counting_plan(audio_bytes, chunking):
        decodes.append(1)
        return real_plan(audio_bytes, chunking)

    monkeypatch.setattr(transcriptions, "plan_audio_chunks", counting_plan)

    async def scenario() -> None:
        gated = GatedTranscriptionClient()
        app = chunking_app(gated, max_concurrent_long_audio_requests=1)
        admission = app.state.long_audio_admission
        async with asgi_client(app) as client:
            first = asyncio.create_task(post_transcription(client, wav_upload(2.5)))
            await asyncio.wait_for(gated.started.wait(), timeout=10.0)
            assert admission.active == 1
            assert decodes == [1]

            rejected = await post_transcription(client, wav_upload(2.5))
            assert rejected.status_code == 503
            assert "max_concurrent_long_audio_requests" in rejected.json()["detail"]
            assert decodes == [1]
            assert admission.active == 1

            # A short clip is one engine request with no waveform to hold.
            gated.gate.set()
            short = await post_transcription(client, wav_upload(0.5), "short.wav")
            assert short.status_code == 200

            response = await first
            assert response.status_code == 200
            assert admission.active == 0

            # The slot is free again for the next long upload.
            again = await post_transcription(client, wav_upload(2.5))
            assert again.status_code == 200
            assert admission.active == 0

    asyncio.run(scenario())


def test_long_audio_admission_is_released_when_a_chunk_fails() -> None:
    transcription_client = ChunkRecordingTranscriptionClient(fail_chunk=0)
    app = chunking_app(transcription_client, max_concurrent_long_audio_requests=1)
    client = TestClient(app)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr"},
        files={"file": ("long.wav", wav_upload(2.5), "audio/wav")},
    )
    assert response.status_code == 500
    assert app.state.long_audio_admission.active == 0

    transcription_client.fail_chunk = None
    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr"},
        files={"file": ("long.wav", wav_upload(2.5), "audio/wav")},
    )
    assert response.status_code == 200
    assert app.state.long_audio_admission.active == 0


def test_long_audio_admission_counter_contract() -> None:
    from fastapi import HTTPException

    from sglang_omni.serve.transcriptions import LongAudioAdmission

    with pytest.raises(ValueError):
        LongAudioAdmission(0)
    gate = LongAudioAdmission(2)
    assert gate.try_acquire() and gate.try_acquire()
    assert not gate.try_acquire()
    with pytest.raises(HTTPException) as info:
        gate.acquire_or_reject()
    assert info.value.status_code == 503
    gate.release()
    gate.acquire_or_reject()
    gate.release()
    gate.release()
    with pytest.raises(RuntimeError):
        gate.release()


def test_long_audio_is_transcribed_chunk_by_chunk() -> None:
    transcription_client = ChunkRecordingTranscriptionClient()
    client = chunking_test_client(transcription_client)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr"},
        files={"file": ("long.wav", wav_upload(2.5), "audio/wav")},
    )

    assert response.status_code == 200
    # Chunk count depends on where the energy search cuts; the contract is
    # covered by the splitter tests. Here: more than one chunk, each sent as
    # its own WAV request with an indexed request id (arrival order is
    # scheduling-dependent now that chunks run concurrently).
    count = len(transcription_client.requests)
    assert count > 1
    seen_ids = {request_id for request_id, _ in transcription_client.requests}
    assert {int(rid.rsplit("-chunk-", 1)[-1]) for rid in seen_ids} == set(range(count))
    for _, request in transcription_client.requests:
        assert isinstance(request.prompt, dict)
        assert isinstance(request.prompt["audio_bytes"], bytes)
        assert request.prompt["audio_bytes"][:4] == b"RIFF"
        assert request.prompt["content_type"] == "audio/wav"
    # Chunk texts are assembled in span order regardless of completion order.
    expected_text = " ".join(f"part{index}" for index in range(count))
    assert response.json()["text"] == expected_text
    # usage reports the whole upload, not one chunk.
    assert response.json()["usage"] == {"seconds": 3, "type": "duration"}


def test_chunked_subtitle_format_is_rejected_before_inference() -> None:
    transcription_client = ChunkRecordingTranscriptionClient()
    client = chunking_test_client(
        transcription_client,
        architectures=["MossTranscribeDiarizeForConditionalGeneration"],
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", "response_format": "srt"},
        files={"file": ("long.wav", wav_upload(2.5), "audio/wav")},
    )

    assert response.status_code == 400
    assert "does not support chunked transcription" in response.json()["detail"]
    assert transcription_client.requests == []


def test_noise_floor_chunks_are_skipped_not_transcribed() -> None:
    # A TTS-runaway-shaped upload: loud speech then a ~-70 dBFS noise floor.
    # Floor-only chunks hallucinate when decoded, so they must never be sent.
    import numpy as np

    from sglang_omni.serve.transcription_chunking import encode_wav

    rng = np.random.default_rng(0)
    loud = rng.uniform(-0.5, 0.5, 8000).astype(np.float32)
    floor = rng.uniform(-3e-4, 3e-4, 32000).astype(np.float32)
    upload = encode_wav(np.concatenate([loud, floor]), 16000)

    transcription_client = ChunkRecordingTranscriptionClient()
    client = chunking_test_client(transcription_client)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr"},
        files={"file": ("runaway.wav", upload, "audio/wav")},
    )

    assert response.status_code == 200
    # Only the chunk holding speech reached the engine; the floor-only
    # chunks were answered locally with empty text.
    assert len(transcription_client.requests) == 1
    assert response.json()["text"] == "part0"
    # usage still reports the whole upload, skipped chunks included.
    assert response.json()["usage"] == {"seconds": 3, "type": "duration"}


def test_streamed_long_audio_is_rejected_explicitly() -> None:
    # Streaming cannot chunk; without this 400 a too-long upload would run
    # as a single request and truncate (observed live: 243s audio came back
    # 20% short with HTTP 200). No native limit declared here, so the guard
    # falls back to the chunk length.
    transcription_client = ChunkRecordingTranscriptionClient()
    client = chunking_test_client(transcription_client)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", "stream": "true"},
        files={"file": ("long.wav", wav_upload(2.5), "audio/wav")},
    )

    assert response.status_code == 400
    assert "stream=false" in response.json()["detail"]
    assert transcription_client.requests == []


def count_duration_probes(monkeypatch) -> list[int]:
    from sglang_omni.serve import speech_to_text, transcriptions

    calls: list[int] = []
    real_probe = speech_to_text.probe_audio_duration

    def counting_probe(audio_bytes: bytes) -> float:
        calls.append(1)
        return real_probe(audio_bytes)

    monkeypatch.setattr(speech_to_text, "probe_audio_duration", counting_probe)
    monkeypatch.setattr(transcriptions, "_probe_audio_duration", counting_probe)
    return calls


def test_non_streaming_transcription_probes_the_upload_once(monkeypatch) -> None:
    # The handler probes in a worker thread and hands the duration to the
    # response assembly. A second probe per request was measurable: SeedTTS
    # CI runs ~150 short requests/s, and each sync probe blocks the event
    # loop for the whole process.
    calls = count_duration_probes(monkeypatch)
    client = chunking_test_client(SuccessfulTranscriptionClient())

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr"},
        files={"file": ("short.wav", wav_upload(0.5), "audio/wav")},
    )

    assert response.status_code == 200
    assert len(calls) == 1


def test_streaming_transcription_probes_the_upload_once(monkeypatch) -> None:
    calls = count_duration_probes(monkeypatch)
    client = chunking_test_client(SuccessfulTranscriptionClient())

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", "stream": "true"},
        files={"file": ("short.wav", wav_upload(0.5), "audio/wav")},
    )

    assert response.status_code == 200
    assert len(calls) == 1


class RequestIdRecordingTranscriptionClient(SuccessfulTranscriptionClient):
    """Keeps the request ID of every generation."""

    def __init__(self) -> None:
        super().__init__()
        self.request_ids: list[str | None] = []

    async def completion(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ):
        self.request_ids.append(request_id)
        return await super().completion(
            request, request_id=request_id, audio_format=audio_format
        )

    async def generate(
        self,
        request: GenerateRequest,
        request_id: str | None = None,
    ):
        self.request_ids.append(request_id)
        async for chunk in super().generate(request, request_id):
            yield chunk


@pytest.mark.parametrize("stream", ["false", "true"])
@pytest.mark.parametrize("caller_request_id", [None, "turn-ab12-partial_asr-cd34.5"])
def test_a_transcription_is_named_after_the_callers_request_id(
    stream: str, caller_request_id: str | None
) -> None:
    """The server took its own ID over the caller's X-Request-Id and sent no ID in a non-stream answer."""
    transcription_client = RequestIdRecordingTranscriptionClient()
    client = chunking_test_client(transcription_client)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", "stream": stream},
        files={"file": ("short.wav", wav_upload(0.5), "audio/wav")},
        headers=(
            {} if caller_request_id is None else {"X-Request-Id": caller_request_id}
        ),
    )

    assert response.status_code == 200
    answered_request_id = response.headers["X-Request-Id"]
    assert transcription_client.request_ids == [answered_request_id]
    if caller_request_id is None:
        assert answered_request_id.startswith("transcription-")
    else:
        assert answered_request_id == caller_request_id


@pytest.mark.parametrize("caller_request_id", ["", "a" * 129, "turn:1", "turn/1"])
def test_a_transcription_refuses_a_malformed_request_id(caller_request_id: str) -> None:
    transcription_client = RequestIdRecordingTranscriptionClient()
    client = chunking_test_client(transcription_client)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr"},
        files={"file": ("short.wav", wav_upload(0.5), "audio/wav")},
        headers={"X-Request-Id": caller_request_id},
    )

    assert response.status_code == 400
    assert "X-Request-Id" in response.json()["detail"]
    assert transcription_client.request_ids == []


@pytest.mark.parametrize("stream", ["false", "true"])
def test_a_request_id_in_use_answers_409(stream: str) -> None:
    """A second request with the ID of one in flight answered 400, as if its body were wrong."""
    client = chunking_test_client(
        FailingTranscriptionClient("Request turn-ab12-asr-cd34 already exists")
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", "stream": stream},
        files={"file": ("short.wav", wav_upload(0.5), "audio/wav")},
        headers={"X-Request-Id": "turn-ab12-asr-cd34"},
    )

    assert response.status_code == 409
    assert "already exists" in response.json()["detail"]


def test_streamed_audio_within_the_native_limit_streams_whole() -> None:
    # The chunk length is a scheduling choice for the non-stream path; a
    # stream request only needs to fit the engine natively. 2.5s is past the
    # 1s chunk length but under the 3s native limit, so it streams as one
    # engine request instead of getting a 400.
    transcription_client = SuccessfulTranscriptionClient()
    client = chunking_test_client(transcription_client, max_native_clip_s=3.0)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", "stream": "true"},
        files={"file": ("long.wav", wav_upload(2.5), "audio/wav")},
    )

    assert response.status_code == 200
    assert "transcript.text.done" in response.text


def test_streamed_audio_beyond_the_native_limit_is_rejected() -> None:
    transcription_client = ChunkRecordingTranscriptionClient()
    client = chunking_test_client(transcription_client, max_native_clip_s=2.0)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", "stream": "true"},
        files={"file": ("long.wav", wav_upload(2.5), "audio/wav")},
    )

    assert response.status_code == 400
    assert "2 seconds" in response.json()["detail"]
    assert transcription_client.requests == []


def test_streamed_audio_beyond_total_limit_requests_shorter_file() -> None:
    transcription_client = ChunkRecordingTranscriptionClient()
    client = chunking_test_client(
        transcription_client,
        max_total_audio_s=2.0,
        max_native_clip_s=2.0,
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", "stream": "true"},
        files={"file": ("long.wav", wav_upload(2.5), "audio/wav")},
    )

    assert response.status_code == 400
    assert "use a shorter audio file" in response.json()["detail"]
    assert transcription_client.requests == []


def test_streamed_short_audio_streams_as_before() -> None:
    transcription_client = SuccessfulTranscriptionClient()
    client = chunking_test_client(transcription_client)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", "stream": "true"},
        files={"file": ("short.wav", wav_upload(0.5), "audio/wav")},
    )

    assert response.status_code == 200
    assert "transcript.text.done" in response.text


def test_verbose_json_reports_per_chunk_segments() -> None:
    transcription_client = ChunkRecordingTranscriptionClient()
    client = chunking_test_client(transcription_client)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", "response_format": "verbose_json"},
        files={"file": ("long.wav", wav_upload(2.5), "audio/wav")},
    )

    assert response.status_code == 200
    body = response.json()
    segments = body["segments"]
    # One segment per chunk, with the chunk's own timestamps -- not a single
    # segment spanning the whole upload.
    assert len(segments) == len(transcription_client.requests) > 1
    previous_end = 0.0
    for index, segment in enumerate(segments):
        assert segment["id"] == index
        assert segment["text"] == f"part{index}"
        assert segment["start"] == pytest.approx(previous_end)
        assert segment["end"] > segment["start"]
        previous_end = segment["end"]
    assert previous_end == pytest.approx(2.5, abs=0.01)
    assert body["duration"] == pytest.approx(2.5, abs=0.01)


def test_chunk_segments_skip_silent_chunks() -> None:
    from sglang_omni.serve.transcription_adapters.base import (
        DefaultTranscriptionAdapter,
    )

    response = DefaultTranscriptionAdapter().build_verbose_response_from_chunks(
        text="hello world",
        chunks=[(0.0, 1.0, "hello"), (1.0, 2.0, "   "), (2.0, 2.5, "world")],
        language="en",
        audio_duration_s=2.5,
    )

    # The silent chunk emits no segment and ids stay consecutive.
    assert [(s.id, s.text) for s in response.segments] == [(0, "hello"), (1, "world")]
    assert response.segments[1].start == 2.0


@pytest.mark.parametrize(
    ("message", "expected_status"),
    [("cuda out of memory", 500), (QueueFullError.MESSAGE, 503)],
)
def test_chunk_failure_fails_the_whole_request(
    message: str, expected_status: int
) -> None:
    transcription_client = ChunkRecordingTranscriptionClient(
        fail_chunk=1, fail_message=message
    )
    client = chunking_test_client(transcription_client)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr"},
        files={"file": ("long.wav", wav_upload(2.5), "audio/wav")},
    )

    # No partial 200: one failed chunk fails the request, naming the chunk.
    assert response.status_code == expected_status
    assert "chunk 1" in response.json()["detail"]
    assert message in response.json()["detail"]


def test_chunk_bad_request_failure_maps_to_400() -> None:
    transcription_client = ChunkRecordingTranscriptionClient(
        fail_chunk=0,
        fail_message="Requested audio is longer than the model's context length",
    )
    client = chunking_test_client(transcription_client)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr"},
        files={"file": ("long.wav", wav_upload(2.5), "audio/wav")},
    )

    assert response.status_code == 400
    assert "chunk 0" in response.json()["detail"]


def test_upload_over_the_total_duration_limit_is_rejected() -> None:
    transcription_client = ChunkRecordingTranscriptionClient()
    client = chunking_test_client(transcription_client, max_total_audio_s=2.0)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr"},
        files={"file": ("long.wav", wav_upload(2.5), "audio/wav")},
    )

    assert response.status_code == 400
    assert "accepts audio up to" in response.json()["detail"]
    # Rejected before any engine request or decode.
    assert transcription_client.requests == []


def test_total_duration_limit_is_re_enforced_on_the_decoded_audio(monkeypatch) -> None:
    # A metadata probe can under-measure estimated containers; once the
    # decode reveals the true duration the cap must still hold.
    from sglang_omni.serve import transcriptions

    monkeypatch.setattr(
        transcriptions, "_probe_audio_duration", lambda audio_bytes: 1.5
    )
    transcription_client = ChunkRecordingTranscriptionClient()
    client = chunking_test_client(transcription_client, max_total_audio_s=2.0)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr"},
        files={"file": ("long.wav", wav_upload(2.5), "audio/wav")},
    )

    assert response.status_code == 400
    assert "accepts audio up to" in response.json()["detail"]
    assert transcription_client.requests == []


def test_long_audio_without_chunking_policy_stays_one_request() -> None:
    # No audio_chunking passed to create_app: models that have not declared a
    # policy keep today's single-request behaviour, byte for byte.
    transcription_client = ChunkRecordingTranscriptionClient()
    client = TestClient(create_app(transcription_client, model_name="asr"))
    upload = wav_upload(2.5)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr"},
        files={"file": ("long.wav", upload, "audio/wav")},
    )

    assert response.status_code == 200
    assert len(transcription_client.requests) == 1
    request_id, request = transcription_client.requests[0]
    assert "-chunk-" not in request_id
    assert request.prompt["audio_bytes"] == upload


def test_short_audio_with_chunking_enabled_stays_one_request() -> None:
    transcription_client = ChunkRecordingTranscriptionClient()
    client = chunking_test_client(transcription_client)
    upload = wav_upload(0.5)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr"},
        files={"file": ("short.wav", upload, "audio/wav")},
    )

    assert response.status_code == 200
    assert len(transcription_client.requests) == 1
    assert transcription_client.requests[0][1].prompt["audio_bytes"] == upload


def tiny_plan(num_chunks: int):
    import numpy as np

    from sglang_omni.serve.transcription_chunking import ChunkPlan, ChunkSpan

    chunk_samples = 1600
    spans = [
        ChunkSpan(
            index=i,
            start_sample=i * chunk_samples,
            end_sample=(i + 1) * chunk_samples,
            start_s=i * 0.1,
            end_s=(i + 1) * 0.1,
        )
        for i in range(num_chunks)
    ]
    return ChunkPlan(
        sample_rate=16000,
        duration_s=num_chunks * 0.1,
        spans=spans,
        waveform=np.zeros(num_chunks * chunk_samples, dtype=np.float32),
    )


def run_chunks(
    client: Any,
    plan: Any,
    *,
    max_concurrent: int,
    prompt: str | None = None,
    condition_on_previous_text: bool = False,
    adapter: Any = None,
):
    from sglang_omni.serve.transcription_adapters.base import (
        DefaultTranscriptionAdapter,
    )
    from sglang_omni.serve.transcriptions import transcribe_audio_chunks

    if adapter is None:
        adapter = DefaultTranscriptionAdapter()

    async def texts_only() -> list[str]:
        chunked_result = await transcribe_audio_chunks(
            client,
            plan,
            request_id="req",
            model="asr",
            filename=None,
            language=None,
            prompt=prompt,
            temperature=None,
            repetition_penalty=None,
            max_new_tokens=None,
            max_concurrent=max_concurrent,
            condition_on_previous_text=condition_on_previous_text,
            adapter=adapter,
        )
        return chunked_result.texts

    return asyncio.wait_for(texts_only(), timeout=10.0)


class ScriptedChunkClient:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.requests: list[tuple[str, str | None]] = []

    async def completion(self, request, *, request_id, **kwargs):
        from sglang_omni.client.types import CompletionResult

        response = self.responses[len(self.requests)]
        self.requests.append((request_id, request.extra_params.get("prompt")))
        return CompletionResult(request_id=request_id, text=response)


def test_chunked_transcription_reports_length_when_any_chunk_stops_there() -> None:
    class ReasonClient:
        def __init__(self, reasons: list[str]) -> None:
            self.reasons = reasons
            self.calls = 0

        async def completion(self, request, *, request_id, **kwargs):
            from sglang_omni.client.types import CompletionResult

            reason = self.reasons[self.calls]
            self.calls += 1
            index = request_id.rsplit("-chunk-", 1)[-1]
            return CompletionResult(
                request_id=request_id, text=f"part{index}", finish_reason=reason
            )

    async def scenario() -> None:
        from sglang_omni.serve.transcription_adapters.base import (
            DefaultTranscriptionAdapter,
        )
        from sglang_omni.serve.transcriptions import (
            assemble_chunked_response,
            transcribe_audio_chunks,
        )

        plan = tiny_plan(3)
        chunked_result = await asyncio.wait_for(
            transcribe_audio_chunks(
                ReasonClient(["stop", "length", "stop"]),
                plan,
                request_id="req",
                model="asr",
                filename=None,
                language=None,
                prompt=None,
                temperature=None,
                repetition_penalty=None,
                max_new_tokens=None,
                max_concurrent=3,
                condition_on_previous_text=False,
                adapter=DefaultTranscriptionAdapter(),
            ),
            timeout=10.0,
        )
        texts = chunked_result.texts
        finish_reason = chunked_result.finish_reason
        assert texts == ["part0", "part1", "part2"]
        assert finish_reason == "length"
        response = assemble_chunked_response(
            text="part0 part1 part2",
            response_format="json",
            language="en",
            plan=plan,
            chunk_texts=texts,
            architectures=["WhisperForConditionalGeneration"],
            finish_reason=finish_reason,
        )
        assert json.loads(response.body)["finish_reason"] == "length"
        assert response.headers["x-finish-reason"] == "length"
        verbose = assemble_chunked_response(
            text="part0 part1 part2",
            response_format="verbose_json",
            language="en",
            plan=plan,
            chunk_texts=texts,
            architectures=["Qwen3ASRForConditionalGeneration"],
            finish_reason=finish_reason,
        )
        assert json.loads(verbose.body)["finish_reason"] == "length"
        text_response = assemble_chunked_response(
            text="part0 part1 part2",
            response_format="text",
            language="en",
            plan=plan,
            chunk_texts=texts,
            architectures=None,
            finish_reason=finish_reason,
        )
        assert text_response.body == b"part0 part1 part2"
        assert text_response.headers["x-finish-reason"] == "length"

        quiet_result = await asyncio.wait_for(
            transcribe_audio_chunks(
                ReasonClient(["stop", "stop"]),
                tiny_plan(2),
                request_id="req",
                model="asr",
                filename=None,
                language=None,
                prompt=None,
                temperature=None,
                repetition_penalty=None,
                max_new_tokens=None,
                max_concurrent=2,
                condition_on_previous_text=False,
                adapter=DefaultTranscriptionAdapter(),
            ),
            timeout=10.0,
        )
        quiet_texts = quiet_result.texts
        quiet_reason = quiet_result.finish_reason
        assert quiet_texts == ["part0", "part1"]
        assert quiet_reason is None
        quiet = assemble_chunked_response(
            text="part0 part1",
            response_format="json",
            language="en",
            plan=tiny_plan(2),
            chunk_texts=quiet_texts,
            architectures=None,
            finish_reason=quiet_reason,
        )
        assert "finish_reason" not in json.loads(quiet.body)
        assert "x-finish-reason" not in {name.lower() for name in quiet.headers}

    asyncio.run(scenario())


class SpecDetailsChunkClient:
    """Answers each chunk request, in arrival order, with the next scripted text and statistics."""

    def __init__(
        self, responses: list[tuple[str, SpecTokensDetailsDict | None]]
    ) -> None:
        self.responses = responses
        self.request_ids: list[str] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def completion(self, request, *, request_id, **kwargs):
        from sglang_omni.client.types import CompletionResult

        text, spec_tokens_details = self.responses[
            len(self.request_ids) % len(self.responses)
        ]
        self.request_ids.append(request_id)
        return CompletionResult(
            request_id=request_id, text=text, spec_tokens_details=spec_tokens_details
        )


async def chunked_spec_tokens_details_of(
    client: SpecDetailsChunkClient,
    num_chunks: int,
    *,
    condition_on_previous_text: bool = False,
    architectures: list[str] | None = None,
) -> SpecTokensDetailsDict | None:
    from sglang_omni.serve.transcription_adapters import resolve_adapter
    from sglang_omni.serve.transcriptions import transcribe_audio_chunks

    chunked_result = await asyncio.wait_for(
        transcribe_audio_chunks(
            client,
            tiny_plan(num_chunks),
            request_id="req",
            model="asr",
            filename=None,
            language=None,
            prompt=None,
            temperature=None,
            repetition_penalty=None,
            max_new_tokens=None,
            # One at a time, so the scripted responses meet the chunks in span order.
            max_concurrent=1,
            condition_on_previous_text=condition_on_previous_text,
            adapter=resolve_adapter(architectures),
        ),
        timeout=10.0,
    )
    return chunked_result.spec_tokens_details


def test_chunked_transcription_sums_its_chunks_spec_tokens_details() -> None:
    """A chunked upload dropped every chunk's statistics; its accept length is all output tokens over all verifies, not a mean of chunk means."""
    longer_histogram_details: SpecTokensDetailsDict = {
        "spec_accept_rate": 1.0,
        "spec_accept_length": 4.0,
        "spec_num_correct_drafts": 9,
        "spec_num_proposed_drafts": 9,
        "spec_verify_ct": 3,
        "spec_correct_drafts_histogram": [0, 0, 0, 3],
    }

    async def scenario() -> None:
        # The third chunk reports none, as one that no verify decoded does.
        summed = await chunked_spec_tokens_details_of(
            SpecDetailsChunkClient(
                [
                    ("part0", SPEC_TOKENS_DETAILS),
                    ("part1", longer_histogram_details),
                    ("part2", None),
                ]
            ),
            3,
        )
        assert summed == {
            "spec_accept_rate": 0.8,
            "spec_accept_length": 3.4,
            "spec_num_correct_drafts": 12,
            "spec_num_proposed_drafts": 15,
            "spec_verify_ct": 5,
            "spec_correct_drafts_histogram": [0, 1, 1, 3],
        }
        assert (
            await chunked_spec_tokens_details_of(
                SpecDetailsChunkClient([("part", None)]), 2
            )
            is None
        )

    asyncio.run(scenario())


def test_chunked_spec_tokens_details_omit_the_rate_a_chunk_does_not_report() -> None:
    """Under an adaptive draft width a chunk counts no proposals, so the upload cannot report a rate either."""
    adaptive_width_details: SpecTokensDetailsDict = {
        "spec_accept_length": 4.0,
        "spec_num_correct_drafts": 9,
        "spec_verify_ct": 3,
        "spec_correct_drafts_histogram": [0, 0, 0, 3],
    }

    async def scenario() -> None:
        summed = await chunked_spec_tokens_details_of(
            SpecDetailsChunkClient(
                [("part0", SPEC_TOKENS_DETAILS), ("part1", adaptive_width_details)]
            ),
            2,
        )
        assert summed == {
            "spec_accept_length": 3.4,
            "spec_num_correct_drafts": 12,
            "spec_verify_ct": 5,
            "spec_correct_drafts_histogram": [0, 1, 1, 3],
        }

    asyncio.run(scenario())


def test_chunked_spec_tokens_details_count_a_retried_chunk_once() -> None:
    """The transcript keeps a retried chunk's second decode, so the statistics describe that decode alone."""
    retry_details: SpecTokensDetailsDict = {
        "spec_accept_rate": 1.0,
        "spec_accept_length": 4.0,
        "spec_num_correct_drafts": 9,
        "spec_num_proposed_drafts": 9,
        "spec_verify_ct": 3,
        "spec_correct_drafts_histogram": [0, 0, 0, 3],
    }

    async def scenario() -> None:
        loop = "the decoder keeps repeating this terminal phrase " * 3
        retried_client = SpecDetailsChunkClient(
            [(loop, SPEC_TOKENS_DETAILS), ("clean0", retry_details)]
        )
        summed = await chunked_spec_tokens_details_of(
            retried_client,
            1,
            condition_on_previous_text=True,
            architectures=["WhisperForConditionalGeneration"],
        )
        assert retried_client.request_ids == ["req-chunk-0", "req-chunk-0-retry"]
        assert summed == retry_details

    asyncio.run(scenario())


@pytest.mark.parametrize("response_format", ["json", "verbose_json"])
@pytest.mark.parametrize("return_spec_tokens_details", [False, True])
def test_long_audio_returns_spec_tokens_details_only_when_requested(
    response_format: str, return_spec_tokens_details: bool
) -> None:
    """A long upload answered return_spec_tokens_details=true without sglext, though a short one on the same server returned it."""
    transcription_client = SpecDetailsChunkClient([("part", SPEC_TOKENS_DETAILS)])
    client = chunking_test_client(
        transcription_client, architectures=["Qwen3ASRForConditionalGeneration"]
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "asr",
            "response_format": response_format,
            "return_spec_tokens_details": str(return_spec_tokens_details).lower(),
        },
        files={"file": ("long.wav", wav_upload(2.5), "audio/wav")},
    )

    assert response.status_code == 200
    chunk_count = len(transcription_client.request_ids)
    assert chunk_count > 1
    if return_spec_tokens_details:
        assert response.json()["sglext"] == {
            "spec_tokens_details": {
                "spec_accept_rate": 0.5,
                "spec_accept_length": 2.5,
                "spec_num_correct_drafts": 3 * chunk_count,
                "spec_num_proposed_drafts": 6 * chunk_count,
                "spec_verify_ct": 2 * chunk_count,
                "spec_correct_drafts_histogram": [0, chunk_count, chunk_count],
            }
        }
    else:
        assert "sglext" not in response.json()


def test_chunks_run_concurrently() -> None:
    class BarrierClient:
        """completion() blocks until all expected chunks have arrived.

        A serial implementation deadlocks here (chunk 0 waits forever for
        peers that are never submitted); only a concurrent one passes.
        """

        def __init__(self, expected: int) -> None:
            self.expected = expected
            self.active = 0
            self.max_active = 0
            self.all_in = asyncio.Event()

        async def completion(self, request, *, request_id, **kwargs):
            from sglang_omni.client.types import CompletionResult

            self.active += 1
            self.max_active = max(self.max_active, self.active)
            if self.active >= self.expected:
                self.all_in.set()
            await self.all_in.wait()
            self.active -= 1
            index = request_id.rsplit("-chunk-", 1)[-1]
            return CompletionResult(request_id=request_id, text=f"part{index}")

    async def scenario() -> None:
        barrier_client = BarrierClient(expected=3)
        texts = await run_chunks(barrier_client, tiny_plan(3), max_concurrent=3)
        assert texts == ["part0", "part1", "part2"]
        assert barrier_client.max_active == 3

    asyncio.run(scenario())


def test_whisper_chunks_do_not_condition_on_previous_text_by_default() -> None:
    class IndependentWhisperClient:
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0
            self.prompts: list[str | None] = []

        async def completion(self, request, *, request_id, **kwargs):
            from sglang_omni.client.types import CompletionResult

            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.prompts.append(request.extra_params.get("prompt"))
            await asyncio.sleep(0.01)
            self.active -= 1
            index = request_id.rsplit("-chunk-", 1)[-1]
            return CompletionResult(request_id=request_id, text=f"part{index}")

    async def scenario() -> None:
        from sglang_omni.serve.transcription_adapters import resolve_adapter

        independent_client = IndependentWhisperClient()
        texts = await run_chunks(
            independent_client,
            tiny_plan(3),
            max_concurrent=3,
            prompt="SGLang vocabulary",
            adapter=resolve_adapter(["WhisperForConditionalGeneration"]),
        )
        assert texts == ["part0", "part1", "part2"]
        assert independent_client.prompts == ["SGLang vocabulary"] * 3
        assert independent_client.max_active == 3

    asyncio.run(scenario())


def test_whisper_chunks_chain_previous_text_in_decode_order() -> None:
    class OrderedClient:
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0
            self.prompts: list[str | None] = []

        async def completion(self, request, *, request_id, **kwargs):
            from sglang_omni.client.types import CompletionResult

            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.prompts.append(request.extra_params.get("prompt"))
            await asyncio.sleep(0.01)
            self.active -= 1
            index = request_id.rsplit("-chunk-", 1)[-1]
            return CompletionResult(request_id=request_id, text=f"part{index}")

    async def scenario() -> None:
        from sglang_omni.serve.transcription_adapters import resolve_adapter

        ordered_client = OrderedClient()
        texts = await run_chunks(
            ordered_client,
            tiny_plan(3),
            max_concurrent=3,
            prompt="SGLang vocabulary",
            condition_on_previous_text=True,
            adapter=resolve_adapter(["WhisperForConditionalGeneration"]),
        )
        assert texts == ["part0", "part1", "part2"]
        assert ordered_client.prompts == [
            "SGLang vocabulary",
            "part0",
            "part1",
        ]
        assert ordered_client.max_active == 1

    asyncio.run(scenario())


def test_whisper_retries_degenerate_chunk_once_without_context() -> None:
    async def scenario() -> None:
        from sglang_omni.serve.transcription_adapters import resolve_adapter

        loop = "the decoder keeps repeating this terminal phrase " * 3
        scripted_client = ScriptedChunkClient(
            ["part0", "part1", "part2", loop, "clean3", "part4"]
        )
        texts = await run_chunks(
            scripted_client,
            tiny_plan(5),
            max_concurrent=5,
            prompt="caller prompt",
            condition_on_previous_text=True,
            adapter=resolve_adapter(["WhisperForConditionalGeneration"]),
        )

        assert texts == ["part0", "part1", "part2", "clean3", "part4"]
        assert scripted_client.requests == [
            ("req-chunk-0", "caller prompt"),
            ("req-chunk-1", "part0"),
            ("req-chunk-2", "part1"),
            ("req-chunk-3", "part2"),
            ("req-chunk-3-retry", None),
            ("req-chunk-4", "clean3"),
        ]

    asyncio.run(scenario())


def test_whisper_degenerate_retry_is_bounded() -> None:
    async def scenario() -> None:
        from sglang_omni.serve.transcription_adapters import resolve_adapter

        first_loop = "the first attempt repeats this terminal phrase " * 3
        retry_loop = "the retry also repeats this terminal phrase " * 3
        scripted_client = ScriptedChunkClient([first_loop, retry_loop])
        texts = await run_chunks(
            scripted_client,
            tiny_plan(1),
            max_concurrent=1,
            condition_on_previous_text=True,
            adapter=resolve_adapter(["WhisperForConditionalGeneration"]),
        )

        assert texts == [retry_loop]
        assert scripted_client.requests == [
            ("req-chunk-0", None),
            ("req-chunk-0-retry", None),
        ]

    asyncio.run(scenario())


def test_whisper_retries_degenerate_caller_prompt_chunk() -> None:
    async def scenario() -> None:
        from sglang_omni.serve.transcription_adapters import resolve_adapter

        loop = "the caller context caused this terminal phrase " * 3
        scripted_client = ScriptedChunkClient([loop, "clean0", "part1"])
        texts = await run_chunks(
            scripted_client,
            tiny_plan(2),
            max_concurrent=2,
            prompt="caller prompt",
            condition_on_previous_text=True,
            adapter=resolve_adapter(["WhisperForConditionalGeneration"]),
        )

        assert texts == ["clean0", "part1"]
        assert scripted_client.requests == [
            ("req-chunk-0", "caller prompt"),
            ("req-chunk-0-retry", None),
            ("req-chunk-1", "clean0"),
        ]

    asyncio.run(scenario())


def test_cancelling_whisper_retry_aborts_the_retry_request() -> None:
    class HangingRetryClient:
        def __init__(self) -> None:
            self.retry_started = asyncio.Event()
            self.aborted: list[str] = []
            self.attempts = 0

        async def completion(self, request, *, request_id, **kwargs):
            from sglang_omni.client.types import CompletionResult

            self.attempts += 1
            if self.attempts == 1:
                loop = "the first attempt repeats this terminal phrase " * 3
                return CompletionResult(request_id=request_id, text=loop)
            self.retry_started.set()
            await asyncio.Future()

        async def abort(self, request_id: str) -> None:
            self.aborted.append(request_id)

    async def scenario() -> None:
        from sglang_omni.serve.transcription_adapters import resolve_adapter

        hanging_client = HangingRetryClient()
        work = asyncio.create_task(
            run_chunks(
                hanging_client,
                tiny_plan(1),
                max_concurrent=1,
                condition_on_previous_text=True,
                adapter=resolve_adapter(["WhisperForConditionalGeneration"]),
            )
        )
        await asyncio.wait_for(hanging_client.retry_started.wait(), timeout=10.0)
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work
        assert hanging_client.aborted == ["req-chunk-0-retry"]

    asyncio.run(scenario())


def test_chunk_concurrency_respects_the_limit() -> None:
    class CountingClient:
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0

        async def completion(self, request, *, request_id, **kwargs):
            from sglang_omni.client.types import CompletionResult

            self.active += 1
            self.max_active = max(self.max_active, self.active)
            await asyncio.sleep(0.01)
            self.active -= 1
            index = request_id.rsplit("-chunk-", 1)[-1]
            return CompletionResult(request_id=request_id, text=f"part{index}")

    async def scenario() -> None:
        counting_client = CountingClient()
        texts = await run_chunks(counting_client, tiny_plan(6), max_concurrent=2)
        assert texts == [f"part{i}" for i in range(6)]
        assert counting_client.max_active <= 2

    asyncio.run(scenario())


def test_chunk_texts_join_in_span_order_not_completion_order() -> None:
    class ReversedLatencyClient:
        async def completion(self, request, *, request_id, **kwargs):
            from sglang_omni.client.types import CompletionResult

            index = int(request_id.rsplit("-chunk-", 1)[-1])
            # Later chunks finish first.
            await asyncio.sleep(0.03 * (3 - index))
            return CompletionResult(request_id=request_id, text=f"part{index}")

    async def scenario() -> None:
        texts = await run_chunks(
            ReversedLatencyClient(), tiny_plan(3), max_concurrent=3
        )
        assert texts == ["part0", "part1", "part2"]

    asyncio.run(scenario())


def test_chunk_failure_aborts_the_chunks_still_running() -> None:
    class OneFailsOthersHangClient:
        def __init__(self) -> None:
            self.aborted: list[str] = []
            self.hung = asyncio.Event()

        async def completion(self, request, *, request_id, **kwargs):
            from sglang_omni.client import ClientError

            index = int(request_id.rsplit("-chunk-", 1)[-1])
            if index == 1:
                # Let the others reach their await first.
                await asyncio.sleep(0.01)
                raise ClientError("cuda out of memory")
            self.hung.set()
            await asyncio.Future()  # hangs until cancelled

        async def abort(self, request_id: str) -> None:
            self.aborted.append(request_id)

    async def scenario() -> None:
        hang_client = OneFailsOthersHangClient()
        from sglang_omni.client import ClientError

        with pytest.raises(ClientError, match="chunk 1"):
            await run_chunks(hang_client, tiny_plan(3), max_concurrent=3)
        # The hanging engine requests were aborted by id.
        assert sorted(hang_client.aborted) == ["req-chunk-0", "req-chunk-2"]

    asyncio.run(scenario())


def test_client_disconnect_aborts_all_running_chunks() -> None:
    from sglang_omni.serve.transcription_adapters.base import (
        DefaultTranscriptionAdapter,
    )
    from sglang_omni.serve.transcriptions import (
        await_transcription_with_disconnect_abort,
        transcribe_audio_chunks,
    )

    class HangingClient:
        def __init__(self, expected: int) -> None:
            self.expected = expected
            self.arrived = 0
            self.all_started = asyncio.Event()
            self.aborted: list[str] = []

        async def completion(self, request, *, request_id, **kwargs):
            self.arrived += 1
            if self.arrived >= self.expected:
                self.all_started.set()
            await asyncio.Future()

        async def abort(self, request_id: str) -> None:
            self.aborted.append(request_id)

    class DisconnectingRequest:
        """Reports disconnected only once every chunk is in flight."""

        def __init__(self, all_started: asyncio.Event) -> None:
            self.all_started = all_started

        async def is_disconnected(self) -> bool:
            return self.all_started.is_set()

    async def scenario() -> None:
        hanging_client = HangingClient(expected=2)
        work = transcribe_audio_chunks(
            hanging_client,
            tiny_plan(2),
            request_id="req",
            model="asr",
            filename=None,
            language=None,
            prompt=None,
            temperature=None,
            repetition_penalty=None,
            max_new_tokens=None,
            max_concurrent=2,
            condition_on_previous_text=False,
            adapter=DefaultTranscriptionAdapter(),
        )
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(
                await_transcription_with_disconnect_abort(
                    DisconnectingRequest(hanging_client.all_started), work
                ),
                timeout=10.0,
            )
        assert sorted(hanging_client.aborted) == ["req-chunk-0", "req-chunk-1"]

    asyncio.run(scenario())


def test_cancelling_the_wrapper_itself_aborts_running_chunks() -> None:
    # The wrapper's handler task can be cancelled from outside (server
    # shutdown, ASGI teardown) rather than via is_disconnected(). The
    # finally block must stop the work task too, or its engine requests
    # keep running with nobody left to abort them.
    from sglang_omni.serve.transcription_adapters.base import (
        DefaultTranscriptionAdapter,
    )
    from sglang_omni.serve.transcriptions import (
        await_transcription_with_disconnect_abort,
        transcribe_audio_chunks,
    )

    class HangingClient:
        def __init__(self, expected: int) -> None:
            self.expected = expected
            self.arrived = 0
            self.all_started = asyncio.Event()
            self.aborted: list[str] = []

        async def completion(self, request, *, request_id, **kwargs):
            self.arrived += 1
            if self.arrived >= self.expected:
                self.all_started.set()
            await asyncio.Future()

        async def abort(self, request_id: str) -> None:
            self.aborted.append(request_id)

    class NeverDisconnects:
        async def is_disconnected(self) -> bool:
            return False

    async def scenario() -> None:
        hanging_client = HangingClient(expected=2)
        work = transcribe_audio_chunks(
            hanging_client,
            tiny_plan(2),
            request_id="req",
            model="asr",
            filename=None,
            language=None,
            prompt=None,
            temperature=None,
            repetition_penalty=None,
            max_new_tokens=None,
            max_concurrent=2,
            condition_on_previous_text=False,
            adapter=DefaultTranscriptionAdapter(),
        )
        wrapper_task = asyncio.create_task(
            await_transcription_with_disconnect_abort(NeverDisconnects(), work)
        )
        await asyncio.wait_for(hanging_client.all_started.wait(), timeout=10.0)
        wrapper_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await wrapper_task
        # The work task's cleanup may finish just after the bounded wait; give
        # it a few ticks before asserting the engine-side aborts happened.
        for _ in range(50):
            if len(hanging_client.aborted) == 2:
                break
            await asyncio.sleep(0.01)
        assert sorted(hanging_client.aborted) == ["req-chunk-0", "req-chunk-1"]

    asyncio.run(scenario())


def m4a_upload(duration_s: float, sample_rate: int = 16000) -> bytes:
    """Loud AAC/M4A clip -- a format libsndfile cannot inspect."""
    import io as io_module

    import av
    import numpy as np

    rng = np.random.default_rng(0)
    wave = rng.uniform(-0.5, 0.5, int(duration_s * sample_rate)).astype(np.float32)
    buffer = io_module.BytesIO()
    container = av.open(buffer, mode="w", format="mp4")
    audio_stream = container.add_stream("aac", rate=sample_rate)
    audio_stream.layout = "mono"
    frame = av.AudioFrame.from_ndarray(
        wave.reshape(1, -1), format="fltp", layout="mono"
    )
    frame.sample_rate = sample_rate
    for packet in audio_stream.encode(frame):
        container.mux(packet)
    for packet in audio_stream.encode():
        container.mux(packet)
    container.close()
    return buffer.getvalue()


def test_long_m4a_is_probed_and_chunked() -> None:
    # libsndfile cannot inspect M4A, but load_audio (torchaudio/FFmpeg) can
    # decode it. The probe must cover everything the decoder covers --
    # otherwise a long M4A bypasses chunking and the total-duration guard,
    # runs as one request, and gets silently truncated at the output budget.
    transcription_client = ChunkRecordingTranscriptionClient()
    client = chunking_test_client(transcription_client)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr"},
        files={"file": ("long.m4a", m4a_upload(2.5), "audio/mp4")},
    )

    assert response.status_code == 200
    assert len(transcription_client.requests) > 1
    assert all(
        "-chunk-" in request_id for request_id, _ in transcription_client.requests
    )


def test_unprobeable_audio_with_chunking_enabled_stays_one_request() -> None:
    # soundfile cannot read these bytes, so the duration probe returns 0.0 and
    # the upload keeps today's behaviour instead of paying a decode.
    transcription_client = ChunkRecordingTranscriptionClient()
    client = chunking_test_client(transcription_client)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr"},
        files={"file": ("mystery.bin", b"RIFF not really audio", "audio/wav")},
    )

    assert response.status_code == 200
    assert len(transcription_client.requests) == 1
    assert (
        transcription_client.requests[0][1].prompt["audio_bytes"]
        == b"RIFF not really audio"
    )


def test_transcription_endpoint_returns_text_json() -> None:
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(
        create_app(transcription_client, model_name="openai/whisper-large-v3")
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "openai/whisper-large-v3", "language": "en"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.json() == {"text": "hello world"}
    assert transcription_client.requests
    request = transcription_client.requests[0]
    assert request.model == "openai/whisper-large-v3"
    assert request.prompt["filename"] == "sample.wav"
    assert request.extra_params["language"] == "en"


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (
            "use_audio_in_video requires every video in a multi-video request "
            "to contain a decodable audio track",
            400,
        ),
        ("Embedded audio stream decoded no samples: /tmp/empty.mp4", 400),
        (
            "Invalid media data while extracting embedded audio from /tmp/corrupt.mp4",
            400,
        ),
        ("Invalid media data while decoding video path=/tmp/corrupt.mp4", 400),
        (
            "Qwen3-Omni requires all videos in a request to have the same sampled FPS",
            400,
        ),
        ("video_fps must be positive and finite", 400),
        ("video_max_frames must be positive", 400),
        ("Video pixel budgets must be positive", 400),
        ("Video minimum pixel budget exceeds maximum budget", 400),
        ("Video input has invalid duration or frame rate", 400),
        ("MiniCPM-o video stack_frames currently supports only 1", 400),
        ("MiniCPM-o video inputs must be frame images or a pixel tensor", 400),
        ("MiniCPM-o video inputs must have shape (T, C, H, W), got (3, 64, 64)", 400),
        (
            "MiniCPM-o video frames must have 1, 3, or 4 channels, got (1, 2, 64, 64)",
            400,
        ),
        ("video_url requires a media URL", 400),
        ("Failed to extract embedded audio from /tmp/video.mp4: out of memory", 500),
        (
            "Failed to extract embedded audio from /tmp/video.mp4: permission denied",
            500,
        ),
        (
            "MiniCPM-o timed video input requires decord==0.6.0; "
            "its prebuilt Linux wheel supports x86_64 only",
            500,
        ),
    ],
)
def test_chat_endpoint_classifies_video_media_errors(
    error: str, expected_status: int
) -> None:
    client = TestClient(create_app(fault_client("qwen3-omni", error=error)))
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen3-omni",
            "messages": [{"role": "user", "content": "Describe the video."}],
            "use_audio_in_video": True,
            "stream": False,
        },
    )

    assert response.status_code == expected_status
    assert error in response.text


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_type"),
    [
        (
            "use_audio_in_video requires every video in a multi-video request "
            "to contain a decodable audio track",
            400,
            "invalid_request_error",
        ),
        (
            "Failed to extract embedded audio from /tmp/video.mp4: out of memory",
            500,
            "server_error",
        ),
    ],
)
def test_chat_stream_classifies_video_media_errors(
    error: str, expected_status: int, expected_type: str
) -> None:
    client = TestClient(create_app(fault_client("qwen3-omni", error=error)))
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen3-omni",
            "messages": [{"role": "user", "content": "Describe the video."}],
            "use_audio_in_video": True,
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        line.removeprefix("data: ")
        for line in response.iter_lines()
        if line.startswith("data: ")
    ]
    assert events[-1] == "[DONE]"
    assert events.count("[DONE]") == 1
    assert json.loads(events[-2])["error"] == {
        "message": error,
        "type": expected_type,
        "code": expected_status,
    }


def test_transcription_endpoint_maps_disallowed_special_token_to_400() -> None:
    transcription_client = FailingTranscriptionClient(
        "Encountered text in the prompt corresponding to disallowed "
        "special token: <|startoftranscript|>."
    )
    client = TestClient(
        create_app(
            transcription_client,
            model_name="openai/whisper-large-v3",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "openai/whisper-large-v3",
            "prompt": "<|startoftranscript|> sneaky",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "disallowed special token" in response.json()["detail"]


def test_transcription_endpoint_maps_bad_request_error_to_400() -> None:

    bad_request_error = (
        "Fun-ASR accepts audio up to 30.0 seconds because its official "
        "VAD segment limit is 30 seconds; split longer audio before inference."
    )
    client = TestClient(
        create_app(
            fault_client("qwen3-omni", error=bad_request_error),
            model_name="qwen3-omni",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "qwen3-omni"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "accepts audio up to" in response.json()["detail"]


def test_transcription_endpoint_maps_invalid_audio_error_to_400() -> None:
    client = TestClient(
        create_app(
            fault_client(
                "qwen3-omni",
                error=(
                    "Qwen3-ASR could not decode the uploaded audio; "
                    "provide a valid audio file."
                ),
            ),
            model_name="qwen3-omni",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "qwen3-omni"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "could not decode the uploaded audio" in response.json()["detail"]


def test_transcription_endpoint_preserves_audio_backend_error_as_500() -> None:
    client = TestClient(
        create_app(
            fault_client("qwen3-omni", error="audio decoder backend unavailable"),
            model_name="qwen3-omni",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "qwen3-omni"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 500
    assert "audio decoder backend unavailable" in response.json()["detail"]


def test_transcription_endpoint_maps_kv_capacity_error_to_400() -> None:
    bad_request_error = (
        "Request requires more tokens than the thinker KV cache can hold "
        "(input_tokens=1500, max_new_tokens=128, required_tokens=1628, "
        "kv_capacity=1600)."
    )
    client = TestClient(
        create_app(
            fault_client("qwen3-omni", error=bad_request_error),
            model_name="qwen3-omni",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "qwen3-omni"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "thinker KV cache" in response.json()["detail"]


def test_transcription_endpoint_maps_max_new_tokens_error_to_400() -> None:
    bad_request_error = "max_new_tokens must be between 1 and 200, got 65536"
    client = TestClient(
        create_app(
            fault_client("qwen3-omni", error=bad_request_error),
            model_name="qwen3-omni",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "qwen3-omni"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "max_new_tokens must be" in response.json()["detail"]


def test_transcription_endpoint_maps_unsupported_language_error_to_400() -> None:
    bad_request_error = (
        "Unsupported language: 'Klingon'. Use a supported language code "
        "(ar, en, zh) or canonical name."
    )
    client = TestClient(
        create_app(
            fault_client("qwen3-omni", error=bad_request_error),
            model_name="qwen3-omni",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "qwen3-omni", "language": "Klingon"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "Unsupported language:" in response.json()["detail"]
    assert "Use a supported language code" in response.json()["detail"]


@pytest.mark.parametrize(
    "model_name", ["Qwen/Qwen3-ASR-1.7B", "OpenMOSS-Team/MOSS-Transcribe-Diarize"]
)
@pytest.mark.parametrize("temperature", [-1.0, 0.0])
def test_transcription_temperature_is_validated_before_generation(
    model_name: str, temperature: float
) -> None:
    """Negative temperature reached generation and produced length-limited nonsense."""
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(create_app(transcription_client, model_name=model_name))

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": model_name, "temperature": str(temperature)},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    if temperature < 0:
        assert response.status_code == 422
        assert transcription_client.requests == []
    else:
        assert response.status_code == 200
        assert len(transcription_client.requests) == 1
        assert transcription_client.requests[0].sampling.temperature == temperature


def test_transcription_endpoint_passes_explicit_max_new_tokens() -> None:
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
            "max_new_tokens": "4096",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    assert transcription_client.requests
    request = transcription_client.requests[0]
    assert request.model == "OpenMOSS-Team/MOSS-Transcribe-Diarize"
    assert request.sampling.max_new_tokens == 4096


def test_transcription_endpoint_maps_input_length_error_to_400() -> None:
    transcription_client = FailingTranscriptionClient(
        "Input length (140000 tokens) exceeds the maximum allowed length "
        "(131071 tokens). Use a shorter input or enable --allow-auto-truncate."
    )
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "OpenMOSS-Team/MOSS-Transcribe-Diarize"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "exceeds the maximum allowed length" in response.json()["detail"]


def test_transcription_endpoint_maps_runtime_input_length_error_to_400() -> None:
    transcription_client = FailingTranscriptionClient(
        "Input length (140000 tokens) exceeds the maximum allowed length "
        "(131071 tokens).",
        exc_type=RuntimeError,
    )
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "OpenMOSS-Team/MOSS-Transcribe-Diarize"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400


def test_transcription_endpoint_maps_processor_max_length_error_to_400() -> None:
    transcription_client = FailingTranscriptionClient(
        "Prompt/audio sequence exceeds max_length=132096"
    )
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "OpenMOSS-Team/MOSS-Transcribe-Diarize"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "exceeds max_length" in response.json()["detail"]


@pytest.mark.parametrize(
    ("message", "exc_type", "expected_status"),
    [
        ("scheduler worker crashed", ClientError, 500),
        (QueueFullError.MESSAGE, RuntimeError, 503),
    ],
)
def test_transcription_endpoint_maps_server_and_overload_errors(
    message: str,
    exc_type: type[Exception],
    expected_status: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    transcription_client = FailingTranscriptionClient(message, exc_type=exc_type)
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    with caplog.at_level(logging.WARNING):
        response = client.post(
            "/v1/audio/transcriptions",
            data={"model": "OpenMOSS-Team/MOSS-Transcribe-Diarize"},
            files={"file": ("sample.wav", b"RIFF", "audio/wav")},
        )

    assert response.status_code == expected_status
    assert not any(record.exc_info for record in caplog.records)


def test_transcription_stream_emits_delta_done_and_sentinel() -> None:
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
            "stream": "true",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    body = response.text
    first_delta = body.index('"transcript.text.delta"')
    done_index = body.index('"transcript.text.done"')
    sentinel_index = body.index("data: [DONE]")
    assert first_delta < done_index < sentinel_index
    assert '"delta":"hello "' in body
    assert '"delta":"world"' in body
    assert '"text":"hello world"' in body


@pytest.mark.parametrize(
    "endpoint", ["/v1/audio/transcriptions", "/v1/audio/translations"]
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("return_spec_tokens_details", [False, True])
def test_speech_to_text_returns_spec_tokens_details_only_when_requested(
    endpoint: str, stream: bool, return_spec_tokens_details: bool
) -> None:
    client = TestClient(
        create_app(
            SuccessfulTranscriptionClient(spec_tokens_details=SPEC_TOKENS_DETAILS),
            model_name="openai/whisper-large-v3",
            supports_audio_translation=True,
        )
    )

    response = client.post(
        endpoint,
        data={
            "language": "en",
            "stream": str(stream).lower(),
            "return_spec_tokens_details": str(return_spec_tokens_details).lower(),
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    if stream:
        events = [
            json.loads(line.removeprefix("data: "))
            for line in response.iter_lines()
            if line and line != "data: [DONE]"
        ]
        body = events[-1]
        assert body["type"] == "transcript.text.done"
    else:
        body = response.json()
    if return_spec_tokens_details:
        assert body["sglext"] == {"spec_tokens_details": SPEC_TOKENS_DETAILS}
    else:
        assert "sglext" not in body


def test_transcription_stream_maps_input_length_error_to_400() -> None:
    transcription_client = FailingTranscriptionClient(
        "Input length (140000 tokens) exceeds the maximum allowed length "
        "(131071 tokens).",
        exc_type=RuntimeError,
    )
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
            "stream": "true",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "exceeds the maximum allowed length" in response.json()["detail"]


def test_transcription_first_chunk_disconnect_aborts_backend() -> None:
    async def drive() -> None:
        aborts: list[str] = []
        stream_closed = asyncio.Event()

        class AbortRecordingClient:
            async def abort(self, request_id: str) -> None:
                aborts.append(request_id)

        async def never_first_chunk():
            try:
                await asyncio.Event().wait()
            finally:
                stream_closed.set()
            yield  # unreachable, makes this an async generator

        request = DisconnectingRequest()
        request.disconnected.set()
        with pytest.raises(asyncio.CancelledError):
            await _first_transcription_chunk(
                request,
                AbortRecordingClient(),
                never_first_chunk(),
                "transcription-1",
            )
        assert aborts == ["transcription-1"]
        assert stream_closed.is_set()

    asyncio.run(drive())


@pytest.mark.parametrize(
    ("message", "expected_status"),
    [("scheduler worker crashed", 500), (QueueFullError.MESSAGE, 503)],
)
def test_transcription_stream_maps_server_and_overload_errors(
    message: str, expected_status: int, caplog: pytest.LogCaptureFixture
) -> None:
    transcription_client = FailingTranscriptionClient(message, exc_type=RuntimeError)
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    with caplog.at_level(logging.WARNING):
        response = client.post(
            "/v1/audio/transcriptions",
            data={
                "model": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
                "stream": "true",
            },
            files={"file": ("sample.wav", b"RIFF", "audio/wav")},
        )

    assert response.status_code == expected_status
    assert any(record.exc_info for record in caplog.records) == (expected_status == 500)


def test_transcription_endpoint_uses_openai_temperature_default() -> None:
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(
        create_app(transcription_client, model_name="openai/whisper-large-v3")
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "openai/whisper-large-v3"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    assert transcription_client.requests
    request = transcription_client.requests[0]
    assert request.sampling.temperature == 0.0


class DiarizationTranscriptionClient:
    """Stub returning MOSS-style diarized markup for verbose_json tests."""

    async def completion(self, request, *, request_id, audio_format="wav"):
        from sglang_omni.client.types import CompletionResult

        del request, request_id, audio_format
        return CompletionResult(
            request_id="transcription-1",
            text="[0.00][S01] hello there.[1.20][1.30][S02] bye.[3.00]",
        )


class WhisperTimestampTranscriptionClient(SuccessfulTranscriptionClient):
    async def completion(self, request, *, request_id, audio_format="wav"):
        from sglang_omni.client.types import CompletionResult

        del request_id, audio_format
        self.requests.append(request)
        return CompletionResult(
            request_id="transcription-1",
            text="<|0.00|>hello there.<|1.20|>",
        )


class WhisperProbabilityTranscriptionClient(SuccessfulTranscriptionClient):
    def __init__(
        self,
        *,
        spec_tokens_details: SpecTokensDetailsDict | None = None,
        no_speech_prob: float | None = 0.0125,
        language_probability: float | None = 0.875,
    ) -> None:
        super().__init__(spec_tokens_details=spec_tokens_details)
        self.no_speech_prob = no_speech_prob
        self.language_probability = language_probability

    async def completion(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ) -> CompletionResult:
        assert audio_format == "wav"
        self.requests.append(request)
        return CompletionResult(
            request_id=request_id,
            text="hello there.",
            spec_tokens_details=self.spec_tokens_details,
            no_speech_prob=self.no_speech_prob,
            language_probability=self.language_probability,
        )

    async def generate(
        self,
        request: GenerateRequest,
        request_id: str | None = None,
    ) -> AsyncIterator[GenerateChunk]:
        self.requests.append(request)
        resolved_request_id = request_id or "transcription-1"
        yield GenerateChunk(
            request_id=resolved_request_id,
            text="hello ",
            modality="text",
            spec_tokens_details=self.spec_tokens_details,
        )
        yield GenerateChunk(
            request_id=resolved_request_id,
            text="there.",
            modality="text",
        )
        yield GenerateChunk(
            request_id=resolved_request_id,
            text="hello there.",
            modality="text",
            finish_reason="stop",
            no_speech_prob=self.no_speech_prob,
            language_probability=self.language_probability,
        )


class WhisperBeamTranscriptionClient(SuccessfulTranscriptionClient):
    async def completion(self, request, *, request_id, audio_format="wav"):
        from sglang_omni.client.types import CompletionResult

        del request_id, audio_format
        self.requests.append(request)
        timestamps = request.extra_params.get("return_word_timestamps", False)
        return CompletionResult(
            request_id="transcription-1",
            text="<|0.00|>hello there.<|1.20|>",
            n_best=[
                TranscriptHypothesis(
                    text="<|0.00|>hello there.<|1.20|>",
                    cum_logprob=-1.25,
                    score=-0.25,
                    finish_reason="stop",
                    token_ids=[50364, 10, 20, 50424],
                    token_logprobs=[-0.1, -0.4, -0.5, -0.25],
                    words=(
                        [
                            {"word": " hello", "start": 0.0, "end": 0.4},
                            {"word": " there.", "start": 0.4, "end": 1.2},
                        ]
                        if timestamps
                        else None
                    ),
                ),
                TranscriptHypothesis(
                    text="<|0.00|>hello, there.<|1.20|>",
                    cum_logprob=-2.5,
                    score=-0.42,
                    finish_reason="stop",
                    token_ids=[50364, 10, 11, 20, 50424],
                    token_logprobs=[-0.2, -0.6, -0.7, -0.5, -0.5],
                    words=(
                        [
                            {"word": " hello,", "start": 0.0, "end": 0.5},
                            {"word": " there.", "start": 0.6, "end": 1.2},
                        ]
                        if timestamps
                        else None
                    ),
                ),
            ],
            no_speech_prob=0.0125,
            language_probability=0.875,
        )


class LanguageDetectingTranscriptionClient(SuccessfulTranscriptionClient):
    def __init__(self, *, fail_detection: bool = False) -> None:
        super().__init__()
        self.fail_detection = fail_detection

    def assign_replica_bindings(self, request_id: str) -> dict[str, int] | None:
        del request_id
        return {"asr": 1}

    async def completion(self, request, *, request_id, audio_format="wav"):
        from sglang_omni.client import ClientError
        from sglang_omni.client.types import CompletionResult

        if not request.extra_params.get("detect_language"):
            return await super().completion(
                request, request_id=request_id, audio_format=audio_format
            )
        else:
            self.requests.append(request)
        if self.fail_detection:
            raise ClientError("cuda out of memory")
        else:
            return CompletionResult(request_id=request_id, text="fr")


def whisper_test_client(transcription_client: Any) -> TestClient:
    return TestClient(
        create_app(
            transcription_client,
            model_name="openai/whisper-large-v3",
            architectures=["WhisperForConditionalGeneration"],
        )
    )


@pytest.mark.parametrize(
    "form",
    [
        {"beam_width": "5", "response_format": "verbose_json"},
        {"return_language_probability": "true"},
        {"stream": "true"},
    ],
)
def test_whisper_transcription_without_a_language_detects_it_first(
    form: dict[str, str],
) -> None:
    """An unset language was transcribed as English whatever the audio held."""
    transcription_client = LanguageDetectingTranscriptionClient()

    response = whisper_test_client(transcription_client).post(
        "/v1/audio/transcriptions",
        data={"model": "openai/whisper-large-v3", **form},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    detection, transcription = transcription_client.requests
    assert detection.extra_params["detect_language"] is True
    assert "beam_width" not in detection.extra_params
    assert transcription.extra_params["language"] == "fr"
    assert transcription.extra_params.get("beam_width") == (
        5 if "beam_width" in form else None
    )
    assert detection.replica_bindings == transcription.replica_bindings == {"asr": 1}
    if "response_format" in form:
        assert response.json()["language"] == "french"
    elif "return_language_probability" in form:
        assert response.json()["sglext"] == {"language": "french"}
    else:
        pass


def test_a_failed_language_detection_does_not_fall_back_to_english() -> None:
    transcription_client = LanguageDetectingTranscriptionClient(fail_detection=True)

    response = whisper_test_client(transcription_client).post(
        "/v1/audio/transcriptions",
        data={"model": "openai/whisper-large-v3"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 500
    assert len(transcription_client.requests) == 1


class LanguageDetectingChunkClient(ChunkRecordingTranscriptionClient):
    async def completion(self, request, *, request_id, audio_format="wav"):
        from sglang_omni.client.types import CompletionResult

        if not request.extra_params.get("detect_language"):
            return await super().completion(
                request, request_id=request_id, audio_format=audio_format
            )
        else:
            self.requests.append((request_id, request))
            return CompletionResult(request_id=request_id, text="fr")


def test_long_audio_detects_its_language_once_on_the_first_speech() -> None:
    import numpy as np

    from sglang_omni.serve.transcription_chunking import encode_wav

    rng = np.random.default_rng(0)
    floor = rng.uniform(-3e-4, 3e-4, 16000).astype(np.float32)
    loud = rng.uniform(-0.5, 0.5, 24000).astype(np.float32)
    transcription_client = LanguageDetectingChunkClient()
    client = chunking_test_client(
        transcription_client, architectures=["WhisperForConditionalGeneration"]
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", "response_format": "verbose_json"},
        files={"file": ("long.wav", encode_wav(np.concatenate([floor, loud]), 16000))},
    )

    assert response.status_code == 200
    assert response.json()["language"] == "french"
    (_, detection), *chunks = transcription_client.requests
    assert detection.extra_params["detect_language"] is True
    assert len(chunks) > 1
    first_speech = min(
        chunks, key=lambda chunk: transcription_client.chunk_index(chunk[0])
    )
    assert transcription_client.chunk_index(first_speech[0]) > 0
    assert detection.prompt["audio_bytes"] == first_speech[1].prompt["audio_bytes"]
    assert {chunk.extra_params["language"] for _, chunk in chunks} == {"fr"}


@pytest.mark.parametrize("response_format", ["json", "verbose_json"])
def test_beam_transcription_returns_words_for_each_hypothesis(
    response_format: str,
) -> None:
    backend = WhisperBeamTranscriptionClient()
    client = TestClient(
        create_app(
            backend,
            model_name="openai/whisper-large-v3",
            architectures=["WhisperForConditionalGeneration"],
        )
    )
    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "openai/whisper-large-v3",
            "language": "en",
            "beam_width": "2",
            "response_format": response_format,
            "return_word_timestamps": "true",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )
    assert response.status_code == 200
    first, second = response.json()["sglext"]["n_best"]
    assert first["words"][0] == {"word": " hello", "start": 0.0, "end": 0.4}
    assert second["words"][0] == {"word": " hello,", "start": 0.0, "end": 0.5}
    assert second["token_logprobs"] == [-0.2, -0.6, -0.7, -0.5, -0.5]


@pytest.mark.parametrize("beam_width", [2, 16])
def test_transcription_returns_the_n_best_in_sglext(beam_width: int) -> None:
    transcription_client = WhisperBeamTranscriptionClient()
    client = TestClient(
        create_app(
            transcription_client,
            model_name="openai/whisper-large-v3",
            architectures=["WhisperForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "openai/whisper-large-v3",
            "language": "en",
            "beam_width": str(beam_width),
            "beam_search_diversity_rate": "0.3",
            "beam_search_diversity_mode": "rank",
            "beam_search_length_penalty": "0",
            "beam_search_early_stopping": "true",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.json()["text"] == "hello there."
    assert response.json()["sglext"] == {
        "n_best": [
            {
                "text": "hello there.",
                "cum_logprob": -1.25,
                "score": -0.25,
                "finish_reason": "stop",
                "token_ids": [50364, 10, 20, 50424],
                "token_logprobs": [-0.1, -0.4, -0.5, -0.25],
            },
            {
                "text": "hello, there.",
                "cum_logprob": -2.5,
                "score": -0.42,
                "finish_reason": "stop",
                "token_ids": [50364, 10, 11, 20, 50424],
                "token_logprobs": [-0.2, -0.6, -0.7, -0.5, -0.5],
            },
        ]
    }
    extra_params = transcription_client.requests[0].extra_params
    assert extra_params["beam_width"] == beam_width
    assert extra_params["beam_search_diversity_rate"] == 0.3
    assert extra_params["beam_search_diversity_mode"] == "rank"
    assert extra_params["beam_search_length_penalty"] == 0.0
    assert extra_params["beam_search_early_stopping"] == "true"


@pytest.mark.parametrize(
    "endpoint", ["/v1/audio/transcriptions", "/v1/audio/translations"]
)
@pytest.mark.parametrize(
    ("form", "expected_sglext"),
    [
        ({}, None),
        ({"return_no_speech_prob": "true"}, {"no_speech_prob": 0.0125}),
        (
            {"return_language_probability": "true"},
            {"language_probability": 0.875, "language": "english"},
        ),
        (
            {"return_no_speech_prob": "true", "return_language_probability": "true"},
            {
                "no_speech_prob": 0.0125,
                "language_probability": 0.875,
                "language": "english",
            },
        ),
    ],
)
def test_speech_to_text_returns_start_of_transcript_probabilities_only_when_requested(
    endpoint: str, form: dict[str, str], expected_sglext: dict[str, float] | None
) -> None:
    client = TestClient(
        create_app(
            WhisperProbabilityTranscriptionClient(),
            model_name="openai/whisper-large-v3",
            architectures=["WhisperForConditionalGeneration"],
            supports_audio_translation=True,
        )
    )

    response = client.post(
        endpoint,
        data={"model": "openai/whisper-large-v3", "language": "en", **form},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.json().get("sglext") == expected_sglext


def test_beam_transcription_returns_the_probabilities_next_to_the_n_best() -> None:
    client = TestClient(
        create_app(
            WhisperBeamTranscriptionClient(),
            model_name="openai/whisper-large-v3",
            architectures=["WhisperForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "openai/whisper-large-v3",
            "beam_width": "5",
            "return_no_speech_prob": "true",
            "return_language_probability": "true",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    sglext = response.json()["sglext"]
    assert len(sglext["n_best"]) == 2
    assert (sglext["no_speech_prob"], sglext["language_probability"]) == (0.0125, 0.875)


@pytest.mark.parametrize(
    "endpoint", ["/v1/audio/transcriptions", "/v1/audio/translations"]
)
@pytest.mark.parametrize("response_format", ["json", "text"])
@pytest.mark.parametrize(
    ("form", "expected_sglext"),
    [
        ({}, None),
        ({"return_no_speech_prob": "true"}, {"no_speech_prob": 0.0125}),
        (
            {"return_language_probability": "true"},
            {"language_probability": 0.875, "language": "english"},
        ),
        (
            {"return_no_speech_prob": "true", "return_language_probability": "true"},
            {
                "no_speech_prob": 0.0125,
                "language_probability": 0.875,
                "language": "english",
            },
        ),
    ],
)
def test_streaming_speech_to_text_returns_start_of_transcript_probabilities(
    endpoint: str,
    response_format: str,
    form: dict[str, str],
    expected_sglext: dict[str, float | str] | None,
) -> None:
    client = TestClient(
        create_app(
            WhisperProbabilityTranscriptionClient(),
            model_name="openai/whisper-large-v3",
            architectures=["WhisperForConditionalGeneration"],
            supports_audio_translation=True,
        )
    )

    response = client.post(
        endpoint,
        data={
            "model": "openai/whisper-large-v3",
            "language": "en",
            "response_format": response_format,
            "stream": "true",
            **form,
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert [event["type"] for event in events] == [
        "transcript.text.delta",
        "transcript.text.delta",
        "transcript.text.done",
    ]
    assert events[-1]["text"] == "hello there."
    assert events[-1].get("sglext") == expected_sglext


def test_streaming_speech_to_text_omits_sglext_when_backend_reports_no_probabilities() -> (
    None
):
    client = TestClient(
        create_app(
            WhisperProbabilityTranscriptionClient(
                no_speech_prob=None, language_probability=None
            ),
            model_name="Qwen/Qwen3-ASR",
            architectures=["Qwen3ASRForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "Qwen/Qwen3-ASR",
            "stream": "true",
            "return_no_speech_prob": "true",
            "return_language_probability": "true",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert "sglext" not in events[-1]


def test_streaming_speech_to_text_merges_spec_details_and_probabilities() -> None:
    spec_details: SpecTokensDetailsDict = {
        "spec_accept_length": 2.5,
        "spec_num_correct_drafts": 3,
        "spec_verify_ct": 2,
        "spec_correct_drafts_histogram": [0, 1, 1],
    }
    client = TestClient(
        create_app(
            WhisperProbabilityTranscriptionClient(spec_tokens_details=spec_details),
            model_name="openai/whisper-large-v3",
            architectures=["WhisperForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "openai/whisper-large-v3",
            "language": "en",
            "stream": "true",
            "return_spec_tokens_details": "true",
            "return_no_speech_prob": "true",
            "return_language_probability": "true",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    done = events[-1]
    assert done["sglext"] == {
        "spec_tokens_details": spec_details,
        "no_speech_prob": 0.0125,
        "language_probability": 0.875,
        "language": "english",
    }


@pytest.mark.parametrize("response_format", ["json", "verbose_json"])
@pytest.mark.parametrize(
    ("form", "expected_fields"),
    [
        ({}, None),
        ({"return_no_speech_prob": "true"}, ("no_speech_prob",)),
        ({"return_language_probability": "true"}, ("language_probability",)),
        (
            {"return_no_speech_prob": "true", "return_language_probability": "true"},
            ("no_speech_prob", "language_probability"),
        ),
    ],
)
def test_chunked_transcription_returns_per_chunk_probabilities(
    response_format: str,
    form: dict[str, str],
    expected_fields: tuple[str, ...] | None,
) -> None:
    class PerChunkProbabilityClient(SuccessfulTranscriptionClient):
        async def completion(
            self,
            request: GenerateRequest,
            *,
            request_id: str,
            audio_format: str = "wav",
        ) -> CompletionResult:
            assert audio_format == "wav"
            self.requests.append(request)
            chunk_index = int(request_id.rsplit("-chunk-", 1)[-1])
            return CompletionResult(
                request_id=request_id,
                text=f"chunk {chunk_index}",
                no_speech_prob=0.01 * (chunk_index + 1),
                language_probability=0.95 - 0.05 * chunk_index,
            )

    transcription_client = PerChunkProbabilityClient()
    app = chunking_app(
        transcription_client,
        architectures=["WhisperForConditionalGeneration"],
    )
    client = TestClient(app)

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "asr",
            "language": "en",
            "response_format": response_format,
            **form,
        },
        files={"file": ("sample.wav", wav_upload(2.5), "audio/wav")},
    )

    assert response.status_code == 200
    body = response.json()
    assert len(transcription_client.requests) > 1
    if expected_fields is None:
        assert "sglext" not in body
    else:
        sglext = body["sglext"]
        assert "no_speech_prob" not in sglext
        assert "language_probability" not in sglext
        if "language_probability" in expected_fields:
            assert sglext["language"] == "english"
        else:
            assert "language" not in sglext
        chunk_probabilities = sglext["chunk_probabilities"]
        assert len(chunk_probabilities) == len(transcription_client.requests)
        if response_format == "verbose_json":
            assert len(body["segments"]) == len(chunk_probabilities)
        else:
            pass
        for chunk_index, chunk_probability in enumerate(chunk_probabilities):
            assert chunk_probability["end"] > chunk_probability["start"]
            if "no_speech_prob" in expected_fields:
                assert chunk_probability["no_speech_prob"] == pytest.approx(
                    0.01 * (chunk_index + 1)
                )
            else:
                assert "no_speech_prob" not in chunk_probability
            if "language_probability" in expected_fields:
                assert chunk_probability["language_probability"] == pytest.approx(
                    0.95 - 0.05 * chunk_index
                )
            else:
                assert "language_probability" not in chunk_probability


def test_chunked_transcription_probabilities_skip_silent_chunks_and_keep_empty_decoded_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = ChunkPlan(
        sample_rate=16000,
        duration_s=3.0,
        spans=[
            ChunkSpan(
                index=0,
                start_sample=0,
                end_sample=16000,
                start_s=0.0,
                end_s=1.0,
                has_speech=True,
            ),
            ChunkSpan(
                index=1,
                start_sample=16000,
                end_sample=32000,
                start_s=1.0,
                end_s=2.0,
                has_speech=False,
            ),
            ChunkSpan(
                index=2,
                start_sample=32000,
                end_sample=48000,
                start_s=2.0,
                end_s=3.0,
                has_speech=True,
            ),
        ],
        waveform=np.zeros(48000, dtype=np.float32),
    )

    async def fake_plan(
        audio_bytes: bytes, chunking: ResolvedAudioChunking
    ) -> ChunkPlan:
        assert audio_bytes
        assert chunking.allow_audio_chunking
        return plan

    monkeypatch.setattr(transcriptions, "plan_admitted_upload", fake_plan)

    class MixedChunkClient(SuccessfulTranscriptionClient):
        async def completion(
            self,
            request: GenerateRequest,
            *,
            request_id: str,
            audio_format: str = "wav",
        ) -> CompletionResult:
            assert audio_format == "wav"
            self.requests.append(request)
            if request_id.endswith("-chunk-0"):
                return CompletionResult(
                    request_id=request_id,
                    text="spoken part",
                    no_speech_prob=0.02,
                    language_probability=0.98,
                )
            else:
                return CompletionResult(
                    request_id=request_id,
                    text="",
                    no_speech_prob=0.96,
                    language_probability=0.62,
                )

    app = chunking_app(
        MixedChunkClient(),
        architectures=["WhisperForConditionalGeneration"],
    )
    client = TestClient(app)

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "asr",
            "language": "en",
            "response_format": "verbose_json",
            "return_no_speech_prob": "true",
            "return_language_probability": "true",
        },
        files={"file": ("sample.wav", wav_upload(2.5), "audio/wav")},
    )

    assert response.status_code == 200
    body = response.json()
    assert len(body["segments"]) == 1
    assert body["segments"][0]["text"] == "spoken part"
    assert body["sglext"] == {
        "language": "english",
        "chunk_probabilities": [
            {
                "start": 0.0,
                "end": 1.0,
                "no_speech_prob": 0.02,
                "language_probability": 0.98,
            },
            {
                "start": 2.0,
                "end": 3.0,
                "no_speech_prob": 0.96,
                "language_probability": 0.62,
            },
        ],
    }


def test_streaming_and_chunked_without_language_return_detected_language_in_sglext() -> (
    None
):
    class AutoDetectProbabilityClient(WhisperProbabilityTranscriptionClient):
        async def completion(
            self,
            request: GenerateRequest,
            *,
            request_id: str,
            audio_format: str = "wav",
        ) -> CompletionResult:
            if request.extra_params.get("detect_language"):
                assert audio_format == "wav"
                self.requests.append(request)
                return CompletionResult(request_id=request_id, text="fr")
            else:
                return await super().completion(
                    request, request_id=request_id, audio_format=audio_format
                )

    stream_client = AutoDetectProbabilityClient()
    stream_app = create_app(
        stream_client,
        model_name="openai/whisper-large-v3",
        architectures=["WhisperForConditionalGeneration"],
    )
    stream_response = TestClient(stream_app).post(
        "/v1/audio/transcriptions",
        data={
            "model": "openai/whisper-large-v3",
            "stream": "true",
            "return_language_probability": "true",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )
    assert stream_response.status_code == 200
    events = [
        json.loads(line.removeprefix("data: "))
        for line in stream_response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert events[-1]["sglext"] == {
        "language_probability": 0.875,
        "language": "french",
    }

    chunk_client = AutoDetectProbabilityClient()
    chunk_app = chunking_app(
        chunk_client,
        architectures=["WhisperForConditionalGeneration"],
    )
    chunk_response = TestClient(chunk_app).post(
        "/v1/audio/transcriptions",
        data={
            "model": "asr",
            "return_language_probability": "true",
        },
        files={"file": ("sample.wav", wav_upload(2.5), "audio/wav")},
    )
    assert chunk_response.status_code == 200
    sglext = chunk_response.json()["sglext"]
    assert sglext["language"] == "french"
    assert len(sglext["chunk_probabilities"]) > 1


def test_chunked_transcription_omits_empty_probability_entries_and_merges_spec_details() -> (
    None
):
    spec_details: SpecTokensDetailsDict = {
        "spec_accept_length": 2.0,
        "spec_num_correct_drafts": 2,
        "spec_verify_ct": 1,
        "spec_correct_drafts_histogram": [0, 0, 1],
    }
    english_only_client = WhisperProbabilityTranscriptionClient(
        spec_tokens_details=spec_details,
        no_speech_prob=0.04,
        language_probability=None,
    )
    app = chunking_app(
        english_only_client,
        architectures=["WhisperForConditionalGeneration"],
    )
    client = TestClient(app)

    language_only_response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "asr",
            "language": "en",
            "return_language_probability": "true",
        },
        files={"file": ("sample.wav", wav_upload(2.5), "audio/wav")},
    )
    assert language_only_response.status_code == 200
    assert language_only_response.json()["sglext"] == {"language": "english"}

    combined_response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "asr",
            "language": "en",
            "return_spec_tokens_details": "true",
            "return_no_speech_prob": "true",
            "return_language_probability": "true",
        },
        files={"file": ("sample.wav", wav_upload(2.5), "audio/wav")},
    )
    assert combined_response.status_code == 200
    sglext = combined_response.json()["sglext"]
    assert sglext["language"] == "english"
    assert sglext["spec_tokens_details"]["spec_accept_length"] == pytest.approx(2.0)
    assert len(sglext["chunk_probabilities"]) > 1
    assert all(
        chunk_probability["no_speech_prob"] == pytest.approx(0.04)
        and "language_probability" not in chunk_probability
        for chunk_probability in sglext["chunk_probabilities"]
    )


def test_chunked_transcription_retry_replaces_chunk_probabilities() -> None:
    class RetryProbabilityClient:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def completion(
            self,
            request: GenerateRequest,
            *,
            request_id: str,
            audio_format: str = "wav",
        ) -> CompletionResult:
            assert request.model == "asr"
            assert audio_format == "wav"
            self.calls.append(request_id)
            if request_id.endswith("-chunk-0"):
                return CompletionResult(
                    request_id=request_id,
                    text="first chunk",
                    no_speech_prob=0.01,
                    language_probability=0.99,
                )
            elif request_id.endswith("-chunk-1"):
                return CompletionResult(
                    request_id=request_id,
                    text="looping phrase looping phrase looping phrase ",
                    no_speech_prob=0.45,
                    language_probability=0.55,
                )
            else:
                return CompletionResult(
                    request_id=request_id,
                    text="clean retry",
                    no_speech_prob=0.03,
                    language_probability=0.94,
                )

    retry_client = RetryProbabilityClient()
    result = asyncio.run(
        transcribe_audio_chunks(
            retry_client,
            tiny_plan(2),
            request_id="req",
            model="asr",
            filename=None,
            language="en",
            prompt=None,
            temperature=None,
            repetition_penalty=None,
            max_new_tokens=None,
            max_concurrent=1,
            condition_on_previous_text=True,
            adapter=WhisperASRAdapter(),
        )
    )

    assert retry_client.calls == ["req-chunk-0", "req-chunk-1", "req-chunk-1-retry"]
    assert result.texts == ["first chunk", "clean retry"]
    assert [
        (
            chunk_probability.start,
            chunk_probability.end,
            chunk_probability.no_speech_prob,
            chunk_probability.language_probability,
        )
        for chunk_probability in result.chunk_probabilities
    ] == [
        (0.0, 0.1, 0.01, 0.99),
        (0.1, 0.2, 0.03, 0.94),
    ]


def test_chunked_transcription_omits_sglext_when_backend_reports_no_probabilities() -> (
    None
):
    app = chunking_app(
        SuccessfulTranscriptionClient(),
        architectures=["Qwen3ASRForConditionalGeneration"],
    )
    client = TestClient(app)

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "asr",
            "return_no_speech_prob": "true",
            "return_language_probability": "true",
        },
        files={"file": ("sample.wav", wav_upload(2.5), "audio/wav")},
    )

    assert response.status_code == 200
    assert "sglext" not in response.json()


def test_chunked_transcription_text_format_accepts_probability_flags() -> None:
    app = chunking_app(
        WhisperProbabilityTranscriptionClient(),
        architectures=["WhisperForConditionalGeneration"],
    )
    client = TestClient(app)

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "asr",
            "language": "en",
            "response_format": "text",
            "return_no_speech_prob": "true",
            "return_language_probability": "true",
        },
        files={"file": ("sample.wav", wav_upload(2.5), "audio/wav")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "hello there." in response.text


def test_client_default_stream_builder_extracts_float_probabilities() -> None:
    valid_chunk = Client.default_stream_builder(
        "req-1",
        StreamMessage(
            request_id="req-1",
            from_stage="asr",
            chunk={
                "text": "hello",
                "no_speech_prob": 0.05,
                "language_probability": 0.91,
            },
        ),
    )
    assert valid_chunk.no_speech_prob == pytest.approx(0.05)
    assert valid_chunk.language_probability == pytest.approx(0.91)

    invalid_chunk = Client.default_stream_builder(
        "req-2",
        StreamMessage(
            request_id="req-2",
            from_stage="asr",
            chunk={
                "text": "hello",
                "no_speech_prob": "not-a-float",
                "language_probability": 1,
            },
        ),
    )
    assert invalid_chunk.no_speech_prob is None
    assert invalid_chunk.language_probability is None


@pytest.mark.parametrize(
    ("hypothesis_payload", "expected_token_ids", "expected_token_logprobs"),
    [
        (
            {
                "text": "hello",
                "cum_logprob": -0.5,
                "score": -0.25,
                "finish_reason": "stop",
                "token_ids": [101, 50257],
                "token_logprobs": [-0.3, -0.2],
            },
            [101, 50257],
            [-0.3, -0.2],
        ),
        (
            {
                "text": "hello",
                "cum_logprob": -0.5,
                "score": -0.25,
                "finish_reason": "stop",
            },
            [],
            [],
        ),
    ],
    ids=["with_token_logprobs", "legacy_server_without_token_logprobs"],
)
def test_client_default_result_builder_decodes_n_best_token_logprobs(
    hypothesis_payload: dict[str, object],
    expected_token_ids: list[int],
    expected_token_logprobs: list[float],
) -> None:
    stage_result = {
        "text": "hello",
        "n_best": [hypothesis_payload],
    }

    chunk = Client.default_result_builder("transcription-2", stage_result)

    assert chunk.n_best == [
        TranscriptHypothesis(
            text="hello",
            cum_logprob=-0.5,
            score=-0.25,
            finish_reason="stop",
            token_ids=expected_token_ids,
            token_logprobs=expected_token_logprobs,
        )
    ]
    protocol_hypothesis = TranscriptionHypothesis.model_validate(hypothesis_payload)
    assert protocol_hypothesis.token_ids == expected_token_ids
    assert protocol_hypothesis.token_logprobs == expected_token_logprobs


@pytest.mark.parametrize(
    "form,upload,architectures,message",
    [
        (
            {"stream": "true"},
            b"RIFF",
            ["WhisperForConditionalGeneration"],
            "final transcripts only",
        ),
        ({}, None, ["WhisperForConditionalGeneration"], "split into chunks"),
        (
            {"beam_width": "1", "return_word_timestamps": "true"},
            b"RIFF",
            ["WhisperForConditionalGeneration"],
            "return_word_timestamps",
        ),
        (
            {"response_format": "text", "return_word_timestamps": "true"},
            b"RIFF",
            ["WhisperForConditionalGeneration"],
            "return_word_timestamps",
        ),
        (
            {"response_format": "srt", "return_word_timestamps": "true"},
            b"RIFF",
            ["WhisperForConditionalGeneration"],
            "return_word_timestamps",
        ),
        (
            {"beam_width": "17"},
            b"RIFF",
            ["WhisperForConditionalGeneration"],
            "at most 16",
        ),
        (
            {"temperature": "0.7"},
            b"RIFF",
            ["WhisperForConditionalGeneration"],
            "needs temperature 0",
        ),
        (
            {},
            b"RIFF",
            ["MossTranscribeDiarizeForConditionalGeneration"],
            "beam-search capability",
        ),
    ],
)
def test_transcription_rejects_beam_requests_it_cannot_serve(
    form: dict[str, str],
    upload: bytes | None,
    architectures: list[str],
    message: str,
) -> None:
    transcription_client = WhisperBeamTranscriptionClient()
    app = chunking_app(
        transcription_client,
        architectures=architectures,
        max_concurrent_long_audio_requests=1,
    )
    # A full long-audio slot must not turn the 400 into a 503 that the caller retries.
    app.state.long_audio_admission.active = app.state.long_audio_admission.limit
    client = TestClient(app)

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", "beam_width": "5", **form},
        files={
            "file": (
                "sample.wav",
                wav_upload(2.5) if upload is None else upload,
                "audio/wav",
            )
        },
    )

    assert response.status_code == 400
    assert message in response.json()["detail"]
    assert transcription_client.requests == []


def test_transcription_srt_returns_whisper_timestamp_segments() -> None:
    transcription_client = WhisperTimestampTranscriptionClient()
    client = TestClient(
        create_app(
            transcription_client,
            model_name="openai/whisper-large-v3",
            architectures=["WhisperForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "openai/whisper-large-v3",
            "language": "en",
            "response_format": "srt",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.text == "1\n00:00:00,000 --> 00:00:01,200\nhello there.\n\n"
    assert transcription_client.requests[0].extra_params["segment_timestamps"] is True


def test_transcription_verbose_json_returns_diarized_segments() -> None:
    client = TestClient(
        create_app(
            DiarizationTranscriptionClient(),
            model_name="moss-transcribe-diarize",
            architectures=["MossTranscribeDiarizeForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "moss-transcribe-diarize", "response_format": "verbose_json"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["task"] == "transcribe"
    assert [(s["id"], s["start"], s["end"], s["text"]) for s in body["segments"]] == [
        (0, 0.0, 1.2, "[S01]hello there."),
        (1, 1.3, 3.0, "[S02]bye."),
    ]


def test_transcription_srt_returns_diarized_segments() -> None:
    client = TestClient(
        create_app(
            DiarizationTranscriptionClient(),
            model_name="moss-transcribe-diarize",
            architectures=["MossTranscribeDiarizeForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "moss-transcribe-diarize", "response_format": "srt"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == (
        "1\n"
        "00:00:00,000 --> 00:00:01,200\n"
        "[S01]hello there.\n\n"
        "2\n"
        "00:00:01,300 --> 00:00:03,000\n"
        "[S02]bye.\n\n"
    )


@pytest.mark.parametrize(
    ("form_fields", "expected_keyterms", "expected_applied_keyterms"),
    [
        ({}, None, None),
        ({"keyterms": json.dumps([" RadixArk ", "赵晨阳"])}, ["RadixArk", "赵晨阳"], 2),
        (
            {
                "keyterms": json.dumps(["SGLang"]),
                "response_format": "verbose_json",
            },
            ["SGLang"],
            1,
        ),
        ({"keyterms[]": ["RadixArk", "SGLang"]}, ["RadixArk", "SGLang"], 2),
    ],
)
def test_moss_transcription_forwards_keyterms_and_reports_how_many_applied(
    form_fields: dict[str, str | list[str]],
    expected_keyterms: list[str] | None,
    expected_applied_keyterms: int | None,
) -> None:
    """Clients detect a server without keyterms by applied_keyterms being absent."""
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(
        create_app(
            transcription_client,
            model_name="moss-transcribe-diarize",
            architectures=["MossTranscribeDiarizeForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "moss-transcribe-diarize", **form_fields},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    assert (
        transcription_client.requests[0].extra_params.get("keyterms")
        == expected_keyterms
    )
    assert response.json().get("applied_keyterms") == expected_applied_keyterms


def test_streamed_moss_transcription_forwards_keyterms() -> None:
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(
        create_app(
            transcription_client,
            model_name="moss-transcribe-diarize",
            architectures=["MossTranscribeDiarizeForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "moss-transcribe-diarize",
            "stream": "true",
            "keyterms": json.dumps(["SGLang"]),
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    assert transcription_client.requests[0].extra_params["keyterms"] == ["SGLang"]


@pytest.mark.parametrize(
    ("architecture", "form_fields", "detail"),
    [
        (
            "MossTranscribeDiarizeForConditionalGeneration",
            {"keyterms": "RadixArk"},
            "JSON array",
        ),
        (
            "MossTranscribeDiarizeForConditionalGeneration",
            {"keyterms": '["SGLang", 7]'},
            "non-empty",
        ),
        (
            "MossTranscribeDiarizeForConditionalGeneration",
            {"keyterms[]": ["SGLang", " "]},
            "non-empty",
        ),
        (
            "MossTranscribeDiarizeForConditionalGeneration",
            {"keyterms": json.dumps([f"term{index}" for index in range(21)])},
            "the limit is 20",
        ),
        (
            "MossTranscribeDiarizeForConditionalGeneration",
            {"keyterms[]": ["x" * 31]},
            "longer than 30 characters",
        ),
        (
            "MossTranscribeDiarizeForConditionalGeneration",
            {"keyterms": '["SGLang"]', "keyterms[]": ["RadixArk"]},
            "not both",
        ),
        (
            "WhisperForConditionalGeneration",
            {"keyterms": '["SGLang"]'},
            "takes hotwords",
        ),
    ],
)
def test_transcription_rejects_keyterms_before_inference(
    architecture: str, form_fields: dict[str, str | list[str]], detail: str
) -> None:
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(
        create_app(
            transcription_client,
            model_name="asr",
            architectures=[architecture],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", **form_fields},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert detail in response.json()["detail"]
    assert transcription_client.requests == []


def test_transcription_subtitle_format_requires_model_timestamps() -> None:
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(
        create_app(
            transcription_client,
            model_name="moss-transcribe-diarize",
            architectures=["MossTranscribeDiarizeForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "moss-transcribe-diarize", "response_format": "srt"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "model did not produce segment timestamps"
    assert len(transcription_client.requests) == 1


def test_qwen3_asr_rejects_subtitle_format_before_inference() -> None:
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(
        create_app(
            transcription_client,
            model_name="Qwen/Qwen3-ASR-1.7B",
            architectures=["Qwen3ASRForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "Qwen/Qwen3-ASR-1.7B", "response_format": "srt"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "segment-timestamp capability" in response.json()["detail"]
    assert transcription_client.requests == []


def test_streaming_rejects_subtitle_format_before_inference() -> None:
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(
        create_app(
            transcription_client,
            model_name="moss-transcribe-diarize",
            architectures=["MossTranscribeDiarizeForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "moss-transcribe-diarize",
            "response_format": "srt",
            "stream": "true",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "stream=true supports only" in response.json()["detail"]
    assert transcription_client.requests == []


def test_transcription_verbose_json_falls_back_for_plain_text() -> None:
    client = TestClient(
        create_app(
            SuccessfulTranscriptionClient(),
            model_name="moss-transcribe-diarize",
            architectures=["MossTranscribeDiarizeForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "moss-transcribe-diarize", "response_format": "verbose_json"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    body = response.json()
    assert len(body["segments"]) == 1
    assert body["segments"][0]["text"] == "[S01]hello world"


def wav_bytes(duration_s: float, sample_rate: int = 16000) -> bytes:
    import io

    import numpy as np
    import soundfile as sf

    samples = np.zeros(int(duration_s * sample_rate), dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="WAV")
    return buf.getvalue()


def test_transcription_probes_duration_from_real_wav() -> None:
    client = TestClient(
        create_app(
            DiarizationTranscriptionClient(),
            model_name="moss-transcribe-diarize",
            architectures=["MossTranscribeDiarizeForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "moss-transcribe-diarize", "response_format": "verbose_json"},
        files={"file": ("sample.wav", wav_bytes(3.5), "audio/wav")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["usage"] == {"type": "duration", "seconds": 4}


def test_speech_request_passes_moss_token_count() -> None:
    req = CreateSpeechRequest(input="hello", token_count=180)

    gen_req = SpeechRequestValidator(default_model="moss-tts").build_generate_request(
        req
    )

    assert isinstance(gen_req.metadata["tts_params"], dict)
    assert gen_req.metadata["tts_params"]["token_count"] == 180


# ---------------------------------------------------------------------------
# Admin auth tests
# ---------------------------------------------------------------------------

ADMIN_PATHS_THAT_NEED_AUTH = [
    ("GET", "/model_info"),
    ("POST", "/model_info"),
    ("POST", "/pause_generation"),
    ("POST", "/continue_generation"),
    ("POST", "/update_weights_from_disk"),
    ("POST", "/update_weights_from_tensor"),
    ("POST", "/update_weights_from_distributed"),
    ("POST", "/init_weights_update_group"),
    ("POST", "/destroy_weights_update_group"),
    ("GET", "/weights_checker"),
    ("POST", "/weights_checker"),
]

ADMIN_API_KEY = "secret-key"


def admin_headers(
    key: str = ADMIN_API_KEY,
    *,
    scheme: str = "Bearer",
) -> dict[str, str]:
    return {"Authorization": f"{scheme} {key}"}


def test_admin_routes_open_when_no_key_configured() -> None:
    """Without a key, all admin routes are accessible with no auth header."""
    admin = AdminClient()
    client = TestClient(create_app(admin, model_name="qwen3-omni"))

    resp = client.get("/model_info")
    assert resp.status_code == 200

    resp = client.post("/pause_generation", json={})
    assert resp.status_code == 200


def test_admin_routes_require_bearer_token_when_key_configured() -> None:
    """When admin_api_key is set, requests without the header are rejected."""
    admin = AdminClient()
    client = TestClient(
        create_app(admin, model_name="qwen3-omni", admin_api_key=ADMIN_API_KEY)
    )

    for method, path in ADMIN_PATHS_THAT_NEED_AUTH:
        resp = client.request(method, path, json={})
        assert (
            resp.status_code == 401
        ), f"{method} {path} should be 401, got {resp.status_code}"
        assert "WWW-Authenticate" in resp.headers


def test_admin_routes_reject_wrong_bearer_token() -> None:
    admin = AdminClient()
    client = TestClient(
        create_app(admin, model_name="qwen3-omni", admin_api_key=ADMIN_API_KEY)
    )

    for method, path in ADMIN_PATHS_THAT_NEED_AUTH:
        resp = client.request(method, path, json={}, headers=admin_headers("wrong-key"))
        assert (
            resp.status_code == 403
        ), f"{method} {path} should be 403, got {resp.status_code}"


def test_admin_routes_accept_correct_bearer_token() -> None:
    admin = AdminClient()
    client = TestClient(
        create_app(admin, model_name="qwen3-omni", admin_api_key=ADMIN_API_KEY)
    )

    resp = client.get("/model_info", headers=admin_headers(scheme="bearer"))
    assert resp.status_code == 200

    resp = client.post(
        "/pause_generation",
        json={},
        headers=admin_headers(),
    )
    assert resp.status_code == 200


def test_admin_routes_env_key_is_used_when_no_explicit_key(monkeypatch) -> None:
    monkeypatch.setenv("SGLANG_OMNI_ADMIN_KEY", "env-key")
    admin = AdminClient()
    client = TestClient(create_app(admin, model_name="qwen3-omni"))

    resp = client.get("/model_info")
    assert resp.status_code == 401

    resp = client.get("/model_info", headers=admin_headers("env-key"))
    assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Stub endpoint 501 tests
# ---------------------------------------------------------------------------


def test_unimplemented_tensor_weight_update_returns_501() -> None:
    admin = AdminClient()
    client = TestClient(create_app(admin, model_name="qwen3-omni"))

    resp = client.post("/update_weights_from_tensor", json={})
    assert resp.status_code == 501
    assert resp.json()["error"]["code"] == "not_implemented"
    assert "update_weights_from_disk" in resp.json()["error"]["message"]


def test_distributed_weight_update_routes_forward_to_client() -> None:
    admin = AdminClient()
    client = TestClient(create_app(admin, model_name="qwen3-omni"))

    init = client.post(
        "/init_weights_update_group",
        json={
            "master_address": "10.0.0.1",
            "master_port": 12355,
            "world_size": 2,
            "rank_offset": 1,
            "stages": ["talker"],
            "timeout_s": 0,
        },
    )
    update = client.post(
        "/update_weights_from_distributed",
        json={
            "names": ["w.0"],
            "dtypes": ["bfloat16"],
            "shapes": [[2, 2]],
            "group_name": "weight_update_group",
            "weight_version": "v2",
            "timeout_s": 0,
        },
    )
    destroy = client.post(
        "/destroy_weights_update_group",
        json={
            "group_name": "weight_update_group",
            "stages": ["talker"],
            "timeout_s": 0,
        },
    )

    assert init.status_code == 200
    assert update.status_code == 200
    assert destroy.status_code == 200
    assert admin.calls == [
        (
            "init_weights_update_group",
            {
                "master_address": "10.0.0.1",
                "master_port": 12355,
                "world_size": 2,
                "rank_offset": 1,
                "group_name": "weight_update_group",
                "backend": "nccl",
            },
            ["talker"],
            0,
        ),
        (
            "update_weights_from_distributed",
            {
                "names": ["w.0"],
                "dtypes": ["bfloat16"],
                "shapes": [[2, 2]],
                "group_name": "weight_update_group",
                "flush_cache": True,
                "abort_all_requests": False,
                "weight_version": "v2",
                "torch_empty_cache": False,
            },
            None,
            0,
        ),
        (
            "destroy_weights_update_group",
            {"group_name": "weight_update_group"},
            ["talker"],
            0,
        ),
    ]


@pytest.mark.parametrize("stream", [False, True])
def test_speech_empty_generation_error_allows_next_request(stream: bool) -> None:
    message = "MOSS-TTS Local generated no audio frames. Please retry the request."

    class FailOnceClient(SuccessfulSpeechClient):
        failed = False

        async def generate(self, request, request_id=None):
            if not self.failed:
                self.failed = True
                raise RuntimeError(message)
            async for chunk in super().generate(request, request_id):
                yield chunk

        async def speech(self, request, **kwargs):
            if not self.failed:
                self.failed = True
                raise ClientError(message)
            return await super().speech(request, **kwargs)

        async def abort(self, request_id):
            pass

    client = TestClient(create_app(FailOnceClient(), model_name="moss-tts"))
    body = {
        "model": "moss-tts",
        "input": "hello",
        "stream": stream,
        "response_format": "pcm" if stream else "wav",
    }
    response = client.post("/v1/audio/speech", json=body)
    assert response.status_code == 500
    assert message in response.json()["error"]["message"]
    response = client.post("/v1/audio/speech", json=body)
    assert response.status_code == 200
    assert response.content


@pytest.mark.parametrize(
    ("output_sample_rate", "transport", "response_format", "sample_count"),
    [
        (None, "buffered", "wav", 24001),
        (24000, "audio", "pcm", 24001),
        (8000, "buffered", "pcm", 24001),
        (8000, "audio", "wav", 24001),
        (8000, "sse", "pcm", 24001),
        (44100, "buffered", "wav", 24001),
        (44100, "audio", "pcm", 24001),
        (44100, "sse", "wav", 24001),
        (7350, "audio", "pcm", 24),
        (7350, "sse", "wav", 24),
    ],
)
def test_speech_output_sample_rate_matches_buffered_and_streamed_audio(
    output_sample_rate: int | None,
    transport: Literal["buffered", "audio", "sse"],
    response_format: Literal["pcm", "wav"],
    sample_count: int,
) -> None:
    """Chunk boundaries and cumulative terminal audio must not change the resampled output."""
    audio = np.linspace(-0.5, 0.5, sample_count, dtype=np.float32)
    speech_client = FixedSpeechClient(audio)
    client = TestClient(create_app(speech_client, model_name="tts"))
    payload = {
        "input": "Hello.",
        "response_format": response_format,
        "sample_rate": output_sample_rate,
        "stream": transport != "buffered",
        "stream_format": "sse" if transport == "sse" else "audio",
    }
    response = client.post("/v1/audio/speech", json=payload)
    sample_rate = output_sample_rate or 24000
    assert response.status_code == 200, response.text
    assert response.headers["x-sample-rate"] == str(sample_rate)
    expected_pcm = encode_audio(
        audio, response_format="pcm", output_sample_rate=output_sample_rate
    ).audio_bytes
    if transport == "sse":
        events = parse_speech_sse_events(response.text, False)
        assert events[-1]["type"] == "speech.audio.done"
        assert events[-1]["duration"] == round(len(expected_pcm) / (2 * sample_rate), 3)
        audio_bytes = b"".join(
            base64.b64decode(event["audio"]) for event in events[:-1]
        )
    else:
        audio_bytes = response.content
    if response_format == "wav":
        assert audio_bytes[:4] == b"RIFF"
        assert struct.unpack("<I", audio_bytes[24:28]) == (sample_rate,)
        audio_bytes = audio_bytes[44:]
    else:
        pass
    assert audio_bytes == expected_pcm
    assert len(audio_bytes) == round(sample_count * sample_rate / 24000) * 2


@pytest.mark.parametrize(
    ("response_format", "sample_rate"),
    [("wav", 1), ("wav", "16000"), ("wav", True), ("wav", 192001), ("flac", 65536)],
)
def test_speech_rejects_invalid_output_sample_rate_before_generation(
    response_format: Literal["wav", "flac"],
    sample_rate: int | str | bool,
) -> None:
    speech_client = FixedSpeechClient(np.zeros(2400, dtype=np.float32))
    client = TestClient(create_app(speech_client, model_name="tts"))
    response = client.post(
        "/v1/audio/speech",
        json={
            "input": "Hello.",
            "response_format": response_format,
            "sample_rate": sample_rate,
        },
    )
    assert response.status_code == 400
    assert speech_client.requests == []


def test_resampled_stream_rate_change_fails_before_first_output() -> None:
    """A source-rate change while the resampler still buffers audio must fail the request, not flush or record success."""
    first = GenerateChunk(
        request_id="resampled-error", audio_data=[0.1] * 24, sample_rate=24000
    )
    terminal = GenerateChunk(
        request_id="resampled-error", audio_data=[0.1] * 24, sample_rate=16000
    )
    speech_client = ScriptedStreamingSpeechClient([first, terminal])
    app = create_app(speech_client, model_name="tts")
    client = TestClient(app)
    response = client.post(
        "/v1/audio/speech",
        json={"input": "Hello.", "stream": True, "sample_rate": 8000},
    )
    assert response.status_code == 500
    assert response.json()["error"]["type"] == "server_error"
    assert speech_client.closed is True
    assert len(speech_client.aborted) == 1
    assert app.state.speech_stream_outcomes.get(speech_client.aborted[0]) is None
