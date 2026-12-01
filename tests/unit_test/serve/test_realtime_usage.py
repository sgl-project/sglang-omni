# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
from starlette.websockets import WebSocketState

from sglang_omni.client.types import CompletionStreamChunk, UsageInfo
from sglang_omni.serve.realtime import session as session_module
from sglang_omni.serve.realtime.session import RealtimeSession
from sglang_omni.serve.usage import openai_usage

USAGE = UsageInfo(prompt_tokens=11, completion_tokens=7, total_tokens=18)


class FakeVAD:
    def __init__(self, config: object | None = None) -> None: ...

    def reset(self) -> None: ...


class RecordingWebSocket:
    application_state = WebSocketState.CONNECTED
    client_state = WebSocketState.CONNECTED

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def send_text(self, payload: str) -> None:
        self.events.append(json.loads(payload))


class ScriptedClient:
    def __init__(self, chunks: list[CompletionStreamChunk]) -> None:
        self.chunks = chunks

    async def completion_stream(
        self, request: Any, *, request_id: str, audio_format: str = "wav"
    ) -> AsyncIterator[CompletionStreamChunk]:
        del request, request_id, audio_format
        for chunk in self.chunks:
            yield chunk

    async def abort(self, request_id: str) -> None:
        del request_id


async def run_case(
    monkeypatch: pytest.MonkeyPatch,
    chunks: list[CompletionStreamChunk],
) -> dict[str, int | None] | None:
    monkeypatch.setattr(session_module, "StreamingVAD", FakeVAD)
    websocket = RecordingWebSocket()
    session = RealtimeSession(
        websocket,  # type: ignore[arg-type]
        client=ScriptedClient(chunks),  # type: ignore[arg-type]
        model_name="qwen3-omni",
        supports_audio_output=True,
    )
    session.session_object.modalities = ["text", "audio"]
    await session.run_response("audio")
    done = next(
        event["response"]
        for event in websocket.events
        if event["type"] == "response.done"
    )
    return done["usage"]


def test_openai_usage_prefers_speech_counters() -> None:
    assert openai_usage(None) is None
    assert openai_usage(USAGE) == {
        "input_tokens": 11,
        "output_tokens": 7,
        "total_tokens": 18,
    }
    assert openai_usage(
        UsageInfo(
            prompt_tokens=11,
            completion_tokens=7,
            total_tokens=18,
            speech_input_tokens=5,
            speech_output_tokens=3,
        )
    ) == {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8}


@pytest.mark.asyncio
async def test_usage_on_final_audio_chunk_uses_realtime_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    usage = await run_case(
        monkeypatch,
        [
            CompletionStreamChunk(request_id="r", modality="text", text="answer"),
            CompletionStreamChunk(
                request_id="r",
                modality="audio",
                audio_b64="AQI=",
                finish_reason="stop",
                usage=USAGE,
            ),
        ],
    )

    assert usage == {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}


@pytest.mark.asyncio
async def test_usage_from_earlier_chunk_is_not_overwritten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    usage = await run_case(
        monkeypatch,
        [
            CompletionStreamChunk(
                request_id="r",
                modality="text",
                text="answer",
                finish_reason="stop",
                usage=USAGE,
            ),
            CompletionStreamChunk(
                request_id="r",
                modality="audio",
                audio_b64="AQI=",
                finish_reason="stop",
            ),
        ],
    )

    assert usage == {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}


@pytest.mark.asyncio
async def test_usage_without_finish_reason_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    usage = await run_case(
        monkeypatch,
        [
            CompletionStreamChunk(
                request_id="r", modality="text", text="answer", usage=USAGE
            ),
            CompletionStreamChunk(request_id="r", modality="audio", audio_b64="AQI="),
        ],
    )

    assert usage == {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}


@pytest.mark.asyncio
async def test_speech_token_counts_take_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    usage = await run_case(
        monkeypatch,
        [
            CompletionStreamChunk(
                request_id="r",
                modality="text",
                text="answer",
                finish_reason="stop",
                usage=UsageInfo(
                    prompt_tokens=11,
                    completion_tokens=7,
                    total_tokens=18,
                    speech_input_tokens=5,
                    speech_output_tokens=3,
                ),
            ),
            CompletionStreamChunk(
                request_id="r",
                modality="audio",
                audio_b64="AQI=",
                finish_reason="stop",
            ),
        ],
    )

    assert usage == {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8}


@pytest.mark.asyncio
async def test_response_without_usage_reports_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    usage = await run_case(
        monkeypatch,
        [
            CompletionStreamChunk(
                request_id="r",
                modality="text",
                text="answer",
                finish_reason="stop",
            ),
            CompletionStreamChunk(
                request_id="r",
                modality="audio",
                audio_b64="AQI=",
                finish_reason="stop",
            ),
        ],
    )

    assert usage is None
