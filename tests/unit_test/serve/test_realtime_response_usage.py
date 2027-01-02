# SPDX-License-Identifier: Apache-2.0
"""Token usage that RealtimeSession reports on response.done, and the mapping behind it."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest
from starlette.websockets import WebSocketState

from sglang_omni.client.types import CompletionStreamChunk, GenerateRequest, UsageInfo
from sglang_omni.serve.realtime import session as session_module
from sglang_omni.serve.realtime.session import RealtimeSession

ENGINE_USAGE = UsageInfo(prompt_tokens=11, completion_tokens=7, total_tokens=18)
SPEECH_USAGE = UsageInfo(
    prompt_tokens=11,
    completion_tokens=7,
    total_tokens=18,
    speech_input_tokens=5,
    speech_output_tokens=3,
)
REALTIME_USAGE: dict[str, int | None] = {
    "input_tokens": 11,
    "output_tokens": 7,
    "total_tokens": 18,
}


class FakeVAD:
    def __init__(self, config: object | None = None) -> None: ...

    def reset(self) -> None: ...


class RecordingWebSocket:
    application_state = WebSocketState.CONNECTED
    client_state = WebSocketState.CONNECTED

    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    async def send_text(self, payload: str) -> None:
        self.events.append(json.loads(payload))


class ScriptedClient:
    def __init__(self, chunks: list[CompletionStreamChunk]) -> None:
        self.chunks = chunks

    async def completion_stream(
        self, request: GenerateRequest, *, request_id: str, audio_format: str = "wav"
    ) -> AsyncIterator[CompletionStreamChunk]:
        for chunk in self.chunks:
            yield chunk

    async def abort(self, request_id: str) -> None:
        pass


def text_chunk(
    *, finish_reason: str | None = None, usage: UsageInfo | None = None
) -> CompletionStreamChunk:
    return CompletionStreamChunk(
        request_id="r",
        modality="text",
        text="answer",
        finish_reason=finish_reason,
        usage=usage,
    )


def audio_chunk(
    *, finish_reason: str | None = None, usage: UsageInfo | None = None
) -> CompletionStreamChunk:
    return CompletionStreamChunk(
        request_id="r",
        modality="audio",
        audio_b64="AQI=",
        finish_reason=finish_reason,
        usage=usage,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "expected_usage"),
    [
        pytest.param(
            [text_chunk(), audio_chunk(finish_reason="stop", usage=ENGINE_USAGE)],
            REALTIME_USAGE,
            id="usage_on_final_audio_chunk",
        ),
        pytest.param(
            [
                text_chunk(finish_reason="stop", usage=ENGINE_USAGE),
                audio_chunk(finish_reason="stop"),
            ],
            REALTIME_USAGE,
            id="usage_on_earlier_finished_chunk",
        ),
        pytest.param(
            [text_chunk(usage=ENGINE_USAGE), audio_chunk()],
            REALTIME_USAGE,
            id="usage_without_finish_reason",
        ),
        pytest.param(
            [
                text_chunk(finish_reason="stop", usage=SPEECH_USAGE),
                audio_chunk(finish_reason="stop"),
            ],
            {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
            id="speech_counts_take_precedence",
        ),
        pytest.param(
            [text_chunk(finish_reason="stop"), audio_chunk(finish_reason="stop")],
            None,
            id="no_usage",
        ),
    ],
)
async def test_response_done_reports_usage_in_the_realtime_schema(
    monkeypatch: pytest.MonkeyPatch,
    chunks: list[CompletionStreamChunk],
    expected_usage: dict[str, int | None] | None,
) -> None:
    """response.done carried chat-completions usage fields and internal nulls, and dropped usage sent on a chunk without finish_reason."""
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

    response_done = next(
        event for event in websocket.events if event["type"] == "response.done"
    )
    assert response_done["response"]["usage"] == expected_usage


@pytest.mark.parametrize(
    ("usage", "expected_usage"),
    [
        pytest.param(
            ENGINE_USAGE,
            REALTIME_USAGE,
            id="chat_counts",
        ),
        pytest.param(
            SPEECH_USAGE,
            {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
            id="speech_counts_win",
        ),
        pytest.param(
            UsageInfo(
                prompt_tokens=11,
                completion_tokens=7,
                total_tokens=18,
                speech_output_tokens=3,
            ),
            {"input_tokens": 11, "output_tokens": 3, "total_tokens": 14},
            id="speech_output_only",
        ),
        pytest.param(
            UsageInfo(completion_tokens=7, total_tokens=18),
            {"input_tokens": None, "output_tokens": 7, "total_tokens": 18},
            id="missing_side_keeps_engine_total",
        ),
        pytest.param(
            UsageInfo(),
            {"input_tokens": None, "output_tokens": None, "total_tokens": None},
            id="all_none",
        ),
    ],
)
def test_to_response_usage_maps_engine_counts(
    usage: UsageInfo, expected_usage: dict[str, int | None]
) -> None:
    """The mapping must prefer speech counts per side and only recompute the total when both sides are known."""
    assert usage.to_response_usage() == expected_usage
