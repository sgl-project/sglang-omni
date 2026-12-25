# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import base64
import json
import logging
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect, WebSocketState

from sglang_omni.audio import vad as vad_module
from sglang_omni.audio.vad import StatelessVAD, StreamingVAD, VADConfig, VADEvent
from sglang_omni.client import CompletionResult, GenerateRequest
from sglang_omni.config import RealtimeTranscriptionConfig
from sglang_omni.serve.realtime import transcription_session as session_module
from sglang_omni.serve.realtime.transcription_session import (
    RealtimeTranscriptionSession,
)


class RecordingWebSocket:
    application_state = WebSocketState.CONNECTED
    client_state = WebSocketState.CONNECTED

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def send_text(self, payload: str) -> None:
        self.events.append(json.loads(payload))

    async def close(self) -> None:
        self.application_state = WebSocketState.DISCONNECTED
        self.client_state = WebSocketState.DISCONNECTED


class FakeSpeechModel:
    """Scores a frame as speech when it holds any non-zero sample."""

    def __init__(self) -> None:
        self.reset_calls = 0

    def predict(self, frame: np.ndarray, _sample_rate: int) -> float:
        return 1.0 if np.any(frame) else 0.0

    def reset(self) -> None:
        self.reset_calls += 1


def use_fake_speech_model(monkeypatch: pytest.MonkeyPatch) -> FakeSpeechModel:
    """Run the real StatelessVAD over a fake model so Silero is never loaded."""
    model = FakeSpeechModel()
    monkeypatch.setattr(
        session_module, "StatelessVAD", lambda config: StatelessVAD(config, model=model)
    )
    return model


class FakeStrategy:
    def create_state(self, **settings: Any) -> object:
        return settings

    def build_decode_request(self, **_: Any) -> GenerateRequest:
        return GenerateRequest(prompt="audio", stream=False)

    def update_hypothesis(
        self,
        *,
        generated_text: str,
        language: str | None,
        state: object,
    ) -> str:
        assert isinstance(state, dict)
        state["language"] = language
        return generated_text


class FakeClient:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = outputs
        self.calls: list[str] = []
        self.aborted: list[str] = []

    async def completion(
        self, _request: GenerateRequest, *, request_id: str
    ) -> CompletionResult:
        self.calls.append(request_id)
        text = self.outputs.pop(0) if self.outputs else f"text-{len(self.calls)}"
        return CompletionResult(request_id=request_id, text=text, language="English")

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class BlockingClient(FakeClient):
    def __init__(self) -> None:
        super().__init__([])
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def completion(
        self, _request: GenerateRequest, *, request_id: str
    ) -> CompletionResult:
        self.calls.append(request_id)
        if len(self.calls) == 1:
            self.started.set()
            await self.release.wait()
        return CompletionResult(
            request_id=request_id,
            text=f"text-{len(self.calls)}",
            language="English",
        )


class BlockingSecondClient(FakeClient):
    def __init__(self) -> None:
        super().__init__([])
        self.second_started = asyncio.Event()

    async def completion(
        self, _request: GenerateRequest, *, request_id: str
    ) -> CompletionResult:
        self.calls.append(request_id)
        if len(self.calls) == 2:
            self.second_started.set()
            await asyncio.Event().wait()
        return CompletionResult(
            request_id=request_id,
            text=f"text-{len(self.calls)}",
            language="English",
        )


class LanguageClient(FakeClient):
    """Reports the given language for each decode in call order."""

    def __init__(self, languages: list[str | None]) -> None:
        super().__init__([])
        self.languages = languages

    async def completion(
        self, _request: GenerateRequest, *, request_id: str
    ) -> CompletionResult:
        self.calls.append(request_id)
        return CompletionResult(
            request_id=request_id,
            text=f"text-{len(self.calls)}",
            language=self.languages.pop(0),
        )


def make_pcm(seconds: float, amplitude: int = 1000) -> bytes:
    samples = int(16000 * seconds)
    return amplitude.to_bytes(2, "little", signed=True) * samples


def audio_event(pcm: bytes) -> dict[str, Any]:
    return {
        "type": "input_audio_buffer.append",
        "audio": base64.b64encode(pcm).decode(),
    }


async def make_session(
    monkeypatch: pytest.MonkeyPatch,
    *,
    outputs: list[str] | None = None,
    max_segment_s: float | None = 60.0,
) -> tuple[RealtimeTranscriptionSession, RecordingWebSocket, FakeClient]:
    use_fake_speech_model(monkeypatch)
    websocket = RecordingWebSocket()
    client = FakeClient(outputs or [])
    session = RealtimeTranscriptionSession(
        websocket,  # type: ignore[arg-type]
        client=client,  # type: ignore[arg-type]
        model_name="qwen3-asr",
        transcription_config=RealtimeTranscriptionConfig(
            strategy_cls=FakeStrategy,
            decode_interval_ms=2000,
            max_segment_s=max_segment_s,
        ),
        strategy=FakeStrategy(),
        session_id="sess-test",
    )
    await session.dispatch(
        {
            "type": "session.update",
            "session": {"turn_detection": None},
        }
    )
    return session, websocket, client


@pytest.mark.asyncio
async def test_partial_is_replaced_by_one_final_segment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, websocket, _client = await make_session(
        monkeypatch, outputs=["hello wor", "hello world"]
    )
    await session.dispatch(audio_event(make_pcm(2.0)))
    for _ in range(10):
        await asyncio.sleep(0)
        if any(event["type"] == "transcription.segment" for event in websocket.events):
            break

    await session.dispatch({"type": "input_audio_buffer.commit"})
    await session.dispatch({"type": "transcription.done"})

    hypotheses = [
        event for event in websocket.events if event["type"] == "transcription.segment"
    ]
    assert [(event["text"], event["is_final"]) for event in hypotheses] == [
        ("hello wor", False),
        ("hello world", True),
    ]
    indexes = [event["event_index"] for event in websocket.events]
    assert indexes == sorted(indexes) and len(indexes) == len(set(indexes))
    completed = websocket.events[-1]
    assert completed["type"] == "transcription.completed"
    assert completed["text"] == "hello world"
    assert session.decode_worker_task.done()


@pytest.mark.asyncio
async def test_audio_during_decode_coalesces_to_one_followup_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, websocket, _client = await make_session(monkeypatch)
    client = BlockingClient()
    session.client = client  # type: ignore[assignment]

    await session.dispatch(audio_event(make_pcm(2.0)))
    await client.started.wait()
    await session.dispatch(audio_event(make_pcm(2.0)))
    client.release.set()
    for _ in range(20):
        await asyncio.sleep(0)
        partials = [
            event
            for event in websocket.events
            if event["type"] == "transcription.segment"
        ]
        if len(partials) == 2:
            break

    assert len(client.calls) == 2
    # The first partial covers the audio its decode saw, not what arrived meanwhile.
    assert [(event["audio_start_ms"], event["audio_end_ms"]) for event in partials] == [
        (0, 2000),
        (0, 4000),
    ]
    await session.teardown()


@pytest.mark.asyncio
async def test_events_after_done_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    session, websocket, client = await make_session(monkeypatch)
    await session.dispatch(audio_event(make_pcm(1.0)))
    await session.dispatch({"type": "transcription.done"})
    assert websocket.events[-1]["type"] == "transcription.completed"
    worker = session.decode_worker_task

    for event in (
        {"type": "input_audio_buffer.clear"},
        {"type": "input_audio_buffer.commit"},
        {"type": "transcription.done"},
        audio_event(make_pcm(0.1)),
    ):
        await session.dispatch(event)
        assert websocket.events[-1]["type"] == "error"
        assert websocket.events[-1]["error"]["code"] == "input_already_done"

    # clear in particular must not spawn a fresh worker or a second decode.
    assert session.decode_worker_task is worker
    assert len(client.calls) == 1
    await session.teardown()


@pytest.mark.asyncio
async def test_teardown_aborts_inflight_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, websocket, _client = await make_session(monkeypatch)
    client = BlockingClient()
    session.client = client  # type: ignore[assignment]

    await session.dispatch(audio_event(make_pcm(2.0)))
    await client.started.wait()
    await session.teardown()

    assert client.aborted == [client.calls[0]]
    assert session.decode_worker_task.done()
    assert websocket.client_state == WebSocketState.DISCONNECTED


@pytest.mark.asyncio
async def test_clear_aborts_active_segment_and_session_remains_usable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vad = use_fake_speech_model(monkeypatch)
    websocket = RecordingWebSocket()
    client = BlockingSecondClient()
    strategy = FakeStrategy()
    session = RealtimeTranscriptionSession(
        websocket,  # type: ignore[arg-type]
        client=client,  # type: ignore[arg-type]
        model_name="qwen3-asr",
        transcription_config=RealtimeTranscriptionConfig(
            strategy_cls=FakeStrategy,
            decode_interval_ms=2000,
            server_vad=True,
            max_segment_s=30.0,
        ),
        strategy=strategy,
        session_id="sess-clear",
    )

    await session.dispatch(audio_event(make_pcm(2.0)))
    for _ in range(10):
        await asyncio.sleep(0)
        if any(event["type"] == "transcription.segment" for event in websocket.events):
            break
    assert session.active_segment is not None
    cleared_state = session.active_segment.strategy_state

    await session.dispatch(audio_event(make_pcm(2.0)))
    await client.second_started.wait()
    await session.dispatch({"type": "input_audio_buffer.clear"})

    assert client.aborted == [client.calls[1]]
    assert session.audio_buffer.is_empty()
    assert session.active_segment is None
    assert vad.reset_calls == 1
    assert not session.decode_worker_task.done()
    assert not session.pending_finals
    assert not session.final_waiters
    assert websocket.events[-1]["type"] == "input_audio_buffer.cleared"
    assert not any(
        event["type"] == "transcription.segment"
        and event["segment_id"] == 0
        and event["is_final"]
        for event in websocket.events
    )

    await session.dispatch(audio_event(make_pcm(1.0)))
    assert session.active_segment is not None
    assert session.active_segment.strategy_state is not cleared_state
    await session.dispatch({"type": "input_audio_buffer.commit"})
    await session.dispatch({"type": "transcription.done"})

    finals = [
        event
        for event in websocket.events
        if event["type"] == "transcription.segment" and event["is_final"]
    ]
    assert [(event["segment_id"], event["text"]) for event in finals] == [(1, "text-3")]
    assert websocket.events[-1]["type"] == "transcription.completed"
    assert websocket.events[-1]["text"] == "text-3"


@pytest.mark.asyncio
async def test_silent_final_does_not_reach_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, websocket, client = await make_session(monkeypatch)

    await session.dispatch(audio_event(make_pcm(0.5, amplitude=0)))
    await session.dispatch({"type": "input_audio_buffer.commit"})
    await session.dispatch({"type": "transcription.done"})

    assert client.calls == []
    assert websocket.events[-2]["type"] == "transcription.segment"
    assert websocket.events[-2]["text"] == ""
    assert websocket.events[-2]["is_final"] is True
    assert websocket.events[-1]["type"] == "transcription.completed"
    assert websocket.events[-1]["text"] == ""


@pytest.mark.asyncio
async def test_hard_limit_finalizes_in_audio_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, websocket, _client = await make_session(monkeypatch, max_segment_s=1.0)
    await session.dispatch(audio_event(make_pcm(2.25)))
    await session.dispatch({"type": "transcription.done"})

    finals = [
        event
        for event in websocket.events
        if event["type"] == "transcription.segment" and event["is_final"]
    ]
    assert [event["segment_id"] for event in finals] == [0, 1, 2]
    assert [(event["audio_start_ms"], event["audio_end_ms"]) for event in finals] == [
        (0, 1000),
        (1000, 2000),
        (2000, 2250),
    ]
    assert websocket.events[-1]["type"] == "transcription.completed"
    assert websocket.events[-1]["text"] == "text-1 text-2 text-3"


@pytest.mark.asyncio
async def test_vad_idle_silence_keeps_buffer_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_fake_speech_model(monkeypatch)
    websocket = RecordingWebSocket()
    session = RealtimeTranscriptionSession(
        websocket,  # type: ignore[arg-type]
        client=FakeClient([]),  # type: ignore[arg-type]
        model_name="qwen3-asr",
        transcription_config=RealtimeTranscriptionConfig(
            strategy_cls=FakeStrategy,
            decode_interval_ms=2000,
            server_vad=True,
            max_segment_s=1.0,
        ),
        strategy=FakeStrategy(),
        session_id="sess-idle",
    )

    # Server VAD never reports speech, so no segment starts and _queue_final
    # never drains the buffer. Streaming past max_segment_s + 4s of audio
    # must still not raise BufferOverflow.
    for _ in range(8):
        await session.dispatch(audio_event(make_pcm(1.0, amplitude=0)))

    assert session.active_segment is None
    assert not [event for event in websocket.events if event["type"] == "error"]
    assert session.audio_buffer.num_bytes < session.audio_buffer.max_bytes
    await session.teardown()


class ExplodingStrategy(FakeStrategy):
    def create_state(self, **settings: Any) -> object:
        raise RuntimeError("strategy exploded")


@pytest.mark.asyncio
async def test_handler_exception_is_reported_and_session_survives(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    session, websocket, client = await make_session(monkeypatch, outputs=["hello"])
    session.strategy = ExplodingStrategy()

    with caplog.at_level(logging.ERROR):
        await session.dispatch(audio_event(make_pcm(0.5)))

    assert websocket.events[-1]["type"] == "error"
    assert websocket.events[-1]["error"]["code"] == "internal_error"
    assert "strategy exploded" in caplog.text

    session.strategy = FakeStrategy()
    await session.dispatch(audio_event(make_pcm(0.5)))
    await session.dispatch({"type": "input_audio_buffer.commit"})
    await session.dispatch({"type": "transcription.done"})
    assert websocket.events[-1]["type"] == "transcription.completed"
    assert websocket.events[-1]["text"] == "hello"


@pytest.mark.asyncio
async def test_prefix_padding_must_fit_inside_silence_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, websocket, _client = await make_session(monkeypatch)
    session.transcription_config = RealtimeTranscriptionConfig(
        strategy_cls=FakeStrategy, server_vad=True
    )

    await session.dispatch(
        {
            "type": "session.update",
            "session": {
                "turn_detection": {
                    "type": "server_vad",
                    "prefix_padding_ms": 600,
                    "silence_duration_ms": 500,
                }
            },
        }
    )
    assert websocket.events[-1]["type"] == "error"
    assert websocket.events[-1]["error"]["code"] == "invalid_turn_detection"
    assert session.vad is None

    await session.dispatch(
        {
            "type": "session.update",
            "session": {
                "turn_detection": {
                    "type": "server_vad",
                    "prefix_padding_ms": 400,
                    "silence_duration_ms": 500,
                }
            },
        }
    )
    assert websocket.events[-1]["type"] == "session.updated"
    assert session.vad is not None
    await session.teardown()


@pytest.mark.asyncio
async def test_vad_settings_reject_negative_padding_and_zero_silence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, websocket, _client = await make_session(monkeypatch)
    session.transcription_config = RealtimeTranscriptionConfig(
        strategy_cls=FakeStrategy, server_vad=True
    )

    for turn_detection in (
        {"type": "server_vad", "prefix_padding_ms": -300, "silence_duration_ms": 500},
        {"type": "server_vad", "prefix_padding_ms": 0, "silence_duration_ms": 0},
    ):
        await session.dispatch(
            {"type": "session.update", "session": {"turn_detection": turn_detection}}
        )
        assert websocket.events[-1]["type"] == "error", turn_detection
        assert websocket.events[-1]["error"]["code"] == "invalid_turn_detection"
        assert session.vad is None
    await session.teardown()


class FailOnceStrategy(FakeStrategy):
    def __init__(self) -> None:
        self.failures_left = 1

    def create_state(self, **settings: Any) -> object:
        if self.failures_left:
            self.failures_left -= 1
            raise RuntimeError("onset exploded")
        return super().create_state(**settings)


@pytest.mark.asyncio
async def test_failed_onset_does_not_strand_the_vad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vad = use_fake_speech_model(monkeypatch)
    websocket = RecordingWebSocket()
    session = RealtimeTranscriptionSession(
        websocket,  # type: ignore[arg-type]
        client=FakeClient([]),  # type: ignore[arg-type]
        model_name="qwen3-asr",
        transcription_config=RealtimeTranscriptionConfig(
            strategy_cls=FakeStrategy,
            decode_interval_ms=2000,
            server_vad=True,
            max_segment_s=30.0,
        ),
        strategy=FailOnceStrategy(),
        session_id="sess-onset",
    )

    # First onset: the VAD reports it, then segment creation fails.
    await session.dispatch(audio_event(make_pcm(0.5)))
    assert websocket.events[-1]["type"] == "error"
    assert session.active_segment is None
    assert vad.reset_calls == 0  # nothing to resync, the VAD holds no turn state

    # Still told that no turn is open, the VAD reports the onset again on the
    # next speech frame and the utterance is transcribed normally.
    await session.dispatch(audio_event(make_pcm(2.0)))
    assert session.active_segment is not None
    await session.dispatch({"type": "input_audio_buffer.commit"})
    await session.dispatch({"type": "transcription.done"})
    finals = [
        event
        for event in websocket.events
        if event["type"] == "transcription.segment" and event["is_final"]
    ]
    assert len(finals) == 1 and finals[0]["text"]
    assert websocket.events[-1]["type"] == "transcription.completed"
    assert websocket.events[-1]["text"] == finals[0]["text"]


def no_vad_session() -> tuple[RealtimeTranscriptionSession, RecordingWebSocket]:
    websocket = RecordingWebSocket()
    session = RealtimeTranscriptionSession(
        websocket,  # type: ignore[arg-type]
        client=FakeClient([]),  # type: ignore[arg-type]
        model_name="no-vad-asr",
        transcription_config=RealtimeTranscriptionConfig(
            strategy_cls=FakeStrategy,
            server_vad=False,
        ),
        strategy=FakeStrategy(),
        session_id="sess-no-vad",
    )
    return session, websocket


@pytest.mark.asyncio
async def test_model_without_server_vad_starts_in_manual_mode() -> None:
    session, websocket = no_vad_session()
    await session.send(
        session_module.TranscriptionSessionCreated(session=session.session_object())
    )

    assert websocket.events[-1]["session"]["turn_detection"] is None
    assert session.vad is None
    await session.dispatch(audio_event(make_pcm(0.5)))
    assert session.active_segment is not None
    await session.teardown()


@pytest.mark.asyncio
async def test_model_without_server_vad_rejects_turn_detection() -> None:
    session, websocket = no_vad_session()
    await session.dispatch(
        {
            "type": "session.update",
            "session": {"turn_detection": {"type": "server_vad"}},
        }
    )

    assert websocket.events[-1]["type"] == "error"
    assert websocket.events[-1]["error"]["code"] == "unsupported_turn_detection"
    assert session.vad is None
    await session.teardown()


def vad_session(
    monkeypatch: pytest.MonkeyPatch, *, max_segment_s: float = 30.0
) -> tuple[RealtimeTranscriptionSession, RecordingWebSocket]:
    use_fake_speech_model(monkeypatch)
    websocket = RecordingWebSocket()
    session = RealtimeTranscriptionSession(
        websocket,  # type: ignore[arg-type]
        client=FakeClient([]),  # type: ignore[arg-type]
        model_name="qwen3-asr",
        transcription_config=RealtimeTranscriptionConfig(
            strategy_cls=FakeStrategy,
            server_vad=True,
            max_segment_s=max_segment_s,
        ),
        strategy=FakeStrategy(),
        session_id="sess-vad",
    )
    return session, websocket


class ContentStreamingVAD(StreamingVAD):
    def infer(self, frame: np.ndarray) -> float:
        return 1.0 if np.any(frame) else 0.0


@pytest.mark.asyncio
async def test_frame_vad_reports_the_same_boundaries_as_streaming_vad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        sys.modules, "silero_vad", SimpleNamespace(load_silero_vad=lambda onnx: None)
    )
    reference = ContentStreamingVAD(VADConfig())
    session, websocket = vad_session(monkeypatch)
    audio = (
        make_pcm(0.4, amplitude=0)
        + make_pcm(1.0)
        + make_pcm(0.8, amplitude=0)
        + make_pcm(0.6)
        + make_pcm(0.3, amplitude=0)  # a pause shorter than silence_duration_ms
        + make_pcm(0.5)
        + make_pcm(0.8, amplitude=0)
    )

    expected = []
    packet_bytes = 1000 * 2  # not a multiple of the 512-sample frame
    for start in range(0, len(audio), packet_bytes):
        packet = audio[start : start + packet_bytes]
        for emit in reference.process(packet):
            started = emit.event_type == VADEvent.SPEECH_STARTED
            expected.append((started, vad_module.offsets_to_ms(emit.sample_offset)))
        await session.dispatch(audio_event(packet))

    reported = [
        (
            event["type"].endswith("speech_started"),
            event.get("audio_start_ms", event.get("audio_end_ms")),
        )
        for event in websocket.events
        if event["type"].startswith("input_audio_buffer.speech_")
    ]
    assert [started for started, _ms in expected] == [True, False, True, False]
    assert reported == expected
    await session.teardown()


@pytest.mark.asyncio
async def test_hard_cut_inside_trailing_silence_leaves_no_empty_segment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, websocket = vad_session(monkeypatch, max_segment_s=1.0)

    # Speech ends at 0.9 s, the hard cut lands at 1.0 s inside the silence,
    # and the offset fires later for the utterance the cut already closed.
    for packet in [make_pcm(0.9)] + [make_pcm(0.1, amplitude=0)] * 8:
        await session.dispatch(audio_event(packet))
    await session.dispatch({"type": "transcription.done"})

    stops = [
        event
        for event in websocket.events
        if event["type"] == "input_audio_buffer.speech_stopped"
    ]
    assert [event["segment_id"] for event in stops] == [0]
    committed = [
        event["segment_id"]
        for event in websocket.events
        if event["type"] == "input_audio_buffer.committed"
    ]
    finals = [
        event["segment_id"]
        for event in websocket.events
        if event["type"] == "transcription.segment" and event["is_final"]
    ]
    assert committed == finals == [0]


@pytest.mark.asyncio
async def test_segment_opened_by_hard_cut_reports_the_cut_as_its_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, websocket = vad_session(monkeypatch, max_segment_s=1.0)

    # One utterance outlasts max_segment_s, so its second segment opens at
    # the cut with no speech_started of its own.
    audio = make_pcm(0.4, amplitude=0) + make_pcm(1.5) + make_pcm(0.8, amplitude=0)
    packet_bytes = 1600 * 2
    for start in range(0, len(audio), packet_bytes):
        await session.dispatch(audio_event(audio[start : start + packet_bytes]))
    await session.dispatch({"type": "transcription.done"})

    starts = [
        event
        for event in websocket.events
        if event["type"] == "input_audio_buffer.speech_started"
    ]
    assert [event["segment_id"] for event in starts] == [0]
    speech_start_ms = starts[0]["audio_start_ms"]
    finals = [
        event
        for event in websocket.events
        if event["type"] == "transcription.segment" and event["is_final"]
    ]
    assert [(event["segment_id"], event["audio_start_ms"]) for event in finals] == [
        (0, speech_start_ms),
        (1, speech_start_ms + 1000),
    ]
    assert finals[0]["audio_end_ms"] == finals[1]["audio_start_ms"]
    assert finals[1]["audio_end_ms"] > finals[1]["audio_start_ms"]


@pytest.mark.asyncio
async def test_segments_and_completed_report_the_spoken_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, websocket, _client = await make_session(monkeypatch)
    session.client = LanguageClient([None, "English"])  # type: ignore[assignment]
    await session.dispatch(
        {"type": "session.update", "session": {"language": "Chinese"}}
    )

    # A decode that reports no language keeps the session hint, and a silent
    # trailing segment does not override the language of the last speech.
    for pcm in (make_pcm(0.5), make_pcm(0.5), make_pcm(0.5, amplitude=0)):
        await session.dispatch(audio_event(pcm))
        await session.dispatch({"type": "input_audio_buffer.commit"})
    await session.dispatch({"type": "transcription.done"})

    finals = [
        event
        for event in websocket.events
        if event["type"] == "transcription.segment" and event["is_final"]
    ]
    assert [(event["text"], event["language"]) for event in finals] == [
        ("text-1", "Chinese"),
        ("text-2", "English"),
        ("", "Chinese"),
    ]
    assert websocket.events[-1]["type"] == "transcription.completed"
    assert websocket.events[-1]["language"] == "English"


@pytest.mark.asyncio
async def test_session_update_sets_the_decode_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, websocket, client = await make_session(monkeypatch)

    await session.dispatch(
        {"type": "session.update", "session": {"decode_interval_ms": 100}}
    )
    assert websocket.events[-1]["error"]["code"] == "invalid_event"
    await session.dispatch(
        {"type": "session.update", "session": {"decode_interval_ms": 500}}
    )
    assert websocket.events[-1]["session"]["decode_interval_ms"] == 500
    await session.dispatch(
        {"type": "session.update", "session": {"decode_interval_ms": None}}
    )
    assert websocket.events[-1]["session"]["decode_interval_ms"] == 2000
    await session.dispatch(
        {"type": "session.update", "session": {"decode_interval_ms": 500}}
    )

    # Half a second of audio is a full refresh at 500 ms, never at 2000 ms.
    await session.dispatch(audio_event(make_pcm(0.5)))
    for _ in range(10):
        await asyncio.sleep(0)
        if client.calls:
            break
    partials = [
        event for event in websocket.events if event["type"] == "transcription.segment"
    ]
    assert [(event["audio_end_ms"], event["is_final"]) for event in partials] == [
        (500, False)
    ]

    await session.dispatch(
        {"type": "session.update", "session": {"decode_interval_ms": 1000}}
    )
    assert websocket.events[-1]["error"]["code"] == "session_active"
    assert session.settings.decode_interval_ms == 500
    await session.teardown()


class DisconnectingWebSocket(RecordingWebSocket):
    """Raises WebSocketDisconnect once the client leaves mid-session."""

    def __init__(self) -> None:
        super().__init__()
        self.is_disconnected = False

    async def send_text(self, payload: str) -> None:
        if self.is_disconnected:
            raise WebSocketDisconnect(code=1006)
        else:
            await super().send_text(payload)


class CrashingHypothesisStrategy(FakeStrategy):
    def update_hypothesis(
        self,
        *,
        generated_text: str,
        language: str | None,
        state: object,
    ) -> str:
        raise RuntimeError("hypothesis crashed")


@pytest.mark.asyncio
async def test_done_exits_when_client_leaves_with_multiple_finals_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, _websocket, _client = await make_session(monkeypatch, max_segment_s=1.0)
    websocket = DisconnectingWebSocket()
    client = BlockingClient()
    session.websocket = websocket  # type: ignore[assignment]
    session.client = client  # type: ignore[assignment]

    await session.dispatch(audio_event(make_pcm(2.5)))
    await asyncio.wait_for(client.started.wait(), timeout=1.0)

    done_task = asyncio.create_task(session.dispatch({"type": "transcription.done"}))
    for _ in range(10):
        await asyncio.sleep(0)
        committed = [
            event
            for event in websocket.events
            if event["type"] == "input_audio_buffer.committed"
        ]
        if len(committed) == 3:
            break
    assert len(committed) == 3
    assert len(session.final_waiters) == 3

    websocket.is_disconnected = True
    client.release.set()

    with pytest.raises(WebSocketDisconnect):
        await asyncio.wait_for(done_task, timeout=1.0)

    assert session.decode_worker_task.done()
    assert not session.pending_finals
    assert not session.final_waiters
    assert len(client.calls) == 1
    await session.teardown()


@pytest.mark.asyncio
async def test_done_reports_error_when_worker_crashes_with_pending_finals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, websocket, _client = await make_session(monkeypatch, max_segment_s=1.0)
    client = BlockingClient()
    session.client = client  # type: ignore[assignment]
    session.strategy = CrashingHypothesisStrategy()

    await session.dispatch(audio_event(make_pcm(2.5)))
    await asyncio.wait_for(client.started.wait(), timeout=1.0)

    done_task = asyncio.create_task(session.dispatch({"type": "transcription.done"}))
    for _ in range(10):
        await asyncio.sleep(0)
        if len(session.final_waiters) == 3:
            break
    assert len(session.final_waiters) == 3

    client.release.set()
    await asyncio.wait_for(done_task, timeout=1.0)

    assert session.decode_worker_task.done()
    assert not session.pending_finals
    assert not session.final_waiters
    assert len(client.calls) == 1
    assert websocket.events[-1]["type"] == "error"
    assert websocket.events[-1]["error"]["code"] == "internal_error"
    assert not any(
        event["type"] == "transcription.completed" for event in websocket.events
    )
    await session.teardown()


@pytest.mark.asyncio
async def test_done_exits_when_worker_already_died_before_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, websocket, _client = await make_session(monkeypatch, max_segment_s=10.0)
    session.strategy = CrashingHypothesisStrategy()

    await session.dispatch(audio_event(make_pcm(2.0)))
    for _ in range(20):
        await asyncio.sleep(0)
        if session.decode_worker_task.done():
            break
    assert session.decode_worker_task.done()

    await asyncio.wait_for(
        session.dispatch({"type": "transcription.done"}), timeout=1.0
    )

    assert not session.pending_finals
    assert not session.final_waiters
    assert websocket.events[-1]["type"] == "error"
    assert websocket.events[-1]["error"]["code"] == "internal_error"
    await session.teardown()


@pytest.mark.asyncio
async def test_multiple_pending_finals_complete_cleanly_when_client_stays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, websocket, _client = await make_session(monkeypatch, max_segment_s=1.0)
    client = BlockingClient()
    session.client = client  # type: ignore[assignment]

    await session.dispatch(audio_event(make_pcm(2.5)))
    await asyncio.wait_for(client.started.wait(), timeout=1.0)

    done_task = asyncio.create_task(session.dispatch({"type": "transcription.done"}))
    for _ in range(10):
        await asyncio.sleep(0)
        if len(session.final_waiters) == 3:
            break
    assert len(session.final_waiters) == 3

    client.release.set()
    await asyncio.wait_for(done_task, timeout=1.0)

    finals = [
        event
        for event in websocket.events
        if event["type"] == "transcription.segment" and event["is_final"]
    ]
    assert [event["segment_id"] for event in finals] == [0, 1, 2]
    assert websocket.events[-1]["type"] == "transcription.completed"
    assert websocket.events[-1]["text"] == "text-1 text-2 text-3"
    assert session.decode_worker_task.done()
    assert not session.pending_finals
    assert not session.final_waiters
    await session.teardown()
