# SPDX-License-Identifier: Apache-2.0
"""Session runtime contracts that depend on scheduling the wire cannot pin."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import struct
import weakref
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing, asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Literal

import anyio
import pytest
from starlette.types import Message
from starlette.websockets import WebSocket

import sglang_omni.serve.realtime.runtime as runtime_module
from sglang_omni.admission import QueueFullError
from sglang_omni.client.client import Client
from sglang_omni.profiler.duplex_events import SessionUnitReadyObservation
from sglang_omni.profiler.event_recorder import get_recorder
from sglang_omni.proto.streams import (
    AUDIO,
    INTERRUPT,
    PCM_F32,
    RESUME_OUTPUT,
    SPEECH_STARTED,
    TEXT,
    TEXT_DELTA,
    TURN_DONE,
    TURN_INTERRUPTED,
    TURN_STARTED,
    YIELD_OUTPUT,
)
from sglang_omni.serve.realtime.control import (
    Closed,
    ControlEvent,
    Created,
    Drained,
    Failure,
    UnitCompleted,
    Updated,
)
from sglang_omni.serve.realtime.lateness import SUSTAINED_LATE_UNITS
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    RealtimeSessionManager,
)
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    InputTranscription,
    OutputEvent,
    PlaybackControl,
    ResponseFinished,
    ResponseProgress,
    ResponseStarted,
    SpeechStarted,
    SpeechStopped,
    TextDelta,
    TextFinished,
)
from sglang_omni.serve.realtime.output_buffer import (
    ENVELOPE_BYTES,
    OutputBuffer,
    envelope_size_bytes,
)
from sglang_omni.serve.realtime.projection import ServerEvent
from sglang_omni.serve.realtime.protocol import SharedRealtimeSession
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.schema import JsonObject, SessionConfiguration
from sglang_omni.serve.realtime.session_bridge import SessionBridge, capabilities_of
from sglang_omni.serve.realtime.types import (
    MS_PER_SECOND,
    Capabilities,
    ContextLimitError,
    Envelope,
    InteractionAdapter,
    OutputBudgetError,
    OutputSink,
    ProtocolError,
    RuntimeLimits,
    SessionOpenTimeoutError,
    Unit,
)
from tests.unit_test.fixtures.realtime_fakes import FakeClock, HealthCoordinator
from tests.unit_test.fixtures.session_client import PORTS, FakeSessionClient

MODEL_NAME = "duplex-test"
SAMPLE_RATE = 16000
NATIVE_UNIT_MS = 20
UNIT_BYTES = SAMPLE_RATE * NATIVE_UNIT_MS // 1000 * 2
RUNTIME_LOGGER_NAME = "sglang_omni.serve.realtime.runtime"
PROTOCOL_LOGGER_NAME = "sglang_omni.serve.realtime.protocol"
MAX_STALLED_FRAMES = 16
CANCELLED_RESPONSE_ID = "resp_1"
CANCELLED_ITEM_ID = "item_1"
ACTIVITY_TIMEOUT_SECONDS = 0.5
DEADLINE_EPSILON_SECONDS = ACTIVITY_TIMEOUT_SECONDS / 10
TEST_WAIT_TIMEOUT_SECONDS = 5.0
ACTIVITY_LIMITS = RuntimeLimits(
    session_update_timeout_s=ACTIVITY_TIMEOUT_SECONDS,
    idle_timeout_s=ACTIVITY_TIMEOUT_SECONDS,
)
LISTENING_GRACE_SECONDS = 1.0
LISTENING_IDLE_TIMEOUT_SECONDS = 3.0
LISTENING_LIMITS = RuntimeLimits(
    idle_timeout_s=LISTENING_IDLE_TIMEOUT_SECONDS,
    is_listening_event_enabled=True,
    listening_event_grace_s=LISTENING_GRACE_SECONDS,
)


@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    """Drive the realtime runtime clock and asyncio.sleep from one fake clock."""
    clock = FakeClock()
    monkeypatch.setattr(runtime_module, "time", clock)
    monkeypatch.setattr(asyncio, "sleep", clock.sleep)
    return clock


class GatedAdapter(InteractionAdapter):
    """Blocks on the first unit until released, emitting a fixed reply per unit."""

    def __init__(self, reply: list[OutputEvent]) -> None:
        self.reply = reply
        self.units: list[Unit] = []
        self.output_sink: OutputSink | None = None
        self.has_started = asyncio.Event()
        self.release = asyncio.Event()
        self.close_call_count = 0

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        self.output_sink = emit

    async def process(self, unit: Unit) -> int:
        assert self.output_sink is not None
        self.units.append(unit)
        for event in self.reply:
            await self.output_sink(event)
        self.has_started.set()
        await self.release.wait()
        return unit.real_samples

    async def close(self) -> None:
        self.close_call_count += 1


class GatedAdmissionAdapter(GatedAdapter):
    """Reports when admission starts and holds it until released."""

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        self.has_started.set()
        await self.release.wait()
        await super().open(session_id, config, emit)


class GatedClearAdapter(GatedAdapter):
    async def clear(self) -> int:
        self.has_started.set()
        await self.release.wait()
        return 0


class GatedUpdateAdapter(GatedAdapter):
    should_reject_update: bool = False

    async def update(self, config: SessionConfiguration) -> None:
        self.has_started.set()
        await self.release.wait()
        if self.should_reject_update:
            raise ProtocolError("invalid_request", "hot update rejected")
        else:
            pass


class CommandAdapter(GatedAdapter):
    """Supports turn commands and can pause commit until released."""

    async def commit(self) -> None:
        self.has_started.set()
        await self.release.wait()

    async def cancel(self) -> None:
        pass

    async def truncate(self, item_id: str, audio_end_ms: float) -> None:
        pass


class GatedNaturalTailAdapter(GatedAdapter):
    def __init__(self) -> None:
        super().__init__([])
        self.tail_started = asyncio.Event()
        self.release_tail = asyncio.Event()
        self.cancel_called = asyncio.Event()
        self.tail_calls = 0
        self.tail_input_unit: Unit | None = None

    async def finish_tail(self, last_unit: Unit, max_tail_units: int) -> None:
        assert last_unit.eos
        assert max_tail_units == 3
        self.tail_calls += 1
        self.tail_input_unit = last_unit
        self.tail_started.set()
        await self.release_tail.wait()

    async def cancel(self) -> None:
        self.cancel_called.set()


class RejectedOpenAdapter(GatedAdmissionAdapter):
    def __init__(self, open_error: Exception | None = None) -> None:
        super().__init__([])
        self.open_error = open_error if open_error is not None else QueueFullError()
        self.cleanup_started: asyncio.Event = asyncio.Event()
        self.cleanup_release: asyncio.Event = asyncio.Event()

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        await super().open(session_id, config, emit)
        raise self.open_error

    async def close(self) -> None:
        self.cleanup_started.set()
        await self.cleanup_release.wait()


class StalledClientWebSocket:
    """Plays scripted frames, yielding between them like a socket read, and holds every server frame until it reads."""

    def __init__(self, frames: list[str]) -> None:
        self.frames = frames
        self.sent_events: list[JsonObject] = []
        self.is_reading = asyncio.Event()
        self.close_frame: tuple[int, str | None] | None = None

    async def receive(self) -> dict[str, str]:
        await asyncio.sleep(0)
        if self.frames:
            return {"type": "websocket.receive", "text": self.frames.pop(0)}
        else:
            return {"type": "websocket.disconnect"}

    async def send_text(self, text: str) -> None:
        await self.is_reading.wait()
        self.sent_events.append(json.loads(text))

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        self.close_frame = (code, reason)


class GatedWebSocketTransport:
    def __init__(self, gated_event_types: set[str]) -> None:
        self.gated_event_types: set[str] = gated_event_types
        self.sent_events: list[ServerEvent] = []
        self.sent_event = asyncio.Event()
        self.send_started: asyncio.Queue[ServerEvent] = asyncio.Queue()
        self.send_releases: asyncio.Queue[None] = asyncio.Queue()
        self.close_frame: tuple[int, str] | None = None
        self.incoming_messages: asyncio.Queue[Message] = asyncio.Queue()
        self.incoming_messages.put_nowait({"type": "websocket.connect"})

    def response_events(self) -> list[ServerEvent]:
        return [
            event
            for event in self.sent_events
            if event["type"].startswith(("response.", "sglang.output."))
        ]

    async def wait_for_event(self, event_type: str, occurrence: int = 1) -> ServerEvent:
        while True:
            matching_events = [
                event for event in self.sent_events if event["type"] == event_type
            ]
            if len(matching_events) >= occurrence:
                return matching_events[occurrence - 1]
            self.sent_event.clear()
            matching_events = [
                event for event in self.sent_events if event["type"] == event_type
            ]
            if len(matching_events) >= occurrence:
                return matching_events[occurrence - 1]
            await asyncio.wait_for(self.sent_event.wait(), TEST_WAIT_TIMEOUT_SECONDS)

    async def receive(self) -> Message:
        return await self.incoming_messages.get()

    async def send(self, message: Message) -> None:
        if message["type"] == "websocket.send":
            server_event: ServerEvent = json.loads(message["text"])
            if server_event["type"] in self.gated_event_types:
                self.send_started.put_nowait(server_event)
                await self.send_releases.get()
            else:
                pass
            self.sent_events.append(server_event)
            self.sent_event.set()
        elif message["type"] == "websocket.close":
            if "websocket.close" in self.gated_event_types:
                self.send_started.put_nowait({"type": "websocket.close"})
                await self.send_releases.get()
            else:
                pass
            self.close_frame = (message["code"], message["reason"])
        else:
            pass


@asynccontextmanager
async def sending_session(
    runtime: SessionRuntime, gated_event_types: set[str]
) -> AsyncIterator[tuple[GatedWebSocketTransport, asyncio.Task[None]]]:
    transport = GatedWebSocketTransport(gated_event_types)
    websocket = WebSocket(
        {"type": "websocket"}, receive=transport.receive, send=transport.send
    )
    await websocket.accept()
    sender = asyncio.create_task(SharedRealtimeSession(websocket, runtime).send())
    try:
        yield transport, sender
    finally:
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)


@asynccontextmanager
async def running_runtime(runtime: SessionRuntime) -> AsyncIterator[SessionRuntime]:
    runtime.start()
    try:
        yield runtime
    finally:
        await asyncio.wait_for(
            runtime.close("client_closed"), TEST_WAIT_TIMEOUT_SECONDS
        )


@asynccontextmanager
async def open_runtime(
    adapter: GatedAdapter,
    limits: RuntimeLimits | None = None,
    capabilities: Capabilities | None = None,
    config: SessionConfiguration | None = None,
) -> AsyncIterator[SessionRuntime]:
    runtime = SessionRuntime(
        MODEL_NAME,
        capabilities or Capabilities(),
        lambda: adapter,
        limits or RuntimeLimits(),
    )
    async with running_runtime(runtime):
        await runtime.update(config or {}, "client_update")
        yield runtime


@pytest.mark.asyncio
async def test_bridge_controls_pause_resume_fifo_after_inflight_audio_without_losing_pcm() -> (
    None
):
    client = FakeSessionClient()
    bridge = SessionBridge(client, PORTS)
    capabilities = replace(
        capabilities_of(PORTS), supports_priority_output_control=True
    )
    runtime = SessionRuntime(MODEL_NAME, capabilities, lambda: bridge, RuntimeLimits())
    audio_a = struct.pack("<ff", 0.25, -0.5)
    audio_b = struct.pack("<ff", -0.25, 0.75)
    expected_a = struct.pack("<hh", 8191, -16383)
    expected_b = struct.pack("<hh", -8191, 24575)

    async with running_runtime(runtime):
        await runtime.update(
            {
                "output_modalities": ["audio"],
                "sglang": {"priority_output_control": True},
            },
            "open",
        )
        client.control(TURN_STARTED, turn=3)
        client.emit(AUDIO, PCM_F32, audio_a, turn=3)
        client.emit(AUDIO, PCM_F32, audio_b, turn=3)

        async with sending_session(runtime, {"response.output_audio.delta"}) as (
            transport,
            _sender,
        ):
            first_audio = await asyncio.wait_for(
                transport.send_started.get(), TEST_WAIT_TIMEOUT_SECONDS
            )
            assert base64.b64decode(first_audio["delta"]) == expected_a
            client.notify_output_control(YIELD_OUTPUT, turn=3)
            transport.send_releases.put_nowait(None)

            await transport.wait_for_event("sglang.output.pause")
            assert [event["type"] for event in transport.response_events()] == [
                "response.created",
                "response.output_audio.delta",
                "sglang.output.pause",
            ]
            assert transport.send_started.empty()

            client.notify_output_control(RESUME_OUTPUT, turn=3)
            client.notify_output_control(YIELD_OUTPUT, turn=3)
            await transport.wait_for_event("sglang.output.pause", occurrence=2)
            assert [event["type"] for event in transport.response_events()] == [
                "response.created",
                "response.output_audio.delta",
                "sglang.output.pause",
                "sglang.output.resume",
                "sglang.output.pause",
            ]
            control_events = [
                event
                for event in transport.response_events()
                if event["type"].startswith("sglang.output.")
            ]
            assert all(
                set(event) == {"type", "response_id", "event_id"}
                and event["response_id"] == "resp_0"
                and event["event_id"].startswith("evt_")
                for event in control_events
            )
            assert transport.send_started.empty()

            client.notify_output_control(RESUME_OUTPUT, turn=3)
            second_audio = await asyncio.wait_for(
                transport.send_started.get(), TEST_WAIT_TIMEOUT_SECONDS
            )
            assert base64.b64decode(second_audio["delta"]) == expected_b
            transport.send_releases.put_nowait(None)
            client.control(TURN_DONE, turn=3)
            await transport.wait_for_event("response.done")

            assert [
                event["type"]
                for event in transport.response_events()
                if event["type"].startswith(
                    ("sglang.output.", "response.output_audio.")
                )
            ] == [
                "response.output_audio.delta",
                "sglang.output.pause",
                "sglang.output.resume",
                "sglang.output.pause",
                "sglang.output.resume",
                "response.output_audio.delta",
                "response.output_audio.done",
            ]
            assert [
                base64.b64decode(event["delta"])
                for event in transport.response_events()
                if event["type"] == "response.output_audio.delta"
            ] == [expected_a, expected_b]
            assert (
                sum(
                    event["type"] == "response.done"
                    for event in transport.response_events()
                )
                == 1
            )
            assert "resp_0" not in runtime.output_buffer.responses
            client.notify_output_control(INTERRUPT, turn=3)
            late_stop = await transport.wait_for_event("sglang.output.stop")
            assert late_stop["response_id"] == "resp_0"
            assert (
                sum(
                    event["type"] == "response.created"
                    for event in transport.response_events()
                )
                == 1
            )
            assert (
                sum(
                    event["type"] == "response.done"
                    for event in transport.response_events()
                )
                == 1
            )


@pytest.mark.asyncio
async def test_control_before_response_start_is_applied_before_audio_can_escape() -> (
    None
):
    client = FakeSessionClient()
    client.tentative_barge_in_effective = True
    bridge = SessionBridge(client, PORTS)
    capabilities = replace(
        capabilities_of(PORTS),
        supports_priority_output_control=True,
        supports_tentative_barge_in=True,
    )
    runtime = SessionRuntime(MODEL_NAME, capabilities, lambda: bridge, RuntimeLimits())
    audio = struct.pack("<ff", 0.25, -0.5)
    expected_audio = struct.pack("<hh", 8191, -16383)

    async with running_runtime(runtime):
        await runtime.update(
            {
                "output_modalities": ["audio"],
                "sglang": {
                    "priority_output_control": True,
                    "tentative_barge_in": True,
                },
            },
            "open",
        )
        async with sending_session(runtime, set()) as (transport, _sender):
            created = await transport.wait_for_event("session.created")
            assert created["session"]["sglang"] == {
                "granted": None,
                "supports_priority_output_control": True,
                "supports_tentative_barge_in": True,
            }
            updated = await transport.wait_for_event("session.updated")
            assert updated["session"]["sglang"]["granted"]["tentative_barge_in"] is True
            scenarios = (
                (
                    (YIELD_OUTPUT, RESUME_OUTPUT, YIELD_OUTPUT),
                    ("sglang.output.pause", "sglang.output.resume"),
                ),
                (
                    (YIELD_OUTPUT, RESUME_OUTPUT),
                    (),
                ),
                (
                    (YIELD_OUTPUT, INTERRUPT, RESUME_OUTPUT, YIELD_OUTPUT),
                    ("sglang.output.stop",),
                ),
            )

            for occurrence, (controls, expected_controls) in enumerate(scenarios, 1):
                turn = 7 + occurrence
                response_id = f"resp_{occurrence - 1}"
                event_start = len(transport.response_events())
                cancelled = "sglang.output.stop" in expected_controls

                for command in controls:
                    client.notify_output_control(command, turn=turn)

                client.control(TURN_STARTED, turn=turn)
                client.emit(AUDIO, PCM_F32, audio, turn=turn)

                if "sglang.output.pause" in expected_controls:
                    await transport.wait_for_event("sglang.output.pause")
                    assert [
                        event["type"]
                        for event in transport.response_events()[event_start:]
                    ] == ["response.created", "sglang.output.pause"]
                    client.notify_output_control(RESUME_OUTPUT, turn=turn)
                if cancelled:
                    await transport.wait_for_event("sglang.output.stop")
                else:
                    audio_event = await transport.wait_for_event(
                        "response.output_audio.delta", occurrence=occurrence
                    )
                    assert base64.b64decode(audio_event["delta"]) == expected_audio

                client.control(
                    TURN_INTERRUPTED if cancelled else TURN_DONE,
                    turn=turn,
                )
                terminal = await transport.wait_for_event(
                    "response.done", occurrence=occurrence
                )
                assert terminal["response"]["status"] == (
                    "cancelled" if cancelled else "completed"
                )

                expected_types = ["response.created", *expected_controls]
                if not cancelled:
                    expected_types.append("response.output_audio.delta")
                expected_types.append("response.done")

                events = [
                    event
                    for event in transport.response_events()[event_start:]
                    if event["type"].startswith("sglang.output.")
                    or event["type"]
                    in (
                        "response.created",
                        "response.output_audio.delta",
                        "response.done",
                    )
                ]
                assert [event["type"] for event in events] == expected_types
                for event in events:
                    assert (
                        event["response"]["id"]
                        if event["type"] in ("response.created", "response.done")
                        else event["response_id"]
                    ) == response_id


@pytest.mark.asyncio
async def test_bridge_interrupt_purges_queued_and_late_audio_before_canonical_terminal() -> (
    None
):
    client = FakeSessionClient()
    bridge = SessionBridge(client, PORTS)
    capabilities = replace(
        capabilities_of(PORTS), supports_priority_output_control=True
    )
    runtime = SessionRuntime(MODEL_NAME, capabilities, lambda: bridge, RuntimeLimits())
    in_flight_pcm = struct.pack("<ff", 0.25, -0.5)
    queued_pcm = struct.pack("<ff", -0.25, 0.75)
    late_pcm = struct.pack("<ff", 0.5, -0.75)
    expected_pcm = struct.pack("<hh", 8191, -16383)

    async with running_runtime(runtime):
        await runtime.update({"sglang": {"priority_output_control": True}}, "open")
        client.control(TURN_STARTED, turn=5)
        client.emit(TEXT, TEXT_DELTA, {"text": "keep this text"}, turn=5)
        client.emit(AUDIO, PCM_F32, in_flight_pcm, turn=5)
        client.emit(AUDIO, PCM_F32, queued_pcm, turn=5)

        async with sending_session(runtime, {"response.output_audio.delta"}) as (
            transport,
            _sender,
        ):
            audio_send = await asyncio.wait_for(
                transport.send_started.get(), TEST_WAIT_TIMEOUT_SECONDS
            )
            assert base64.b64decode(audio_send["delta"]) == expected_pcm
            client.notify_output_control(INTERRUPT, turn=5)
            assert [
                envelope.event for envelope in runtime.output_buffer.priority_envelopes
            ] == [PlaybackControl("resp_0", "interrupt")]
            assert not any(
                isinstance(envelope.event, AudioDelta)
                and envelope.event.response_id == "resp_0"
                for envelope, _ in runtime.output_buffer.queued_envelopes
            )
            transport.send_releases.put_nowait(None)
            stop_event = await transport.wait_for_event("sglang.output.stop")
            assert stop_event["response_id"] == "resp_0"
            assert not any(
                event["type"] == "response.done" for event in transport.sent_events
            )

            client.emit(AUDIO, PCM_F32, late_pcm, turn=5)
            client.control(SPEECH_STARTED, turn=5, t_ms=100.0)
            await transport.wait_for_event("input_audio_buffer.speech_started")
            sent_audio = [
                event
                for event in transport.response_events()
                if event["type"] == "response.output_audio.delta"
            ]
            assert [base64.b64decode(event["delta"]) for event in sent_audio] == [
                expected_pcm
            ]
            assert not any(
                isinstance(envelope.event, AudioDelta)
                and envelope.event.response_id == "resp_0"
                for envelope, _ in runtime.output_buffer.queued_envelopes
            )
            assert not any(
                event["type"] == "response.done" for event in transport.sent_events
            )

            client.control(TURN_INTERRUPTED, turn=5)
            await transport.wait_for_event("response.done")

            assert [event["type"] for event in transport.response_events()] == [
                "response.created",
                "response.output_text.delta",
                "response.output_audio.delta",
                "sglang.output.stop",
                "response.output_text.done",
                "response.output_audio.done",
                "response.done",
            ]
            audio_events = [
                event
                for event in transport.response_events()
                if event["type"] == "response.output_audio.delta"
            ]
            assert [base64.b64decode(event["delta"]) for event in audio_events] == [
                expected_pcm
            ]
            terminal_events = [
                event
                for event in transport.response_events()
                if event["type"] == "response.done"
            ]
            assert len(terminal_events) == 1
            assert terminal_events[0]["response"]["status"] == "cancelled"
            assert (
                terminal_events[0]["response"]["output"][0]["content"][0]["text"]
                == "keep this text"
            )


async def receive_until(
    runtime: SessionRuntime,
    event_type: type[Drained | UnitCompleted | Closed | Updated],
) -> list[Envelope]:
    envelopes: list[Envelope] = []
    loop = asyncio.get_running_loop()
    deadline_seconds = loop.time() + TEST_WAIT_TIMEOUT_SECONDS
    async with aclosing(runtime.outputs()) as outputs:
        while True:
            envelope = await asyncio.wait_for(
                anext(outputs), deadline_seconds - loop.time()
            )
            envelopes.append(envelope)
            if isinstance(envelope.event, event_type):
                return envelopes
            else:
                pass


@pytest.mark.asyncio
async def test_a_cancel_tells_the_adapter_how_much_input_came_before_it() -> None:
    class InputCountingAdapter(GatedAdapter):
        cancelled_at: int | None = None

        async def cancel_at_input(self, accepted_samples: int) -> None:
            self.cancelled_at = accepted_samples

    adapter = InputCountingAdapter([])
    async with open_runtime(adapter) as runtime:
        await runtime.append(b"\1" * UNIT_BYTES * 3, 0, None, "client_append_0")
        await asyncio.wait_for(adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS)
        await runtime.cancel()
        adapter.release.set()

    assert adapter.cancelled_at == UNIT_BYTES * 3 // 2


@pytest.mark.asyncio
async def test_an_adapter_with_several_units_reports_its_own_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class TwoUnitAdapter(GatedAdapter):
        max_unanswered_units = 2

        async def close(self) -> None:
            await asyncio.sleep(0)
            assert self.unit_answered is not None
            self.unit_answered()
            await super().close()

    adapter = TwoUnitAdapter([])
    adapter.release.set()
    reported = asyncio.Event()

    async def report(session_id: str, is_behind: Callable[[], bool]) -> None:
        assert is_behind()
        reported.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(runtime_module, "report_host_load", report)
    async with open_runtime(
        adapter, capabilities=Capabilities(reports_unit_lateness=True)
    ) as runtime:
        assert runtime.lateness is not None
        assert runtime.lateness.max_unanswered_units == 2
        await runtime.append(b"\1" * UNIT_BYTES * 3, 0, None, "client_append_0")
        await receive_until(runtime, UnitCompleted)
        assert runtime.lateness.ages_ms == []
        assert adapter.unit_answered is not None
        adapter.unit_answered()
        assert len(runtime.lateness.ages_ms) == 1
        assert runtime.host_load_task is None
        runtime.lateness.unit_ms = -1.0
        runtime.lateness.late_streak = SUSTAINED_LATE_UNITS - 1
        adapter.unit_answered()
        host_load_task = runtime.host_load_task
        await asyncio.wait_for(reported.wait(), TEST_WAIT_TIMEOUT_SECONDS)

    assert host_load_task is not None and host_load_task.cancelled()
    assert runtime.host_load_task is host_load_task


def ready_observation(
    timestamp_ns: int, run_id: str = "run-a"
) -> SessionUnitReadyObservation:
    return SessionUnitReadyObservation(timestamp_ns=timestamp_ns, run_id=run_id)


@pytest.mark.asyncio
async def test_a_session_reports_how_long_units_waited_behind_a_held_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    adapter = GatedAdapter([])
    held_s = 0.1
    with caplog.at_level(logging.INFO):
        async with open_runtime(
            adapter, capabilities=Capabilities(reports_unit_lateness=True)
        ) as runtime:
            await runtime.append(b"\1" * UNIT_BYTES * 3, 0, None, "client_append_0")
            await asyncio.wait_for(
                adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS
            )
            await asyncio.sleep(held_s)
            await runtime.end("client_end")
            adapter.release.set()
            await receive_until(runtime, Drained)
            lateness = runtime.lateness

    assert lateness is not None
    assert len(adapter.units) == len(lateness.ages_ms) == lateness.late_units == 3
    assert lateness.max_wait_ms >= held_s * 1000
    assert lateness.max_run_ms >= held_s * 1000
    assert "pace: 3 units, 3 late" in caplog.text


@pytest.mark.asyncio
async def test_eos_marks_only_the_last_unit_when_end_arrives_mid_backlog() -> None:
    adapter = GatedAdapter([])
    async with open_runtime(adapter) as runtime:
        await runtime.append(b"\1" * UNIT_BYTES, 0, None, "client_append_0")
        await asyncio.wait_for(adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS)
        await runtime.append(b"\1" * UNIT_BYTES * 2, 1, None, "client_append_1")
        await runtime.end("client_end")

        adapter.release.set()
        drained = (await receive_until(runtime, Drained))[-1].event

        assert [unit.eos for unit in adapter.units] == [False, False, True]
        assert isinstance(drained, Drained)
        assert (drained.accepted_end_ms, drained.consumed_ms) == (60.0, 60.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("audio_bytes", "receipt_samples", "padding_ms", "cancel_drain"),
    [
        (0, [], 0, False),
        (UNIT_BYTES, [320], 0, False),
        (UNIT_BYTES // 2, [160], 10, False),
        (UNIT_BYTES * 2, [320, 320], 0, True),
    ],
)
async def test_separate_eos_only_acknowledges_audio_before_drain(
    audio_bytes: int, receipt_samples: list[int], padding_ms: int, cancel_drain: bool
) -> None:
    """Empty EOS used to emit an extra receipt for unpadded input."""

    class GatedDrainAdapter(GatedAdapter):
        async def process(self, unit: Unit) -> int:
            self.units.append(unit)
            if unit.eos:
                self.has_started.set()
                await self.release.wait()
            else:
                pass
            return unit.real_samples

    adapter = GatedDrainAdapter([])
    capabilities = Capabilities(separate_audio_eos=True, tail_policy="pad")
    async with open_runtime(adapter, capabilities=capabilities) as runtime:
        if audio_bytes:
            await runtime.append(bytes(audio_bytes), 0, None, "append")
        else:
            pass
        await runtime.end("end")
        await asyncio.wait_for(adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS)
        assert [
            (unit.real_samples, len(unit.pcm), unit.eos) for unit in adapter.units
        ] == [
            *((samples, UNIT_BYTES, False) for samples in receipt_samples),
            (0, 0, True),
        ]
        receipts = []
        while (envelope := runtime.output_buffer.dequeue()) is not None:
            assert not isinstance(envelope.event, Drained)
            if isinstance(envelope.event, UnitCompleted):
                assert envelope.unit is not None
                receipts.append((envelope.event.unit_id, envelope.unit.real_samples))
            else:
                pass
        assert receipts == [
            (f"unit_{index}", samples) for index, samples in enumerate(receipt_samples)
        ]
        if cancel_drain:
            await runtime.close("client_closed")
            remaining = await receive_until(runtime, Closed)
            assert remaining[-1].event == Closed("client_closed")
            assert not any(isinstance(value.event, Drained) for value in remaining)
            assert adapter.close_call_count == 1
        else:
            adapter.release.set()
            remaining = await receive_until(runtime, Drained)
            audio_ms = capabilities.input_duration_ms(sum(receipt_samples))
            assert remaining[-1].event == Drained(
                audio_ms, audio_ms, 0, padding_ms, "end"
            )
        assert not any(isinstance(value.event, UnitCompleted) for value in remaining)


def test_separate_eos_requires_whole_native_units() -> None:
    with pytest.raises(ValueError, match="separate_audio_eos"):
        Capabilities(separate_audio_eos=True, native_input_frame_samples=160)


@pytest.mark.asyncio
@pytest.mark.parametrize("tail_samples", [0, 4_800])
async def test_native_frames_dispatch_before_receipt_and_pad_only_at_eos(
    tail_samples: int,
) -> None:
    """A unit receipt used to retain the last native frame's audio."""
    sample_rate_hz = 24_000
    frame_samples = 3_200
    native_unit_samples = 9_600
    capabilities = Capabilities(
        input_sample_rate_hz=sample_rate_hz,
        native_unit_ms=400,
        native_input_frame_samples=frame_samples,
        tail_policy="pad",
    )
    adapter = GatedAdapter([])
    async with open_runtime(adapter, capabilities=capabilities) as runtime:
        await runtime.append(b"\1\0" * frame_samples, 0, None, "first_frame")
        await asyncio.wait_for(adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS)
        assert adapter.units[0].pcm == b"\1\0" * frame_samples

        await runtime.append(b"\2\0" * (2 * frame_samples), 1, None, "next_frames")
        adapter.release.set()
        receipt = (await receive_until(runtime, UnitCompleted))[-1]
        assert receipt.event == UnitCompleted("unit_0")
        assert (
            receipt.unit is not None
            and receipt.unit.real_samples == native_unit_samples
        )
        assert receipt.unit.pcm == b""
        assert [unit.unit_id for unit in adapter.units] == ["unit_0"] * 3
        assert [unit.pipeline_sequence for unit in adapter.units] == [0, 1, 2]
        assert all(not unit.eos for unit in adapter.units)

        if tail_samples:
            await runtime.append(b"\3\0" * tail_samples, 2, None, "tail_audio")
        else:
            pass
        await runtime.end("client_end")
        envelopes = await receive_until(runtime, Drained)
        receipts = [
            envelope
            for envelope in envelopes
            if isinstance(envelope.event, UnitCompleted)
        ]
        if tail_samples:
            assert len(receipts) == 1 and receipts[0].unit is not None
            assert receipts[0].event == UnitCompleted("unit_1")
            assert receipts[0].unit.real_samples == tail_samples
            assert [unit.pcm for unit in adapter.units[3:]] == [
                b"\3\0" * frame_samples,
                b"\3\0" * 1_600 + bytes(3_200),
                bytes(6_400),
            ]
        else:
            assert receipts == []
            assert [unit.pcm for unit in adapter.units[3:]] == [b""]
        assert [unit.eos for unit in adapter.units[3:]] == (
            [False, False, True] if tail_samples else [True]
        )
        drained = envelopes[-1].event
        assert isinstance(drained, Drained)
        assert (
            drained.accepted_end_ms
            == drained.consumed_ms
            == (600.0 if tail_samples else 400.0)
        )
        assert drained.padding_ms == (200.0 if tail_samples else 0.0)


@pytest.mark.asyncio
async def test_natural_tail_receives_image_at_audio_unit_boundary() -> None:
    """An image in the empty terminal unit must reach natural finish after full audio."""
    image = b"\xff\xd8frame"
    adapter = GatedNaturalTailAdapter()
    adapter.release_tail.set()
    async with open_runtime(
        adapter,
        capabilities=Capabilities(
            input_modalities=("audio", "image"), supports_natural_finish=True
        ),
        config={"sglang": {"finish_mode": "natural", "max_tail_units": 3}},
    ) as runtime:
        await runtime.append(b"\1" * UNIT_BYTES, 0, None, "client_append")
        await asyncio.wait_for(adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS)
        await runtime.append_image(image, NATIVE_UNIT_MS, "client_image")
        await runtime.end("client_end")
        adapter.release.set()
        await asyncio.wait_for(adapter.tail_started.wait(), TEST_WAIT_TIMEOUT_SECONDS)

        assert len(adapter.units) == 1
        assert adapter.tail_input_unit is not None
        assert adapter.tail_input_unit.real_samples == 0
        assert adapter.tail_input_unit.images == (image,)


@pytest.mark.asyncio
async def test_cancel_is_processed_while_natural_tail_is_in_flight() -> None:
    """An input-end tail must not delay response.cancel until all silence is processed."""
    adapter = GatedNaturalTailAdapter()
    adapter.release.set()
    async with open_runtime(
        adapter,
        capabilities=Capabilities(supports_natural_finish=True),
        config={"sglang": {"finish_mode": "natural", "max_tail_units": 3}},
    ) as runtime:
        await runtime.append(b"\1" * UNIT_BYTES, 0, None, "client_append")
        await runtime.end("client_end")
        try:
            await asyncio.wait_for(
                adapter.tail_started.wait(), TEST_WAIT_TIMEOUT_SECONDS
            )
            assert runtime.is_unit_in_flight
            await asyncio.wait_for(runtime.cancel(), TEST_WAIT_TIMEOUT_SECONDS)
            assert adapter.cancel_called.is_set()
            assert not adapter.release_tail.is_set()
        finally:
            adapter.release_tail.set()
        assert runtime.pump_task is not None
        await asyncio.wait_for(runtime.pump_task, TEST_WAIT_TIMEOUT_SECONDS)
        assert adapter.tail_calls == 1


@pytest.mark.asyncio
async def test_duplicate_input_end_is_rejected_while_natural_tail_runs() -> None:
    """A repeated end during tail processing must not start another terminal path."""
    adapter = GatedNaturalTailAdapter()
    adapter.release.set()
    async with open_runtime(
        adapter,
        capabilities=Capabilities(supports_natural_finish=True),
        config={"sglang": {"finish_mode": "natural", "max_tail_units": 3}},
    ) as runtime:
        await runtime.append(b"\1" * UNIT_BYTES, 0, None, "client_append")
        await runtime.end("client_end")
        try:
            await asyncio.wait_for(
                adapter.tail_started.wait(), TEST_WAIT_TIMEOUT_SECONDS
            )
            with pytest.raises(ProtocolError) as error:
                await runtime.end("duplicate_end")
            assert error.value.code == "invalid_state"
            assert adapter.tail_calls == 1
        finally:
            adapter.release_tail.set()
        assert runtime.pump_task is not None
        await asyncio.wait_for(runtime.pump_task, TEST_WAIT_TIMEOUT_SECONDS)


@pytest.mark.asyncio
async def test_ready_before_profiler_start_is_not_retrofitted(tmp_path: Path) -> None:
    recorder = get_recorder()
    if recorder.is_active():
        recorder.stop(wait=True)
    else:
        pass
    adapter = GatedAdapter([])
    async with open_runtime(adapter) as runtime:
        await runtime.append(b"\1" * UNIT_BYTES * 2, 0, None, "client_append_0")
        await adapter.has_started.wait()

        recorder.start("run-a", str(tmp_path), "coordinator")
        await runtime.end("client_end")
        adapter.release.set()
        await receive_until(runtime, Drained)
        await runtime.close("client_closed")
        recorder.stop(wait=True)

        assert [unit.ready_observation for unit in adapter.units] == [None, None]


@pytest.mark.asyncio
async def test_multiple_units_from_one_append_share_ready_timestamp(
    monkeypatch,
) -> None:
    ready_observations = iter((ready_observation(100), ready_observation(200)))
    monkeypatch.setattr(
        runtime_module,
        "capture_session_unit_ready",
        lambda: next(ready_observations),
    )
    adapter = GatedAdapter([])
    async with open_runtime(adapter) as runtime:
        await runtime.append(b"\1" * UNIT_BYTES * 2, 0, None, "client_append_0")
        await adapter.has_started.wait()
        await runtime.end("client_end")

        adapter.release.set()
        await receive_until(runtime, Drained)
        await runtime.close("client_closed")

        assert [unit.ready_observation.timestamp_ns for unit in adapter.units] == [
            100,
            100,
        ]


@pytest.mark.parametrize("has_empty_tail", [False, True])
@pytest.mark.asyncio
async def test_eos_marks_terminal_units_ready_at_eos(
    monkeypatch: pytest.MonkeyPatch, has_empty_tail: bool
) -> None:
    ready_observations = iter((ready_observation(100), ready_observation(200)))
    monkeypatch.setattr(
        runtime_module,
        "capture_session_unit_ready",
        lambda: next(ready_observations),
    )
    adapter = GatedAdapter([])
    async with open_runtime(adapter) as runtime:
        append_bytes = UNIT_BYTES if has_empty_tail else UNIT_BYTES + UNIT_BYTES // 2
        await runtime.append(b"\1" * append_bytes, 0, None, "client_append_0")
        await adapter.has_started.wait()
        await runtime.end("client_end")

        adapter.release.set()
        await receive_until(runtime, Drained)
        await runtime.close("client_closed")

        assert [unit.ready_observation.timestamp_ns for unit in adapter.units] == [
            100,
            200,
        ]
        if has_empty_tail:
            assert [unit.real_samples for unit in adapter.units] == [
                UNIT_BYTES // 2,
                0,
            ]
        else:
            pass


@pytest.mark.asyncio
async def test_optional_image_does_not_delay_audio_ready_timestamp(
    monkeypatch,
) -> None:
    ready_observations = iter(
        (ready_observation(100), ready_observation(200), ready_observation(300))
    )
    monkeypatch.setattr(
        runtime_module,
        "capture_session_unit_ready",
        lambda: next(ready_observations),
    )
    adapter = GatedAdapter([])
    runtime = SessionRuntime(
        MODEL_NAME,
        Capabilities(input_modalities=("audio", "image")),
        lambda: adapter,
        RuntimeLimits(),
    )
    await runtime.update({}, "client_update")
    await runtime.append(b"\1" * UNIT_BYTES, 0, None, "client_append_0")
    await adapter.has_started.wait()
    await runtime.append(b"\1" * UNIT_BYTES, 1, None, "client_append_1")
    await runtime.append_image(b"\xff\xd8frame", 20, "client_image")
    await runtime.end("client_end")
    adapter.release.set()
    await receive_until(runtime, Drained)

    await runtime.close("client_closed")

    assert adapter.units[1].images == (b"\xff\xd8frame",)
    assert [unit.ready_observation.timestamp_ns for unit in adapter.units] == [100, 200]


@pytest.mark.asyncio
async def test_close_finishes_only_responses_the_client_has_seen() -> None:
    adapter = GatedAdapter([ResponseStarted("seen"), ResponseStarted("unseen")])
    async with open_runtime(adapter) as runtime:
        await runtime.append(b"\1" * UNIT_BYTES, 0, None, "client_append_0")
        await asyncio.wait_for(adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS)
        adapter.release.set()
        for envelope in await receive_until(runtime, UnitCompleted):
            if envelope.event == ResponseStarted("seen"):
                runtime.output_buffer.before_send(envelope)
                runtime.output_buffer.sent(envelope)
            else:
                pass

        await runtime.close("client_closed")
        closing = [envelope.event for envelope in await receive_until(runtime, Closed)]

        finished = [event for event in closing if isinstance(event, ResponseFinished)]
        assert [event.response_id for event in finished] == ["seen"]
        assert finished[0].status == "cancelled"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "code", "has_traceback"),
    [
        (
            RuntimeError(
                "context_exhausted: the session reached the thinker context length"
            ),
            "context_exhausted",
            False,
        ),
        (
            RuntimeError("session_capacity_exhausted: session KV capacity exhausted"),
            "session_capacity_exhausted",
            False,
        ),
        (RuntimeError("talker step failed"), "internal", True),
        (OutputBudgetError(), "output_budget_exhausted", False),
        (ContextLimitError(), "context_limit", False),
    ],
)
async def test_unit_failure_closes_session_and_logs_once(
    error: Exception,
    code: str,
    has_traceback: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingAdapter(GatedAdapter):
        async def process(self, unit: Unit) -> int:
            raise error

    with caplog.at_level(logging.WARNING, logger=RUNTIME_LOGGER_NAME):
        async with open_runtime(FailingAdapter([])) as runtime:
            await runtime.append(b"\1" * UNIT_BYTES, 0, None, "append")
            envelopes = await asyncio.wait_for(receive_until(runtime, Closed), 5)
    failures = [entry.event for entry in envelopes if isinstance(entry.event, Failure)]
    assert len(failures) == 1
    assert failures[0].code == code
    assert failures[0].is_fatal
    assert failures[0].message == str(error)
    runtime_records = [
        record for record in caplog.records if record.name == RUNTIME_LOGGER_NAME
    ]
    assert len(runtime_records) == 1
    assert runtime_records[0].levelno == logging.ERROR
    assert bool(runtime_records[0].exc_info) == has_traceback


@pytest.mark.asyncio
async def test_sglive_front_negotiates_before_first_microphone_packet(
    fake_clock: FakeClock,
) -> None:
    """A timeout during negotiation prevented SGLive from starting its microphone."""
    transport = GatedWebSocketTransport(set())
    websocket = WebSocket(
        {"type": "websocket"}, receive=transport.receive, send=transport.send
    )
    await websocket.accept()
    capabilities = Capabilities(input_modalities=("audio", "image"))
    runtime = SessionRuntime(
        MODEL_NAME, capabilities, lambda: GatedAdapter([]), ACTIVITY_LIMITS
    )
    session = SharedRealtimeSession(websocket, runtime)
    async with running_runtime(runtime):
        deadline = asyncio.create_task(fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS))
        await session.dispatch(
            {
                "type": "session.update",
                "event_id": "gw-cfg",
                "session": {
                    "sglang": {"max_slice_nums": 1},
                    "instructions": "Describe the screen.",
                },
            }
        )
        await deadline
        assert runtime.state == "OPEN"
        sender = asyncio.create_task(session.send())
        try:
            updated = await transport.wait_for_event("session.updated")
            assert updated["client_event_id"] == "gw-cfg"
            assert updated["session"]["sglang"]["max_slice_nums"] == 1
            await session.dispatch(
                {
                    "type": "input_audio_buffer.append",
                    "event_id": "gw-1",
                    "audio": "AQI=",
                    "sglang": {"seq": 0},
                }
            )
            assert runtime.accepted_samples == 1
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)


@pytest.mark.parametrize("is_valid", [True, False])
@pytest.mark.asyncio
async def test_update_deadline_during_initial_negotiation(
    fake_clock: FakeClock,
    is_valid: bool,
) -> None:
    """A timely first update used to time out while its configuration was being validated."""
    runtime = SessionRuntime(
        MODEL_NAME, Capabilities(), lambda: GatedAdapter([]), ACTIVITY_LIMITS
    )
    async with running_runtime(runtime):
        # note (shichangs): The clock advances when the update yields to the negotiation worker.
        deadline_task = asyncio.create_task(
            fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS)
        )
        if is_valid:
            await runtime.update({}, "update")
            await deadline_task
            assert runtime.state == "OPEN"
            envelopes = await receive_until(runtime, Updated)
            assert [type(entry.event) for entry in envelopes] == [Created, Updated]
            await advance_past_deadline(fake_clock, runtime, ACTIVITY_TIMEOUT_SECONDS)
            await assert_idle_closed(runtime)
        else:
            with pytest.raises(ProtocolError) as error:
                await runtime.update({"model": "wrong-model"}, "update")
            assert error.value.code == "invalid_request"
            await deadline_task
            envelopes = await receive_until(runtime, Closed)
            assert closing_failure(envelopes) == (
                "session_update_timeout",
                "session_update_timeout",
            )


@pytest.mark.asyncio
async def test_update_deadline_does_not_cut_off_an_admission_in_progress(
    fake_clock: FakeClock,
) -> None:
    adapter = GatedAdmissionAdapter([])
    runtime = SessionRuntime(
        MODEL_NAME,
        Capabilities(),
        lambda: adapter,
        ACTIVITY_LIMITS,
    )
    async with running_runtime(runtime):
        update_task = asyncio.create_task(runtime.update({}, "update"))
        await adapter.has_started.wait()
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 2)
        assert not update_task.done()
        assert runtime.state == "CREATED"
        adapter.release.set()
        await update_task
        assert runtime.state == "OPEN"
        await runtime.close("client_closed")
        envelopes = await receive_until(runtime, Closed)

    assert [
        entry.event for entry in envelopes if isinstance(entry.event, Failure)
    ] == []
    assert envelopes[-1].event == Closed("client_closed")


@pytest.mark.asyncio
async def test_update_after_the_deadline_is_rejected_without_admission(
    fake_clock: FakeClock,
) -> None:
    adapter = GatedAdmissionAdapter([])
    adapter.release.set()
    runtime = SessionRuntime(
        MODEL_NAME,
        Capabilities(),
        lambda: adapter,
        ACTIVITY_LIMITS,
    )
    async with running_runtime(runtime):
        await fake_clock.advance(0)
        # note (Codex): Queue the command before waking the watchdog to exercise the admission fence.
        update_task = asyncio.create_task(runtime.update({}, "update"))
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS + DEADLINE_EPSILON_SECONDS)
        await update_task
        envelopes = await receive_until(runtime, Closed)

    assert not adapter.has_started.is_set()
    failures = [entry.event for entry in envelopes if isinstance(entry.event, Failure)]
    assert [failure.code for failure in failures] == ["session_update_timeout"]
    assert closing_failure(envelopes) == (
        "session_update_timeout",
        "session_update_timeout",
    )
    assert runtime.state == "CLOSED"


@pytest.mark.asyncio
@pytest.mark.parametrize(("audio", "expected_samples"), [("AQI=", 1), ("invalid", 0)])
async def test_reader_releases_audio_frame_before_next_receive(
    audio: str, expected_samples: int
) -> None:
    """Idle connections kept the previous audio frame even when it was rejected."""

    class AudioFrame(str):
        pass

    frame = AudioFrame(
        json.dumps(
            {
                "type": "input_audio_buffer.append",
                "event_id": "audio",
                "audio": audio,
                "sglang": {"seq": 0},
            }
        )
    )
    reference = weakref.ref(frame)
    transport = GatedWebSocketTransport(set())
    transport.incoming_messages.put_nowait({"type": "websocket.receive", "text": frame})
    del frame

    async def receive() -> Message:
        if transport.incoming_messages.empty():
            assert reference() is None
            return {"type": "websocket.disconnect"}
        else:
            return await transport.receive()

    websocket = WebSocket({"type": "websocket"}, receive=receive, send=transport.send)
    await websocket.accept()
    async with open_runtime(GatedAdapter([])) as runtime:
        assert await SharedRealtimeSession(websocket, runtime).read()
        assert runtime.accepted_samples == expected_samples


@pytest.mark.asyncio
async def test_sglive_reader_releases_screen_frame_before_microphone_input() -> None:
    """An idle SGLive reader retained the encoded screenshot until the next mic packet."""

    class ScreenFrame(str):
        pass

    image = b"\xff\xd8screen"
    frame = ScreenFrame(
        json.dumps(
            {
                "type": "sglang.input_image.append",
                "event_id": "gw-1",
                "image": base64.b64encode(image).decode(),
                "sglang": {"t_ms": 0},
            }
        )
    )
    reference = weakref.ref(frame)
    transport = GatedWebSocketTransport(set())
    transport.incoming_messages.put_nowait({"type": "websocket.receive", "text": frame})
    del frame
    pcm = bytes(UNIT_BYTES)
    microphone = json.dumps(
        {
            "type": "input_audio_buffer.append",
            "event_id": "gw-2",
            "audio": base64.b64encode(pcm).decode(),
            "sglang": {"seq": 0},
        }
    )

    async def receive() -> Message:
        if transport.incoming_messages.empty():
            assert reference() is None
            transport.incoming_messages.put_nowait({"type": "websocket.disconnect"})
            return {"type": "websocket.receive", "text": microphone}
        else:
            return await transport.receive()

    websocket = WebSocket({"type": "websocket"}, receive=receive, send=transport.send)
    await websocket.accept()
    adapter = GatedAdapter([])
    adapter.release.set()
    capabilities = Capabilities(input_modalities=("audio", "image"))
    async with open_runtime(adapter, capabilities=capabilities) as runtime:
        assert await SharedRealtimeSession(websocket, runtime).read()
        await asyncio.wait_for(adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS)
        assert adapter.units[0].images == (image,)
        assert adapter.units[0].pcm == pcm


@pytest.mark.asyncio
async def test_sender_releases_delivered_audio_before_next_output() -> None:
    """An idle sender retained delivered audio and the input that produced it."""
    async with open_runtime(
        GatedAdapter([]), capabilities=Capabilities(output_modalities=("audio",))
    ) as runtime:
        await runtime.emit(ResponseStarted("response"))
        audio = AudioDelta("response", "item", b"\1\2")
        unit = Unit(index=0, start_sample=0, pcm=b"\3\4", real_samples=1)
        audio_reference = weakref.ref(audio)
        unit_reference = weakref.ref(unit)
        await runtime.emit(audio, unit)
        del audio, unit
        async with sending_session(runtime, set()) as (transport, sender):
            event = await transport.wait_for_event("response.output_audio.delta")
            assert base64.b64decode(event["delta"]) == b"\1\2"
            assert not sender.done()
            assert audio_reference() is None
            assert unit_reference() is None


def test_an_audio_delta_is_sized_by_its_base64_audio_and_the_envelope() -> None:
    pcm = bytes(range(256)) * 7
    envelope = Envelope(event=AudioDelta("response", "item", pcm))
    assert envelope_size_bytes(envelope) == len(base64.b64encode(pcm)) + ENVELOPE_BYTES


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_type", "client_reads", "fatal_codes", "dispatch_errors"),
    [
        ("input_audio_buffer.append", False, ["output_budget_exhausted"], 1),
        ("unsupported", False, ["output_budget_exhausted"], 0),
        ("input_audio_buffer.append", True, [], 0),
    ],
)
async def test_client_that_stops_reading_fails_with_the_output_budget_code(
    event_type: str,
    client_reads: bool,
    fatal_codes: list[str],
    dispatch_errors: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.ERROR, logger=PROTOCOL_LOGGER_NAME)
    runtime = SessionRuntime(
        MODEL_NAME,
        Capabilities(),
        lambda: GatedAdapter([]),
        RuntimeLimits(max_output_bytes=3 * ENVELOPE_BYTES),
    )
    update = {"type": "session.update", "event_id": "update", "session": {}}
    frames = [
        {
            "type": event_type,
            "event_id": f"frame_{sequence}",
            "audio": base64.b64encode(b"\1\0").decode("ascii"),
            "sglang": {"seq": sequence},
        }
        for sequence in range(MAX_STALLED_FRAMES)
    ]
    websocket = StalledClientWebSocket(
        [json.dumps(frame) for frame in [update, *frames]]
    )
    if client_reads:
        websocket.is_reading.set()
    else:
        pass
    run_task = asyncio.create_task(SharedRealtimeSession(websocket, runtime).run())
    while runtime.close_task is None:
        await asyncio.sleep(0)
    websocket.is_reading.set()
    await asyncio.wait_for(run_task, 5)

    assert [
        event["error"]["code"]
        for event in websocket.sent_events
        if event["type"] == "error" and event["sglang"]["fatal"]
    ] == fatal_codes
    protocol_records = [
        record for record in caplog.records if record.name == PROTOCOL_LOGGER_NAME
    ]
    assert len(protocol_records) == dispatch_errors
    assert all(record.levelno == logging.ERROR for record in protocol_records)
    assert not any(record.exc_info for record in protocol_records)


@pytest.mark.asyncio
async def test_queued_outputs_release_input_media() -> None:
    """Replies and receipts kept input audio and images alive for slow readers."""
    speech = SpeechStarted("item", 0.0)
    transcript = InputTranscription("item", "hello", True)
    adapter = GatedAdapter([speech])
    capabilities = Capabilities(input_modalities=("audio", "image"))
    image = b"\xff\xd8frame"
    pcm = b"\1" * UNIT_BYTES
    async with open_runtime(adapter, capabilities=capabilities) as runtime:
        await runtime.append_image(image, 0, "client_image")
        await runtime.append(pcm, 0, None, "client_audio")
        await asyncio.wait_for(adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS)
        unit = adapter.units[0]
        assert unit.pcm == pcm and unit.images == (image,)
        assert adapter.output_sink is not None
        await adapter.output_sink(transcript, unit)
        adapter.release.set()
        envelopes = await receive_until(runtime, UnitCompleted)

    metadata = replace(unit, pcm=b"", images=())
    unit_outputs = [
        (envelope.event, envelope.unit)
        for envelope in envelopes
        if envelope.unit is not None
    ]
    assert unit_outputs == [
        (speech, metadata),
        (transcript, metadata),
        (UnitCompleted(unit.unit_id), metadata),
    ]


@pytest.mark.asyncio
async def test_sglive_slow_front_preserves_reply_audio_without_screen_input() -> None:
    """A blocked SGLive front retained its screenshot and microphone input on the reply."""
    reply = AudioDelta("response", "item", b"\1\2")
    adapter = GatedAdapter([ResponseStarted("response"), reply])
    capabilities = Capabilities(
        input_modalities=("audio", "image"), output_modalities=("audio",)
    )
    async with open_runtime(adapter, capabilities=capabilities) as runtime:
        async with sending_session(runtime, {"response.created"}) as (
            transport,
            sender,
        ):
            await transport.wait_for_event("session.updated")
            await runtime.append_image(b"\xff\xd8screen", 0, "gw-1")
            await runtime.append(bytes(UNIT_BYTES), 0, None, "gw-2")
            await asyncio.wait_for(
                transport.send_started.get(), TEST_WAIT_TIMEOUT_SECONDS
            )
            await asyncio.wait_for(
                adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS
            )
            queued = [
                envelope.unit
                for envelope, _ in runtime.output_buffer.queued_envelopes
                if envelope.event == reply
            ]
            assert queued == [replace(adapter.units[0], pcm=b"", images=())]
            adapter.release.set()
            transport.send_releases.put_nowait(None)
            audio = await transport.wait_for_event("response.output_audio.delta")
            receipt = await transport.wait_for_event("sglang.unit.done")
            assert base64.b64decode(audio["delta"]) == reply.pcm
            assert audio["sglang"]["unit_id"] == receipt["unit_id"] == "unit_0"
            assert audio["sglang"]["media_time"] == {
                "t_start_ms": 0,
                "duration_ms": NATIVE_UNIT_MS,
            }
            assert not sender.done()


def test_output_budget_counts_outbound_events_only() -> None:
    buffer = OutputBuffer(RuntimeLimits(max_output_bytes=3 * ENVELOPE_BYTES))
    unit = Unit(0, 0, bytes(32000), 16000, images=(bytes(512 * 1024),) * 4)
    completed = Envelope(event=UnitCompleted(unit.unit_id), unit=unit)
    buffer.enqueue(completed)
    with pytest.raises(OutputBudgetError, match="outbound event budget exhausted"):
        buffer.enqueue(Envelope(event=AudioDelta("response", "item", bytes(2048))))
    buffer.enqueue(completed)
    buffer.enqueue(completed)
    with pytest.raises(OutputBudgetError, match="outbound event budget exhausted"):
        buffer.enqueue(completed)
    assert buffer.queued_bytes == 3 * ENVELOPE_BYTES
    assert [buffer.dequeue() for _ in range(4)] == [completed] * 3 + [None]


def test_priority_controls_hold_and_resume_the_unchanged_fifo_after_response_created() -> (
    None
):
    buffer = OutputBuffer(RuntimeLimits())
    response_id = "resp_priority"
    item_id = "item_priority"
    audio_a = AudioDelta(response_id, item_id, b"\1\2")
    text_delta = TextDelta(response_id, item_id, "text can continue")
    progress = ResponseProgress(response_id, item_id, 1, 20.0)
    audio_b = AudioDelta(response_id, item_id, b"\3\4")
    speech_started = SpeechStarted(item_id, 20.0)
    speech_stopped = SpeechStopped(item_id, 40.0)
    transcription = InputTranscription(item_id, "spoken while held", True)
    completion = ResponseFinished(
        response_id, item_id, "retained", True, "completed", "stop"
    )
    for event in (
        ResponseStarted(response_id),
        text_delta,
        audio_a,
        progress,
        speech_started,
        audio_b,
        speech_stopped,
        transcription,
    ):
        buffer.emit(event, None, ("text", "audio"))

    assert buffer.enqueue_playback_control(PlaybackControl(response_id, "yield_output"))
    buffer.emit(completion, None, ("text", "audio"))
    created = buffer.dequeue()
    assert created is not None and created.event == ResponseStarted(response_id)
    buffer.before_send(created)
    pause = buffer.dequeue()
    assert pause is not None
    assert pause.event == PlaybackControl(response_id, "yield_output")
    assert pause.unit is None and pause.chunk_index == 0
    assert buffer.held_response_id == response_id
    assert buffer.dequeue().event == text_delta
    held_bytes = buffer.queued_bytes
    bypassed = [buffer.dequeue(), buffer.dequeue(), buffer.dequeue()]
    assert [envelope.event for envelope in bypassed] == [
        speech_started,
        speech_stopped,
        transcription,
    ]
    assert [envelope.chunk_index for envelope in bypassed] == [4, 6, 7]
    held_bytes -= sum(envelope_size_bytes(envelope) for envelope in bypassed)
    assert buffer.queued_bytes == held_bytes
    assert buffer.dequeue() is None
    assert buffer.queued_bytes == held_bytes

    assert buffer.enqueue_playback_control(
        PlaybackControl(response_id, "resume_output")
    )
    resume = buffer.dequeue()
    assert resume is not None
    assert resume.event == PlaybackControl(response_id, "resume_output")
    assert buffer.held_response_id is None
    assert [buffer.dequeue().event for _ in range(4)] == [
        audio_a,
        progress,
        audio_b,
        completion,
    ]
    assert buffer.next_chunk_index == 9


@pytest.mark.asyncio
async def test_priority_reserve_is_bounded_and_fails_through_session_close() -> None:
    limits = RuntimeLimits(max_output_bytes=ENVELOPE_BYTES + 260)
    adapter = GatedAdapter([])
    capabilities = Capabilities(
        output_modalities=("audio",),
        supports_priority_output_control=True,
    )
    runtime = SessionRuntime(MODEL_NAME, capabilities, lambda: adapter, limits)
    runtime.start()
    await runtime.update(
        {
            "output_modalities": ["audio"],
            "sglang": {"priority_output_control": True},
        },
        "open",
    )
    created = runtime.output_buffer.dequeue()
    updated = runtime.output_buffer.dequeue()
    assert created is not None and isinstance(created.event, Created)
    assert updated is not None and isinstance(updated.event, Updated)
    assert runtime.output_buffer.dequeue() is None
    assert runtime.output_buffer.queued_bytes == 0
    assert adapter.output_sink is not None
    await adapter.output_sink(ResponseStarted("resp_budget"))
    audio = AudioDelta("resp_budget", "item_budget", b"\1\2")
    await adapter.output_sink(audio)
    ordinary_bytes = runtime.output_buffer.queued_bytes
    assert ordinary_bytes == limits.max_output_bytes

    for _ in range(8):
        runtime.enqueue_playback_control(PlaybackControl("resp_budget", "yield_output"))
        runtime.enqueue_playback_control(
            PlaybackControl("resp_budget", "resume_output")
        )
    assert len(runtime.output_buffer.priority_envelopes) == 16
    assert runtime.output_buffer.queued_bytes == ordinary_bytes
    assert any(
        envelope.event == audio
        for envelope, _ in runtime.output_buffer.queued_envelopes
    )

    runtime.enqueue_playback_control(PlaybackControl("resp_budget", "yield_output"))
    assert runtime.state == "OPEN"
    assert runtime.close_task is not None
    assert not runtime.output_buffer.priority_envelopes
    assert runtime.output_buffer.held_response_id is None
    runtime.enqueue_playback_control(PlaybackControl("resp_budget", "yield_output"))
    assert not runtime.output_buffer.priority_envelopes

    await runtime.close("client_closed")

    assert runtime.close_reason == "output_budget_exhausted"
    assert adapter.close_call_count == 1
    assert [
        envelope.event for envelope, _ in runtime.output_buffer.queued_envelopes
    ] == [
        Failure(
            "output_budget_exhausted",
            "priority playback control budget exhausted",
            True,
        ),
        Closed("output_budget_exhausted"),
    ]


def test_interrupt_purges_only_target_queued_audio() -> None:
    buffer = OutputBuffer(RuntimeLimits())
    target_id = "resp_target"
    other_id = "resp_other"
    target_audio = AudioDelta(target_id, "item_target", b"\1\2")
    other_audio = AudioDelta(other_id, "item_other", b"\3\4")
    buffer.emit(ResponseStarted(target_id), None, ("text", "audio"))
    buffer.emit(target_audio, None, ("text", "audio"))
    buffer.emit(ResponseStarted(other_id), None, ("text", "audio"))
    buffer.emit(other_audio, None, ("text", "audio"))

    assert buffer.enqueue_playback_control(PlaybackControl(target_id, "interrupt"))
    assert not any(
        isinstance(envelope.event, AudioDelta)
        and envelope.event.response_id == target_id
        for envelope, _ in buffer.queued_envelopes
    )
    assert any(
        isinstance(envelope.event, AudioDelta) and envelope.event == other_audio
        for envelope, _ in buffer.queued_envelopes
    )

    target_created = buffer.dequeue()
    assert target_created is not None and target_created.event == ResponseStarted(
        target_id
    )
    buffer.before_send(target_created)
    assert buffer.dequeue().event == PlaybackControl(target_id, "interrupt")
    other_created = buffer.dequeue()
    assert other_created is not None and other_created.event == ResponseStarted(
        other_id
    )
    buffer.before_send(other_created)
    assert buffer.dequeue().event == other_audio


def test_closing_a_held_visible_response_releases_its_terminal() -> None:
    buffer = OutputBuffer(RuntimeLimits())
    response_id = "resp_held_close"
    buffer.emit(ResponseStarted(response_id), None, ("text", "audio"))
    buffer.emit(
        AudioDelta(response_id, "item_held_close", b"\1\2"), None, ("text", "audio")
    )
    assert buffer.enqueue_playback_control(PlaybackControl(response_id, "yield_output"))
    created = buffer.dequeue()
    assert created is not None
    buffer.before_send(created)

    buffer.finish_responses("cancelled", "client_closed")
    buffer.enqueue_terminal(Closed("client_closed"))
    drained: list[OutputEvent | ControlEvent] = []
    while (envelope := buffer.dequeue()) is not None:
        drained.append(envelope.event)

    assert buffer.held_response_id is None
    assert not buffer.priority_envelopes
    assert drained == [
        TextFinished(response_id, "item_held_close", ""),
        ResponseFinished(
            response_id, "item_held_close", "", False, "cancelled", "client_closed"
        ),
        Closed("client_closed"),
    ]


def test_a_cancelled_response_drops_only_its_queued_audio() -> None:
    """A socket slower than the reply still held two audio deltas of a cancelled reply, and both left after the cancel. They are dropped at the cancelled response.done, while the reply's text, progress and audio done, an earlier reply's queued audio and the terminals stay in order with the byte count exact."""
    buffer = OutputBuffer(RuntimeLimits())
    earlier_audio = AudioDelta("resp_0", "item_0", bytes(UNIT_BYTES))
    earlier_finished = ResponseFinished(
        "resp_0", "item_0", "earlier", True, "completed", "stop"
    )
    cancelled_text = TextDelta(CANCELLED_RESPONSE_ID, CANCELLED_ITEM_ID, "unheard")
    cancelled_progress = ResponseProgress(
        CANCELLED_RESPONSE_ID, CANCELLED_ITEM_ID, 7, 40.0
    )
    cancelled_audio_done = AudioFinished(CANCELLED_RESPONSE_ID, CANCELLED_ITEM_ID)
    cancelled_finished = ResponseFinished(
        CANCELLED_RESPONSE_ID,
        CANCELLED_ITEM_ID,
        "unheard",
        True,
        "cancelled",
        "interrupted",
    )
    for event in (
        ResponseStarted("resp_0"),
        earlier_audio,
        earlier_finished,
        ResponseStarted(CANCELLED_RESPONSE_ID),
        AudioDelta(CANCELLED_RESPONSE_ID, CANCELLED_ITEM_ID, bytes(UNIT_BYTES)),
        cancelled_text,
        AudioDelta(CANCELLED_RESPONSE_ID, CANCELLED_ITEM_ID, bytes(UNIT_BYTES)),
        cancelled_progress,
        cancelled_audio_done,
        cancelled_finished,
    ):
        buffer.emit(event, None, ("text", "audio"))

    assert buffer.queued_bytes == 256 + 1112 + 263 + 256 + 263 + 256 + 256 + 263
    drained_events: list[OutputEvent] = []
    while (envelope := buffer.dequeue()) is not None:
        drained_events.append(envelope.event)
    assert drained_events == [
        ResponseStarted("resp_0"),
        earlier_audio,
        earlier_finished,
        ResponseStarted(CANCELLED_RESPONSE_ID),
        cancelled_text,
        cancelled_progress,
        cancelled_audio_done,
        cancelled_finished,
    ]


def test_cancelled_terminal_releases_its_hold_without_synthesizing_a_stop() -> None:
    buffer = OutputBuffer(RuntimeLimits())
    response_id = "resp_cancelled_hold"
    finished = ResponseFinished(
        response_id, "item_cancelled_hold", "unheard", True, "cancelled", "stop"
    )
    buffer.emit(ResponseStarted(response_id), None, ("text", "audio"))
    created = buffer.dequeue()
    assert created is not None and created.event == ResponseStarted(response_id)
    buffer.before_send(created)
    assert buffer.enqueue_playback_control(PlaybackControl(response_id, "yield_output"))
    assert buffer.dequeue().event == PlaybackControl(response_id, "yield_output")
    audio = AudioDelta(response_id, finished.item_id, bytes(2))
    buffer.emit(audio, None, ("text", "audio"))

    buffer.emit(finished, None, ("text", "audio"))

    assert buffer.held_response_id is None
    assert not buffer.enqueue_playback_control(
        PlaybackControl(response_id, "resume_output")
    )
    assert buffer.dequeue().event == finished
    assert buffer.enqueue_playback_control(PlaybackControl(response_id, "interrupt"))
    assert buffer.dequeue().event == PlaybackControl(response_id, "interrupt")


def test_cancelled_terminal_does_not_release_another_response_hold() -> None:
    buffer = OutputBuffer(RuntimeLimits())
    cancelled_id = "resp_cancelled"
    held_id = "resp_held"
    for response_id in (cancelled_id, held_id):
        created = ResponseStarted(response_id)
        buffer.emit(created, None, ("text", "audio"))
        envelope = buffer.dequeue()
        assert envelope is not None and envelope.event == created
        buffer.before_send(envelope)
    cancelled_audio = AudioDelta(cancelled_id, "item_cancelled", bytes(2))
    held_audio = AudioDelta(held_id, "item_held", bytes(2))
    buffer.emit(cancelled_audio, None, ("text", "audio"))

    assert buffer.enqueue_playback_control(PlaybackControl(held_id, "yield_output"))
    assert buffer.dequeue().event == PlaybackControl(held_id, "yield_output")
    buffer.emit(held_audio, None, ("text", "audio"))
    cancelled_finished = ResponseFinished(
        cancelled_id, "item_cancelled", "unheard", True, "cancelled", "stop"
    )
    buffer.emit(cancelled_finished, None, ("text", "audio"))

    assert buffer.held_response_id == held_id
    assert buffer.dequeue() is None
    assert buffer.enqueue_playback_control(PlaybackControl(held_id, "resume_output"))
    assert buffer.dequeue().event == PlaybackControl(held_id, "resume_output")
    assert [buffer.dequeue().event, buffer.dequeue().event] == [
        held_audio,
        cancelled_finished,
    ]


@pytest.mark.asyncio
async def test_competing_closes_keep_initial_failure_reason() -> None:
    """Concurrent close requests must preserve the initial failure reported to clients."""
    async with open_runtime(GatedAdapter([])) as runtime:
        runtime.fail("context full", "context_exhausted")
        await asyncio.wait_for(
            asyncio.gather(runtime.close("disconnect"), runtime.close("client_closed")),
            TEST_WAIT_TIMEOUT_SECONDS,
        )

    assert runtime.close_reason == "context_exhausted"


@pytest.mark.parametrize(
    "termination", ["cancelled_future", "cancelled_task", "client_close"]
)
@pytest.mark.asyncio
async def test_process_cancellation_releases_session_resources(
    termination: Literal["cancelled_future", "cancelled_task", "client_close"],
) -> None:
    """Cancelling input processing must close the session and release its resources."""

    class CancellableAdapter(GatedAdapter):
        async def process(self, unit: Unit) -> int:
            self.has_started.set()
            if termination == "cancelled_future":
                consumed_samples: asyncio.Future[int] = (
                    asyncio.get_running_loop().create_future()
                )
                consumed_samples.cancel()
                return await consumed_samples
            else:
                await self.release.wait()
                return unit.real_samples

    adapter = CancellableAdapter([])
    async with open_runtime(adapter) as runtime:
        await runtime.append(b"\1" * UNIT_BYTES, 0, None, "append")
        await asyncio.wait_for(adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS)
        if termination == "cancelled_task":
            assert runtime.pump_task is not None
            runtime.pump_task.cancel()
        elif termination == "client_close":
            await runtime.close("client_closed")
        else:
            pass

        envelopes = await receive_until(runtime, Closed)
        if termination == "client_close":
            assert envelopes[-1].event == Closed("client_closed")
            assert not any(
                isinstance(envelope.event, Failure) for envelope in envelopes
            )
        else:
            assert closing_failure(envelopes) == ("internal", "internal")
        assert adapter.close_call_count == 1
        assert runtime.state == "CLOSED"


@pytest.mark.asyncio
async def test_admission_finishing_after_close_releases_adapter_without_opening() -> (
    None
):
    """An admission that succeeds after the session started closing must release the adapter and never open the session."""

    adapter = GatedAdmissionAdapter([])
    runtime = SessionRuntime(
        MODEL_NAME, Capabilities(), lambda: adapter, RuntimeLimits()
    )
    runtime.start()
    update_task = asyncio.create_task(runtime.update({}, "open"))
    await asyncio.wait_for(adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS)
    close_task = asyncio.create_task(runtime.close("client_closed"))
    await asyncio.sleep(0)
    adapter.release.set()
    await asyncio.wait_for(update_task, TEST_WAIT_TIMEOUT_SECONDS)
    await asyncio.wait_for(close_task, TEST_WAIT_TIMEOUT_SECONDS)

    envelopes = await asyncio.wait_for(
        receive_until(runtime, Closed), TEST_WAIT_TIMEOUT_SECONDS
    )
    assert not any(isinstance(envelope.event, Updated) for envelope in envelopes)
    assert adapter.close_call_count == 1
    assert runtime.pump_task is None
    assert runtime.state == "CLOSED"


@pytest.mark.parametrize("cancellation_stage", ["open", "admission_cleanup"])
@pytest.mark.parametrize("should_close_first", [False, True])
@pytest.mark.asyncio
async def test_cancelled_admission_closes_resources_and_rejects_queued_update(
    cancellation_stage: Literal["open", "admission_cleanup"],
    should_close_first: bool,
) -> None:
    """Cancelling admission must release resources and reject queued session updates."""

    class CancellableAdmissionAdapter(GatedAdapter):
        def __init__(self) -> None:
            super().__init__([])
            self.cleanup_started: asyncio.Event = asyncio.Event()
            self.is_resource_open: bool = False

        async def open(
            self, session_id: str, config: SessionConfiguration, emit: OutputSink
        ) -> None:
            self.is_resource_open = True
            self.has_started.set()
            if cancellation_stage == "admission_cleanup":
                raise RuntimeError("pipeline unavailable")
            else:
                await self.release.wait()

        async def close(self) -> None:
            await super().close()
            if cancellation_stage == "admission_cleanup" and self.close_call_count == 1:
                self.cleanup_started.set()
                await self.release.wait()
            else:
                pass
            self.is_resource_open = False

    adapter = CancellableAdmissionAdapter()
    factory_call_count = 0

    def create_adapter() -> InteractionAdapter:
        nonlocal factory_call_count
        factory_call_count += 1
        return adapter

    runtime = SessionRuntime(
        MODEL_NAME, Capabilities(), create_adapter, RuntimeLimits()
    )
    async with running_runtime(runtime):
        update_task = asyncio.create_task(runtime.update({}, "open"))
        queued_update_task: asyncio.Task[None] | None = None
        client_close_task: asyncio.Task[None] | None = None
        try:
            cancellation_started = (
                adapter.cleanup_started
                if cancellation_stage == "admission_cleanup"
                else adapter.has_started
            )
            await asyncio.wait_for(
                cancellation_started.wait(), TEST_WAIT_TIMEOUT_SECONDS
            )
            queued_update_task = asyncio.create_task(runtime.update({}, "queued"))
            await asyncio.sleep(0)
            if should_close_first:
                client_close_task = asyncio.create_task(runtime.close("client_closed"))
                await asyncio.sleep(0)
            else:
                pass
            update_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(update_task, TEST_WAIT_TIMEOUT_SECONDS)
            with pytest.raises(ProtocolError, match="closing"):
                await asyncio.wait_for(queued_update_task, TEST_WAIT_TIMEOUT_SECONDS)

            envelopes = await receive_until(runtime, Closed)
            if should_close_first:
                assert envelopes[-1].event == Closed("client_closed")
                assert not any(
                    isinstance(envelope.event, Failure) for envelope in envelopes
                )
            else:
                assert closing_failure(envelopes) == ("internal", "internal")
                assert [
                    envelope.event.client_event_id
                    for envelope in envelopes
                    if isinstance(envelope.event, Failure)
                ] == ["open"]
            assert factory_call_count == 1
            assert adapter.close_call_count == (
                2 if cancellation_stage == "admission_cleanup" else 1
            )
            assert not adapter.is_resource_open
            assert runtime.state == "CLOSED"
        finally:
            update_task.cancel()
            pending_tasks = [update_task]
            if queued_update_task is not None:
                queued_update_task.cancel()
                pending_tasks.append(queued_update_task)
            else:
                pass
            if client_close_task is not None:
                pending_tasks.append(client_close_task)
            else:
                pass
            await asyncio.gather(*pending_tasks, return_exceptions=True)


@pytest.mark.parametrize("cleanup_failure", ["exception", "timeout"])
@pytest.mark.asyncio
async def test_failed_admission_cleanup_rejects_queued_update_and_releases_resources(
    cleanup_failure: Literal["exception", "timeout"],
) -> None:
    """Failed admission cleanup must release resources and reject queued session updates."""

    class FailedCleanupAdapter(GatedAdapter):
        def __init__(self) -> None:
            super().__init__([])
            self.cleanup_started: asyncio.Event = asyncio.Event()
            self.is_resource_open: bool = False

        async def open(
            self, session_id: str, config: SessionConfiguration, emit: OutputSink
        ) -> None:
            self.is_resource_open = True
            raise RuntimeError("pipeline unavailable")

        async def close(self) -> None:
            await super().close()
            if self.close_call_count == 1:
                self.cleanup_started.set()
                await self.release.wait()
                raise RuntimeError("pipeline cleanup failed")
            else:
                self.is_resource_open = False

    adapter = FailedCleanupAdapter()
    factory_call_count = 0

    def create_adapter() -> InteractionAdapter:
        nonlocal factory_call_count
        factory_call_count += 1
        return adapter

    runtime = SessionRuntime(
        MODEL_NAME,
        Capabilities(),
        create_adapter,
        RuntimeLimits(cleanup_timeout_s=ACTIVITY_TIMEOUT_SECONDS),
    )
    async with running_runtime(runtime):
        update_task = asyncio.create_task(runtime.update({}, "open"))
        queued_update_task: asyncio.Task[None] | None = None
        try:
            await asyncio.wait_for(
                adapter.cleanup_started.wait(), TEST_WAIT_TIMEOUT_SECONDS
            )
            queued_update_task = asyncio.create_task(runtime.update({}, "queued"))
            await asyncio.sleep(0)
            if cleanup_failure == "exception":
                adapter.release.set()
            else:
                pass

            with pytest.raises(RuntimeError, match="admission cleanup failed"):
                await asyncio.wait_for(update_task, TEST_WAIT_TIMEOUT_SECONDS)
            with pytest.raises(ProtocolError, match="closing"):
                await asyncio.wait_for(queued_update_task, TEST_WAIT_TIMEOUT_SECONDS)

            envelopes = await receive_until(runtime, Closed)
            assert closing_failure(envelopes) == ("internal", "internal")
            assert [
                envelope.event.client_event_id
                for envelope in envelopes
                if isinstance(envelope.event, Failure)
            ] == ["open"]
            assert factory_call_count == 1
            assert adapter.close_call_count == 2
            assert not adapter.is_resource_open
            assert runtime.state == "CLOSED"
        finally:
            update_task.cancel()
            pending_tasks = [update_task]
            if queued_update_task is not None:
                queued_update_task.cancel()
                pending_tasks.append(queued_update_task)
            else:
                pass
            await asyncio.gather(*pending_tasks, return_exceptions=True)


def closing_failure(envelopes: list[Envelope]) -> tuple[str, str]:
    failures = [
        envelope.event for envelope in envelopes if isinstance(envelope.event, Failure)
    ]
    closed = envelopes[-1].event
    assert len(failures) == 1 and failures[0].is_fatal and isinstance(closed, Closed)
    return failures[0].code, closed.reason


async def assert_idle_closed(runtime: SessionRuntime) -> None:
    envelopes = await receive_until(runtime, Closed)
    assert closing_failure(envelopes) == ("idle_timeout", "idle_timeout")
    assert runtime.state == "CLOSED"


async def advance_past_deadline(
    clock: FakeClock, runtime: SessionRuntime, deadline_seconds: float
) -> None:
    """Check the session is still open just before the deadline, then move past it."""
    await clock.advance(deadline_seconds - DEADLINE_EPSILON_SECONDS)
    assert runtime.state == "OPEN"
    await clock.advance(2 * DEADLINE_EPSILON_SECONDS)


@pytest.mark.asyncio
async def test_slow_pipeline_open_is_not_a_session_update_timeout(
    fake_clock: FakeClock,
) -> None:
    adapter = GatedAdmissionAdapter([])
    runtime = SessionRuntime(
        MODEL_NAME, Capabilities(), lambda: adapter, ACTIVITY_LIMITS
    )
    async with running_runtime(runtime):
        update_task = asyncio.create_task(runtime.update({}, "client_update"))
        await adapter.has_started.wait()
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 2)
        assert not update_task.done()
        adapter.release.set()
        await update_task
        assert runtime.state == "OPEN"
        await advance_past_deadline(fake_clock, runtime, ACTIVITY_TIMEOUT_SECONDS)
        await assert_idle_closed(runtime)


@pytest.mark.parametrize("cleanup_delay_seconds", [0, ACTIVITY_TIMEOUT_SECONDS * 1.25])
@pytest.mark.asyncio
async def test_failed_admission_after_deadline_closes_without_retry(
    fake_clock: FakeClock,
    cleanup_delay_seconds: float,
) -> None:
    """An admission that fails after the deadline must close the session instead of accepting a retry."""
    adapter = RejectedOpenAdapter()
    if cleanup_delay_seconds == 0:
        adapter.cleanup_release.set()
    else:
        pass
    runtime = SessionRuntime(
        MODEL_NAME, Capabilities(), lambda: adapter, ACTIVITY_LIMITS
    )
    async with running_runtime(runtime):
        update_task = asyncio.create_task(runtime.update({}, "client_update"))
        await adapter.has_started.wait()
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 2.5)
        adapter.release.set()
        await adapter.cleanup_started.wait()
        await fake_clock.advance(cleanup_delay_seconds)
        adapter.cleanup_release.set()
        await update_task
        with pytest.raises(ProtocolError, match="closing"):
            await runtime.update({}, "client_retry")
        envelopes = await receive_until(runtime, Closed)
        assert closing_failure(envelopes) == (
            "session_update_timeout",
            "session_update_timeout",
        )


@pytest.mark.parametrize(
    ("open_error", "expected_error"),
    [
        (RuntimeError("backend initialization failed"), RuntimeError),
        (TimeoutError(), SessionOpenTimeoutError),
    ],
)
@pytest.mark.asyncio
async def test_backend_failure_after_admission_deadline_keeps_its_error(
    fake_clock: FakeClock,
    open_error: Exception,
    expected_error: type[Exception],
) -> None:
    adapter = RejectedOpenAdapter(open_error)
    adapter.cleanup_release.set()
    runtime = SessionRuntime(
        MODEL_NAME, Capabilities(), lambda: adapter, ACTIVITY_LIMITS
    )
    async with running_runtime(runtime):
        update_task = asyncio.create_task(runtime.update({}, "client_update"))
        await adapter.has_started.wait()
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 2)
        adapter.release.set()
        with pytest.raises(expected_error) as failure:
            await update_task
        assert str(failure.value)
        assert not isinstance(failure.value, ProtocolError)
        assert runtime.close_task is None


@pytest.mark.asyncio
async def test_repeated_failed_admissions_keep_original_deadline(
    fake_clock: FakeClock,
) -> None:
    """Failed admissions must not restart the deadline, so retries cannot keep an unadmitted session open."""

    class RejectedAdapter(GatedAdapter):
        async def open(
            self, session_id: str, config: SessionConfiguration, emit: OutputSink
        ) -> None:
            raise QueueFullError()

    factory_call_count = 0

    def create_adapter() -> InteractionAdapter:
        nonlocal factory_call_count
        factory_call_count += 1
        return RejectedAdapter([])

    runtime = SessionRuntime(
        MODEL_NAME, Capabilities(), create_adapter, ACTIVITY_LIMITS
    )
    async with running_runtime(runtime):
        for attempt_index in range(3):
            await fake_clock.advance(
                ACTIVITY_TIMEOUT_SECONDS * 0.4 if attempt_index else 0
            )
            with pytest.raises(ProtocolError) as rejection:
                await runtime.update({}, f"attempt_{attempt_index}")
            assert rejection.value.code == "admission_rejected"
        update_task = asyncio.create_task(runtime.update({}, "late_retry"))
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.4)
        await update_task
        with pytest.raises(ProtocolError, match="closing"):
            await runtime.update({}, "after_close")

        envelopes = await receive_until(runtime, Closed)
        assert closing_failure(envelopes) == (
            "session_update_timeout",
            "session_update_timeout",
        )
        assert factory_call_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("is_valid_image", [False, True])
async def test_only_accepted_images_extend_idle_timeout(
    fake_clock: FakeClock,
    is_valid_image: bool,
) -> None:
    adapter = GatedAdapter([])
    async with open_runtime(
        adapter, ACTIVITY_LIMITS, Capabilities(input_modalities=("audio", "image"))
    ) as runtime:
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS / 2)
        if is_valid_image:
            await runtime.append_image(b"\xff\xd8frame", 0, "client_image")
        else:
            with pytest.raises(ProtocolError, match="image must be JPEG or PNG"):
                await runtime.append_image(b"invalid", 0, "client_image")

        await advance_past_deadline(fake_clock, runtime, ACTIVITY_TIMEOUT_SECONDS / 2)
        if is_valid_image:
            await advance_past_deadline(
                fake_clock,
                runtime,
                ACTIVITY_TIMEOUT_SECONDS / 2 - DEADLINE_EPSILON_SECONDS,
            )
        else:
            pass
        await assert_idle_closed(runtime)


@pytest.mark.asyncio
async def test_steady_input_keeps_session_open_past_idle_timeout(
    fake_clock: FakeClock,
) -> None:
    adapter = GatedAdapter([])
    async with open_runtime(adapter, ACTIVITY_LIMITS) as runtime:
        # Note (Haiyang Luo): One sample updates input activity without a complete input unit.
        for sequence in range(3):
            await runtime.append(b"\1\0", sequence, None, f"client_append_{sequence}")
            await fake_clock.advance(
                ACTIVITY_TIMEOUT_SECONDS - DEADLINE_EPSILON_SECONDS
            )
            assert runtime.state == "OPEN"

        assert runtime.state == "OPEN" and not adapter.units
        await fake_clock.advance(2 * DEADLINE_EPSILON_SECONDS)
        await assert_idle_closed(runtime)


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["commit", "cancel", "truncate"])
async def test_client_commands_restart_idle_timeout(
    fake_clock: FakeClock,
    command: Literal["commit", "cancel", "truncate"],
) -> None:
    """Successful client turn commands keep an otherwise idle session open."""
    adapter = CommandAdapter([])
    adapter.release.set()
    async with open_runtime(
        adapter, ACTIVITY_LIMITS, Capabilities(supports_client_commit=True)
    ) as runtime:
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.75)
        if command == "commit":
            await runtime.commit()
        elif command == "cancel":
            await runtime.cancel()
        else:
            await runtime.truncate("item_1", 0.0)
        await fake_clock.advance(0)

        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.75)
        assert runtime.state == "OPEN"
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.5)
        await assert_idle_closed(runtime)


@pytest.mark.parametrize("is_slow_update", [False, True])
@pytest.mark.asyncio
async def test_successful_hot_update_restarts_idle_timeout(
    fake_clock: FakeClock,
    is_slow_update: bool,
) -> None:
    """An accepted hot update gets a fresh idle window after it finishes."""
    adapter = GatedUpdateAdapter([])
    async with open_runtime(
        adapter, ACTIVITY_LIMITS, Capabilities(supports_instruction_updates=True)
    ) as runtime:
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.75)
        update_task = asyncio.create_task(
            runtime.update({"instructions": "Updated instructions"}, "client_update")
        )
        await adapter.has_started.wait()
        if is_slow_update:
            await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.5)
            assert runtime.state == "OPEN"
            assert not update_task.done()
            await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.25)
        else:
            pass
        adapter.release.set()
        await update_task
        assert runtime.config["instructions"] == "Updated instructions"

        await fake_clock.advance(
            ACTIVITY_TIMEOUT_SECONDS * 0.75 + DEADLINE_EPSILON_SECONDS
        )
        assert runtime.state == "OPEN"
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.25)
        await assert_idle_closed(runtime)


@pytest.mark.parametrize(
    ("is_adapter_rejection", "error_message"),
    [(False, "session field is frozen"), (True, "hot update rejected")],
)
@pytest.mark.asyncio
async def test_rejected_hot_update_does_not_restart_idle_timeout(
    fake_clock: FakeClock,
    is_adapter_rejection: bool,
    error_message: str,
) -> None:
    """An invalid hot update must not extend an otherwise idle session."""
    adapter = GatedUpdateAdapter([])
    adapter.should_reject_update = True
    adapter.release.set()
    async with open_runtime(
        adapter,
        ACTIVITY_LIMITS,
        Capabilities(supports_instruction_updates=is_adapter_rejection),
    ) as runtime:
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.75)
        with pytest.raises(ProtocolError, match=error_message):
            await runtime.update({"instructions": "Rejected instructions"}, "rejected")
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.5)
        await assert_idle_closed(runtime)


@pytest.mark.parametrize("command", ["commit", "end"])
@pytest.mark.asyncio
async def test_command_accepted_before_idle_deadline_reaches_adapter_when_watchdog_runs_first(
    fake_clock: FakeClock,
    command: Literal["commit", "end"],
) -> None:
    """An accepted commit or end of input must survive the old idle deadline while awaiting the pump."""
    adapter = CommandAdapter([])
    async with open_runtime(
        adapter, ACTIVITY_LIMITS, Capabilities(supports_client_commit=True)
    ) as runtime:
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS - DEADLINE_EPSILON_SECONDS)
        [(watchdog_deadline_seconds, watchdog_wakeup)] = fake_clock.sleepers
        assert watchdog_deadline_seconds == ACTIVITY_TIMEOUT_SECONDS
        # note (Codex): Queue the watchdog first to model a delay across the deadline.
        watchdog_wakeup.set_result(None)
        if command == "commit":
            await runtime.commit()
        else:
            await runtime.end("end")
        assert not adapter.has_started.is_set()

        await fake_clock.advance(2 * DEADLINE_EPSILON_SECONDS)

        assert runtime.state == "OPEN"
        assert adapter.has_started.is_set()
        adapter.release.set()
        await fake_clock.advance(0)


@pytest.mark.asyncio
async def test_asynchronous_output_restarts_idle_timeout(fake_clock: FakeClock) -> None:
    """Replies streaming after input stops keep the session open until output stops."""
    adapter = GatedAdapter([])
    async with open_runtime(adapter, ACTIVITY_LIMITS) as runtime:
        assert adapter.output_sink is not None
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.75)
        await adapter.output_sink(ResponseStarted("response_0"))
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.75)
        assert runtime.state == "OPEN"

        await adapter.output_sink(TextDelta("response_0", "item_0", "reply"))
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.75)
        assert runtime.state == "OPEN"
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.5)
        await assert_idle_closed(runtime)


@pytest.mark.asyncio
async def test_queued_audio_delivery_restarts_idle_timeout(
    fake_clock: FakeClock,
) -> None:
    """Buffered audio must finish delivery when socket progress outlasts production."""
    adapter = GatedAdapter([])
    audio_chunks = [b"\1\2", b"\3\4", b"\5\6"]
    async with open_runtime(
        adapter, ACTIVITY_LIMITS, Capabilities(output_modalities=("audio",))
    ) as runtime:
        assert adapter.output_sink is not None
        await adapter.output_sink(ResponseStarted("response_0"))
        for pcm in audio_chunks:
            await adapter.output_sink(AudioDelta("response_0", "item_0", pcm))
        await adapter.output_sink(AudioFinished("response_0", "item_0"))
        await adapter.output_sink(
            ResponseFinished("response_0", "item_0", "", True, "completed", "stop")
        )

        async with sending_session(runtime, {"response.output_audio.delta"}) as (
            transport,
            sender,
        ):
            for pcm in audio_chunks:
                event = await asyncio.wait_for(
                    transport.send_started.get(), TEST_WAIT_TIMEOUT_SECONDS
                )
                assert base64.b64decode(event["delta"]) == pcm
                await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.75)
                assert runtime.state == "OPEN"
                transport.send_releases.put_nowait(None)
                await fake_clock.advance(0)

            assert [
                base64.b64decode(event["delta"])
                for event in transport.sent_events
                if event["type"] == "response.output_audio.delta"
            ] == audio_chunks
            assert [
                event["type"]
                for event in transport.sent_events
                if event["type"].startswith("response.")
            ] == [
                "response.created",
                "response.output_audio.delta",
                "response.output_audio.delta",
                "response.output_audio.delta",
                "response.output_audio.done",
                "response.done",
            ]
            assert transport.sent_events[-1]["response"]["status"] == "completed"
            await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.75)
            assert runtime.state == "OPEN"
            await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.5)
            await asyncio.wait_for(sender, TEST_WAIT_TIMEOUT_SECONDS)
            assert transport.close_frame == (1008, "idle_timeout")


@pytest.mark.asyncio
async def test_stalled_audio_send_with_queued_output_still_expires(
    fake_clock: FakeClock,
) -> None:
    """An unfinished socket send must not keep queued audio and adapter resources alive."""
    adapter = GatedAdapter([])
    async with open_runtime(
        adapter, ACTIVITY_LIMITS, Capabilities(output_modalities=("audio",))
    ) as runtime:
        assert adapter.output_sink is not None
        await adapter.output_sink(ResponseStarted("response_0"))
        await adapter.output_sink(AudioDelta("response_0", "item_0", b"\1\2"))
        await adapter.output_sink(AudioDelta("response_0", "item_0", b"\3\4"))
        async with sending_session(runtime, {"response.output_audio.delta"}) as (
            transport,
            sender,
        ):
            await asyncio.wait_for(
                transport.send_started.get(), TEST_WAIT_TIMEOUT_SECONDS
            )
            await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 1.25)

            assert runtime.state == "CLOSED"
            assert runtime.close_reason == "idle_timeout"
            assert adapter.close_call_count == 1
            assert not sender.done()

            transport.send_releases.put_nowait(None)
            await asyncio.wait_for(sender, TEST_WAIT_TIMEOUT_SECONDS)
            assert [
                base64.b64decode(event["delta"])
                for event in transport.sent_events
                if event["type"] == "response.output_audio.delta"
            ] == [b"\1\2"]
            assert transport.close_frame == (1008, "idle_timeout")


@pytest.mark.asyncio
async def test_error_delivery_does_not_restart_idle_timeout(
    fake_clock: FakeClock,
) -> None:
    """Sending rejection errors must not extend an otherwise idle session."""
    adapter = GatedAdapter([])
    async with open_runtime(adapter, ACTIVITY_LIMITS) as runtime:
        async with sending_session(runtime, {"error"}) as (transport, sender):
            await fake_clock.advance(0)
            for _ in range(2):
                await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.25)
                runtime.notify(Failure("invalid_request", "invalid command", False))
                event = await asyncio.wait_for(
                    transport.send_started.get(), TEST_WAIT_TIMEOUT_SECONDS
                )
                assert event["error"]["code"] == "invalid_request"
                transport.send_releases.put_nowait(None)
                await fake_clock.advance(0)

            await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.75)
            assert runtime.state == "CLOSED"
            event = await asyncio.wait_for(
                transport.send_started.get(), TEST_WAIT_TIMEOUT_SECONDS
            )
            assert event["error"]["code"] == "idle_timeout"
            transport.send_releases.put_nowait(None)
            await asyncio.wait_for(sender, TEST_WAIT_TIMEOUT_SECONDS)
            assert transport.close_frame == (1008, "idle_timeout")


@pytest.mark.asyncio
async def test_commit_in_progress_is_protected_and_completion_restarts_idle_window(
    fake_clock: FakeClock,
) -> None:
    """A commit without audio stays active while blocked and gets a fresh idle window."""
    adapter = CommandAdapter([])
    async with open_runtime(
        adapter, ACTIVITY_LIMITS, Capabilities(supports_client_commit=True)
    ) as runtime:
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.75)
        await runtime.commit()
        await adapter.has_started.wait()
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 1.5)
        assert runtime.state == "OPEN"

        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.5)
        adapter.release.set()
        await fake_clock.advance(0)
        await fake_clock.advance(
            ACTIVITY_TIMEOUT_SECONDS * 0.75 + DEADLINE_EPSILON_SECONDS
        )
        assert runtime.state == "OPEN"
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 0.25)
        await assert_idle_closed(runtime)


@pytest.mark.parametrize(
    "idle_timeout_seconds", [ACTIVITY_TIMEOUT_SECONDS / 2, ACTIVITY_TIMEOUT_SECONDS * 2]
)
@pytest.mark.asyncio
async def test_clear_in_progress_is_protected_and_completion_restarts_idle_window(
    fake_clock: FakeClock,
    idle_timeout_seconds: float,
) -> None:
    adapter = GatedClearAdapter([])
    async with open_runtime(
        adapter,
        RuntimeLimits(idle_timeout_s=idle_timeout_seconds),
    ) as runtime:
        await fake_clock.advance(idle_timeout_seconds * 0.75)
        clear_task = asyncio.create_task(runtime.clear("client_clear"))
        await adapter.has_started.wait()
        # note (Haiyang Luo): The watchdog wakes at the old deadline, sees the held lock, and sleeps one more period.
        await fake_clock.advance(idle_timeout_seconds * 0.5)
        assert not clear_task.done()
        assert runtime.state == "OPEN"

        await fake_clock.advance(idle_timeout_seconds * 0.25)
        adapter.release.set()
        await clear_task
        # note (Haiyang Luo): The watchdog wakes again here; only the clear completion keeps the session open.
        await fake_clock.advance(idle_timeout_seconds * 0.75 + DEADLINE_EPSILON_SECONDS)
        assert runtime.state == "OPEN"
        await fake_clock.advance(idle_timeout_seconds * 0.25)
        await assert_idle_closed(runtime)


@pytest.mark.asyncio
async def test_unit_in_flight_is_not_idle_and_idle_resumes_after_it(
    fake_clock: FakeClock,
) -> None:
    adapter = GatedAdapter([])
    async with open_runtime(adapter, ACTIVITY_LIMITS) as runtime:
        await runtime.append(b"\1" * UNIT_BYTES, 0, None, "client_append_0")
        await asyncio.wait_for(adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS)

        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 3)
        assert runtime.state == "OPEN"

        adapter.release.set()
        completed = (await receive_until(runtime, UnitCompleted))[-1].event
        assert completed == UnitCompleted(adapter.units[0].unit_id)
        await advance_past_deadline(fake_clock, runtime, ACTIVITY_TIMEOUT_SECONDS)
        await assert_idle_closed(runtime)


@pytest.mark.asyncio
async def test_unit_completing_as_idle_deadline_expires_keeps_session_open(
    fake_clock: FakeClock,
) -> None:
    adapter = GatedAdapter([])
    async with open_runtime(adapter, ACTIVITY_LIMITS) as runtime:
        await runtime.append(b"\1" * UNIT_BYTES, 0, None, "client_append_0")
        await asyncio.wait_for(adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS)
        await fake_clock.advance(0)

        # note (Codex): Releasing first queues completion ahead of the expired watchdog.
        adapter.release.set()
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 1.5)
        completed = (await receive_until(runtime, UnitCompleted))[-1].event
        assert completed == UnitCompleted(adapter.units[0].unit_id)

        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS / 4)
        assert runtime.state == "OPEN"


@pytest.mark.asyncio
async def test_idle_timeout_shorter_than_admission_is_honored_after_open(
    fake_clock: FakeClock,
) -> None:
    limits = RuntimeLimits(
        session_update_timeout_s=ACTIVITY_TIMEOUT_SECONDS * 4,
        idle_timeout_s=ACTIVITY_TIMEOUT_SECONDS,
    )
    runtime = SessionRuntime(
        MODEL_NAME, Capabilities(), lambda: GatedAdapter([]), limits
    )
    async with running_runtime(runtime):
        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS / 8)
        await runtime.update({}, "client_update")
        await advance_past_deadline(fake_clock, runtime, ACTIVITY_TIMEOUT_SECONDS)
        await assert_idle_closed(runtime)


@pytest.mark.parametrize(
    "blocked_event_type",
    ["session.created", "response.output_audio.delta", "websocket.close"],
)
@pytest.mark.asyncio
async def test_timeout_releases_connection_with_blocked_websocket_send(
    fake_clock: FakeClock,
    blocked_event_type: Literal[
        "session.created", "response.output_audio.delta", "websocket.close"
    ],
) -> None:
    """A blocked socket must release its connection slot after runtime cleanup."""
    adapter = GatedAdapter([])
    manager = RealtimeSessionManager(
        deployment=RealtimeDeployment(
            capabilities=Capabilities(output_modalities=("audio",)),
            adapter_factory=lambda: adapter,
            limits=RuntimeLimits(
                idle_timeout_s=ACTIVITY_TIMEOUT_SECONDS,
                session_update_timeout_s=ACTIVITY_TIMEOUT_SECONDS,
                cleanup_timeout_s=ACTIVITY_TIMEOUT_SECONDS / 10,
            ),
            max_connections=1,
        ),
        client=Client(HealthCoordinator(True)),
        model_name=MODEL_NAME,
    )
    transport = GatedWebSocketTransport({blocked_event_type})
    websocket = WebSocket(
        {"type": "websocket"}, receive=transport.receive, send=transport.send
    )
    await websocket.accept()
    session = manager.open(websocket)
    assert isinstance(session, SharedRealtimeSession)

    async def run_connection() -> None:
        try:
            await session.run()
        finally:
            await manager.close(session.session_id)

    connection_task = asyncio.create_task(run_connection())
    try:
        await fake_clock.advance(0)
        if blocked_event_type == "session.created":
            expected_reason = "session_update_timeout"
        else:
            expected_reason = "idle_timeout"
            await session.runtime.update({}, "client_update")
            if blocked_event_type == "response.output_audio.delta":
                await session.runtime.emit(ResponseStarted("response_0"))
                await session.runtime.emit(AudioDelta("response_0", "item_0", b"\1\2"))
            else:
                pass
        if blocked_event_type != "websocket.close":
            await asyncio.wait_for(
                transport.send_started.get(), TEST_WAIT_TIMEOUT_SECONDS
            )
        else:
            pass

        await fake_clock.advance(ACTIVITY_TIMEOUT_SECONDS * 1.25)
        assert session.runtime.state == "CLOSED"
        assert session.runtime.close_reason == expected_reason
        if blocked_event_type == "websocket.close":
            await asyncio.wait_for(
                transport.send_started.get(), TEST_WAIT_TIMEOUT_SECONDS
            )
        else:
            pass
        await asyncio.wait_for(connection_task, TEST_WAIT_TIMEOUT_SECONDS)

        assert manager.active_sessions() == []
        assert adapter.close_call_count == (
            0 if blocked_event_type == "session.created" else 1
        )
        assert session.runtime.watchdog_task is not None
        assert session.runtime.watchdog_task.done()
    finally:
        connection_task.cancel()
        await asyncio.gather(connection_task, return_exceptions=True)


@pytest.mark.parametrize("cancellation_kind", ["scope", "task"])
@pytest.mark.asyncio
async def test_cancellation_during_connection_cleanup_preserves_its_origin(
    monkeypatch: pytest.MonkeyPatch, cancellation_kind: Literal["scope", "task"]
) -> None:
    """Closing a session must not replace the caller's cancellation with a child task's cancellation."""
    adapter = GatedAdapter([])
    runtime = SessionRuntime(
        MODEL_NAME, Capabilities(), lambda: adapter, RuntimeLimits()
    )
    transport = GatedWebSocketTransport({"session.created"})
    websocket = WebSocket(
        {"type": "websocket"}, receive=transport.receive, send=transport.send
    )
    await websocket.accept()
    transport.incoming_messages.put_nowait(
        {
            "type": "websocket.receive",
            "text": json.dumps(
                {"type": "session.update", "event_id": "open", "session": {}}
            ),
        }
    )
    transport.incoming_messages.put_nowait(
        {"type": "websocket.disconnect", "code": 1000}
    )
    close_runtime = runtime.close
    connection_task = asyncio.current_task()
    assert connection_task is not None
    cancel_scope = anyio.CancelScope()

    async def close_then_cancel(reason: str, event_id: str | None = None) -> None:
        assert (await transport.send_started.get())["type"] == "session.created"
        await close_runtime(reason, event_id)
        if cancellation_kind == "scope":
            cancel_scope.cancel()
        else:
            connection_task.cancel("connection cancelled")

    monkeypatch.setattr(runtime, "close", close_then_cancel)
    session = SharedRealtimeSession(websocket, runtime)
    if cancellation_kind == "scope":
        with cancel_scope:
            await session.run()
        assert cancel_scope.cancelled_caught
    else:
        with pytest.raises(asyncio.CancelledError, match="connection cancelled"):
            await session.run()
    assert runtime.state == "CLOSED"
    assert adapter.close_call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("channels", [1, 2])
async def test_ordered_tool_input_skips_cancelled_result_without_separate_eos(
    channels: int,
) -> None:
    """A cancelled queued answer used to consume the call ID before retry."""
    answers: list[tuple[str, str]] = []

    class OrderedAdapter(GatedAdapter):
        async def answer_call(self, call_id: str, output: str) -> None:
            assert len(self.units) == 2
            answers.append((call_id, output))

    adapter = OrderedAdapter([])
    async with open_runtime(
        adapter,
        capabilities=Capabilities(ordered_tool_inputs=True, input_channels=(1, 2)),
        config={
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 16000, "channels": channels}
                }
            }
        },
    ) as runtime:
        await runtime.append(bytes(UNIT_BYTES * channels), 0, None, "audio")
        await asyncio.wait_for(adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS)
        await runtime.append(bytes(UNIT_BYTES * channels), 1, None, "queued")
        cancelled = asyncio.create_task(runtime.answer_call("call", "cancelled"))
        await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        retry = asyncio.create_task(runtime.answer_call("call", "retry"))
        await asyncio.sleep(0)
        assert not answers
        await runtime.end("end")
        adapter.release.set()
        await asyncio.wait_for(retry, TEST_WAIT_TIMEOUT_SECONDS)
        assert answers == [("call", "retry")]
        await receive_until(runtime, Drained)
        assert [unit.eos for unit in adapter.units] == [False, False, True]


@pytest.mark.asyncio
async def test_unordered_tool_result_after_input_end() -> None:
    """Ending audio input must not block a direct tool response."""
    answers: list[tuple[str, str]] = []

    class DirectAdapter(GatedAdapter):
        async def answer_call(self, call_id: str, output: str) -> None:
            answers.append((call_id, output))

    adapter = DirectAdapter([])
    async with open_runtime(adapter) as runtime:
        await runtime.end("end")
        await runtime.answer_call("call", "answer")
        assert answers == [("call", "answer")]
        adapter.release.set()


@pytest.mark.asyncio
async def test_listening_event_fires_once_after_drain_and_keeps_idle_deadline(
    fake_clock: FakeClock,
) -> None:
    """The grace starts at drain, elapsed time starts at input end, and the signal leaves the idle deadline in place."""
    adapter = GatedAdapter([])
    async with open_runtime(adapter, LISTENING_LIMITS) as runtime:
        async with sending_session(runtime, set()) as (transport, _):
            await runtime.append(b"\1" * UNIT_BYTES, 0, None, "client_append_0")
            await asyncio.wait_for(
                adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS
            )
            await runtime.end("client_end")
            await fake_clock.advance(LISTENING_GRACE_SECONDS)
            adapter.release.set()
            drained = await transport.wait_for_event("sglang.input_audio.drained")
            await fake_clock.advance(LISTENING_GRACE_SECONDS / 2)
            assert all(
                event["type"] != "sglang.turn.listening"
                for event in transport.sent_events
            )
            await fake_clock.advance(LISTENING_GRACE_SECONDS / 2)
            listening = await transport.wait_for_event("sglang.turn.listening")
            assert listening["event_id"].startswith("evt_")
            assert listening == {
                "event_id": listening["event_id"],
                "type": "sglang.turn.listening",
                "accepted_end_ms": drained["accepted_end_ms"],
                "consumed_ms": drained["consumed_ms"],
                "since_end_ms": 2 * LISTENING_GRACE_SECONDS * MS_PER_SECOND,
                "client_event_id": "client_end",
            }
            assert drained["consumed_ms"] == float(NATIVE_UNIT_MS)
            await fake_clock.advance(
                LISTENING_IDLE_TIMEOUT_SECONDS - LISTENING_GRACE_SECONDS
            )
            closed = await transport.wait_for_event("session.closed")
            assert closed["reason"] == "idle_timeout"
            assert [
                event
                for event in transport.sent_events
                if event["type"] == "sglang.turn.listening"
            ] == [listening]


@pytest.mark.parametrize(
    "starts_before_drain", [True, False], ids=["before-drain", "during-grace"]
)
@pytest.mark.asyncio
async def test_a_started_response_suppresses_the_listening_event(
    fake_clock: FakeClock,
    starts_before_drain: bool,
) -> None:
    """A response that started at either side of drain still counts after it finishes."""
    adapter = GatedAdapter([])
    async with open_runtime(adapter, LISTENING_LIMITS) as runtime:
        async with sending_session(runtime, set()) as (transport, _):
            await runtime.append(b"\1" * UNIT_BYTES, 0, None, "client_append_0")
            await asyncio.wait_for(
                adapter.has_started.wait(), TEST_WAIT_TIMEOUT_SECONDS
            )
            assert adapter.output_sink is not None
            if starts_before_drain:
                await adapter.output_sink(ResponseStarted("response_0"))
            else:
                pass
            await runtime.end("client_end")
            adapter.release.set()
            await transport.wait_for_event("sglang.input_audio.drained")
            if not starts_before_drain:
                await adapter.output_sink(ResponseStarted("response_0"))
            else:
                pass
            await adapter.output_sink(
                ResponseFinished("response_0", "item_0", "", False, "completed", "stop")
            )
            await transport.wait_for_event("response.done")
            await fake_clock.advance(LISTENING_GRACE_SECONDS)
            assert all(
                event["type"] != "sglang.turn.listening"
                for event in transport.sent_events
            )


@pytest.mark.asyncio
async def test_listening_event_is_suppressed_as_soon_as_close_starts(
    fake_clock: FakeClock,
) -> None:
    """A close waiting for a command lock must suppress the listening notification at its deadline."""
    adapter = GatedAdapter([])
    adapter.release.set()
    async with open_runtime(adapter, LISTENING_LIMITS) as runtime:
        async with sending_session(runtime, set()) as (transport, _):
            await runtime.end("client_end")
            await transport.wait_for_event("sglang.input_audio.drained")
            async with runtime.command_lock:
                close_task = asyncio.create_task(runtime.close("client_closed"))
                await fake_clock.advance(0)
                await fake_clock.advance(LISTENING_GRACE_SECONDS)
            await close_task
            await transport.wait_for_event("session.closed")
            assert all(
                event["type"] != "sglang.turn.listening"
                for event in transport.sent_events
            )


@pytest.mark.asyncio
async def test_natural_tail_can_start_a_reply_after_the_listening_event(
    fake_clock: FakeClock,
) -> None:
    """A tail that is still running at the grace deadline can start a response after the listening notification."""
    adapter = GatedNaturalTailAdapter()
    adapter.release.set()
    async with open_runtime(
        adapter,
        LISTENING_LIMITS,
        capabilities=Capabilities(supports_natural_finish=True),
        config={"sglang": {"finish_mode": "natural", "max_tail_units": 3}},
    ) as runtime:
        async with sending_session(runtime, set()) as (transport, _):
            await runtime.append(b"\1" * UNIT_BYTES, 0, None, "client_append")
            await runtime.end("client_end")
            await asyncio.wait_for(
                adapter.tail_started.wait(), TEST_WAIT_TIMEOUT_SECONDS
            )
            await transport.wait_for_event("sglang.input_audio.drained")
            await fake_clock.advance(LISTENING_GRACE_SECONDS)
            await transport.wait_for_event("sglang.turn.listening")
            assert adapter.output_sink is not None
            await adapter.output_sink(ResponseStarted("tail_response"))
            created = await transport.wait_for_event("response.created")
            assert created["response"]["id"] == "tail_response"
            adapter.release_tail.set()


@pytest.mark.asyncio
async def test_listening_event_is_off_by_default(fake_clock: FakeClock) -> None:
    """The default session keeps its existing granted limits and stays silent after drain."""
    adapter = GatedAdapter([])
    adapter.release.set()
    async with open_runtime(adapter) as runtime:
        async with sending_session(runtime, set()) as (transport, _):
            updated = await transport.wait_for_event("session.updated")
            limits = updated["session"]["sglang"]["granted"]["limits"]
            assert "is_listening_event_enabled" not in limits
            assert "listening_event_grace_s" not in limits
            await runtime.end("client_end")
            await transport.wait_for_event("sglang.input_audio.drained")
            await fake_clock.advance(LISTENING_GRACE_SECONDS * 2)
            assert all(
                event["type"] != "sglang.turn.listening"
                for event in transport.sent_events
            )


@pytest.mark.asyncio
async def test_listening_event_overflow_closes_with_the_output_budget_error(
    fake_clock: FakeClock,
) -> None:
    """A full output queue at the grace deadline used to lose the event and leave the session open."""
    adapter = GatedAdapter([])
    adapter.release.set()
    queued_event_count = 8
    limits = replace(
        LISTENING_LIMITS, max_output_bytes=queued_event_count * ENVELOPE_BYTES
    )
    async with open_runtime(adapter, limits) as runtime:
        await runtime.end("client_end")
        await receive_until(runtime, Drained)
        for index in range(queued_event_count):
            await runtime.update({}, f"client_update_{index}")
        await fake_clock.advance(LISTENING_GRACE_SECONDS)
        assert closing_failure(await receive_until(runtime, Closed)) == (
            "output_budget_exhausted",
            "output_budget_exhausted",
        )
