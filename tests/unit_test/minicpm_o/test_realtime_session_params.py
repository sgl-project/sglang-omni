# SPDX-License-Identifier: Apache-2.0
"""Per-session sampling and references reach the model without replacing deployment defaults."""

import asyncio
import base64
import json
from dataclasses import replace
from typing import Literal
from unittest.mock import AsyncMock, Mock

import pytest

from sglang_omni.client.client import Client
from sglang_omni.models.minicpm_o.components.code2wav import OUTPUT_SAMPLE_RATE
from sglang_omni.models.minicpm_o.components.streaming_perception import (
    SAMPLE_RATE,
    UNIT_SAMPLES,
)
from sglang_omni.models.minicpm_o.native_config import (
    DEFAULT_SPEECH_SETTINGS,
    MiniCPMODuplexPipelineConfig,
    MiniCPMODuplexSampling,
    MiniCPMODuplexSpeech,
)
from sglang_omni.models.minicpm_o.native_stages import PerceptionHooks, SpeechHooks
from sglang_omni.models.minicpm_o.session_adapters import (
    DELEGATE_FUNCTION_NAME,
    MAX_CALL_OUTPUT_CHARS,
    build_realtime_deployment,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.proto.streams import CONTROL, INTERRUPT, SESSION_CONTROL, TRUNCATE
from sglang_omni.proto.tools import ToolResponse, tool_response_chunk
from sglang_omni.serve.realtime.negotiation import SessionNegotiation
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    FunctionCallFinished,
    OutputEvent,
    ResponseFinished,
    ResponseStarted,
    TextFinished,
)
from sglang_omni.serve.realtime.schema import JsonObject, SessionConfiguration
from sglang_omni.serve.realtime.types import (
    InteractionAdapter,
    OutputBudgetError,
    ProtocolError,
    Unit,
)
from tests.unit_test.fixtures.session_client import FakeSessionClient
from tests.unit_test.serve.test_realtime_reference_audio import wav_reference

REFERENCE = {"media_type": "audio/wav", "data": wav_reference()}
SESSION_CONFIG: SessionConfiguration = {
    "audio": {"input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE}}}
}
FIRST_RESPONSE = "session-response-0"
FIRST_ITEM = "session-response-0-message"
SECOND_RESPONSE = "session-response-1"
SECOND_ITEM = "session-response-1-message"
# Each spoken unit's audio lasts 10 ms and the tail unit's 5 ms, so the reply's units end at 10, 20 and 25 ms.
UNIT_AUDIO_MS = 10
UNIT_AUDIO_SAMPLES = OUTPUT_SAMPLE_RATE * UNIT_AUDIO_MS // 1000
HEARD_PCM = b"\1\0" * UNIT_AUDIO_SAMPLES
RUNNING_UNIT_PCM = b"\2\0" * UNIT_AUDIO_SAMPLES
TAIL_PCM = b"\3\0" * (UNIT_AUDIO_SAMPLES // 2)
NEXT_REPLY_PCM = b"\4\0" * UNIT_AUDIO_SAMPLES


def interrupt_of_turn_1(keep_through_unit: int) -> tuple[TimedChunk, None, bool]:
    """The control a stop of turn 1 sends, keeping the reply through unit keep_through_unit, the last one the client received unless a held truncate named an earlier one."""
    return (
        TimedChunk(
            CONTROL,
            0,
            0,
            0,
            {"type": INTERRUPT, "keep_through_unit": keep_through_unit},
            format=SESSION_CONTROL,
            turn=1,
        ),
        None,
        False,
    )


def truncate_of_turn_1(
    audio_end_ms: float, keep_through_unit: int
) -> tuple[TimedChunk, None, bool]:
    """The control a client truncate of turn 1 at audio_end_ms sends, keeping the reply through unit keep_through_unit."""
    return (
        TimedChunk(
            CONTROL,
            0,
            0,
            0,
            {
                "type": TRUNCATE,
                "t_ms": audio_end_ms,
                "keep_through_unit": keep_through_unit,
            },
            format=SESSION_CONTROL,
            turn=1,
        ),
        None,
        False,
    )


def voice(
    pcm: bytes, *, end_of_turn: bool = False, delegates: tuple[str, ...] = ()
) -> dict[str, object]:
    return dict(
        text="",
        pcm=pcm,
        end_of_turn=end_of_turn,
        is_listen=not pcm or end_of_turn,
        model_end_of_turn=end_of_turn,
        is_speech_cut=False,
        delegates=list(delegates),
    )


class VoiceCoordinator(FakeSessionClient):
    """Records the appends; the test emits each unit's voice chunk and its input_done itself."""

    def __init__(self) -> None:
        super().__init__(auto_done=False)
        self.append_started = asyncio.Event()

    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> int:
        appended_unit_index = await super().append_session(session_identity, chunk)
        self.append_started.set()
        return appended_unit_index

    def voice(
        self, input_seq: int, turn: int | None, payload: dict[str, object]
    ) -> None:
        self.emit("voice", None, payload, input_seq=input_seq, turn=turn)


class TailCoordinator(FakeSessionClient):
    """Answers every append, with a model turn ending at the chosen unit."""

    def __init__(self, end_on_unit: int | None) -> None:
        super().__init__()
        self.end_on_unit = end_on_unit

    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> int:
        return await super().append_session(session_identity, chunk)

    def answer(self, chunk: TimedChunk) -> None:
        end_of_turn = chunk.seq == self.end_on_unit or chunk.eos
        payload = voice(b"" if chunk.eos else HEARD_PCM, end_of_turn=end_of_turn)
        self.outputs.put_nowait(
            OutputChunk(
                self.identity,
                0,
                chunk.seq,
                "voice",
                0,
                0,
                payload,
                eos=chunk.eos,
                turn=1,
            )
        )


class DelayedReplyCoordinator(TailCoordinator):
    """A completed first reply leaves listening units before the next reply starts."""

    def __init__(
        self,
        second_reply_start_unit: int = 3,
        second_reply_end_unit: int = 4,
        first_reply_end_unit: int = 0,
    ) -> None:
        super().__init__(end_on_unit=None)
        self.second_reply_start_unit = second_reply_start_unit
        self.second_reply_end_unit = second_reply_end_unit
        self.first_reply_end_unit = first_reply_end_unit

    def answer(self, chunk: TimedChunk) -> None:
        if chunk.seq == 0:
            payload = voice(HEARD_PCM, end_of_turn=self.first_reply_end_unit == 0)
            turn = 1
        elif chunk.seq == self.first_reply_end_unit:
            payload = voice(b"", end_of_turn=True)
            turn = 1
        elif chunk.seq == self.second_reply_start_unit:
            payload = voice(NEXT_REPLY_PCM)
            turn = 2
        elif chunk.seq == self.second_reply_end_unit:
            payload = voice(TAIL_PCM, end_of_turn=True)
            turn = 2
        else:
            payload = voice(b"")
            turn = None
        self.outputs.put_nowait(
            OutputChunk(
                self.identity,
                0,
                chunk.seq,
                "voice",
                0,
                0,
                payload,
                eos=chunk.eos,
                turn=turn,
            )
        )


async def open_adapter(
    coordinator: VoiceCoordinator,
    *,
    deliver_partial_audio: bool = False,
    stream_decode_chunks: bool = False,
    output_received: asyncio.Event | None = None,
    limits: SessionLimits | None = None,
) -> tuple[InteractionAdapter, list[OutputEvent]]:
    deployment = build_realtime_deployment(
        Client(coordinator),
        MiniCPMODuplexPipelineConfig(
            model_path="unused",
            speech=MiniCPMODuplexSpeech(
                stream_decode_chunks=stream_decode_chunks,
                deliver_partial_audio=deliver_partial_audio,
            ),
        ),
    )
    adapter = deployment.adapter_factory()
    if limits is not None:
        adapter.limits = limits
    else:
        pass
    events: list[OutputEvent] = []

    async def record(event: OutputEvent, unit: Unit | None = None) -> None:
        events.append(event)
        if output_received is not None and isinstance(event, AudioDelta):
            output_received.set()
        else:
            pass

    await adapter.open("session", SESSION_CONFIG, record)
    return adapter, events


def unit(input_seq: int) -> Unit:
    return Unit(
        input_seq, input_seq * UNIT_SAMPLES, b"\0\0" * UNIT_SAMPLES, UNIT_SAMPLES
    )


async def run_unit(
    adapter: InteractionAdapter,
    coordinator: VoiceCoordinator,
    input_seq: int,
    turn: int | None,
    payload: dict[str, object],
    *,
    cancel_at: Literal["before_output", "after_output"] | None = None,
) -> None:
    """Append one unit whose voice chunk arrives while it is in flight; the client stop, when asked for, lands before or after that chunk."""
    processing = asyncio.create_task(adapter.process(unit(input_seq)))
    await asyncio.sleep(0)
    if cancel_at == "before_output":
        await adapter.cancel()
    else:
        pass
    coordinator.voice(input_seq, turn, payload)
    await asyncio.sleep(0)
    if cancel_at == "after_output":
        await adapter.cancel()
    else:
        pass
    coordinator.done(input_seq)
    await processing


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("end_on_unit", "expected_reason", "expected_unit_eos"),
    [
        (0, "stop", [False, True]),
        (2, "stop", [False, False, False, True]),
        (None, "max_output_tokens", [False, False, False, True]),
    ],
)
async def test_natural_tail_generates_bounded_silence_then_ends_the_session_input(
    end_on_unit: int | None, expected_reason: str, expected_unit_eos: list[bool]
) -> None:
    """After client input ends, the native model continues on server silence until its turn ends or the tail cap stops it."""
    coordinator = TailCoordinator(end_on_unit)
    adapter, events = await open_adapter(coordinator)
    last_unit = replace(unit(0), eos=True)

    await adapter.process(replace(last_unit, eos=False))
    await adapter.finish_tail(last_unit, 2)
    await adapter.close()

    assert [chunk.eos for chunk in coordinator.appended] == expected_unit_eos
    assert all(
        chunk.payload == b"\0\0" * UNIT_SAMPLES for chunk in coordinator.appended[1:-1]
    )
    (finished,) = [event for event in events if isinstance(event, ResponseFinished)]
    assert finished.reason == expected_reason
    assert finished.status == (
        "completed" if expected_reason == "stop" else "incomplete"
    )


@pytest.mark.asyncio
async def test_natural_tail_delivers_image_on_empty_terminal_unit() -> None:
    """An image after the final full audio unit must reach the coordinator during natural finish."""
    image = b"\xff\xd8frame"
    coordinator = TailCoordinator(end_on_unit=0)
    adapter, _ = await open_adapter(coordinator)
    await adapter.process(unit(0))
    await adapter.finish_tail(
        replace(unit(1), pcm=b"", real_samples=0, eos=True, images=(image,)), 1
    )
    await adapter.close()

    assert [chunk.seq for chunk in coordinator.appended] == [0, 1, 2]
    assert coordinator.appended[1].payload == {
        "pcm": b"\0\0" * UNIT_SAMPLES,
        "images": [image],
    }
    assert coordinator.appended[2].eos


@pytest.mark.asyncio
async def test_cancel_during_natural_tail_stops_after_the_current_unit() -> None:
    """Cancelling a speaking reply during tail must not spend the remaining silence budget."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator)
    await run_unit(adapter, coordinator, 0, 1, voice(HEARD_PCM))

    coordinator.append_started.clear()
    tail_task = asyncio.create_task(adapter.finish_tail(replace(unit(0), eos=True), 3))
    try:
        await asyncio.wait_for(coordinator.append_started.wait(), 5)
        assert coordinator.appended[-1].seq == 1
        await adapter.cancel()
        coordinator.append_started.clear()
        coordinator.done(1)
        await asyncio.wait_for(coordinator.append_started.wait(), 5)
        assert coordinator.appended[-1].seq == 2
        assert coordinator.appended[-1].eos
        coordinator.voice(2, 1, voice(b"", end_of_turn=True))
        coordinator.done(2)
        await asyncio.wait_for(tail_task, 5)
    finally:
        if not tail_task.done():
            tail_task.cancel()
            await asyncio.gather(tail_task, return_exceptions=True)
        else:
            pass
        await adapter.close()

    assert [(chunk.seq, chunk.eos) for chunk in coordinator.appended] == [
        (0, False),
        (1, False),
        (2, True),
    ]
    assert [event for event in events if isinstance(event, ResponseFinished)] == [
        ResponseFinished(
            FIRST_RESPONSE, FIRST_ITEM, "", True, "cancelled", "interrupted"
        )
    ]


@pytest.mark.asyncio
async def test_natural_tail_starts_after_a_padded_final_input_unit() -> None:
    """A partial client unit occupies a full native unit after padding, so silence starts at its end."""
    coordinator = TailCoordinator(end_on_unit=1)
    adapter, _ = await open_adapter(coordinator)
    last_unit = replace(unit(0), real_samples=UNIT_SAMPLES // 2, eos=True)

    await adapter.process(replace(last_unit, eos=False))
    await adapter.finish_tail(last_unit, 2)
    await adapter.close()

    assert [chunk.t_start_ms for chunk in coordinator.appended] == [
        0.0,
        1000.0,
        2000.0,
    ]


@pytest.mark.asyncio
async def test_natural_tail_waits_for_reply_to_latest_input_after_listening_units() -> (
    None
):
    """A reply completed before later listening input must not make natural finish skip the next reply."""
    coordinator = DelayedReplyCoordinator()
    adapter, events = await open_adapter(coordinator)
    for input_seq in range(3):
        await adapter.process(unit(input_seq))
    await adapter.finish_tail(replace(unit(2), eos=True), 3)
    await adapter.close()

    assert [chunk.seq for chunk in coordinator.appended] == list(range(6))
    assert [chunk.eos for chunk in coordinator.appended] == [
        False,
        False,
        False,
        False,
        False,
        True,
    ]
    assert [event for event in events if isinstance(event, ResponseFinished)] == [
        ResponseFinished(FIRST_RESPONSE, FIRST_ITEM, "", True, "completed", "stop"),
        ResponseFinished(SECOND_RESPONSE, SECOND_ITEM, "", True, "completed", "stop"),
    ]


@pytest.mark.asyncio
async def test_natural_tail_cap_marks_a_late_reply_incomplete() -> None:
    """If the latest reply starts only as EOS is sent after the tail cap, it reports the cap rather than input end."""
    coordinator = DelayedReplyCoordinator(
        second_reply_start_unit=4, second_reply_end_unit=5
    )
    adapter, events = await open_adapter(coordinator)
    for input_seq in range(3):
        await adapter.process(unit(input_seq))
    await adapter.finish_tail(replace(unit(2), eos=True), 1)
    await adapter.close()

    assert [chunk.seq for chunk in coordinator.appended] == list(range(5))
    assert [chunk.eos for chunk in coordinator.appended] == [
        False,
        False,
        False,
        False,
        True,
    ]
    assert [event for event in events if isinstance(event, ResponseFinished)][-1] == (
        ResponseFinished(
            SECOND_RESPONSE,
            SECOND_ITEM,
            "",
            True,
            "incomplete",
            "max_output_tokens",
        )
    )


@pytest.mark.asyncio
async def test_empty_input_end_after_a_completed_reply_skips_tail_silence() -> None:
    """An empty end marker after a full unit must not spend the tail budget on an already completed reply."""
    coordinator = TailCoordinator(end_on_unit=0)
    adapter, events = await open_adapter(coordinator)
    await adapter.process(unit(0))

    await adapter.finish_tail(
        Unit(index=1, start_sample=UNIT_SAMPLES, pcm=b"", real_samples=0, eos=True),
        3,
    )
    await adapter.close()

    assert [(chunk.seq, chunk.eos) for chunk in coordinator.appended] == [
        (0, False),
        (1, True),
    ]
    assert [event for event in events if isinstance(event, ResponseFinished)] == [
        ResponseFinished(FIRST_RESPONSE, FIRST_ITEM, "", True, "completed", "stop")
    ]


@pytest.mark.asyncio
async def test_cancelled_previous_reply_does_not_skip_the_next_reply_tail() -> None:
    """A closed cancelled reply must not prevent a later reply from starting on server silence."""
    coordinator = DelayedReplyCoordinator(first_reply_end_unit=1)
    adapter, events = await open_adapter(coordinator)
    await adapter.process(unit(0))
    await adapter.cancel()
    await adapter.process(unit(1))
    await adapter.process(unit(2))

    await adapter.finish_tail(replace(unit(2), eos=True), 3)
    await adapter.close()

    assert [(chunk.seq, chunk.eos) for chunk in coordinator.appended] == [
        (0, False),
        (1, False),
        (2, False),
        (3, False),
        (4, False),
        (5, True),
    ]
    assert [event for event in events if isinstance(event, ResponseFinished)] == [
        ResponseFinished(
            FIRST_RESPONSE, FIRST_ITEM, "", True, "cancelled", "interrupted"
        ),
        ResponseFinished(SECOND_RESPONSE, SECOND_ITEM, "", True, "completed", "stop"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cancel_at", "last_delivered_unit", "received_pcm"),
    [
        ("before_output", 0, [HEARD_PCM]),
        ("after_output", 1, [HEARD_PCM, RUNNING_UNIT_PCM]),
    ],
    ids=["the_running_unit_arrives_after_the_stop", "the_running_unit_arrived_first"],
)
async def test_cancel_stops_the_open_reply_and_names_the_last_unit_the_client_received(
    cancel_at: Literal["before_output", "after_output"],
    last_delivered_unit: int,
    received_pcm: list[bytes],
) -> None:
    """A client stop interrupts the open reply's turn: the turn's audio that arrives after the stop is dropped, the interrupt names the last unit whose audio the client did receive, the reply ends as cancelled when its turn ends, and the next reply completes as usual."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator)

    await run_unit(adapter, coordinator, 0, 1, voice(HEARD_PCM))
    await run_unit(
        adapter, coordinator, 1, 1, voice(RUNNING_UNIT_PCM), cancel_at=cancel_at
    )
    await run_unit(adapter, coordinator, 2, 1, voice(TAIL_PCM, end_of_turn=True))
    await run_unit(adapter, coordinator, 3, 2, voice(NEXT_REPLY_PCM, end_of_turn=True))
    await adapter.close()

    assert coordinator.controlled == [interrupt_of_turn_1(last_delivered_unit)]
    assert events == [
        ResponseStarted(FIRST_RESPONSE),
        *(AudioDelta(FIRST_RESPONSE, FIRST_ITEM, pcm) for pcm in received_pcm),
        TextFinished(FIRST_RESPONSE, FIRST_ITEM, ""),
        AudioFinished(FIRST_RESPONSE, FIRST_ITEM),
        ResponseFinished(
            FIRST_RESPONSE, FIRST_ITEM, "", True, "cancelled", "interrupted"
        ),
        ResponseStarted(SECOND_RESPONSE),
        AudioDelta(SECOND_RESPONSE, SECOND_ITEM, NEXT_REPLY_PCM),
        TextFinished(SECOND_RESPONSE, SECOND_ITEM, ""),
        AudioFinished(SECOND_RESPONSE, SECOND_ITEM),
        ResponseFinished(SECOND_RESPONSE, SECOND_ITEM, "", True, "completed", "stop"),
    ]


@pytest.mark.asyncio
async def test_a_second_cancel_of_the_same_reply_sends_no_control() -> None:
    """A reply is interrupted once; a repeated client stop before it ends sends nothing more to the pipeline."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator)

    await run_unit(adapter, coordinator, 0, 1, voice(HEARD_PCM))
    await adapter.cancel()
    await adapter.cancel()
    await adapter.close()

    assert coordinator.controlled == [interrupt_of_turn_1(0)]
    assert events == [
        ResponseStarted(FIRST_RESPONSE),
        AudioDelta(FIRST_RESPONSE, FIRST_ITEM, HEARD_PCM),
    ]


@pytest.mark.asyncio
async def test_cancel_without_an_open_reply_sends_no_control() -> None:
    """A client stop with no open reply sends nothing to the pipeline and emits no event."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator)

    await adapter.cancel()
    await adapter.close()

    assert coordinator.controlled == []
    assert events == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("audio_end_ms", "truncate_controls"),
    [
        (25.0, []),
        (30.0, []),
        (20.0, [truncate_of_turn_1(20.0, 1)]),
        (15.0, [truncate_of_turn_1(15.0, 0)]),
        (5.0, [truncate_of_turn_1(5.0, -1)]),
    ],
    ids=[
        "every_received_unit_played",
        "beyond_the_received_audio",
        "through_the_second_unit",
        "inside_the_second_unit",
        "inside_the_first_unit",
    ],
)
async def test_a_truncate_after_the_stop_keeps_the_reply_through_the_last_unit_the_client_played(
    audio_end_ms: float, truncate_controls: list[tuple[TimedChunk, None, bool]]
) -> None:
    """A client truncate after the stop names the last unit whose audio had fully ended at audio_end_ms: a position inside a unit rounds down to the unit before it, one before the first unit keeps none of the reply, and one at or beyond the received audio sends nothing, since the stop already keeps the reply through the last received unit."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator)

    await run_unit(adapter, coordinator, 0, 1, voice(HEARD_PCM))
    await run_unit(adapter, coordinator, 1, 1, voice(RUNNING_UNIT_PCM))
    await run_unit(
        adapter, coordinator, 2, 1, voice(TAIL_PCM), cancel_at="after_output"
    )
    await adapter.truncate(FIRST_ITEM, audio_end_ms)
    await run_unit(adapter, coordinator, 3, 1, voice(b"", end_of_turn=True))
    await adapter.close()

    assert coordinator.controlled == [interrupt_of_turn_1(2), *truncate_controls]
    assert events[-1] == ResponseFinished(
        FIRST_RESPONSE, FIRST_ITEM, "", True, "cancelled", "interrupted"
    )


@pytest.mark.asyncio
async def test_a_truncate_of_an_open_reply_sends_nothing_and_later_ones_only_move_back() -> (
    None
):
    """A truncate while the reply is open and not stopped sends nothing and does not bend the stop, which keeps the reply through the last unit the client received; after the stop a truncate sends a control only when it keeps less than what is already kept, so a repeated or later position sends nothing."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator)

    await run_unit(adapter, coordinator, 0, 1, voice(HEARD_PCM))
    await run_unit(adapter, coordinator, 1, 1, voice(RUNNING_UNIT_PCM))
    await adapter.truncate(FIRST_ITEM, 10.0)
    await run_unit(
        adapter, coordinator, 2, 1, voice(TAIL_PCM), cancel_at="before_output"
    )
    await adapter.truncate(FIRST_ITEM, 20.0)
    await adapter.truncate(FIRST_ITEM, 10.0)
    await adapter.truncate(FIRST_ITEM, 5.0)
    await adapter.truncate(FIRST_ITEM, 5.0)
    await adapter.close()

    assert coordinator.controlled == [
        interrupt_of_turn_1(1),
        truncate_of_turn_1(10.0, 0),
        truncate_of_turn_1(5.0, -1),
    ]
    assert events == [
        ResponseStarted(FIRST_RESPONSE),
        AudioDelta(FIRST_RESPONSE, FIRST_ITEM, HEARD_PCM),
        AudioDelta(FIRST_RESPONSE, FIRST_ITEM, RUNNING_UNIT_PCM),
    ]


@pytest.mark.asyncio
async def test_a_late_truncate_of_a_stopped_reply_never_bends_the_stop_of_the_next_one() -> (
    None
):
    """A truncate meant for the stopped reply that arrives once the next reply is open lands nowhere: it sends nothing, and the next reply's stop still keeps that reply through the last unit the client received."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator)

    await run_unit(
        adapter, coordinator, 0, 1, voice(HEARD_PCM), cancel_at="after_output"
    )
    await run_unit(adapter, coordinator, 1, 1, voice(b"", end_of_turn=True))
    await run_unit(adapter, coordinator, 2, 2, voice(NEXT_REPLY_PCM))
    await run_unit(adapter, coordinator, 3, 2, voice(NEXT_REPLY_PCM))
    await adapter.truncate(FIRST_ITEM, 5.0)
    await adapter.cancel()
    await adapter.close()

    assert coordinator.controlled == [
        interrupt_of_turn_1(0),
        (
            TimedChunk(
                CONTROL,
                0,
                0,
                0,
                {"type": INTERRUPT, "keep_through_unit": 3},
                format=SESSION_CONTROL,
                turn=2,
            ),
            None,
            False,
        ),
    ]


@pytest.mark.asyncio
async def test_a_truncate_cuts_a_reply_the_model_ended_until_the_next_reply_starts() -> (
    None
):
    """Once the model ends a reply itself, the usual barge-in of native duplex, a client truncate cuts it like a stopped one: it sends the kept unit, a later position sends nothing, and once the next reply is open a truncate sends nothing."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator)

    await run_unit(adapter, coordinator, 0, 1, voice(HEARD_PCM))
    await run_unit(
        adapter, coordinator, 1, 1, voice(RUNNING_UNIT_PCM, end_of_turn=True)
    )
    await adapter.truncate(FIRST_ITEM, 10.0)
    await adapter.truncate(FIRST_ITEM, 20.0)
    await run_unit(adapter, coordinator, 2, 2, voice(NEXT_REPLY_PCM))
    await adapter.truncate(SECOND_ITEM, 5.0)
    await adapter.close()

    assert coordinator.controlled == [truncate_of_turn_1(10.0, 0)]
    assert events == [
        ResponseStarted(FIRST_RESPONSE),
        AudioDelta(FIRST_RESPONSE, FIRST_ITEM, HEARD_PCM),
        AudioDelta(FIRST_RESPONSE, FIRST_ITEM, RUNNING_UNIT_PCM),
        TextFinished(FIRST_RESPONSE, FIRST_ITEM, ""),
        AudioFinished(FIRST_RESPONSE, FIRST_ITEM),
        ResponseFinished(FIRST_RESPONSE, FIRST_ITEM, "", True, "completed", "stop"),
        ResponseStarted(SECOND_RESPONSE),
        AudioDelta(SECOND_RESPONSE, SECOND_ITEM, NEXT_REPLY_PCM),
    ]


@pytest.mark.asyncio
async def test_a_truncate_naming_an_earlier_reply_leaves_the_ended_latest_reply_alone() -> (
    None
):
    """Two replies the model ended itself: a truncate naming the first one sends nothing, so its position never cuts the second reply, and a truncate naming the second one cuts that reply."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator)

    await run_unit(adapter, coordinator, 0, 1, voice(HEARD_PCM, end_of_turn=True))
    await run_unit(adapter, coordinator, 1, 2, voice(NEXT_REPLY_PCM))
    await run_unit(adapter, coordinator, 2, 2, voice(NEXT_REPLY_PCM, end_of_turn=True))
    await adapter.truncate(FIRST_ITEM, 5.0)
    await adapter.truncate(SECOND_ITEM, 10.0)
    await adapter.close()

    assert coordinator.controlled == [
        (
            TimedChunk(
                CONTROL,
                0,
                0,
                0,
                {"type": TRUNCATE, "t_ms": 10.0, "keep_through_unit": 1},
                format=SESSION_CONTROL,
                turn=2,
            ),
            None,
            False,
        )
    ]


@pytest.mark.asyncio
async def test_a_truncate_cuts_the_stopped_reply_until_the_next_reply_starts() -> None:
    """A truncate that arrives after the stopped reply's response.done still cuts it; one with no reply yet, or after the next reply started, sends nothing and raises nothing."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator)

    await adapter.truncate(FIRST_ITEM, 10.0)
    await run_unit(adapter, coordinator, 0, 1, voice(HEARD_PCM))
    await run_unit(
        adapter, coordinator, 1, 1, voice(RUNNING_UNIT_PCM), cancel_at="after_output"
    )
    await run_unit(adapter, coordinator, 2, 1, voice(b"", end_of_turn=True))
    await adapter.truncate(FIRST_ITEM, 10.0)
    await run_unit(adapter, coordinator, 3, 2, voice(NEXT_REPLY_PCM))
    await adapter.truncate(SECOND_ITEM, 5.0)
    await adapter.close()

    assert coordinator.controlled == [
        interrupt_of_turn_1(1),
        truncate_of_turn_1(10.0, 0),
    ]
    assert events == [
        ResponseStarted(FIRST_RESPONSE),
        AudioDelta(FIRST_RESPONSE, FIRST_ITEM, HEARD_PCM),
        AudioDelta(FIRST_RESPONSE, FIRST_ITEM, RUNNING_UNIT_PCM),
        TextFinished(FIRST_RESPONSE, FIRST_ITEM, ""),
        AudioFinished(FIRST_RESPONSE, FIRST_ITEM),
        ResponseFinished(
            FIRST_RESPONSE, FIRST_ITEM, "", True, "cancelled", "interrupted"
        ),
        ResponseStarted(SECOND_RESPONSE),
        AudioDelta(SECOND_RESPONSE, SECOND_ITEM, NEXT_REPLY_PCM),
    ]


@pytest.mark.asyncio
async def test_a_unit_delivered_in_several_chunks_is_played_once_its_last_chunk_is() -> (
    None
):
    """A unit whose audio reaches the client in several chunks ends where its last chunk ends, so a truncate between its chunks rounds down to the unit before it."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator)

    await run_unit(adapter, coordinator, 0, 1, voice(HEARD_PCM))
    processing = asyncio.create_task(adapter.process(unit(1)))
    await asyncio.sleep(0)
    coordinator.voice(1, 1, voice(TAIL_PCM))
    coordinator.voice(1, 1, voice(TAIL_PCM))
    await asyncio.sleep(0)
    await adapter.cancel()
    coordinator.done(1)
    await processing
    await adapter.truncate(FIRST_ITEM, 15.0)
    await adapter.truncate(FIRST_ITEM, 20.0)
    await adapter.close()

    assert coordinator.controlled == [
        interrupt_of_turn_1(1),
        truncate_of_turn_1(15.0, 0),
    ]
    assert events == [
        ResponseStarted(FIRST_RESPONSE),
        AudioDelta(FIRST_RESPONSE, FIRST_ITEM, HEARD_PCM),
        AudioDelta(FIRST_RESPONSE, FIRST_ITEM, TAIL_PCM),
        AudioDelta(FIRST_RESPONSE, FIRST_ITEM, TAIL_PCM),
    ]


@pytest.mark.asyncio
async def test_a_reply_without_a_turn_plays_when_nothing_was_cancelled() -> None:
    """Without a client stop, a voice chunk whose turn is unset is played and completes, not fenced as a cancelled turn."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator)

    await run_unit(adapter, coordinator, 0, None, voice(HEARD_PCM, end_of_turn=True))
    await adapter.close()

    assert coordinator.controlled == []
    assert events == [
        ResponseStarted(FIRST_RESPONSE),
        AudioDelta(FIRST_RESPONSE, FIRST_ITEM, HEARD_PCM),
        TextFinished(FIRST_RESPONSE, FIRST_ITEM, ""),
        AudioFinished(FIRST_RESPONSE, FIRST_ITEM),
        ResponseFinished(FIRST_RESPONSE, FIRST_ITEM, "", True, "completed", "stop"),
    ]


CALL_ID = "session-call-0"
TASK = "weather in Nanjing"


def answer_of(call_id: str, output: str) -> tuple[TimedChunk, list[str], bool]:
    """The control an answer to call_id sends: the output, to the thinker alone, in no turn, so no stop cancels it."""
    return (
        tool_response_chunk(
            [ToolResponse(id=call_id, name="delegate", response=output)], None
        ),
        ["thinker"],
        False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_id", "output", "param"),
    [
        ("session-call-1", "Sunny.", "item.call_id"),
        (CALL_ID, " \n", "item.output"),
        (CALL_ID, "x" * (MAX_CALL_OUTPUT_CHARS + 1), "item.output"),
    ],
    ids=["a_call_the_model_never_made", "a_blank_output", "an_output_past_the_bound"],
)
async def test_the_client_answers_a_call_once_with_an_output_the_model_can_take(
    call_id: str, output: str, param: str
) -> None:
    """The session kept the call from the client, passed on an output the model cannot take or used up the call on it, or let the model read an answer twice."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator)
    await run_unit(adapter, coordinator, 0, 1, voice(HEARD_PCM, delegates=(TASK,)))

    with pytest.raises(ProtocolError) as refusal:
        await adapter.answer_call(call_id, output)
    await adapter.answer_call(CALL_ID, "Sunny.")
    with pytest.raises(ProtocolError) as repeat_refusal:
        await adapter.answer_call(CALL_ID, "Sunny.")
    await adapter.close()

    assert [
        event.call_id for event in events if isinstance(event, FunctionCallFinished)
    ] == [CALL_ID]
    assert (refusal.value.code, refusal.value.param) == ("invalid_request", param)
    assert (repeat_refusal.value.code, repeat_refusal.value.param) == (
        "invalid_request",
        "item.call_id",
    )
    assert coordinator.controlled == [answer_of(CALL_ID, "Sunny.")]


def test_the_deployment_grants_the_client_stop() -> None:
    """The adapter ends the reply on response.cancel and the model listens until the user speaks again, so a page may offer its stop button as a real stop."""
    deployment = build_realtime_deployment(
        Client(VoiceCoordinator()), MiniCPMODuplexPipelineConfig(model_path="unused")
    )
    assert deployment.capabilities.to_granted_capabilities()["supports_cancel"] is True


def test_a_client_may_declare_the_function_the_session_calls() -> None:
    """The session refused the delegate tool an OpenAI Realtime client declares, so such a client could not configure the session whose calls it answers."""
    deployment = build_realtime_deployment(
        Client(VoiceCoordinator()), MiniCPMODuplexPipelineConfig(model_path="unused")
    )
    negotiation = SessionNegotiation(
        model="test", capabilities=deployment.capabilities, limits=deployment.limits
    )
    tool: JsonObject = {"type": "function", "name": DELEGATE_FUNCTION_NAME}

    session, _ = negotiation.negotiate({}, "CREATED", {"tools": [tool]})

    assert session["tools"] == [tool]


async def open_session_params(
    config: MiniCPMODuplexPipelineConfig, sglang: JsonObject
) -> JsonObject:
    client = AsyncMock(spec=Client)
    client.open_session.return_value = SessionIdentity("session", 0)
    deployment = build_realtime_deployment(client, config)
    negotiation = SessionNegotiation(
        model="test", capabilities=deployment.capabilities, limits=deployment.limits
    )
    session, _ = negotiation.negotiate(
        {}, "CREATED", {"instructions": "be brief", "sglang": sglang}
    )
    adapter = deployment.adapter_factory()
    await adapter.open("session", session, AsyncMock())
    try:
        client.open_session.assert_awaited_once()
        return client.open_session.call_args.args[0].params
    finally:
        await adapter.close()


@pytest.mark.asyncio
async def test_session_stack_frames_reach_perception() -> None:
    """A session's stack_frames reaches perception in its open request."""
    params = await open_session_params(
        MiniCPMODuplexPipelineConfig(model_path="unused"), {"stack_frames": 5}
    )
    assert params["stack_frames"] == 5


@pytest.mark.asyncio
async def test_fc_prompt_audio_override_is_local_to_fc_sessions() -> None:
    config = MiniCPMODuplexPipelineConfig(
        model_path="unused", fc_include_reference_audio=False
    )
    params = await open_session_params(config, {"sampling": {"duplex_protocol": "fc"}})
    assert params["fc_include_reference_audio"] is False
    assert "fc_include_reference_audio" not in await open_session_params(config, {})


@pytest.mark.asyncio
async def test_session_overrides_stay_local_to_the_session() -> None:
    config = MiniCPMODuplexPipelineConfig(
        model_path="unused",
        sampling=MiniCPMODuplexSampling(greedy=True, temperature=0.3),
    )
    override = MiniCPMODuplexSampling(
        greedy=False,
        temperature=0.4,
        top_k=50,
        top_p=0.6,
        repetition_penalty=1.2,
        listen_prob_scale=0.5,
        force_listen_count=0,
        max_new_tokens_per_unit=8,
        repetition_window_size=64,
        talker_temperature=0.6,
        talker_repetition_penalty=1.1,
    ).model_dump()
    overridden = await open_session_params(
        config,
        {
            "sampling": override,
            "reference_audio": REFERENCE,
            "tts_reference_audio": REFERENCE,
        },
    )
    plain = await open_session_params(config, {})
    audio = base64.b64decode(REFERENCE["data"])
    assert overridden == {
        "instructions": "be brief",
        **override,
        "reference_audio": audio,
        "tts_reference_audio": audio,
        "max_slice_nums": 1,
        "stack_frames": 1,
    }
    assert plain == {
        "instructions": "be brief",
        **config.sampling.model_dump(),
        "max_slice_nums": 1,
        "stack_frames": 1,
    }
    assert config.sampling.temperature == 0.3


def test_stage_reference_precedence_is_per_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_open = Mock()
    monkeypatch.setattr(
        "sglang_omni.models.minicpm_o.native_stages.MiniCPMOPerceptionState.open",
        state_open,
    )
    perception = PerceptionHooks(
        Mock(),
        Mock(),
        Mock(),
        reference_audio=b"default",
        image_encoder=Mock(),
        mel_filter_bank=Mock(),
        reference_cache_capacity=1,
    )
    perception.reference_embeds = Mock(
        side_effect=lambda reference_audio: reference_audio
    )
    runtime = Mock()
    speech = SpeechHooks(
        runtime,
        b"default",
        gather_window_ms=DEFAULT_SPEECH_SETTINGS.gather_window_ms,
    )
    for session_id, params in (
        ("separate", {"reference_audio": b"input", "tts_reference_audio": b"output"}),
        ("shared", {"reference_audio": b"input"}),
        ("default", {}),
    ):
        request = OmniRequest(
            None,
            params={
                "instructions": "",
                "max_slice_nums": 1,
                "stack_frames": 1,
                **params,
            },
        )
        perception.open(SessionIdentity(session_id), request)
        speech.open(SessionIdentity(session_id), request)
    assert [call.kwargs["reference_embeds"] for call in state_open.call_args_list] == [
        b"input",
        b"input",
        b"default",
    ]
    assert [
        call.kwargs["reference_audio"] for call in runtime.open_session.call_args_list
    ] == [b"output", b"input", b"default"]


@pytest.mark.parametrize("stream_decode_chunks", [False, True])
@pytest.mark.parametrize("deliver_partial_audio", [False, True])
def test_partial_audio_switches_are_independent(
    stream_decode_chunks: bool, deliver_partial_audio: bool
) -> None:
    config = MiniCPMODuplexPipelineConfig(
        model_path="unused",
        speech=MiniCPMODuplexSpeech(
            stream_decode_chunks=stream_decode_chunks,
            deliver_partial_audio=deliver_partial_audio,
        ),
    )
    deployment = build_realtime_deployment(Client(VoiceCoordinator()), config)
    assert config.stage_factory_kwargs("speech")["stream_decode_chunks"] is (
        stream_decode_chunks
    )
    assert deployment.adapter_factory().deliver_partial_audio is deliver_partial_audio


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_before_final_audio", [True, False])
async def test_partial_audio_cancel_and_truncate_use_complete_units(
    cancel_before_final_audio: bool,
) -> None:
    coordinator = VoiceCoordinator()
    audio_received = asyncio.Event()
    adapter, events = await open_adapter(
        coordinator, deliver_partial_audio=True, output_received=audio_received
    )
    try:
        await run_unit(adapter, coordinator, 0, 1, voice(HEARD_PCM))
        audio_received.clear()
        processing = asyncio.create_task(adapter.process(unit(1)))
        await asyncio.sleep(0)
        coordinator.voice(1, 1, {**voice(TAIL_PCM), "is_partial_unit": True})
        await asyncio.wait_for(audio_received.wait(), timeout=5)
        assert events[-1] == AudioDelta(FIRST_RESPONSE, FIRST_ITEM, TAIL_PCM)
        assert not processing.done()

        if cancel_before_final_audio:
            await adapter.cancel()
            await adapter.truncate(FIRST_ITEM, 15.0)
            assert coordinator.controlled == [interrupt_of_turn_1(0)]
            coordinator.voice(1, 1, voice(TAIL_PCM, end_of_turn=True))
            coordinator.done(1)
            await asyncio.wait_for(processing, timeout=5)
            assert [event.pcm for event in events if isinstance(event, AudioDelta)] == [
                HEARD_PCM,
                TAIL_PCM,
            ]
            assert isinstance(events[-1], ResponseFinished)
            assert events[-1].status == "cancelled"
        else:
            audio_received.clear()
            coordinator.voice(1, 1, voice(TAIL_PCM))
            await asyncio.wait_for(audio_received.wait(), timeout=5)
            assert not processing.done()
            coordinator.done(1)
            await asyncio.wait_for(processing, timeout=5)
            await adapter.cancel()
            await adapter.truncate(FIRST_ITEM, 15.0)
            assert coordinator.controlled == [
                interrupt_of_turn_1(1),
                truncate_of_turn_1(15.0, 0),
            ]
    finally:
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("final_before_cancel", [False, True])
async def test_buffered_chunked_cancel_keeps_only_committed_units(
    final_before_cancel: bool,
) -> None:
    """Buffered fragments and a final marker do not become delivered history before input_done."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator, stream_decode_chunks=True)
    try:
        await run_unit(adapter, coordinator, 0, 1, voice(HEARD_PCM))
        await run_unit(adapter, coordinator, 1, 1, voice(RUNNING_UNIT_PCM))
        coordinator.append_started.clear()
        processing = asyncio.create_task(adapter.process(unit(2)))
        await asyncio.wait_for(coordinator.append_started.wait(), timeout=5)
        coordinator.voice(2, 1, {**voice(TAIL_PCM), "is_partial_unit": True})
        if final_before_cancel:
            coordinator.voice(2, 1, voice(TAIL_PCM, end_of_turn=True))
        else:
            pass
        await asyncio.sleep(0)
        assert [event.pcm for event in events if isinstance(event, AudioDelta)] == [
            HEARD_PCM,
            RUNNING_UNIT_PCM,
        ]
        await adapter.cancel()
        await adapter.truncate(FIRST_ITEM, 10.0)
        assert coordinator.controlled == [
            interrupt_of_turn_1(1),
            truncate_of_turn_1(10.0, 0),
        ]
        if not final_before_cancel:
            coordinator.voice(2, 1, voice(TAIL_PCM, end_of_turn=True))
        else:
            pass
        coordinator.done(2)
        await asyncio.wait_for(processing, timeout=5)
        assert [event.pcm for event in events if isinstance(event, AudioDelta)] == [
            HEARD_PCM,
            RUNNING_UNIT_PCM,
        ]
        assert isinstance(events[-1], ResponseFinished)
        assert events[-1].status == "cancelled"
        await run_unit(
            adapter, coordinator, 3, 2, voice(NEXT_REPLY_PCM, end_of_turn=True)
        )
        assert events[-1].status == "completed"
    finally:
        await adapter.close()


@pytest.mark.asyncio
async def test_buffered_chunked_audio_commits_at_input_done() -> None:
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator, stream_decode_chunks=True)
    try:
        coordinator.append_started.clear()
        processing = asyncio.create_task(adapter.process(unit(0)))
        await asyncio.wait_for(coordinator.append_started.wait(), timeout=5)
        coordinator.voice(0, 1, {**voice(HEARD_PCM), "is_partial_unit": True})
        coordinator.voice(0, 1, {**voice(TAIL_PCM), "is_partial_unit": True})
        coordinator.voice(0, 1, voice(b""))
        await asyncio.sleep(0)
        assert not processing.done()
        assert events == []
        coordinator.done(0)
        await asyncio.wait_for(processing, timeout=5)
        assert [event.pcm for event in events if isinstance(event, AudioDelta)] == [
            HEARD_PCM,
            TAIL_PCM,
        ]
        await adapter.cancel()
        assert coordinator.controlled == [interrupt_of_turn_1(0)]
    finally:
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "end",
    ["failure", "raw_chunk_budget", "raw_byte_budget", "event_budget", "disconnect"],
)
async def test_buffered_chunked_failed_unit_does_not_release_audio(end: str) -> None:
    coordinator = VoiceCoordinator()
    limits = {
        "raw_chunk_budget": SessionLimits(max_output_chunks=1),
        "raw_byte_budget": SessionLimits(max_output_bytes=1),
        "event_budget": SessionLimits(max_output_chunks=2),
    }.get(end)
    adapter, events = await open_adapter(
        coordinator, stream_decode_chunks=True, limits=limits
    )
    try:
        processing = asyncio.create_task(adapter.process(unit(0)))
        await asyncio.wait_for(coordinator.append_started.wait(), timeout=5)
        coordinator.voice(0, 1, {**voice(TAIL_PCM), "is_partial_unit": True})
        await asyncio.sleep(0)
        assert events == []
        if end == "failure":
            coordinator.fail(RuntimeError("speech failed"))
            with pytest.raises(RuntimeError, match="speech failed"):
                await asyncio.wait_for(processing, timeout=5)
        elif end == "disconnect":
            await adapter.close()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(processing, timeout=5)
        else:
            if end != "raw_byte_budget":
                coordinator.voice(0, 1, voice(TAIL_PCM))
                coordinator.done(0)
            else:
                pass
            with pytest.raises(OutputBudgetError, match="output budget"):
                await asyncio.wait_for(processing, timeout=5)
        assert events == []
    finally:
        if not coordinator.closed.is_set():
            await adapter.close()
        else:
            pass


@pytest.mark.asyncio
async def test_partial_audio_preserves_final_delegate_call() -> None:
    coordinator = VoiceCoordinator()
    audio_received = asyncio.Event()
    adapter, events = await open_adapter(
        coordinator, deliver_partial_audio=True, output_received=audio_received
    )
    try:
        processing = asyncio.create_task(adapter.process(unit(0)))
        await asyncio.sleep(0)
        coordinator.voice(0, 1, {**voice(HEARD_PCM), "is_partial_unit": True})
        await asyncio.wait_for(audio_received.wait(), timeout=5)
        assert events == [
            ResponseStarted(FIRST_RESPONSE),
            AudioDelta(FIRST_RESPONSE, FIRST_ITEM, HEARD_PCM),
        ]
        assert not processing.done()
        coordinator.voice(0, 1, voice(b"", delegates=(TASK,)))
        coordinator.done(0)
        await asyncio.wait_for(processing, timeout=5)
        assert [
            event.call_id for event in events if isinstance(event, FunctionCallFinished)
        ] == [CALL_ID]
        await adapter.answer_call(CALL_ID, "Sunny.")
        await adapter.cancel()
        assert coordinator.controlled == [
            answer_of(CALL_ID, "Sunny."),
            interrupt_of_turn_1(0),
        ]
    finally:
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "end", ["failure", "event_budget", "byte_budget", "disconnect"]
)
async def test_partial_audio_does_not_complete_failed_or_closed_unit(end: str) -> None:
    coordinator = VoiceCoordinator()
    audio_received = asyncio.Event()
    limits = {
        "event_budget": SessionLimits(max_output_chunks=2),
        "byte_budget": SessionLimits(
            max_output_bytes=sum(
                len(repr(event).encode())
                for event in (
                    ResponseStarted(FIRST_RESPONSE),
                    AudioDelta(FIRST_RESPONSE, FIRST_ITEM, TAIL_PCM),
                )
            )
        ),
    }.get(end)
    adapter, events = await open_adapter(
        coordinator,
        deliver_partial_audio=True,
        output_received=audio_received,
        limits=limits,
    )
    try:
        processing = asyncio.create_task(adapter.process(unit(0)))
        await asyncio.sleep(0)
        coordinator.voice(0, 1, {**voice(TAIL_PCM), "is_partial_unit": True})
        await asyncio.wait_for(audio_received.wait(), timeout=5)
        assert not processing.done()
        if end == "failure":
            coordinator.fail(RuntimeError("speech failed"))
            with pytest.raises(RuntimeError, match="speech failed"):
                await asyncio.wait_for(processing, timeout=5)
        elif end == "disconnect":
            await adapter.close()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(processing, timeout=5)
        else:
            coordinator.voice(0, 1, voice(TAIL_PCM))
            coordinator.done(0)
            with pytest.raises(OutputBudgetError, match="output budget"):
                await asyncio.wait_for(processing, timeout=5)
        assert events == [
            ResponseStarted(FIRST_RESPONSE),
            AudioDelta(FIRST_RESPONSE, FIRST_ITEM, TAIL_PCM),
        ]
    finally:
        if not coordinator.closed.is_set():
            await adapter.close()
        else:
            pass


def test_deployment_sampling_reads_checkpoint_generation_config_when_enabled(
    tmp_path,
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "generation_config.json").write_text(
        json.dumps({"do_sample": True, "temperature": 0.6, "top_k": 20, "top_p": 0.95})
    )

    def params_for(config: MiniCPMODuplexPipelineConfig) -> dict[str, object]:
        adapter = build_realtime_deployment(Mock(), config).adapter_factory()
        return adapter.request_builder({"sglang": {}}).params

    off = params_for(MiniCPMODuplexPipelineConfig(model_path=str(model_dir)))
    assert off["temperature"] == 0.7
    assert off["top_p"] == 0.8
    assert off["greedy"] is False

    on = params_for(
        MiniCPMODuplexPipelineConfig(
            model_path=str(model_dir), sampling_from_generation_config=True
        )
    )
    assert on["temperature"] == 0.6
    assert on["top_p"] == 0.95
    assert on["top_k"] == 20
    assert on["greedy"] is False
    assert on["listen_prob_scale"] == 1.0

    explicit = params_for(
        MiniCPMODuplexPipelineConfig(
            model_path=str(model_dir),
            sampling_from_generation_config=True,
            sampling=MiniCPMODuplexSampling(temperature=0.2),
        )
    )
    assert explicit["temperature"] == 0.2
    assert explicit["top_p"] == 0.95

    session = build_realtime_deployment(
        Mock(),
        MiniCPMODuplexPipelineConfig(
            model_path=str(model_dir), sampling_from_generation_config=True
        ),
    ).adapter_factory()
    assert (
        session.request_builder({"sglang": {"sampling": {"temperature": 0.3}}}).params[
            "temperature"
        ]
        == 0.3
    )
