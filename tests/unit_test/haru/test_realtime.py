# SPDX-License-Identifier: Apache-2.0
"""Test Haru admission, first-frame output and audio input through realtime."""

import asyncio
from contextlib import aclosing

import pytest

from sglang_omni.client.client import Client
from sglang_omni.models.haru.config import INPUT_FRAME_SAMPLES, HaruPipelineConfig
from sglang_omni.models.haru.realtime import (
    QUIET_FRAME_RMS,
    TURN_END_QUIET_FRAMES,
    HaruOutput,
    build_session_request,
    create_realtime_deployment,
)
from sglang_omni.proto.session import OutputChunk, SessionIdentity, TimedChunk
from sglang_omni.serve.realtime.control import Accepted, Drained, Updated
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    ResponseFinished,
    ResponseStarted,
    TextDelta,
)
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.types import RuntimeLimits
from tests.unit_test.fixtures.session_client import FakeSessionClient

FRAME_PCM = bytes(2 * INPUT_FRAME_SAMPLES)


class HaruSessionClient(FakeSessionClient):
    def __init__(
        self,
        delayed_sequence: int | None = None,
        first_frame_text: str = "hello",
        first_output_sequence: int = 0,
    ) -> None:
        super().__init__(auto_done=False)
        self.delayed_sequence = delayed_sequence
        self.first_frame_text = first_frame_text
        self.first_output_sequence = first_output_sequence
        self.delayed_output = asyncio.Event()

    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> int:
        assert chunk.seq == len(self.appended)
        sequence = await super().append_session(session_identity, chunk)
        if sequence == self.delayed_sequence:
            self.delayed_output.set()
        else:
            self.done(sequence)
        return sequence

    def answer(self, chunk: TimedChunk) -> None:
        if chunk.seq < self.first_output_sequence:
            pass
        elif chunk.payload or not chunk.eos:
            self.emit(
                "audio",
                "haru",
                {
                    "pcm": FRAME_PCM,
                    "text": (
                        self.first_frame_text
                        if chunk.seq == self.first_output_sequence
                        else ""
                    ),
                },
                input_seq=chunk.seq,
            )
        else:
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize("speak_first", [False, True])
async def test_prompt_is_prefilled_before_session_updated(speak_first: bool) -> None:
    coordinator = HaruSessionClient()
    deployment = create_realtime_deployment(
        Client(coordinator), HaruPipelineConfig(model_path="Haru-4B")
    )
    runtime = SessionRuntime(
        "Haru-4B",
        deployment.capabilities,
        deployment.adapter_factory,
        deployment.limits,
    )
    try:
        async with aclosing(runtime.outputs()) as outputs:
            await runtime.update(
                {"sglang": {"sampling": {"speak_first": speak_first}}},
                "initial_update",
            )
            assert isinstance((await anext(outputs)).event, Updated)
            assert coordinator.appended == [
                TimedChunk("audio", 0, 0, 0, b"", format="pcm16")
            ]
            if not speak_first:
                await runtime.append(FRAME_PCM, 0, None, "first_audio")
                assert isinstance((await anext(outputs)).event, Accepted)
            else:
                pass
            async with asyncio.timeout(5):
                assert isinstance((await anext(outputs)).event, ResponseStarted)
                assert isinstance((await anext(outputs)).event, AudioDelta)
                transcript = (await anext(outputs)).event
            assert isinstance(transcript, TextDelta) and transcript.text == "hello"
            if speak_first:
                assert len(coordinator.appended) == 1
            else:
                assert coordinator.appended[1].seq == 1
                assert coordinator.appended[1].payload == FRAME_PCM
    finally:
        await runtime.close("test_finished")


@pytest.mark.asyncio
async def test_opening_prompt_continuation_keeps_following_frames_in_order() -> None:
    coordinator = HaruSessionClient(first_output_sequence=1)
    deployment = create_realtime_deployment(
        Client(coordinator), HaruPipelineConfig(model_path="Haru-4B")
    )
    runtime = SessionRuntime(
        "Haru-4B",
        deployment.capabilities,
        deployment.adapter_factory,
        deployment.limits,
    )
    try:
        async with asyncio.timeout(5), aclosing(runtime.outputs()) as outputs:
            await runtime.update(
                {"sglang": {"sampling": {"speak_first": True}}}, "initial_update"
            )
            assert isinstance((await anext(outputs)).event, Updated)
            assert isinstance((await anext(outputs)).event, ResponseStarted)
            assert isinstance((await anext(outputs)).event, AudioDelta)
            transcript = (await anext(outputs)).event
            assert isinstance(transcript, TextDelta) and transcript.text == "hello"
            assert [chunk.seq for chunk in coordinator.appended] == [0, 1]

            await runtime.append(FRAME_PCM, 0, None, "first_input")
            assert isinstance((await anext(outputs)).event, Accepted)
            event = (await anext(outputs)).event
            if isinstance(event, ResponseStarted):
                event = (await anext(outputs)).event
            else:
                pass
            assert isinstance(event, AudioDelta)
            assert [chunk.seq for chunk in coordinator.appended] == [0, 1, 2]
            assert coordinator.appended[2].payload == FRAME_PCM
    finally:
        await runtime.close("test_finished")


@pytest.mark.asyncio
async def test_cancelling_an_in_flight_frame_only_ends_the_current_reply() -> None:
    coordinator = HaruSessionClient(delayed_sequence=1)
    deployment = create_realtime_deployment(
        Client(coordinator), HaruPipelineConfig(model_path="Haru-4B")
    )
    runtime = SessionRuntime(
        "Haru-4B",
        deployment.capabilities,
        deployment.adapter_factory,
        deployment.limits,
    )
    try:
        async with asyncio.timeout(5), aclosing(runtime.outputs()) as outputs:
            await runtime.update(
                {"sglang": {"sampling": {"speak_first": True}}}, "initial_update"
            )
            assert isinstance((await anext(outputs)).event, Updated)
            first_response = (await anext(outputs)).event
            assert isinstance(first_response, ResponseStarted)
            assert isinstance((await anext(outputs)).event, AudioDelta)
            assert isinstance((await anext(outputs)).event, TextDelta)

            await runtime.append(FRAME_PCM, 0, None, "first_input")
            await coordinator.delayed_output.wait()
            cancel_started = asyncio.Event()

            async def cancel() -> None:
                cancel_started.set()
                await runtime.cancel()

            cancel_task = asyncio.create_task(cancel())
            await cancel_started.wait()
            assert not cancel_task.done()
            coordinator.done(1)
            await cancel_task
            while not isinstance(
                (envelope := await anext(outputs)).event, ResponseFinished
            ):
                assert not isinstance(envelope.event, AudioDelta)
            cancelled = envelope.event
            assert cancelled.response_id == first_response.response_id
            assert cancelled.status == "cancelled"

            await runtime.append(FRAME_PCM, 1, None, "second_input")
            assert isinstance((await anext(outputs)).event, Accepted)
            second_response = (await anext(outputs)).event
            assert isinstance(second_response, ResponseStarted)
            assert second_response.response_id != first_response.response_id
            assert isinstance((await anext(outputs)).event, AudioDelta)

            await runtime.end("input_end")
            completed = None
            while not isinstance((envelope := await anext(outputs)).event, Drained):
                if isinstance(envelope.event, ResponseFinished):
                    completed = envelope.event
                else:
                    pass
            assert completed is not None
            assert completed.response_id == second_response.response_id
            assert (completed.status, completed.reason) == ("completed", "stop")
            assert len(coordinator.opened) == 1
            assert [chunk.seq for chunk in coordinator.appended] == [0, 1, 2, 3]
    finally:
        await runtime.close("test_finished")


@pytest.mark.asyncio
async def test_a_response_past_the_default_text_limit_keeps_the_session_open() -> None:
    """Haru-122B can write text on every frame without going quiet, so the default limit closed the call."""
    text = "x" * (RuntimeLimits().max_history_chars + 1)
    coordinator = HaruSessionClient(first_frame_text=text)
    deployment = create_realtime_deployment(
        Client(coordinator), HaruPipelineConfig(model_path="Haru-4B")
    )
    runtime = SessionRuntime(
        "Haru-4B",
        deployment.capabilities,
        deployment.adapter_factory,
        deployment.limits,
    )
    try:
        async with asyncio.timeout(5), aclosing(runtime.outputs()) as outputs:
            await runtime.update(
                {"sglang": {"sampling": {"speak_first": True}}}, "initial_update"
            )
            assert isinstance((await anext(outputs)).event, Updated)
            assert isinstance((await anext(outputs)).event, ResponseStarted)
            assert isinstance((await anext(outputs)).event, AudioDelta)
            transcript = (await anext(outputs)).event
            assert isinstance(transcript, TextDelta) and transcript.text == text

            await runtime.append(FRAME_PCM, 0, None, "next_input")
            assert isinstance((await anext(outputs)).event, Accepted)
            assert isinstance((await anext(outputs)).event, AudioDelta)
    finally:
        await runtime.close("test_finished")


def test_a_session_request_always_carries_its_seed() -> None:
    pipeline_config = HaruPipelineConfig(model_path="Haru-4B")
    drawn = [
        build_session_request(pipeline_config, {}).params["seed"] for _ in range(2)
    ]
    chosen = build_session_request(
        pipeline_config, {"sglang": {"sampling": {"seed": 7}}}
    ).params["seed"]

    assert all(type(seed) is int and 0 <= seed < 2**63 for seed in drawn)
    assert drawn[0] != drawn[1]
    assert chosen == 7


def test_a_response_ends_once_haru_has_been_quiet_for_2_s_after_speaking() -> None:
    """A call kept one response, so nothing marked where one of Haru's turns ended."""
    haru_output = HaruOutput()
    speech_pcm = (10 * QUIET_FRAME_RMS).to_bytes(2, "little") * INPUT_FRAME_SAMPLES
    quiet_pcm = (QUIET_FRAME_RMS - 1).to_bytes(2, "little") * INPUT_FRAME_SAMPLES
    finished: list[ResponseFinished] = []

    def frame(pcm: bytes, text: str = "") -> list[str]:
        events = haru_output(
            OutputChunk(
                session_identity=SessionIdentity("call"),
                seq=0,
                input_seq=0,
                modality="audio",
                t_start_ms=0.0,
                duration_ms=0.0,
                payload={"pcm": pcm, "text": text},
            )
        )
        finished.extend(
            event for event in events if isinstance(event, ResponseFinished)
        )
        return [type(event).__name__ for event in events]

    # Quiet audio before Haru first speaks does not end the response it opened.
    assert frame(quiet_pcm) == ["ResponseStarted", "AudioDelta"]
    for _ in range(2 * TURN_END_QUIET_FRAMES):
        assert frame(quiet_pcm) == ["AudioDelta"]
    assert frame(speech_pcm, "Hi, how are you?") == ["AudioDelta", "TextDelta"]
    # Speech that outlasts its text, and a pause under 2 s, stay in the turn.
    for _ in range(2 * TURN_END_QUIET_FRAMES):
        assert frame(speech_pcm) == ["AudioDelta"]
    for _ in range(TURN_END_QUIET_FRAMES - 1):
        assert frame(quiet_pcm) == ["AudioDelta"]
    assert frame(speech_pcm) == ["AudioDelta"]
    for _ in range(TURN_END_QUIET_FRAMES - 1):
        assert frame(quiet_pcm) == ["AudioDelta"]
    assert frame(quiet_pcm) == [
        "AudioDelta",
        "TextFinished",
        "AudioFinished",
        "ResponseFinished",
    ]
    assert [(event.status, event.reason, event.text) for event in finished] == [
        ("completed", "pause", "Hi, how are you?")
    ]
    # The next response stays open through quiet audio until Haru speaks again.
    assert frame(quiet_pcm) == ["ResponseStarted", "AudioDelta"]
    for _ in range(2 * TURN_END_QUIET_FRAMES):
        assert frame(quiet_pcm) == ["AudioDelta"]
    assert frame(speech_pcm, "Again.") == ["AudioDelta", "TextDelta"]

    events = haru_output.finish("completed", "stop")
    assert isinstance(events[-1], ResponseFinished)
    assert events[-1].response_id == "call-o1-r1"
    assert events[-1].text == "Again."
