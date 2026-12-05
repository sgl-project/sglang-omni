# SPDX-License-Identifier: Apache-2.0
"""Test Haru admission, first-frame output and audio input through realtime."""

import asyncio
import base64
import io
import wave
from contextlib import aclosing

import pytest

from sglang_omni.client.client import Client
from sglang_omni.models.haru.config import (
    INPUT_FRAME_SAMPLES,
    MAX_REFERENCE_AUDIO_BYTES,
    SAMPLE_RATE_HZ,
    HaruPipelineConfig,
)
from sglang_omni.models.haru.realtime import (
    build_session_request,
    create_realtime_deployment,
)
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.serve.realtime.control import Accepted, Drained, Updated
from sglang_omni.serve.realtime.negotiation import SessionNegotiation
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    ResponseFinished,
    ResponseStarted,
    TextDelta,
)
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.types import ProtocolError
from tests.unit_test.fixtures.session_client import FakeSessionClient

FRAME_PCM = bytes(2 * INPUT_FRAME_SAMPLES)


class HaruSessionClient(FakeSessionClient):
    def __init__(self, delayed_sequence: int | None = None) -> None:
        super().__init__(auto_done=False)
        self.delayed_sequence = delayed_sequence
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
        if chunk.payload or not chunk.eos:
            self.emit(
                "audio",
                "haru",
                {"pcm": FRAME_PCM, "text": "hello" if chunk.seq == 0 else ""},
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


def test_a_session_request_always_carries_its_seed() -> None:
    pipeline_config = HaruPipelineConfig(model_path="Haru-4B")
    drawn = [build_session_request(pipeline_config, {}).params["seed"] for _ in "ab"]
    chosen = build_session_request(
        pipeline_config, {"sglang": {"sampling": {"seed": 7}}}
    ).params["seed"]

    assert all(type(seed) is int and 0 <= seed < 2**63 for seed in drawn)
    assert drawn[0] != drawn[1]
    assert chosen == 7


def reference_patch(data: bytes) -> dict[str, object]:
    return {
        "sglang": {
            "reference_audio": {
                "media_type": "audio/wav",
                "data": base64.b64encode(data).decode("ascii"),
            }
        }
    }


def wav(seconds: int, extra_frames: int = 0) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE_HZ)
        audio.writeframes(bytes((seconds * SAMPLE_RATE_HZ + extra_frames) * 2))
    return output.getvalue()


def haru_negotiation() -> SessionNegotiation:
    deployment = create_realtime_deployment(
        Client(HaruSessionClient()), HaruPipelineConfig(model_path="Haru-4B")
    )
    return SessionNegotiation(
        model="Haru-4B",
        capabilities=deployment.capabilities,
        limits=deployment.limits,
    )


def test_haru_accepts_the_official_180_second_reference() -> None:
    reference = wav(180)
    config, _ = haru_negotiation().negotiate({}, "CREATED", reference_patch(reference))
    request = build_session_request(HaruPipelineConfig(model_path="Haru-4B"), config)

    assert request.inputs == reference
    assert "reference_audio" not in request.params


@pytest.mark.parametrize(
    ("data", "message"),
    [
        pytest.param(wav(180, 1), "at most 180 seconds", id="over_180_seconds"),
        pytest.param(
            bytes(MAX_REFERENCE_AUDIO_BYTES + 1),
            f"exceeds {MAX_REFERENCE_AUDIO_BYTES} bytes",
            id="over_byte_limit",
        ),
    ],
)
def test_haru_rejects_a_reference_over_its_limit(data: bytes, message: str) -> None:
    with pytest.raises(ProtocolError) as error:
        haru_negotiation().negotiate({}, "CREATED", reference_patch(data))

    assert error.value.code == "invalid_request"
    assert error.value.param == "session.sglang.reference_audio.data"
    assert message in str(error.value.__cause__)
