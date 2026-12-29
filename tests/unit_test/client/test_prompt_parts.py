# SPDX-License-Identifier: Apache-2.0
"""Prompt parts generated in turn reach the caller as one speech result."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import numpy as np
import pytest

from sglang_omni.admission import QueueFullError, StreamBacklogFullError
from sglang_omni.client import Client
from sglang_omni.client.audio import to_numpy
from sglang_omni.client.types import GenerateRequest
from sglang_omni.pipeline import Coordinator
from sglang_omni.proto import CompleteMessage, OmniRequest, StreamMessage
from sglang_omni.serve.speech_streaming import SpeechAudioStream
from sglang_omni.utils.audio_payload import audio_waveform_payload
from tests.unit_test.fixtures.pipeline_fakes import RecordingCoordinatorControlPlane

SAMPLES_PER_PART = 40
PART_LEVELS = {"one": 0.1, "two": 0.2, "three": 0.3}


def waveform_payload(samples: np.ndarray) -> dict[str, object]:
    return {
        **audio_waveform_payload(samples, source_hint="test speech"),
        "sample_rate": 24000,
    }


class PartCoordinator:
    """Speaks each prompt at a level of its own and records what the client runs and aborts."""

    def __init__(self, *, repeats_final_waveform: bool = False) -> None:
        self.repeats_final_waveform = repeats_final_waveform
        self.started: list[tuple[str, object]] = []
        self.running: set[str] = set()
        self.aborted: list[str] = []
        self.hold: asyncio.Event | None = None
        self.refusals_left: dict[str, int] = {}
        self.failing_prompt: str | None = None

    def result(self, request: OmniRequest, *, has_audio: bool) -> dict[str, object]:
        return {
            **(waveform_payload(self.waveform(request)) if has_audio else {}),
            "modality": "audio",
            "finish_reason": "length" if request.inputs == "two" else "stop",
            "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
        }

    @staticmethod
    def waveform(request: OmniRequest) -> np.ndarray:
        return np.full(SAMPLES_PER_PART, PART_LEVELS[request.inputs], dtype=np.float32)

    def admit(self, request: OmniRequest) -> None:
        if self.refusals_left.get(request.inputs, 0) > 0:
            self.refusals_left[request.inputs] -= 1
            raise QueueFullError()
        else:
            pass

    async def submit(self, request_id: str, request: OmniRequest) -> object:
        self.admit(request)
        self.started.append((request_id, request.inputs))
        self.running.add(request_id)
        if self.hold is not None:
            await self.hold.wait()
        else:
            pass
        self.running.discard(request_id)
        return self.result(request, has_audio=True)

    async def stream(
        self, request_id: str, request: OmniRequest
    ) -> AsyncIterator[StreamMessage | CompleteMessage]:
        self.admit(request)
        self.started.append((request_id, request.inputs))
        for samples in np.split(self.waveform(request), 4):
            yield StreamMessage(
                request_id=request_id,
                from_stage="vocoder",
                chunk=waveform_payload(samples),
                modality="audio",
            )
            if request.inputs == self.failing_prompt:
                raise QueueFullError()
            else:
                pass
        yield CompleteMessage(
            request_id=request_id,
            from_stage="vocoder",
            success=True,
            result=self.result(request, has_audio=self.repeats_final_waveform),
        )

    async def abort(self, request_id: str) -> bool:
        if request_id in self.running:
            self.running.discard(request_id)
            self.aborted.append(request_id)
            return True
        else:
            return False


def three_part_request(*, stream: bool) -> GenerateRequest:
    return GenerateRequest(
        prompt="one two three", prompt_parts=["one", "two", "three"], stream=stream
    )


def expected_audio() -> np.ndarray:
    return np.repeat(np.array(list(PART_LEVELS.values())), SAMPLES_PER_PART)


def test_buffered_parts_are_joined_in_order_with_their_usage_summed() -> None:
    coordinator = PartCoordinator()

    speech = asyncio.run(
        Client(coordinator).speech(
            three_part_request(stream=False), request_id="r", response_format="pcm"
        )
    )

    samples = np.frombuffer(speech.audio_bytes, dtype="<i2") / 32768
    np.testing.assert_allclose(samples, expected_audio(), atol=1e-3)
    assert coordinator.started == [
        ("r-0-0", "one"),
        ("r-1-0", "two"),
        ("r-2-0", "three"),
    ]
    assert speech.usage is not None
    assert (speech.usage.prompt_tokens, speech.usage.completion_tokens) == (9, 15)
    assert speech.usage.engine_time_s is None
    assert speech.finish_reason == "length"


@pytest.mark.parametrize("repeats_final_waveform", [False, True])
def test_streamed_parts_reach_the_reader_once(repeats_final_waveform: bool) -> None:
    """A part's final waveform repeats its own chunks; counted against the whole stream, it would drop or repeat audio."""
    coordinator = PartCoordinator(repeats_final_waveform=repeats_final_waveform)
    audio_stream = SpeechAudioStream(output_sample_rate=None, speed=1.0)

    async def read() -> tuple[bytes, list[str | None]]:
        pcm = b""
        finish_reasons = []
        async for chunk in Client(coordinator).generate(
            three_part_request(stream=True), request_id="r"
        ):
            assert chunk.request_id == "r"
            finish_reasons.append(chunk.finish_reason)
            if chunk.audio_data is not None:
                pcm += audio_stream.push(chunk) or b""
            else:
                pass
        return pcm, finish_reasons

    pcm, finish_reasons = asyncio.run(read())

    np.testing.assert_allclose(
        np.frombuffer(pcm, dtype="<i2") / 32768, expected_audio(), atol=1e-3
    )
    assert finish_reasons[-1] == "length"
    assert set(finish_reasons[:-1]) == {None}


def test_cancelled_speech_aborts_the_running_part_and_starts_no_other() -> None:
    """The caller aborts by the request's own id, which no part runs under."""
    coordinator = PartCoordinator()

    async def cancel_first_part() -> None:
        coordinator.hold = asyncio.Event()
        speech = asyncio.create_task(
            Client(coordinator).speech(three_part_request(stream=False), request_id="r")
        )
        while not coordinator.running:
            await asyncio.sleep(0)
        speech.cancel()
        with pytest.raises(asyncio.CancelledError):
            await speech

    asyncio.run(cancel_first_part())

    assert coordinator.started == [("r-0-0", "one")]
    assert coordinator.aborted == ["r-0-0"]


@pytest.mark.parametrize("stream", [False, True])
def test_a_full_queue_delays_a_later_part_and_refuses_the_first(stream: bool) -> None:
    """A later part that was refused failed a request whose speech had already begun."""

    async def spoken_samples(refused_prompt: str) -> int:
        coordinator = PartCoordinator()
        coordinator.refusals_left = {refused_prompt: 3}
        chunks = Client(coordinator).generate(
            three_part_request(stream=stream), request_id="r"
        )
        return sum(
            [
                len(to_numpy(chunk.audio_data))
                async for chunk in chunks
                if chunk.audio_data is not None
            ]
        )

    assert asyncio.run(spoken_samples("two")) == 3 * SAMPLES_PER_PART
    with pytest.raises(QueueFullError):
        asyncio.run(spoken_samples("one"))


def test_a_part_that_fails_after_its_audio_began_is_not_spoken_again() -> None:
    """A later stage can report a full queue after the part's first audio was sent."""
    coordinator = PartCoordinator()
    coordinator.failing_prompt = "two"

    async def read() -> None:
        async for _ in Client(coordinator).generate(
            three_part_request(stream=True), request_id="r"
        ):
            pass

    with pytest.raises(QueueFullError):
        asyncio.run(asyncio.wait_for(read(), 5))
    assert [prompt for _, prompt in coordinator.started] == ["one", "two"]


def test_a_part_ended_for_unread_output_is_not_run_again() -> None:
    """Ended before its first chunk was read, it looked like a refused part and was run again without end."""
    coordinator = Coordinator(
        "inproc://complete",
        "inproc://abort",
        entry_stage="vocoder",
        terminal_stages=["vocoder"],
        max_total_backlog_bytes=10,
    )
    coordinator.control_plane = RecordingCoordinatorControlPlane()
    coordinator.register_stage("vocoder", "inproc://vocoder")
    started: list[str] = []

    async def speak() -> None:
        """Send one chunk per part; that of the second part alone is over the limit."""
        while True:
            for request_id in set(coordinator.stream_backlogs) - set(started):
                started.append(request_id)
                payload_bytes = 4 if len(started) == 1 else 12
                await coordinator.handle_stream(
                    StreamMessage(
                        request_id=request_id,
                        from_stage="vocoder",
                        chunk={
                            "audio_waveform": bytes(payload_bytes),
                            "audio_waveform_shape": [payload_bytes // 4],
                            "audio_waveform_dtype": "float32",
                            "sample_rate": 24000,
                        },
                        modality="audio",
                    )
                )
                if len(started) == 1:
                    await coordinator.handle_completion(
                        CompleteMessage(
                            request_id, "vocoder", True, result={"modality": "audio"}
                        )
                    )
                else:
                    pass
            await asyncio.sleep(0)

    async def read() -> None:
        speaker = asyncio.create_task(speak())
        try:
            async for _ in Client(coordinator).generate(
                three_part_request(stream=True), request_id="r"
            ):
                pass
        finally:
            speaker.cancel()

    with pytest.raises(StreamBacklogFullError):
        asyncio.run(asyncio.wait_for(read(), 5))
    assert started == ["r-0-0", "r-1-0"]
    assert coordinator.requests == {}
