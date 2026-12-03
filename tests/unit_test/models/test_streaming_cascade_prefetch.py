# SPDX-License-Identifier: Apache-2.0
"""Ordering and cancellation of streaming speech prefetch."""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator

import httpx
import numpy as np
import pytest

from sglang_omni.models.streaming_cascade.base import SPEECH_SAMPLE_RATE_HZ, text_chunk
from sglang_omni.models.streaming_cascade.synthesizers import (
    OpenAISpeechSynthesizer,
    OpenAISpeechSynthesizerConfig,
)
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    PCM_F32,
    REPLY_PROGRESS,
    REPLY_SENTENCE,
    REPLY_WORD_TIMING,
    control_type,
)


class SpeechService(OpenAISpeechSynthesizer):
    def __init__(
        self, *, prefetch_next: bool = False, timing_alignment_url: str = ""
    ) -> None:
        super().__init__(
            OpenAISpeechSynthesizerConfig(
                base_url="http://speech.test/v1",
                model="test-tts",
                prefetch_next=prefetch_next,
                timing_alignment_url=timing_alignment_url,
            )
        )
        self.allow_tail = {
            sentence: asyncio.Event() for sentence in ("First.", "Second.", "Third.")
        }
        self.started = {sentence: asyncio.Event() for sentence in self.allow_tail}
        self.closed: list[str] = []
        self.streamed: list[tuple[str, int]] = []

    async def speak(
        self, sentence: str, language: str | None, style: str | None
    ) -> AsyncGenerator[np.ndarray, None]:
        self.started[sentence].set()
        try:
            for number in (1, 2):
                if number == 2:
                    await self.allow_tail[sentence].wait()
                self.streamed.append((sentence, number))
                value = 10 * list(self.allow_tail).index(sentence) + number
                yield np.array([value], dtype="<f4")
        finally:
            self.closed.append(sentence)


async def reply_deltas() -> AsyncIterator[TimedChunk]:
    yield text_chunk("First. Second. Third.", 1)


def audio(outputs: list[TimedChunk]) -> list[float]:
    return [
        float(np.frombuffer(chunk.payload, dtype="<f4")[0])
        for chunk in outputs
        if chunk.format == PCM_F32
    ]


@pytest.mark.asyncio
async def test_prefetch_warms_one_request_and_emits_audio_in_order():
    synthesizer = SpeechService(prefetch_next=True)
    outputs: list[TimedChunk] = []
    task = asyncio.create_task(
        synthesizer.speak_reply(reply_deltas(), 1, outputs.append)
    )
    try:
        await asyncio.wait_for(synthesizer.started["Second."].wait(), timeout=1)
        # Only the first chunk of the second request was read, and it is
        # withheld until the first request finishes.
        assert synthesizer.streamed == [("First.", 1), ("Second.", 1)]
        assert audio(outputs) == [1]
        assert not synthesizer.started["Third."].is_set()
        synthesizer.allow_tail["First."].set()
        await asyncio.wait_for(synthesizer.started["Third."].wait(), timeout=1)
        assert audio(outputs) == [1, 2, 11]
        synthesizer.allow_tail["Second."].set()
        synthesizer.allow_tail["Third."].set()
        await asyncio.wait_for(task, timeout=1)
        assert audio(outputs) == [1, 2, 11, 12, 21, 22]
        assert [control_type(chunk) for chunk in outputs if control_type(chunk)] == [
            REPLY_SENTENCE,
            REPLY_PROGRESS,
        ] * 3
        assert [
            chunk.payload["text_end"]
            for chunk in outputs
            if control_type(chunk) == REPLY_PROGRESS
        ] == [6, 14, 21]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await synthesizer.close()


@pytest.mark.asyncio
async def test_prefetch_is_disabled_by_default():
    synthesizer = SpeechService()
    outputs: list[TimedChunk] = []
    task = asyncio.create_task(
        synthesizer.speak_reply(reply_deltas(), 1, outputs.append)
    )
    try:
        await asyncio.wait_for(synthesizer.started["First."].wait(), timeout=1)
        assert not synthesizer.started["Second."].is_set()
        for allow_tail in synthesizer.allow_tail.values():
            allow_tail.set()
        await asyncio.wait_for(task, timeout=1)
        assert audio(outputs) == [1, 2, 11, 12, 21, 22]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await synthesizer.close()


@pytest.mark.asyncio
async def test_cancel_closes_the_current_and_warmed_requests():
    synthesizer = SpeechService(prefetch_next=True)
    outputs: list[TimedChunk] = []
    task = asyncio.create_task(
        synthesizer.speak_reply(reply_deltas(), 1, outputs.append)
    )
    try:
        await asyncio.wait_for(synthesizer.started["Second."].wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert set(synthesizer.closed) == {"First.", "Second."}
        assert audio(outputs) == [1]
        assert not synthesizer.started["Third."].is_set()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await synthesizer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_status", [200, 503])
async def test_playback_word_times_use_spoken_text_and_precede_corresponding_pcm(
    worker_status: int,
):
    received_text: list[str] = []

    def align(request: httpx.Request) -> httpx.Response:
        received_text.append(json.loads(request.content)["text"])
        return httpx.Response(
            worker_status,
            json={
                "boundaries": [
                    {
                        "text_start_chars": 0,
                        "text_end_chars": len(received_text[-1]) - 1,
                        "audio_start_samples": 0,
                        "audio_end_samples": 2,
                    }
                ]
            },
        )

    async def formatted_deltas() -> AsyncIterator[TimedChunk]:
        yield text_chunk("😀 **First**. Second.", 1)

    synthesizer = SpeechService(timing_alignment_url="http://align.test")
    await synthesizer.alignment_client.aclose()
    synthesizer.alignment_client = httpx.AsyncClient(
        transport=httpx.MockTransport(align)
    )
    synthesizer.config.sentence_pause_ms = 50
    for allow_tail in synthesizer.allow_tail.values():
        allow_tail.set()
    outputs: list[TimedChunk] = []
    try:
        await synthesizer.speak_reply(formatted_deltas(), 1, outputs.append)
        assert received_text == ["First.", "Second."]
        timings = [
            (index, chunk.payload)
            for index, chunk in enumerate(outputs)
            if control_type(chunk) == REPLY_WORD_TIMING
        ]
        assert audio(outputs) == [1, 2, 0, 11, 12]
        if worker_status == 503:
            assert timings == []
        else:
            first, second = timings
            assert outputs[first[0] + 1].format == PCM_F32
            assert first[1]["text_start"] == 4
            assert first[1]["text_end"] == 9
            assert first[1]["audio_start_ms"] == 0
            assert outputs[second[0] + 1].format == PCM_F32
            assert second[1]["audio_start_ms"] == 50 + 2000 / SPEECH_SAMPLE_RATE_HZ
            assert second[1]["audio_ms"] == 50 + 4000 / SPEECH_SAMPLE_RATE_HZ
    finally:
        await synthesizer.close()
