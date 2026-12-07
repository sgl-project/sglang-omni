# SPDX-License-Identifier: Apache-2.0
"""Ordering and cancellation of streaming speech prefetch."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator

import numpy as np
import pytest

from sglang_omni.models.streaming_cascade.base import text_chunk
from sglang_omni.models.streaming_cascade.synthesizers import (
    OpenAISpeechSynthesizer,
    OpenAISpeechSynthesizerConfig,
)
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    PCM_F32,
    REPLY_PROGRESS,
    REPLY_SENTENCE,
    control_type,
)


class SpeechService(OpenAISpeechSynthesizer):
    def __init__(
        self,
        *,
        prefetch_next: bool = False,
        min_cjk_clause_chars: int = 0,
        first_cjk_clause_chars: int | None = None,
    ) -> None:
        super().__init__(
            OpenAISpeechSynthesizerConfig(
                base_url="http://speech.test/v1",
                model="test-tts",
                prefetch_next=prefetch_next,
                min_cjk_clause_chars=min_cjk_clause_chars,
                first_cjk_clause_chars=first_cjk_clause_chars,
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


async def cjk_reply_deltas() -> AsyncIterator[TimedChunk]:
    yield text_chunk("从前啊，有只兔子在森林，后来。", 1)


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
async def test_speech_spans_keep_the_short_cjk_opening():
    synthesizer = SpeechService(min_cjk_clause_chars=6, first_cjk_clause_chars=3)
    spans = []
    try:
        async for span in synthesizer.speech_spans(cjk_reply_deltas()):
            spans.append(span)
            if span.audio is not None:
                await span.audio.aclose()
            else:
                pass
    finally:
        await synthesizer.close()
    assert [span.text_end for span in spans] == [4, 12, 15]
