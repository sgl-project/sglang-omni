# SPDX-License-Identifier: Apache-2.0
"""Ordering and cancellation of streaming speech prefetch."""

import asyncio
import base64
import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager

import httpx
import numpy as np
import pytest

from sglang_omni.models.streaming_cascade import synthesizers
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
    REPLY_TRACE,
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


class GatedPCMStream(httpx.AsyncByteStream):
    def __init__(self, first: int, *, hold_head: bool = False) -> None:
        self.first = first
        self.allow_head = asyncio.Event()
        self.reading_head = asyncio.Event()
        self.reading_tail = asyncio.Event()
        self.allow_tail = asyncio.Event()
        self.closed = asyncio.Event()
        self.sent_first = False
        if not hold_head:
            self.allow_head.set()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.reading_head.set()
        await self.allow_head.wait()
        self.sent_first = True
        yield np.full(4, self.first, dtype="<i2").tobytes()
        self.reading_tail.set()
        await self.allow_tail.wait()
        yield np.full(3, self.first + 1000, dtype="<i2").tobytes()

    async def aclose(self) -> None:
        self.closed.set()


class TimedSpeechService:
    def __init__(self) -> None:
        self.streams = {
            "First.": GatedPCMStream(1000, hold_head=True),
            "Second.": GatedPCMStream(3000),
            "Third.": GatedPCMStream(5000),
        }
        self.aligning = {sentence: asyncio.Event() for sentence in self.streams}
        self.allow_align = {sentence: asyncio.Event() for sentence in self.streams}
        self.aligned = {sentence: asyncio.Event() for sentence in self.streams}
        self.alignment_cancelled: set[str] = set()
        self.request_tasks: dict[str, asyncio.Task] = {}

    def speech(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/audio/speech"
        sentence = json.loads(request.content)["input"]
        if sentence == "Second.":
            assert self.streams["First."].sent_first
        task = asyncio.current_task()
        assert task is not None
        self.request_tasks[sentence] = task
        return httpx.Response(
            200,
            headers={"X-Sample-Rate": str(SPEECH_SAMPLE_RATE_HZ)},
            stream=self.streams[sentence],
        )

    async def align(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/align"
        body = json.loads(request.content)
        sentence = body["text"]
        stream = self.streams[sentence]
        assert stream.closed.is_set()
        assert body["sample_rate_hz"] == SPEECH_SAMPLE_RATE_HZ
        # Speech PCM16 is decoded to floats and then requantized for alignment.
        samples = np.frombuffer(base64.b64decode(body["audio"]), dtype="<i2")
        np.testing.assert_allclose(
            samples, [stream.first] * 4 + [stream.first + 1000] * 3, rtol=0, atol=1
        )
        self.aligning[sentence].set()
        try:
            await self.allow_align[sentence].wait()
        except asyncio.CancelledError:
            self.alignment_cancelled.add(sentence)
            raise
        self.aligned[sentence].set()
        return httpx.Response(
            200,
            json={
                "boundaries": [
                    {
                        "text_start_chars": 0,
                        "text_end_chars": len(sentence) - 1,
                        "audio_start_samples": 1,
                        "audio_end_samples": 5,
                    }
                ]
            },
        )


@asynccontextmanager
async def timed_prefetch_reply(*, startup_reserve_ms: int = 0):
    service = TimedSpeechService()
    synthesizer = OpenAISpeechSynthesizer(
        OpenAISpeechSynthesizerConfig(
            base_url="http://speech.test/v1",
            model="test-tts",
            prefetch_next=True,
            timing_alignment_url="http://alignment.test",
            sentence_pause_ms=0,
        )
    )
    await synthesizer.client.aclose()
    await synthesizer.alignment_client.aclose()
    synthesizer.config.timing_startup_reserve_ms = startup_reserve_ms
    synthesizer.client = httpx.AsyncClient(
        transport=httpx.MockTransport(service.speech)
    )
    synthesizer.alignment_client = httpx.AsyncClient(
        transport=httpx.MockTransport(service.align)
    )
    outputs: list[TimedChunk] = []
    reply = asyncio.create_task(
        synthesizer.speak_reply(reply_deltas(), 1, outputs.append)
    )
    try:
        yield service, outputs, reply
    finally:
        reply.cancel()
        await asyncio.gather(reply, return_exceptions=True)
        await synthesizer.close()


@pytest.mark.asyncio
async def test_short_opening_waits_for_prefetch_up_to_the_reserve():
    async with timed_prefetch_reply(startup_reserve_ms=1000) as (
        service,
        outputs,
        reply,
    ):
        first = service.streams["First."]
        second = service.streams["Second."]
        first.allow_head.set()
        first.allow_tail.set()
        service.allow_align["First."].set()
        await asyncio.wait_for(service.aligned["First."].wait(), timeout=1)
        await asyncio.wait_for(second.reading_tail.wait(), timeout=1)
        assert [control_type(chunk) for chunk in outputs] == [REPLY_SENTENCE]

        second.allow_tail.set()
        service.allow_align["Second."].set()
        service.streams["Third."].allow_tail.set()
        service.allow_align["Third."].set()
        await asyncio.wait_for(reply, timeout=1)
        assert audio(outputs) == [
            value / 32768 for value in (1000, 2000, 3000, 4000, 5000, 6000)
        ]


@pytest.mark.asyncio
async def test_timed_prefetch_aligns_the_next_span_before_emitting_current_pcm():
    async with timed_prefetch_reply() as (service, outputs, reply):
        first = service.streams["First."]
        second = service.streams["Second."]
        await asyncio.wait_for(first.reading_head.wait(), timeout=1)
        assert set(service.request_tasks) == {"First."}
        first.allow_head.set()
        await asyncio.wait_for(first.reading_tail.wait(), timeout=1)
        await asyncio.wait_for(second.reading_tail.wait(), timeout=1)
        second.allow_tail.set()
        await asyncio.wait_for(service.aligning["Second."].wait(), timeout=1)
        first.allow_tail.set()
        await asyncio.wait_for(service.aligning["First."].wait(), timeout=1)
        service.allow_align["Second."].set()
        await asyncio.wait_for(service.aligned["Second."].wait(), timeout=1)
        assert [control_type(chunk) for chunk in outputs] == [REPLY_SENTENCE]
        assert set(service.request_tasks) == {"First.", "Second."}

        service.allow_align["First."].set()
        service.streams["Third."].allow_tail.set()
        service.allow_align["Third."].set()
        await asyncio.wait_for(reply, timeout=1)

    assert [control_type(chunk) or chunk.format for chunk in outputs] == [
        REPLY_SENTENCE,
        REPLY_WORD_TIMING,
        PCM_F32,
        PCM_F32,
        REPLY_PROGRESS,
    ] * 3
    assert audio(outputs) == [
        value / 32768 for value in (1000, 2000, 3000, 4000, 5000, 6000)
    ]
    words = [
        chunk.payload for chunk in outputs if control_type(chunk) == REPLY_WORD_TIMING
    ]
    assert [(word["text_start"], word["text_end"]) for word in words] == [
        (0, 5),
        (7, 13),
        (15, 20),
    ]
    assert [word["span_text_end"] for word in words] == [6, 14, 21]
    assert [word["audio_start_ms"] for word in words] == pytest.approx(
        [offset * 1000 / SPEECH_SAMPLE_RATE_HZ for offset in (1, 8, 15)]
    )
    assert [word["audio_ms"] for word in words] == pytest.approx(
        [offset * 1000 / SPEECH_SAMPLE_RATE_HZ for offset in (5, 12, 19)]
    )


@pytest.mark.asyncio
async def test_trace_tracks_raw_pcm_alignment_and_emission_for_each_prefetched_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SGLANG_OMNI_CASCADE_TRACE", "1")
    monkeypatch.setattr(synthesizers, "PCM_TRACE_INTERVAL_MS", 0.125)
    async with timed_prefetch_reply() as (service, outputs, reply):
        first = service.streams["First."]
        second = service.streams["Second."]
        await asyncio.wait_for(first.reading_head.wait(), timeout=1)
        first.allow_head.set()
        await asyncio.wait_for(second.reading_tail.wait(), timeout=1)
        second.allow_tail.set()
        service.allow_align["Second."].set()
        await asyncio.wait_for(service.aligned["Second."].wait(), timeout=1)
        assert not audio(outputs)
        first.allow_tail.set()
        service.allow_align["First."].set()
        service.streams["Third."].allow_tail.set()
        service.allow_align["Third."].set()
        await asyncio.wait_for(reply, timeout=1)

    traces = [chunk.payload for chunk in outputs if control_type(chunk) == REPLY_TRACE]
    assert [trace["server_ms"] for trace in traces] == sorted(
        trace["server_ms"] for trace in traces
    )
    for index, text_end in enumerate((6, 14, 21)):
        markers = {
            trace["stage"]: trace
            for trace in traces
            if trace["span_text_end"] == text_end
        }
        assert list(markers) == [
            "speech.span_ready",
            "tts.request",
            "tts.first_pcm",
            "tts.pcm_progress",
            "tts.done",
            "align.start",
            "align.done",
            "tts.emit",
        ]
        assert markers["tts.first_pcm"]["audio_ms"] == pytest.approx(
            4000 / SPEECH_SAMPLE_RATE_HZ
        )
        assert markers["tts.pcm_progress"]["audio_ms"] == pytest.approx(
            7000 / SPEECH_SAMPLE_RATE_HZ
        )
        assert markers["tts.done"]["audio_ms"] == pytest.approx(
            7000 / SPEECH_SAMPLE_RATE_HZ
        )
        assert markers["tts.done"]["leading_quiet_ms"] == 0
        assert markers["tts.done"]["trailing_quiet_ms"] == 0
        assert markers["tts.emit"]["audio_ms"] == pytest.approx(
            index * 7000 / SPEECH_SAMPLE_RATE_HZ
        )
        assert markers["tts.emit"]["inserted_pause_ms"] == 0
        assert markers["tts.emit"]["audible_start_ms"] == pytest.approx(
            (index * 7 + 1) * 1000 / SPEECH_SAMPLE_RATE_HZ
        )
        assert markers["tts.emit"]["audible_end_ms"] == pytest.approx(
            (index * 7 + 5) * 1000 / SPEECH_SAMPLE_RATE_HZ
        )


class PrefixPCMStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.allow_tail = asyncio.Event()
        self.waiting_tail = asyncio.Event()
        self.closed = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield np.full(11520, 1000, dtype="<i2").tobytes()
        yield np.full(5760, 2000, dtype="<i2").tobytes()
        self.waiting_tail.set()
        await self.allow_tail.wait()
        yield np.full(1920, 3000, dtype="<i2").tobytes()

    async def aclose(self) -> None:
        self.closed.set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario", ["committed", "cancel", "timeout", "unavailable", "missing", "mixed"]
)
async def test_incremental_alignment_streams_pcm_with_or_without_word_times(
    scenario: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SGLANG_OMNI_CASCADE_TRACE", "1")
    stream = PrefixPCMStream()
    early_pcm = asyncio.Event()
    alignment_events: list[str] = []
    requested_text: list[str] = []
    outputs: list[TimedChunk] = []

    def speech(request: httpx.Request) -> httpx.Response:
        requested_text.append(json.loads(request.content)["input"])
        return httpx.Response(
            200, headers={"X-Sample-Rate": str(SPEECH_SAMPLE_RATE_HZ)}, stream=stream
        )

    def align(request: httpx.Request) -> httpx.Response:
        alignment_events.append("request")
        request_json = json.loads(request.content)
        assert request_json["text"] == "甲乙丙。"
        duration_samples = len(base64.b64decode(request_json["audio"])) // 2
        is_final = duration_samples == 19200
        if scenario == "timeout":
            raise httpx.ReadTimeout("alignment timed out", request=request)
        elif scenario == "unavailable" and duration_samples == 17280:
            return httpx.Response(503)
        boundaries = []
        for index, (start_samples, end_samples) in enumerate(
            (
                (0, 960 if is_final else 1920),
                (960 if is_final else 1920, 7600),
                (7600, 7600 if duration_samples == 11520 else duration_samples),
            )
        ):
            boundary = {"text_end_chars": index + 1, "audio_end_samples": end_samples}
            if (
                scenario != "missing"
                and not (scenario == "mixed" and index == 1)
                and (is_final or index != 2)
            ):
                boundary.update(
                    text_start_chars=index, audio_start_samples=start_samples
                )
            boundaries.append(boundary)
        return httpx.Response(200, json={"boundaries": boundaries})

    def emit(chunk: TimedChunk) -> None:
        if control_type(chunk) == REPLY_TRACE:
            if chunk.payload["stage"].startswith("align."):
                alignment_events.append(chunk.payload["stage"])
            return
        outputs.append(chunk)
        if chunk.format == PCM_F32:
            early_pcm.set()
        else:
            pass

    async def deltas() -> AsyncIterator[TimedChunk]:
        yield text_chunk("甲乙丙。", 1)

    synthesizer = OpenAISpeechSynthesizer(
        OpenAISpeechSynthesizerConfig(
            base_url="http://speech.test/v1",
            model="test-tts",
            timing_alignment_url="http://alignment.test",
            whole_sentences=True,
            timing_incremental_alignment=True,
        )
    )
    await synthesizer.client.aclose()
    await synthesizer.alignment_client.aclose()
    synthesizer.client = httpx.AsyncClient(transport=httpx.MockTransport(speech))
    synthesizer.alignment_client = httpx.AsyncClient(
        transport=httpx.MockTransport(align)
    )
    reply = asyncio.create_task(synthesizer.speak_reply(deltas(), 1, emit))
    try:
        await asyncio.wait_for(stream.waiting_tail.wait(), timeout=1)
        await asyncio.wait_for(early_pcm.wait(), timeout=1)
        probe = ["align.start", "request", "align.done"]
        if scenario in ("committed", "cancel"):
            assert alignment_events == probe * 2
            assert [control_type(chunk) or chunk.format for chunk in outputs] == [
                REPLY_SENTENCE,
                REPLY_WORD_TIMING,
                PCM_F32,
            ]
            assert outputs[-2].payload["audio_ms"] == 80
            assert outputs[-1].duration_ms == 80
        else:
            assert outputs[1].format == PCM_F32
            assert outputs[1].duration_ms == 480
        if scenario == "cancel":
            reply.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(reply, timeout=1)
            assert stream.closed.is_set()
            assert not stream.allow_tail.is_set()
            assert len(outputs) == 3
            return
        else:
            stream.allow_tail.set()
        await asyncio.wait_for(reply, timeout=1)
        assert requested_text == ["甲乙丙。"]
        timings = [
            (chunk.payload["text_end"], chunk.payload["audio_ms"])
            for chunk in outputs
            if control_type(chunk) == REPLY_WORD_TIMING
        ]
        if scenario == "committed":
            assert alignment_events == probe * 3
            assert timings == [(1, 80), (2, 7600 / 24), (3, 800)]
            second_word = next(
                chunk
                for chunk in outputs
                if control_type(chunk) == REPLY_WORD_TIMING
                and chunk.payload["text_end"] == 2
            )
            assert second_word.payload["audio_start_ms"] == 80
        else:
            assert alignment_events == probe * (2 if scenario == "unavailable" else 1)
            assert timings == []
        sent_audio_ms = 0.0
        for chunk in outputs:
            if control_type(chunk) == REPLY_WORD_TIMING:
                assert chunk.payload["audio_start_ms"] >= sent_audio_ms
            elif chunk.format == PCM_F32:
                sent_audio_ms += chunk.duration_ms
            else:
                pass
        assert sent_audio_ms == 800
        pcm = np.concatenate(
            [
                np.frombuffer(chunk.payload, dtype="<f4")
                for chunk in outputs
                if chunk.format == PCM_F32
            ]
        )
        np.testing.assert_array_equal(
            pcm * 32768, np.repeat([1000, 2000, 3000], [11520, 5760, 1920])
        )
    finally:
        reply.cancel()
        await asyncio.gather(reply, return_exceptions=True)
        await synthesizer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("aligning", [False, True], ids=["streaming", "aligning"])
async def test_cancel_closes_timed_prefetch_while_streaming_or_aligning(aligning: bool):
    async with timed_prefetch_reply() as (service, outputs, reply):
        service.streams["First."].allow_head.set()
        second = service.streams["Second."]
        await asyncio.wait_for(second.reading_tail.wait(), timeout=1)
        if aligning:
            second.allow_tail.set()
            await asyncio.wait_for(service.aligning["Second."].wait(), timeout=1)

        reply.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(reply, timeout=1)

        assert [control_type(chunk) for chunk in outputs] == [REPLY_SENTENCE]
        assert set(service.request_tasks) == {"First.", "Second."}
        assert all(task.done() for task in service.request_tasks.values())
        assert service.streams["First."].closed.is_set()
        assert second.closed.is_set()
        assert service.alignment_cancelled == ({"Second."} if aligning else set())
