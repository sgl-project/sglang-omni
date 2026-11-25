# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import io
import wave
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import silero_vad

from sglang_omni.audio.vad import (
    VAD_FRAME_SAMPLES,
    VAD_SAMPLE_RATE,
    Emit,
    StreamingVAD,
    VADConfig,
    VADEvent,
    offsets_to_ms,
)
from sglang_omni.serve.realtime.audio_buffer import RealtimeAudioBuffer
from sglang_omni.serve.realtime.events import (
    InputAudioBufferAppend,
    InputAudioBufferClear,
)
from sglang_omni.serve.realtime.session import RealtimeSession

BOUNDARY = [
    "input_audio_buffer.speech_started",
    "input_audio_buffer.speech_stopped",
    "input_audio_buffer.committed",
    "input_audio_buffer.speech_started",
]


def make_pcm(frames: int, amp: int = 0) -> bytes:
    return amp.to_bytes(2, "little", signed=True) * (VAD_FRAME_SAMPLES * frames)


def b64(pcm: bytes) -> str:
    return base64.b64encode(pcm).decode()


def wav_pcm(uri: str) -> bytes:
    with wave.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])), "rb") as wf:
        return wf.readframes(wf.getnframes())


def wav_samples(uri: str) -> int:
    return len(wav_pcm(uri)) // 2


def speechish(frames: int, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    t = np.arange(frames * VAD_FRAME_SAMPLES) / VAD_SAMPLE_RATE
    f0 = 120.0 + 10.0 * np.sin(2 * np.pi * 3 * t)
    x = (
        0.4 * np.sin(2 * np.pi * f0 * t)
        + 0.25 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.15 * np.sin(2 * np.pi * 3 * f0 * t)
        + 0.08 * np.sin(2 * np.pi * 800 * t)
        + 0.05 * rng.normal(0.0, 1.0, t.size)
    )
    x = np.clip(x * (0.5 + 0.5 * np.sin(2 * np.pi * 5 * t)), -1.0, 1.0)
    return (x * 30000).astype(np.int16).tobytes()


class FakeVAD:
    def __init__(self, emits: list[Emit]) -> None:
        self.emits = list(emits)
        self.reset_calls = 0

    def process(self, pcm_bytes: bytes) -> list[Emit]:
        out, self.emits = self.emits, []
        return out

    def reset(self) -> None:
        self.reset_calls += 1


async def empty(*_a: Any, **_k: Any):
    if False:  # pragma: no cover
        yield None


async def stop(session: RealtimeSession) -> None:
    session.closed = True
    if session.queue_drainer is not None and not session.queue_drainer.done():
        session.queue_drainer.cancel()
        await asyncio.gather(session.queue_drainer, return_exceptions=True)


def make_session(
    vad: FakeVAD | None = None,
) -> tuple[RealtimeSession, list[dict[str, Any]], list[tuple[str, str]]]:
    sent: list[dict[str, Any]] = []
    commits: list[tuple[str, str]] = []
    client = MagicMock()
    client.abort = AsyncMock()
    client.completion_stream = MagicMock(side_effect=empty)

    if vad is None:
        session = RealtimeSession(
            MagicMock(), client=client, model_name="m", session_id="s"
        )
    else:
        with patch("sglang_omni.serve.realtime.session.StreamingVAD", return_value=vad):
            session = RealtimeSession(
                MagicMock(), client=client, model_name="m", session_id="s"
            )
        session.vad = vad

    orig_put = session.response_queue.put

    async def put(item: tuple[str, str]) -> None:
        commits.append(item)
        await orig_put(item)

    session.response_queue.put = put  # type: ignore[method-assign]
    session.send = AsyncMock(side_effect=lambda e: sent.append(e))
    return session, sent, commits


async def append(session: RealtimeSession, pcm: bytes) -> None:
    await session.handle_audio_append(
        InputAudioBufferAppend(type="input_audio_buffer.append", audio=b64(pcm))
    )


def by_type(sent: list[dict[str, Any]], typ: str) -> list[dict[str, Any]]:
    return [e for e in sent if e["type"] == typ]


@pytest.mark.asyncio
async def test_adjacent_turn_retains_suffix_and_second_commit():
    stop1 = VAD_FRAME_SAMPLES
    start2 = 4 * VAD_FRAME_SAMPLES
    stop2 = 5 * VAD_FRAME_SAMPLES
    vad = FakeVAD(
        [
            Emit(VADEvent.SPEECH_STARTED, 0),
            Emit(VADEvent.SPEECH_STOPPED, stop1),
            Emit(VADEvent.SPEECH_STARTED, start2),
        ]
    )
    session, sent, commits = make_session(vad)
    second = make_pcm(1, 9000)
    await append(session, make_pcm(1, 12000) + make_pcm(3) + second + make_pcm(1))

    assert [e["type"] for e in sent] == BOUNDARY
    assert vad.reset_calls == 0 and len(commits) == 1
    assert wav_samples(commits[0][1]) == stop1
    assert session.buffer_origin_samples == stop1 and session.vad_origin_samples == 0
    assert second in bytes(session.audio_buffer.buf)

    started, stopped = by_type(sent, BOUNDARY[0]), by_type(sent, BOUNDARY[1])[0]
    assert started[0]["audio_start_ms"] == 0
    assert stopped["audio_end_ms"] == offsets_to_ms(stop1)
    assert started[1]["audio_start_ms"] == offsets_to_ms(start2)
    assert (
        started[0]["audio_start_ms"]
        < stopped["audio_end_ms"]
        < started[1]["audio_start_ms"]
    )

    vad.emits = [Emit(VADEvent.SPEECH_STOPPED, stop2)]
    await append(session, make_pcm(1))
    committed = by_type(sent, BOUNDARY[2])
    assert len(committed) == len(commits) == 2
    assert committed[0]["item_id"] != committed[1]["item_id"]
    assert wav_samples(commits[1][1]) == stop2 - start2
    assert session.buffer_origin_samples == stop2 and vad.reset_calls == 0
    await stop(session)


@pytest.fixture
def deterministic_vad_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep real frame accounting and boundaries; do not classify synthetic tones."""
    monkeypatch.setattr(
        StreamingVAD, "infer", lambda self, frame: float(np.any(frame))
    )


@pytest.mark.asyncio
async def test_silero_silence_threshold_across_appends(deterministic_vad_frames):
    """Silence threshold can accumulate across client appends (network streaming)."""
    first = speechish(5, seed=0)
    second = speechish(5, seed=1)
    session, sent, commits = make_session()
    reset_calls = 0
    orig_reset = session.vad.reset

    def counting_reset() -> None:
        nonlocal reset_calls
        reset_calls += 1
        orig_reset()

    session.vad.reset = counting_reset  # type: ignore[method-assign]

    await append(session, first + make_pcm(15))
    assert [e["type"] for e in sent] == [BOUNDARY[0]]
    assert commits == [] and reset_calls == 0

    await append(session, make_pcm(1) + second)
    assert [e["type"] for e in sent] == BOUNDARY
    assert len(commits) == 1 and reset_calls == 0
    assert session.vad_origin_samples == 0
    assert second in bytes(session.audio_buffer.buf)

    started, stopped = by_type(sent, BOUNDARY[0]), by_type(sent, BOUNDARY[1])[0]
    assert (
        started[0]["audio_start_ms"]
        < stopped["audio_end_ms"]
        < started[1]["audio_start_ms"]
    )

    await append(session, make_pcm(16))
    assert len(commits) == 2 and reset_calls == 0
    assert second in wav_pcm(commits[1][1])
    await stop(session)


def test_vad_streams_share_one_silero_session_but_not_its_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every realtime session loaded its own Silero ONNX session; streams now share one and still score independently."""
    loads = 0
    load_silero_vad = silero_vad.load_silero_vad

    def counting_load(**kwargs: Any) -> Any:
        nonlocal loads
        loads += 1
        return load_silero_vad(**kwargs)

    monkeypatch.setattr(silero_vad, "load_silero_vad", counting_load)
    frames = (
        np.frombuffer(speechish(8), dtype="<i2").astype(np.float32) / 32768.0
    ).reshape(-1, VAD_FRAME_SAMPLES)
    silence = np.zeros(VAD_FRAME_SAMPLES, dtype=np.float32)
    alone, listener, bystander = (StreamingVAD(VADConfig()) for _ in range(3))

    expected = [alone.infer(frame) for frame in frames]
    interleaved = []
    for frame in frames:
        interleaved.append(listener.infer(frame))
        bystander.infer(silence)

    assert loads == 1
    assert max(expected) > 0.5
    assert interleaved == expected


def test_tail_zero_returns_empty_bytes():
    buf = RealtimeAudioBuffer()
    buf.buf.extend(make_pcm(2, 1000))
    assert buf.tail(0) == b""
    assert buf.tail(2) == bytes(buf.buf[-2:])


@pytest.mark.asyncio
async def test_empty_append_does_not_advance_after_partial_commit(
    deterministic_vad_frames,
):
    """Empty append must not re-feed retained suffix through VAD."""
    second = speechish(5, seed=1)
    session, sent, commits = make_session()
    await append(session, speechish(5, seed=0) + make_pcm(16) + second)

    assert [e["type"] for e in sent] == BOUNDARY and len(commits) == 1
    assert not session.audio_buffer.is_empty()
    samples_before = session.vad.samples_consumed
    origin_before = session.buffer_origin_samples
    retained = bytes(session.audio_buffer.buf)

    await append(session, b"")

    assert session.vad.samples_consumed == samples_before
    assert session.buffer_origin_samples == origin_before
    assert bytes(session.audio_buffer.buf) == retained
    assert len(commits) == 1
    await stop(session)


@pytest.mark.asyncio
async def test_clear_resets_vad_timeline():
    vad = FakeVAD([])
    session, sent, _ = make_session(vad)
    session.audio_buffer.append_b64(b64(make_pcm(2, 1000)))
    await session.handle_audio_clear(
        InputAudioBufferClear(type="input_audio_buffer.clear")
    )
    assert session.audio_buffer.is_empty()
    assert (
        session.buffer_origin_samples
        == session.vad_origin_samples
        == 2 * VAD_FRAME_SAMPLES
    )
    assert vad.reset_calls == 1 and sent[-1]["type"] == "input_audio_buffer.cleared"
