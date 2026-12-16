# SPDX-License-Identifier: Apache-2.0
"""Music benchmark guards for WAV headers, exact samples and missing parity references."""

import hashlib
import io
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
import pytest

import benchmarks.benchmarker.music as benchmark
from benchmarks.benchmarker.music import (
    MusicCase,
    MusicPhase,
    MusicResult,
    audio_stats,
    run_phase,
    summarize,
)


def wav_bytes() -> bytes:
    samples = np.array([[1000, -2000], [3000, -4000]], dtype="<i2")
    output = io.BytesIO()
    with wave.open(output, "wb") as waveform:
        waveform.setnchannels(2)
        waveform.setsampwidth(2)
        waveform.setframerate(32000)
        waveform.writeframes(samples.tobytes())
    return output.getvalue()


def music_case(name: str = "full") -> MusicCase:
    return MusicCase(
        name=name,
        payload={"input": "music", "response_format": "wav"},
        sample_rate_hz=32000,
        channels=2,
        parity_group="song",
    )


def test_first_audio_waits_for_pcm_after_a_header_only_chunk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A WAV header by itself used to be counted as audible output by the old probe."""
    clock = [100.0]
    waveform = wav_bytes()

    class TimedChunks(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            clock[0] = 100.1
            yield waveform[:44]
            clock[0] = 100.4
            yield waveform[44:]

    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: clock[0])
    check_audio = benchmark.audio_stats

    def slow_validation(body: bytes, case: MusicCase) -> benchmark.AudioStats:
        clock[0] += 10.0
        return check_audio(body, case)

    monkeypatch.setattr(benchmark, "audio_stats", slow_validation)
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, stream=TimedChunks())
    )
    with httpx.Client(transport=transport) as client:
        result = run_phase(
            client,
            "http://music.test",
            MusicPhase(
                name="stream", cases=["full"], concurrency=1, repeats=1, warmup=0
            ),
            {"full": music_case()},
            tmp_path,
        )[0]
    assert result.succeeded
    assert result.first_audio_seconds == pytest.approx(0.4)
    assert result.latency_seconds == pytest.approx(0.4)
    assert result.round_elapsed_seconds == pytest.approx(0.4)
    assert result.chunk_audio_bytes == [8]
    assert result.audio is not None
    assert result.audio.pcm_sha256 == hashlib.sha256(waveform[44:]).hexdigest()


@pytest.mark.parametrize("mismatch", ["channels", "duration"])
def test_audio_geometry_and_exact_duration_are_checked(
    mismatch: Literal["channels", "duration"]
) -> None:
    case = music_case()
    if mismatch == "channels":
        case.channels = 1
    else:
        case.exact_duration_seconds = 1.0
    with pytest.raises(ValueError):
        audio_stats(wav_bytes(), case)


def test_pcm_error_text_is_not_reported_as_generated_audio() -> None:
    case = music_case()
    case.audio_format = "pcm"
    with pytest.raises(ValueError, match="placeholder"):
        audio_stats(b'{"error":"backend unavailable"} ', case)


def test_parity_cannot_pass_without_its_reference_case() -> None:
    streamed, full = music_case("stream"), music_case("full")
    result = MusicResult(
        phase="stream",
        repeat=0,
        case="stream",
        succeeded=True,
        latency_seconds=0.1,
        round_elapsed_seconds=0.1,
        first_audio_seconds=0.1,
        audio=audio_stats(wav_bytes(), streamed),
    )
    summary = summarize([result], {"stream": streamed, "full": full})
    assert not summary.passed
    assert not summary.parity["song"].passed
