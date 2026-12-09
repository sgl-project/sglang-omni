# SPDX-License-Identifier: Apache-2.0
"""Generated speech playback metrics on the Omni /metrics scrape."""

import asyncio
import base64
import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry
from starlette.types import Message, Receive, Scope, Send

from sglang_omni.serve.audio_metrics import (
    ORPHANED_STATE_TTL_NS,
    AudioMetrics,
    create_omni_metrics,
)
from sglang_omni.serve.speech_metrics import SpeechMetricsMiddleware

PCM_HEADERS = [
    (b"x-sample-rate", b"24000"),
    (b"x-channels", b"1"),
    (b"x-bit-depth", b"16"),
]
# 4800 bytes of 24 kHz mono 16-bit PCM is 0.1 s of audio.
PCM_CHUNK = bytes(4800)
WAV_HEADER = bytes(44)


def sse_frame(event: dict[str, str], is_named: bool) -> bytes:
    data = f"data: {json.dumps(event)}\n\n"
    return (f"event: {event['type']}\n{data}" if is_named else data).encode()


def sse_delta(audio: bytes, response_format: str, is_named: bool) -> bytes:
    return sse_frame(
        {
            "type": "speech.audio.delta",
            "audio": base64.b64encode(audio).decode("ascii"),
            "response_format": response_format,
        },
        is_named,
    )


@pytest.mark.parametrize("streamed", [False, True])
def test_rtf_covers_complete_request_for_both_response_modes(streamed: bool) -> None:
    """Non-streaming RTF omitted talker work when it measured only the final vocoder stage."""
    registry = CollectorRegistry()
    metrics = AudioMetrics(registry)
    metrics.start("request", 1_000_000_000)
    if streamed:
        metrics.chunk("request", 1_100_000_000, 0.25)
        metrics.chunk("request", 1_200_000_000, 0.25)
    else:
        pass
    metrics.finish("request", 3_000_000_000, audio_duration_s=0.5)
    assert registry.get_sample_value("sglang_omni:audio_rtf_sum") == 4.0
    assert registry.get_sample_value("sglang_omni:audio_rtf_count") == 1


def test_stream_timing_and_continuity() -> None:
    registry = CollectorRegistry()
    metrics = AudioMetrics(registry)
    metrics.start("request-1", 1_000_000_000)
    metrics.chunk("request-1", 1_200_000_000, 0.1)
    metrics.chunk("request-1", 1_350_000_000, 0.1)
    metrics.finish("request-1", 1_400_000_000, audio_duration_s=None)

    assert registry.get_sample_value(
        "sglang_omni:audio_ttfp_seconds_sum"
    ) == pytest.approx(0.2)
    assert registry.get_sample_value(
        "sglang_omni:audio_duration_seconds_sum"
    ) == pytest.approx(0.2)
    assert registry.get_sample_value("sglang_omni:audio_rtf_sum") == pytest.approx(2.0)
    assert registry.get_sample_value(
        "sglang_omni:audio_playback_underrun_seconds_sum"
    ) == pytest.approx(0.05)
    assert (
        registry.get_sample_value(
            "sglang_omni:audio_continuity_ok_total", {"threshold_ms": "100"}
        )
        == 1
    )


@pytest.mark.parametrize(
    ("headers", "bodies", "state", "expected"),
    [
        (
            [(b"content-type", b"audio/pcm"), *PCM_HEADERS],
            [PCM_CHUNK, PCM_CHUNK],
            {"audio_streaming": True},
            {
                "duration_count": 1,
                "duration_sum": 0.2,
                "ttfp_count": 1,
                "continuity_count": 1,
            },
        ),
        (
            [(b"content-type", b"audio/wav"), *PCM_HEADERS],
            [WAV_HEADER, PCM_CHUNK],
            {"audio_streaming": True},
            {"duration_count": 1, "duration_sum": 0.1, "ttfp_count": 1},
        ),
        (
            [(b"content-type", b"text/event-stream"), *PCM_HEADERS],
            [
                sse_delta(b"", "pcm", is_named=False),
                sse_delta(PCM_CHUNK, "pcm", is_named=False),
                sse_frame({"type": "speech.audio.done"}, is_named=False),
            ],
            {"audio_streaming": True},
            {"duration_count": 1, "duration_sum": 0.1, "ttfp_count": 1},
        ),
        (
            [(b"content-type", b"text/event-stream"), *PCM_HEADERS],
            [
                sse_delta(WAV_HEADER, "wav", is_named=True),
                sse_delta(PCM_CHUNK, "wav", is_named=True),
                sse_frame({"type": "speech.audio.done"}, is_named=True),
            ],
            {"audio_streaming": True},
            {"duration_count": 1, "duration_sum": 0.1, "ttfp_count": 1},
        ),
        (
            [(b"content-type", b"text/event-stream"), *PCM_HEADERS],
            [
                sse_delta(PCM_CHUNK, "pcm", is_named=False),
                sse_frame({"type": "error"}, is_named=False),
            ],
            {"audio_streaming": True},
            {"duration_count": 0, "duration_sum": 0, "ttfp_count": 1},
        ),
        (
            [(b"content-type", b"audio/wav")],
            [bytes(10)],
            {"audio_duration_s": 0.5},
            {"duration_count": 1, "duration_sum": 0.5, "ttfp_count": 0},
        ),
        (
            [(b"content-type", b"audio/wav")],
            [WAV_HEADER],
            {"audio_duration_s": 0.0},
            {"duration_count": 0, "duration_sum": 0, "ttfp_count": 0},
        ),
    ],
    ids=[
        "pcm-stream",
        "wav-stream",
        "sse",
        "named-sse-wav",
        "sse-error",
        "non-stream",
        "empty-non-stream",
    ],
)
def test_middleware_measures_speech_responses(
    headers: list[tuple[bytes, bytes]],
    bodies: list[bytes],
    state: dict[str, bool | float],
    expected: dict[str, float],
) -> None:
    """Every speech response shape must count delivered audio, excluding WAV headers and failed SSE streams."""
    registry = CollectorRegistry()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        scope["state"].update(state)
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        for index, body in enumerate(bodies):
            await send(
                {
                    "type": "http.response.body",
                    "body": body,
                    "more_body": index < len(bodies) - 1,
                }
            )

    async def receive() -> Message:
        return {"type": "http.request", "body": b""}

    async def send(message: Message) -> None:
        pass

    asyncio.run(
        SpeechMetricsMiddleware(app, AudioMetrics(registry))(
            {"type": "http", "path": "/v1/audio/speech", "method": "POST"},
            receive,
            send,
        )
    )

    assert (
        registry.get_sample_value("sglang_omni:audio_duration_seconds_count")
        == expected["duration_count"]
    )
    assert registry.get_sample_value(
        "sglang_omni:audio_duration_seconds_sum"
    ) == pytest.approx(expected["duration_sum"])
    assert (
        registry.get_sample_value("sglang_omni:audio_ttfp_seconds_count")
        == expected["ttfp_count"]
    )
    assert registry.get_sample_value(
        "sglang_omni:audio_playback_underrun_seconds_count"
    ) == expected.get("continuity_count", 0)


@pytest.mark.parametrize("failed_payload", [0, 2])
@pytest.mark.parametrize("is_sse", [False, True])
def test_client_disconnect_is_not_a_completed_response(
    failed_payload: int, is_sse: bool
) -> None:
    """A failed first send recorded TTFP, although no audio had left the server."""
    registry = CollectorRegistry()
    payload_count = 0

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        scope["state"]["audio_streaming"] = True
        content_type = b"text/event-stream" if is_sse else b"audio/pcm"
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", content_type), *PCM_HEADERS],
            }
        )
        for index in range(3):
            body = (
                (
                    sse_frame({"type": "speech.audio.done"}, is_named=False)
                    if index == 2
                    else sse_delta(PCM_CHUNK, "pcm", is_named=False)
                )
                if is_sse
                else PCM_CHUNK
            )
            await send(
                {
                    "type": "http.response.body",
                    "body": body,
                    "more_body": index < 2,
                }
            )

    async def receive() -> Message:
        return {"type": "http.request", "body": b""}

    async def send(message: Message) -> None:
        nonlocal payload_count
        if message["type"] == "http.response.body":
            if payload_count == failed_payload:
                raise ConnectionError("client disconnected")
            else:
                payload_count += 1
        else:
            pass

    with pytest.raises(ConnectionError):
        asyncio.run(
            SpeechMetricsMiddleware(app, AudioMetrics(registry))(
                {"type": "http", "path": "/v1/audio/speech", "method": "POST"},
                receive,
                send,
            )
        )

    assert registry.get_sample_value("sglang_omni:audio_duration_seconds_count") == 0
    assert registry.get_sample_value("sglang_omni:audio_ttfp_seconds_count") == (
        1 if failed_payload else 0
    )
    assert registry.get_sample_value(
        "sglang_omni:audio_chunk_interval_seconds_count"
    ) == max(failed_payload - 1, 0)
    assert registry.get_sample_value("sglang_omni:audio_e2e_latency_seconds_count") == 0
    assert registry.get_sample_value("sglang_omni:audio_rtf_count") == 0
    assert (
        registry.get_sample_value("sglang_omni:audio_playback_underrun_seconds_count")
        == 0
    )


@pytest.mark.parametrize("is_sse", [False, True])
def test_send_timing_excludes_response_cleanup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, is_sse: bool
) -> None:
    """Send backpressure was assigned to the next interval and cleanup inflated E2E latency."""
    registry = CollectorRegistry()
    caplog.set_level(logging.INFO, logger="sglang_omni.serve.speech_metrics")
    now_nanoseconds = 1_000_000_000
    send_delays_nanoseconds = iter([200_000_000, 500_000_000, 100_000_000])
    monkeypatch.setattr(
        "sglang_omni.serve.speech_metrics.time.perf_counter_ns",
        lambda: now_nanoseconds,
    )

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        nonlocal now_nanoseconds
        scope["state"].update(
            audio_streaming=True,
        )
        content_type = b"text/event-stream" if is_sse else b"audio/pcm"
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", content_type), *PCM_HEADERS],
            }
        )
        bodies = (
            [
                sse_delta(PCM_CHUNK, "pcm", is_named=False),
                sse_delta(PCM_CHUNK, "pcm", is_named=False),
                sse_frame({"type": "speech.audio.done"}, is_named=False),
            ]
            if is_sse
            else [PCM_CHUNK, PCM_CHUNK, b""]
        )
        for index, body in enumerate(bodies):
            await send(
                {
                    "type": "http.response.body",
                    "body": body,
                    "more_body": index < len(bodies) - 1,
                }
            )
        now_nanoseconds += 5_000_000_000

    async def receive() -> Message:
        return {"type": "http.request", "body": b""}

    async def send(message: Message) -> None:
        nonlocal now_nanoseconds
        if message["type"] == "http.response.body":
            now_nanoseconds += next(send_delays_nanoseconds)
        else:
            pass

    asyncio.run(
        SpeechMetricsMiddleware(app, AudioMetrics(registry))(
            {"type": "http", "path": "/v1/audio/speech", "method": "POST"},
            receive,
            send,
        )
    )
    assert "stream=true status=completed first_chunk_ms=200.00" in caplog.text
    for metric, expected in (
        ("audio_ttfp_seconds", 0.2),
        ("audio_chunk_interval_seconds", 0.5),
        ("audio_e2e_latency_seconds", 0.8),
        ("audio_duration_seconds", 0.2),
        ("audio_playback_underrun_seconds", 0.4),
        ("audio_rtf", 4.0),
    ):
        assert registry.get_sample_value(f"sglang_omni:{metric}_sum") == pytest.approx(
            expected
        )


@pytest.mark.parametrize("chunk_count", [0, 1, 2])
def test_continuity_requires_multiple_audio_chunks(chunk_count: int) -> None:
    """Single-chunk streams inflated continuity rates despite having no chunk boundary."""
    registry = CollectorRegistry()
    metrics = AudioMetrics(registry)
    metrics.start("request", 0)
    for index in range(chunk_count):
        metrics.chunk("request", (index + 1) * 50_000_000, 0.1)
    metrics.finish("request", 200_000_000, audio_duration_s=None)
    assert registry.get_sample_value("sglang_omni:audio_duration_seconds_count") == (
        1 if chunk_count else 0
    )
    assert registry.get_sample_value("sglang_omni:audio_rtf_count") == (
        1 if chunk_count else 0
    )
    assert registry.get_sample_value(
        "sglang_omni:audio_playback_underrun_seconds_count"
    ) == (1 if chunk_count >= 2 else 0)
    for threshold_milliseconds in (50, 100, 200):
        assert registry.get_sample_value(
            "sglang_omni:audio_continuity_ok_total",
            {"threshold_ms": str(threshold_milliseconds)},
        ) == (1 if chunk_count >= 2 else None)


def test_scrape_serves_audio_and_prunes_abandoned_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    omni_metrics = create_omni_metrics()
    app = FastAPI()
    omni_metrics.mount(app)
    omni_metrics.audio.start("completed", 1)
    omni_metrics.audio.finish("completed", 2, audio_duration_s=0.5)
    omni_metrics.audio.start("abandoned", 1)
    omni_metrics.audio.chunk("abandoned", 2, 0.1)
    monkeypatch.setattr(
        "sglang_omni.serve.audio_metrics.time.perf_counter_ns",
        lambda: ORPHANED_STATE_TTL_NS + 3,
    )

    response = TestClient(app).get("/metrics")

    assert response.status_code == 200
    assert "sglang_omni:audio_duration_seconds_sum 0.5" in response.text
    omni_metrics.audio.finish(
        "abandoned", ORPHANED_STATE_TTL_NS + 4, audio_duration_s=None
    )
    assert (
        omni_metrics.registry.get_sample_value(
            "sglang_omni:audio_duration_seconds_count"
        )
        == 1
    )


def test_multiprocess_host_exports_audio_once(tmp_path: Path) -> None:
    """A server started with PROMETHEUS_MULTIPROC_DIR already set exported each audio family twice, which Prometheus rejects."""
    script = """
from prometheus_client import generate_latest

from sglang_omni.serve.audio_metrics import create_omni_metrics

omni_metrics = create_omni_metrics()
omni_metrics.audio.start("request", 0)
omni_metrics.audio.finish("request", 1, audio_duration_s=0.5)
text = generate_latest(omni_metrics.registry).decode()
assert text.count("# TYPE sglang_omni:audio_duration_seconds histogram") == 1, text
assert "sglang_omni:audio_duration_seconds_sum 0.5" in text, text
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        timeout=60,
        env={"PROMETHEUS_MULTIPROC_DIR": str(tmp_path), "PATH": ""},
    )
