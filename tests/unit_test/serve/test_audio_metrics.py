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
    AudioMetrics,
    AudioResponseState,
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
    response_state = AudioResponseState(started_at_ns=1_000_000_000)
    if streamed:
        metrics.chunk(response_state, 1_100_000_000, 0.25)
        metrics.chunk(response_state, 1_200_000_000, 0.25)
    else:
        pass
    metrics.finish(
        response_state, 3_000_000_000, audio_duration_s=0.5, is_streaming=streamed
    )
    assert (
        registry.get_sample_value(
            "sglang_omni:audio_rtf_sum", {"stream": str(streamed).lower()}
        )
        == 4.0
    )
    assert (
        registry.get_sample_value(
            "sglang_omni:audio_rtf_count", {"stream": str(streamed).lower()}
        )
        == 1
    )


def test_stream_timing_and_continuity() -> None:
    registry = CollectorRegistry()
    metrics = AudioMetrics(registry)
    response_state = AudioResponseState(started_at_ns=1_000_000_000)
    metrics.chunk(response_state, 1_200_000_000, 0.1)
    metrics.chunk(response_state, 1_350_000_000, 0.1)
    metrics.finish(
        response_state, 1_400_000_000, audio_duration_s=None, is_streaming=True
    )

    assert registry.get_sample_value(
        "sglang_omni:audio_ttfp_seconds_sum"
    ) == pytest.approx(0.2)
    assert registry.get_sample_value(
        "sglang_omni:audio_duration_seconds_sum"
    ) == pytest.approx(0.2)
    assert registry.get_sample_value(
        "sglang_omni:audio_rtf_sum", {"stream": "true"}
    ) == pytest.approx(2.0)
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
        *[
            (
                [(b"content-type", b"text/event-stream"), *PCM_HEADERS],
                [
                    sse_delta(bytes(byte_count), "pcm", is_named=False),
                    sse_frame({"type": "speech.audio.done"}, is_named=False),
                ],
                {"audio_streaming": True},
                {
                    "duration_count": 1,
                    "duration_sum": byte_count / 48000,
                    "ttfp_count": 1,
                },
            )
            for byte_count in (4801, 4802)
        ],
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
        "sse-two-padding-bytes",
        "sse-one-padding-byte",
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
    failed_payload: int, is_sse: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed first send recorded TTFP, although no audio had left the server."""
    caplog.set_level(logging.INFO, logger="sglang_omni.serve.speech_metrics")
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

    assert "status=aborted" in caplog.text
    assert "status=completed" not in caplog.text
    assert registry.get_sample_value("sglang_omni:audio_duration_seconds_count") == 0
    assert registry.get_sample_value("sglang_omni:audio_ttfp_seconds_count") == (
        1 if failed_payload else 0
    )
    assert registry.get_sample_value(
        "sglang_omni:audio_chunk_interval_seconds_count"
    ) == max(failed_payload - 1, 0)
    assert (
        registry.get_sample_value(
            "sglang_omni:audio_e2e_latency_seconds_count", {"stream": "true"}
        )
        == 0
    )
    assert (
        registry.get_sample_value("sglang_omni:audio_rtf_count", {"stream": "true"})
        == 0
    )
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
        assert registry.get_sample_value(
            f"sglang_omni:{metric}_sum",
            (
                {"stream": "true"}
                if metric in ("audio_e2e_latency_seconds", "audio_rtf")
                else None
            ),
        ) == pytest.approx(expected)


@pytest.mark.parametrize("chunk_count", [0, 1, 2])
def test_continuity_requires_multiple_audio_chunks(chunk_count: int) -> None:
    """Single-chunk streams inflated continuity rates despite having no chunk boundary."""
    registry = CollectorRegistry()
    metrics = AudioMetrics(registry)
    response_state = AudioResponseState(started_at_ns=0)
    for index in range(chunk_count):
        metrics.chunk(response_state, (index + 1) * 50_000_000, 0.1)
    metrics.finish(
        response_state, 200_000_000, audio_duration_s=None, is_streaming=True
    )
    assert registry.get_sample_value("sglang_omni:audio_duration_seconds_count") == (
        1 if chunk_count else 0
    )
    assert registry.get_sample_value(
        "sglang_omni:audio_rtf_count", {"stream": "true"}
    ) == (1 if chunk_count else 0)
    assert registry.get_sample_value(
        "sglang_omni:audio_playback_underrun_seconds_count"
    ) == (1 if chunk_count >= 2 else 0)
    for threshold_milliseconds in (50, 100, 200):
        assert registry.get_sample_value(
            "sglang_omni:audio_continuity_ok_total",
            {"threshold_ms": str(threshold_milliseconds)},
        ) == (1 if chunk_count >= 2 else 0)


@pytest.mark.parametrize("path", ["/metrics", "/metrics/"])
@pytest.mark.parametrize("openmetrics", [False, True])
def test_scrape_preserves_negotiation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, openmetrics: bool
) -> None:
    """Collectors needed a worker directory during construction, and scrapes lost protocol negotiation."""
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    omni_metrics = create_omni_metrics()
    app = FastAPI()
    omni_metrics.mount(app)
    response_state = AudioResponseState(started_at_ns=1)
    omni_metrics.audio.finish(
        response_state, 2, audio_duration_s=0.5, is_streaming=False
    )
    accept = (
        "application/openmetrics-text; version=1.0.0"
        if openmetrics
        else "text/plain; version=0.0.4"
    )
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    response = TestClient(app).get(
        path,
        headers={"Accept": accept, "Accept-Encoding": "gzip"},
        follow_redirects=False,
    )
    assert response.status_code == 200
    assert response.headers["content-encoding"] == "gzip"
    assert response.headers["content-type"].startswith(
        "application/openmetrics-text" if openmetrics else "text/plain"
    )
    # note (goldenfox2025): prometheus-client 0.27.0 keeps colons in OpenMetrics
    # sample names (#1204), whereas earlier releases rewrote them to underscores.
    expected_lines = (
        {
            "sglang_omni:audio_duration_seconds_sum 0.5",
            "sglang_omni_audio_duration_seconds_sum 0.5",
        }
        if openmetrics
        else {"sglang_omni:audio_duration_seconds_sum 0.5"}
    )
    assert any(line in expected_lines for line in response.text.splitlines())
    assert response.text.endswith("# EOF\n") == openmetrics


def test_metrics_mount_leaves_sibling_routes_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A route registered after the scrape returned Prometheus output instead of its own response."""
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    app = FastAPI()
    create_omni_metrics().mount(app)

    @app.get("/metrics-summary")
    def summary() -> dict[str, int]:
        return {"requests": 3}

    response = TestClient(app).get("/metrics-summary", follow_redirects=False)
    assert response.status_code == 200
    assert response.json() == {"requests": 3}


def test_multiprocess_host_exports_audio_once(tmp_path: Path) -> None:
    """A server started with PROMETHEUS_MULTIPROC_DIR already set exported each audio family twice, which Prometheus rejects."""
    script = """
from prometheus_client import Counter, generate_latest

from sglang_omni.serve.audio_metrics import AudioResponseState, create_omni_metrics

stage_counter = Counter("sglang:stage_requests", "Stage requests", registry=None)
stage_counter.inc(3)
omni_metrics = create_omni_metrics()
response_state = AudioResponseState(started_at_ns=0)
omni_metrics.audio.finish(response_state, 1, audio_duration_s=0.5, is_streaming=False)
text = generate_latest(omni_metrics.registry).decode()
assert "sglang:stage_requests_total 3.0" in text, text
assert text.count("# TYPE sglang_omni:audio_duration_seconds histogram") == 1, text
assert "sglang_omni:audio_duration_seconds_sum 0.5" in text, text
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        timeout=60,
        env={"PROMETHEUS_MULTIPROC_DIR": str(tmp_path), "PATH": ""},
    )


@pytest.mark.parametrize(
    ("headers", "body"),
    [
        ([], sse_delta(PCM_CHUNK, "pcm", False)),
        ([(b"x-sample-rate", b"invalid"), *PCM_HEADERS[1:]], b"data: {}\n\n"),
        ([(b"x-sample-rate", b"0"), *PCM_HEADERS[1:]], b"data: {}\n\n"),
        (PCM_HEADERS, b"data: {invalid\n\n"),
        (PCM_HEADERS, b"data: {}\n\n"),
        (
            PCM_HEADERS,
            b'data: {"type":"speech.audio.delta","audio":[],"response_format":"pcm"}\n\n',
        ),
    ],
)
def test_metrics_parse_failure_does_not_interrupt_response(
    headers: list[tuple[bytes, bytes]], body: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    """Malformed metrics metadata used to kill a response after its first successful send."""
    caplog.set_level(logging.INFO, logger="sglang_omni.serve.speech_metrics")
    registry = CollectorRegistry()
    delivered: list[Message] = []
    messages = [
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"text/event-stream"), *headers],
        },
        {"type": "http.response.body", "body": body, "more_body": True},
        {
            "type": "http.response.body",
            "body": sse_frame({"type": "speech.audio.done"}, False),
            "more_body": False,
        },
    ]

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        scope["state"]["audio_streaming"] = True
        for message in messages:
            await send(message)

    async def receive() -> Message:
        return {"type": "http.request", "body": b""}

    async def send(message: Message) -> None:
        delivered.append(message)

    asyncio.run(
        SpeechMetricsMiddleware(app, AudioMetrics(registry))(
            {"type": "http", "path": "/v1/audio/speech", "method": "POST"},
            receive,
            send,
        )
    )
    assert delivered == messages
    assert caplog.text.count("Skipping speech metrics") == 1
    assert "status=completed" in caplog.text
    assert "status=aborted" not in caplog.text
    assert (
        registry.get_sample_value("sglang_omni:audio_rtf_count", {"stream": "true"})
        == 0
    )


def test_continuity_exports_zero_when_all_streams_stall() -> None:
    """Continuity ratios returned no data when every completed stream exceeded every threshold."""
    registry = CollectorRegistry()
    metrics = AudioMetrics(registry)
    for threshold_ms in (50, 100, 200):
        assert (
            registry.get_sample_value(
                "sglang_omni:audio_continuity_ok_total",
                {"threshold_ms": str(threshold_ms)},
            )
            == 0
        )
    response_state = AudioResponseState(started_at_ns=0)
    metrics.chunk(response_state, 100_000_000, 0.1)
    metrics.chunk(response_state, 1_200_000_000, 0.1)
    metrics.finish(
        response_state, 1_300_000_000, audio_duration_s=None, is_streaming=True
    )
    assert (
        registry.get_sample_value("sglang_omni:audio_playback_underrun_seconds_count")
        == 1
    )
    for threshold_ms in (50, 100, 200):
        assert (
            registry.get_sample_value(
                "sglang_omni:audio_continuity_ok_total",
                {"threshold_ms": str(threshold_ms)},
            )
            == 0
        )
