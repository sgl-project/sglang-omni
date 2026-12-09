# SPDX-License-Identifier: Apache-2.0
"""Prometheus collectors and the /metrics scrape for generated speech responses."""

import time
from dataclasses import dataclass

from fastapi import FastAPI
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
    multiprocess,
    values,
)
from starlette.responses import Response

CONTINUITY_THRESHOLDS_MS = (50, 100, 200)
LATENCY_BUCKETS_S = (0.05, 0.1, 0.25, 0.5, 0.8, 1, 2.5, 5, 10, 30, 60, 120, 300)
FAST_BUCKETS_S = (
    0.001,
    0.0025,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1,
    2.5,
    5,
    10,
    30,
    60,
)
RTF_BUCKETS = (0.1, 0.2, 0.5, 0.75, 0.8, 1, 1.25, 1.5, 2, 3, 5, 10)
ORPHANED_STATE_TTL_NS = 3_600_000_000_000


@dataclass(kw_only=True)
class AudioStreamState:
    last_chunk_at_ns: int
    duration_s: float
    buffered_audio_s: float
    chunk_count: int = 1
    max_buffer_underrun_s: float = 0.0


class AudioMetrics:
    """Aggregate audio response timing and continuity."""

    def __init__(self, registry: CollectorRegistry | None) -> None:
        self.time_to_first_audio: Histogram = Histogram(
            "sglang_omni:audio_ttfp_seconds",
            "Time from HTTP request arrival to first successful streamed audio payload send.",
            buckets=LATENCY_BUCKETS_S,
            registry=registry,
        )
        self.real_time_factor: Histogram = Histogram(
            "sglang_omni:audio_rtf",
            "HTTP request elapsed time divided by delivered audio duration.",
            buckets=RTF_BUCKETS,
            registry=registry,
        )
        self.end_to_end_latency: Histogram = Histogram(
            "sglang_omni:audio_e2e_latency_seconds",
            "Time from HTTP request arrival to final successful audio response send.",
            buckets=LATENCY_BUCKETS_S,
            registry=registry,
        )
        self.audio_duration: Histogram = Histogram(
            "sglang_omni:audio_duration_seconds",
            "Generated audio duration.",
            buckets=LATENCY_BUCKETS_S,
            registry=registry,
        )
        self.chunk_interval: Histogram = Histogram(
            "sglang_omni:audio_chunk_interval_seconds",
            "Wall time between consecutive audio chunks.",
            buckets=FAST_BUCKETS_S,
            registry=registry,
        )
        self.buffer_underrun: Histogram = Histogram(
            "sglang_omni:audio_playback_underrun_seconds",
            "Largest estimated playback buffer underrun per completed multi-chunk audio stream.",
            buckets=FAST_BUCKETS_S,
            registry=registry,
        )
        self.continuous_streams: Counter = Counter(
            "sglang_omni:audio_continuity_ok_total",
            "Completed multi-chunk audio streams without an underrun beyond the threshold.",
            ["threshold_ms"],
            registry=registry,
        )
        self.response_started_at_ns: dict[str, int] = {}
        self.streams: dict[str, AudioStreamState] = {}

    def start(self, request_id: str, started_at_ns: int) -> None:
        self.response_started_at_ns[request_id] = started_at_ns

    def abort(self, request_id: str) -> None:
        self.response_started_at_ns.pop(request_id, None)
        self.streams.pop(request_id, None)

    def chunk(self, request_id: str, sent_at_ns: int, duration_s: float) -> None:
        stream_state = self.streams.get(request_id)
        if stream_state is None:
            self.streams[request_id] = AudioStreamState(
                last_chunk_at_ns=sent_at_ns,
                duration_s=duration_s,
                buffered_audio_s=duration_s,
            )
            started_at_ns = self.response_started_at_ns.get(request_id)
            if started_at_ns is not None:
                self.time_to_first_audio.observe(
                    max(0.0, (sent_at_ns - started_at_ns) / 1e9)
                )
            else:
                pass
        else:
            interval_s = max(0.0, (sent_at_ns - stream_state.last_chunk_at_ns) / 1e9)
            self.chunk_interval.observe(interval_s)
            underrun_s = max(0.0, interval_s - stream_state.buffered_audio_s)
            stream_state.max_buffer_underrun_s = max(
                stream_state.max_buffer_underrun_s, underrun_s
            )
            stream_state.buffered_audio_s = (
                max(0.0, stream_state.buffered_audio_s - interval_s) + duration_s
            )
            stream_state.duration_s += duration_s
            stream_state.chunk_count += 1
            stream_state.last_chunk_at_ns = sent_at_ns

    def finish(
        self,
        request_id: str,
        finished_at_ns: int,
        *,
        audio_duration_s: float | None,
    ) -> None:
        """Record a successful response; streamed chunks override audio_duration_s."""
        started_at_ns = self.response_started_at_ns.pop(request_id, None)
        stream_state = self.streams.pop(request_id, None)
        duration_s = (
            stream_state.duration_s if stream_state is not None else audio_duration_s
        )
        if started_at_ns is not None and duration_s is not None and duration_s > 0:
            elapsed_seconds = max(0.0, (finished_at_ns - started_at_ns) / 1e9)
            self.end_to_end_latency.observe(elapsed_seconds)
            self.audio_duration.observe(duration_s)
            self.real_time_factor.observe(elapsed_seconds / duration_s)
        else:
            pass
        if stream_state is not None and stream_state.chunk_count >= 2:
            self.buffer_underrun.observe(stream_state.max_buffer_underrun_s)
            for threshold_ms in CONTINUITY_THRESHOLDS_MS:
                if stream_state.max_buffer_underrun_s <= threshold_ms / 1000:
                    self.continuous_streams.labels(str(threshold_ms)).inc()
                else:
                    pass
        else:
            pass

    def prune(self, now_ns: int) -> None:
        expired = {
            request_id
            for request_id, started_at_ns in self.response_started_at_ns.items()
            if now_ns - started_at_ns > ORPHANED_STATE_TTL_NS
        }
        expired.update(
            request_id
            for request_id, stream_state in self.streams.items()
            if now_ns - stream_state.last_chunk_at_ns > ORPHANED_STATE_TTL_NS
        )
        for request_id in expired:
            self.abort(request_id)


@dataclass(kw_only=True)
class OmniMetrics:
    """One /metrics scrape over worker samples and Omni audio collectors."""

    registry: CollectorRegistry
    audio: AudioMetrics

    def mount(self, app: FastAPI) -> None:
        @app.get("/metrics", include_in_schema=False)
        async def metrics() -> Response:
            self.audio.prune(time.perf_counter_ns())
            return Response(
                generate_latest(self.registry),
                media_type="text/plain; version=0.0.4; charset=utf-8",
            )


def create_omni_metrics() -> OmniMetrics:
    """Build the scrape after PROMETHEUS_MULTIPROC_DIR is set."""
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    # note (Xin Gao): when this process also runs in multiprocess mode, its samples already reach the scrape through the shared directory.
    is_host_multiprocess = values.ValueClass is not values.MutexValue
    return OmniMetrics(
        registry=registry,
        audio=AudioMetrics(None if is_host_multiprocess else registry),
    )
