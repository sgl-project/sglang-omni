# SPDX-License-Identifier: Apache-2.0
"""Prometheus collectors and the /metrics scrape for generated speech responses."""

import re
from collections.abc import Iterator
from dataclasses import dataclass

from fastapi import FastAPI
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Histogram,
    make_asgi_app,
    multiprocess,
)
from prometheus_client.metrics_core import Metric
from starlette.routing import Mount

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
RTF_BUCKETS = (0.02, 0.05, 0.1, 0.2, 0.5, 0.75, 0.8, 1, 1.25, 1.5, 2, 3, 5, 10)


@dataclass(kw_only=True)
class AudioStreamState:
    last_chunk_at_ns: int
    duration_s: float
    buffered_audio_s: float
    chunk_count: int = 1
    max_buffer_underrun_s: float = 0.0


@dataclass(kw_only=True)
class AudioResponseState:
    started_at_ns: int
    stream: AudioStreamState | None = None


class AudioMetrics:
    """Aggregate audio response timing and continuity."""

    def __init__(self, registry: CollectorRegistry) -> None:
        self.time_to_first_audio: Histogram = Histogram(
            "sglang_omni:audio_ttfp_seconds",
            "Time from HTTP request arrival to first successful streamed audio payload send.",
            buckets=LATENCY_BUCKETS_S,
            registry=registry,
        )
        self.real_time_factor: Histogram = Histogram(
            "sglang_omni:audio_rtf",
            "HTTP request elapsed time divided by delivered audio duration.",
            labelnames=["stream"],
            buckets=RTF_BUCKETS,
            registry=registry,
        )
        self.end_to_end_latency: Histogram = Histogram(
            "sglang_omni:audio_e2e_latency_seconds",
            "Time from HTTP request arrival to final successful audio response send.",
            labelnames=["stream"],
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
        for stream_label in ("false", "true"):
            self.real_time_factor.labels(stream_label)
            self.end_to_end_latency.labels(stream_label)
        for threshold_ms in CONTINUITY_THRESHOLDS_MS:
            self.continuous_streams.labels(str(threshold_ms))

    def chunk(
        self, response_state: AudioResponseState, sent_at_ns: int, duration_s: float
    ) -> None:
        stream_state = response_state.stream
        if stream_state is None:
            response_state.stream = AudioStreamState(
                last_chunk_at_ns=sent_at_ns,
                duration_s=duration_s,
                buffered_audio_s=duration_s,
            )
            self.time_to_first_audio.observe(
                max(0.0, (sent_at_ns - response_state.started_at_ns) / 1e9)
            )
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
        response_state: AudioResponseState,
        finished_at_ns: int,
        *,
        audio_duration_s: float | None,
        is_streaming: bool,
    ) -> None:
        """Record a successful response; streamed chunks override audio_duration_s."""
        started_at_ns = response_state.started_at_ns
        stream_state = response_state.stream
        duration_s = (
            stream_state.duration_s if stream_state is not None else audio_duration_s
        )
        if duration_s is not None and duration_s > 0:
            elapsed_seconds = max(0.0, (finished_at_ns - started_at_ns) / 1e9)
            self.end_to_end_latency.labels(str(is_streaming).lower()).observe(
                elapsed_seconds
            )
            self.audio_duration.observe(duration_s)
            self.real_time_factor.labels(str(is_streaming).lower()).observe(
                elapsed_seconds / duration_s
            )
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


@dataclass(kw_only=True, eq=False)
class OmniMetrics:
    """One /metrics scrape over worker samples and Omni audio collectors."""

    registry: CollectorRegistry
    audio: AudioMetrics
    audio_registry: CollectorRegistry
    worker_collector: multiprocess.MultiProcessCollector

    def collect(self) -> Iterator[Metric]:
        worker_families = list(self.worker_collector.collect())
        worker_names = {metric.name for metric in worker_families}
        yield from worker_families
        # note (Xin Gao): use shared aggregates when available, otherwise export the host's local audio samples.
        for metric in self.audio_registry.collect():
            if metric.name not in worker_names:
                yield metric
            else:
                pass

    def mount(self, app: FastAPI) -> None:
        route = Mount("/metrics", make_asgi_app(registry=self.registry))
        # note (Xin Gao): accept both scrape paths without Starlette's slash redirect.
        route.path_regex = re.compile("^/metrics(?P<path>.*)$")
        app.routes.append(route)


def create_omni_metrics() -> OmniMetrics:
    """Build the scrape after PROMETHEUS_MULTIPROC_DIR is set."""
    registry = CollectorRegistry()
    audio_registry = CollectorRegistry()
    metrics = OmniMetrics(
        registry=registry,
        audio=AudioMetrics(audio_registry),
        audio_registry=audio_registry,
        worker_collector=multiprocess.MultiProcessCollector(None),
    )
    registry.register(metrics)
    return metrics
