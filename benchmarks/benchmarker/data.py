# SPDX-License-Identifier: Apache-2.0
"""Shared data structures for the benchmark framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, TypedDict

import aiohttp

RequestClass = Literal["non_streaming", "streaming"]

from sglang_omni.admission import QueueFullError


class FinishReason(str, Enum):
    """Why a generation ended; UNKNOWN when the server reported no reason."""

    UNKNOWN = "unknown"
    STOP = "stop"
    LENGTH = "length"


def finish_reason_from_server(value: str | None) -> FinishReason:
    try:
        return FinishReason(value)
    except ValueError:
        # note (Yucheng Hu): absent from servers without the field; other
        # values are engine states this metric does not classify.
        return FinishReason.UNKNOWN


def is_capacity_rejection(http_status: int, body: str) -> bool:
    """True for the replies that mean the server is full: a worker's queue-full 503 or the router's 429."""
    return http_status == 429 or (http_status == 503 and QueueFullError.matches(body))


async def raise_for_status(
    response: aiohttp.ClientResponse, result: RequestResult
) -> None:
    """response.raise_for_status(), after recording the status and whether the server turned the request away at capacity."""
    result.http_status = response.status
    if response.status >= 400:
        result.is_rejected = is_capacity_rejection(
            response.status, await response.text()
        )
    else:
        pass
    response.raise_for_status()


@dataclass
class RequestResult:
    request_id: str = ""
    text: str = ""
    is_success: bool = False
    latency_s: float = 0.0
    audio_duration_s: float = 0.0
    rtf: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    engine_time_s: float = 0.0
    tok_per_s: float = 0.0
    finish_reason: FinishReason = FinishReason.UNKNOWN
    speech_outcome_id: str = ""
    server_worker_id: str = ""
    wav_path: str = ""
    error: str = ""
    # note (wilsonzheng0327): None when no HTTP reply arrived.
    http_status: int | None = None
    # note (wilsonzheng0327): the server turned the request away at capacity, which is not a failure to serve it.
    is_rejected: bool = False
    audio_ttfp_s: float | None = None
    inter_chunk_s: list[float] = field(default_factory=list)
    chunk_audio_duration_s: list[float] = field(default_factory=list)
    max_playback_underrun_s: float | None = None
    text_ttft_s: float | None = None
    audio_chunk_count: int = 0
    first_audio_payload_bytes: int = 0
    # note (luojiaxuan): the client-side slot cap was busy when this request
    # arrived, so its clock started late and it was not open loop.
    waited_for_slot: bool = False
    # note (luojiaxuan): open-loop runs only; how long after its planned
    # arrival the request was actually sent.
    dispatch_lateness_s: float | None = None
    # note (db-ol): fixed duration runs only. Both times are seconds from the start of the measured window, so settle requests have negative times.
    request_class: RequestClass | None = None
    sent_at_s: float | None = None
    finished_at_s: float | None = None


class MixtureWindow(TypedDict):
    """The mixture block of a fixed duration run's speed results."""

    load: str
    non_streaming_clients: int
    streaming_clients: int
    settle_s: float
    duration_s: float
    pool_size: int
    issued_requests: dict[RequestClass, int]
    pool_cycles: dict[RequestClass, float]
    outside_window_requests: dict[RequestClass, int]
    outside_window_failed_requests: dict[RequestClass, int]
    drain_s: float
