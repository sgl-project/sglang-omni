# SPDX-License-Identifier: Apache-2.0
"""The HTTP client of a talking-head worker (examples/speech_avatar_workers/chunk_server.py) and the speech_video stage's scheduler over a pool of them."""

from __future__ import annotations

import struct
import time

import httpx
import numpy as np

from sglang_omni.models.speech_avatar.node import (
    DEFAULT_CHUNK_MS,
    DEFAULT_LOOKAHEAD_MS,
    DEFAULT_VIDEO_FPS,
    DEFAULT_VIDEO_SIZE,
    render_lead_or_chunk_ms,
)
from sglang_omni.models.speech_avatar.session import (
    ChunkGeometry,
    SpeechVideoHooks,
    WorkerUnavailable,
)
from sglang_omni.models.speech_avatar.timeline import PCM16_SCALE, timeline_sample
from sglang_omni.proto.streams import SESSION_INPUT_SAMPLE_RATE_HZ
from sglang_omni.scheduling.session import DEFAULT_MAX_CONCURRENCY, SessionScheduler
from sglang_omni.serve.services import POLL_INTERVAL_S, READY_TIMEOUT_S

RENDER_PATH = "/render"
HEALTH_PATH = "/health"
# Note (Junnan Li): a worker renders one chunk at a time, and its chunk time was measured with one Session; more Sessions per worker are not measured.
DEFAULT_SESSIONS_PER_WORKER = 1
STATE_LENGTH = struct.Struct("<I")


class HttpChunkWorker:
    """One worker service; the Session's state goes with each chunk and its successor comes back first in the body."""

    def __init__(self, client: httpx.Client, info: dict) -> None:
        self.client = client
        self.info = info
        self.geometry = ChunkGeometry(
            fps=info["fps"],
            chunk_frames=info["chunk_frames"],
            context_samples=info["context_samples"],
            lookahead_samples=info["lookahead_samples"],
        )

    def idle_picture(self) -> bytes:
        answer = self.client.get("/idle")
        answer.raise_for_status()
        return answer.content

    def render(self, state: bytes, speech: np.ndarray) -> tuple[bytes, list[bytes]]:
        pcm16 = (
            np.clip(np.round(speech * PCM16_SCALE), -PCM16_SCALE, PCM16_SCALE - 1)
            .astype("<i2")
            .tobytes()
        )
        try:
            answer = self.client.post(
                RENDER_PATH, content=STATE_LENGTH.pack(len(state)) + state + pcm16
            )
        except httpx.TransportError as error:
            raise WorkerUnavailable(
                f"the speech_video worker at {self.client.base_url} failed: {error!r}"
            ) from error
        if answer.status_code >= 500:
            raise WorkerUnavailable(
                f"the speech_video worker at {self.client.base_url} answered {answer.status_code}: {answer.text}"
            )
        else:
            answer.raise_for_status()
        state_length = int(answer.headers["X-State-Length-Bytes"])
        lengths = [
            int(length)
            for length in answer.headers["X-Payload-Lengths"].split(",")
            if length
        ]
        body = answer.content
        if len(body) != state_length + sum(lengths):
            raise WorkerUnavailable(
                f"the speech_video worker at {self.client.base_url} sent {len(body)} bytes, not {state_length + sum(lengths)}"
            )
        else:
            payloads = []
            offset = state_length
        for length in lengths:
            payloads.append(body[offset : offset + length])
            offset += length
        return body[:state_length], payloads

    def is_healthy(self) -> bool:
        return is_healthy(self.client)


def is_healthy(client: httpx.Client) -> bool:
    try:
        return client.get(HEALTH_PATH).status_code == 200
    except httpx.TransportError:
        return False


def connect_workers(
    urls: list[str], *, startup_timeout_s: float = READY_TIMEOUT_S
) -> list[HttpChunkWorker]:
    """The pool's workers once every one has warmed up, waiting for them as long as the launcher waits for a service; they must all render one geometry."""
    clients = [httpx.Client(base_url=url) for url in urls]
    deadline = time.monotonic() + startup_timeout_s
    for url, client in zip(urls, clients):
        while not is_healthy(client):
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"the speech_video worker at {url} was not ready within {startup_timeout_s:g} s"
                )
            else:
                time.sleep(POLL_INTERVAL_S)
    workers = []
    for client in clients:
        answer = client.get("/info")
        answer.raise_for_status()
        workers.append(HttpChunkWorker(client, answer.json()))
    for url, worker in zip(urls, workers):
        if worker.info != workers[0].info:
            raise ValueError(
                f"the speech_video worker at {url} renders {worker.info}, unlike {urls[0]}: {workers[0].info}"
            )
        else:
            pass
    return workers


def create_scheduler(
    *,
    worker_urls: list[str],
    speech_sample_rate_hz: int,
    fps: int = DEFAULT_VIDEO_FPS,
    width: int = DEFAULT_VIDEO_SIZE,
    height: int = DEFAULT_VIDEO_SIZE,
    chunk_ms: float = DEFAULT_CHUNK_MS,
    lookahead_ms: float = DEFAULT_LOOKAHEAD_MS,
    render_lead_ms: float | None = None,
    tail_ms: float = 0.0,
    input_sample_rate_hz: int = SESSION_INPUT_SAMPLE_RATE_HZ,
    sessions_per_worker: int = DEFAULT_SESSIONS_PER_WORKER,
) -> SessionScheduler:
    workers = connect_workers(worker_urls)
    info = workers[0].info
    geometry = workers[0].geometry
    # Note (Junnan Li): the port the stage announced at configuration time must describe the frames the workers render.
    if (
        geometry.fps != fps
        or (info["width"], info["height"]) != (width, height)
        or timeline_sample(chunk_ms) != geometry.chunk_samples
        or timeline_sample(lookahead_ms) != geometry.lookahead_samples
    ):
        raise ValueError(
            f"the speech_video workers render {info['width']}x{info['height']} at {geometry.fps} fps in {geometry.chunk_ms} ms chunks with {geometry.lookahead_ms} ms of look-ahead, but the stage is configured for {width}x{height} at {fps} fps, {chunk_ms} and {lookahead_ms}"
        )
    else:
        pass
    return SessionScheduler(
        SpeechVideoHooks(
            workers,
            geometry,
            speech_sample_rate_hz,
            idle_picture=workers[0].idle_picture(),
            render_lead_ms=render_lead_or_chunk_ms(chunk_ms, render_lead_ms),
            tail_ms=tail_ms,
            input_sample_rate_hz=input_sample_rate_hz,
        ),
        max_open_sessions=len(workers) * sessions_per_worker,
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
    )


__all__ = ["HttpChunkWorker", "connect_workers", "create_scheduler"]
