# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from sglang_omni.models.liveact.model import (
    DEFAULT_PROMPT,
    SAMPLE_RATE_HZ,
    WINDOW_FRAMES,
    LiveActModel,
    LiveActState,
)
from sglang_omni.models.liveact.node import (
    CHUNK_FRAMES,
    CHUNK_MS,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    FPS,
    LOOKAHEAD_FRAMES,
    render_lead_or_chunk_ms,
)
from sglang_omni.models.speech_video_common.session import (
    ChunkGeometry,
    ChunkRenderer,
    RendererState,
    SpeechVideoHooks,
)
from sglang_omni.scheduling.session import DEFAULT_MAX_CONCURRENCY, SessionScheduler
from sglang_omni.utils.device import device_guard, resolve_device_spec

logger = logging.getLogger(__name__)

FRAME_SAMPLES = SAMPLE_RATE_HZ // FPS
GEOMETRY = ChunkGeometry(
    fps=FPS,
    chunk_frames=CHUNK_FRAMES,
    context_samples=(WINDOW_FRAMES - CHUNK_FRAMES) * FRAME_SAMPLES,
    lookahead_samples=LOOKAHEAD_FRAMES * FRAME_SAMPLES,
)
JPEG_QUALITY = 80
# Note (Junnan Li): A Session's first chunk runs a block that keeps the memory and its second one that updates it, so the warm-up runs both before the stage is ready.
WARMUP_CHUNKS = 2


class LiveActRenderer(ChunkRenderer):
    def __init__(self, model: LiveActModel) -> None:
        self.model = model
        self.geometry = GEOMETRY
        self.pool = ThreadPoolExecutor(max_workers=CHUNK_FRAMES)
        # Note (Junnan Li): A thread's first chunk on the GPU pays its setup, so every chunk runs on the one thread the warm-up primed.
        self.device_thread = ThreadPoolExecutor(max_workers=1)
        self.idle_picture = b""

    def encode(self, frame: np.ndarray) -> bytes:
        out = io.BytesIO()
        Image.fromarray(frame).save(out, format="JPEG", quality=JPEG_QUALITY)
        return out.getvalue()

    def create_state(self) -> LiveActState:
        return self.model.first_state

    def render(
        self, state: RendererState, speech: np.ndarray
    ) -> tuple[LiveActState, list[bytes]]:
        assert isinstance(state, LiveActState)
        next_state, frames = self.device_thread.submit(
            self.model.render, state, speech
        ).result()
        return next_state, list(self.pool.map(self.encode, frames))


def create_scheduler(
    *,
    image: str,
    speech_sample_rate_hz: int,
    max_output_lead_ms: float,
    gpu_id: int | None = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    prompt: str = DEFAULT_PROMPT,
    render_lead_ms: float | None = None,
    tail_ms: float = 0.0,
) -> SessionScheduler:
    device = torch.device(resolve_device_spec(None, gpu_id))
    with device_guard(device):
        model = LiveActModel(
            device, Image.open(image), width=width, height=height, prompt=prompt
        )
    renderer = LiveActRenderer(model)
    silence = np.zeros(GEOMETRY.window_samples, dtype=np.float32)
    state = renderer.create_state()
    for index in range(WARMUP_CHUNKS):
        start = time.perf_counter()
        state, pictures = renderer.render(state, silence)
        logger.info(
            f"liveact warm-up chunk {index}: {(time.perf_counter() - start) * 1000:.1f} ms"
        )
        if index == 0:
            renderer.idle_picture = pictures[0]
        else:
            pass
    render_lead_ms = render_lead_or_chunk_ms(render_lead_ms)
    return SessionScheduler(
        SpeechVideoHooks(
            renderer,
            speech_sample_rate_hz,
            render_lead_ms=render_lead_ms,
            # Note (Junnan Li): A chunk's frames are due from its first, so it starts rendering its render lead before that one.
            max_output_lead_ms=max(max_output_lead_ms, CHUNK_MS + render_lead_ms),
            tail_ms=tail_ms,
        ),
        max_open_sessions=1,
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
    )


__all__ = ["GEOMETRY", "LiveActRenderer", "create_scheduler"]
