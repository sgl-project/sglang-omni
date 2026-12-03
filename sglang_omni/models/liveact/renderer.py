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
)
from sglang_omni.models.liveact.node import (
    CHUNK_FRAMES,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    FPS,
    LOOKAHEAD_FRAMES,
    render_lead_or_chunk_ms,
)
from sglang_omni.models.liveact.session import ChunkGeometry, SpeechVideoHooks
from sglang_omni.proto.streams import SESSION_INPUT_SAMPLE_RATE_HZ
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
# Note (Junnan Li): A Session's first chunk, a later one and one that updates the memory each compile their own graphs.
WARMUP_CHUNKS = 3


class LiveActRenderer:
    def __init__(self, model: LiveActModel) -> None:
        self.model = model
        self.geometry = GEOMETRY
        self.pool = ThreadPoolExecutor(max_workers=CHUNK_FRAMES)
        # Note (Junnan Li): A thread's first chunk on the GPU pays its setup, so every chunk runs on the one thread the warm-up primed.
        self.device_thread = ThreadPoolExecutor(max_workers=1)
        self.idle_picture = b""

    def frames(self, first_frame: int, speech: np.ndarray) -> np.ndarray:
        with device_guard(self.model.device):
            # Note (Junnan Li): The model's caches hold one Session, whose first chunk is its frame 0.
            return self.model.render(first_frame == 0, speech)

    def encode(self, frame: np.ndarray) -> bytes:
        out = io.BytesIO()
        Image.fromarray(frame).save(out, format="JPEG", quality=JPEG_QUALITY)
        return out.getvalue()

    def render(self, first_frame: int, speech: np.ndarray) -> list[bytes]:
        frames = self.device_thread.submit(self.frames, first_frame, speech).result()
        return list(self.pool.map(self.encode, frames))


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
    input_sample_rate_hz: int = SESSION_INPUT_SAMPLE_RATE_HZ,
) -> SessionScheduler:
    device = torch.device(resolve_device_spec(None, gpu_id))
    with device_guard(device):
        model = LiveActModel(
            device, Image.open(image), width=width, height=height, prompt=prompt
        )
    model.compile()
    renderer = LiveActRenderer(model)
    silence = np.zeros(GEOMETRY.window_samples, dtype=np.float32)
    for index in range(WARMUP_CHUNKS):
        start = time.perf_counter()
        pictures = renderer.render(index * CHUNK_FRAMES, silence)
        logger.info(
            f"liveact warm-up chunk {index}: {(time.perf_counter() - start) * 1000:.1f} ms"
        )
        if index == 0:
            renderer.idle_picture = pictures[0]
        else:
            pass
    return SessionScheduler(
        SpeechVideoHooks(
            renderer,
            speech_sample_rate_hz,
            render_lead_ms=render_lead_or_chunk_ms(render_lead_ms),
            max_output_lead_ms=max_output_lead_ms,
            tail_ms=tail_ms,
            input_sample_rate_hz=input_sample_rate_hz,
        ),
        max_open_sessions=1,
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
    )


__all__ = ["GEOMETRY", "LiveActRenderer", "create_scheduler"]
