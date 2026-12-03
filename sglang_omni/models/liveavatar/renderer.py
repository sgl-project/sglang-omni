# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import logging
import time
from concurrent.futures import Future

import numpy as np
from PIL import Image
from torchvision import transforms

from sglang_omni.models.liveavatar.engine import (
    FPS,
    FRAMES_PER_BLOCK,
    EngineSettings,
    LiveAvatarEngine,
    encode_jpeg,
)
from sglang_omni.models.liveavatar.model import AUDIO_SAMPLE_RATE_HZ
from sglang_omni.models.liveavatar.node import (
    CONTEXT_MS,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    LOOKAHEAD_MS,
    PRIME_CHUNKS,
    RENDER_LEAD_MS,
)
from sglang_omni.models.liveavatar.session import PipelinedVideoHooks
from sglang_omni.models.musetalk.session import ChunkGeometry
from sglang_omni.proto.streams import SESSION_INPUT_SAMPLE_RATE_HZ
from sglang_omni.scheduling.session import DEFAULT_MAX_CONCURRENCY, SessionScheduler

logger = logging.getLogger(__name__)

JPEG_QUALITY = 80
SEED = 420
# Note (Junnan Li): the first warm-up Session is long enough to roll the KV cache and reach the second clip's sink, so every graph compiles before the stage is ready.
WARMUP_BLOCKS = (12, 3)
STARTUP_TIMEOUT_S = 3600.0


def reference_picture(image: str, width: int, height: int) -> np.ndarray:
    picture = Image.open(image).convert("RGB")
    return np.array(
        transforms.CenterCrop((height, width))(
            transforms.Resize(min(height, width))(picture)
        )
    )


class LiveAvatarRenderer:
    def __init__(
        self,
        engine: LiveAvatarEngine,
        settings: EngineSettings,
        geometry: ChunkGeometry,
    ) -> None:
        self.engine = engine
        self.geometry = geometry
        # Note (Junnan Li): one block in the DiT and one in the decoder keep both busy, and more would only wait in line.
        self.depth = 2
        self.idle_picture = encode_jpeg(settings.picture, settings.jpeg_quality)

    def submit(self, new_session: bool, speech: np.ndarray) -> Future:
        return self.engine.submit(new_session, speech)

    def warm_up(self) -> None:
        rng = np.random.default_rng(0)
        for blocks in WARMUP_BLOCKS:
            start = time.perf_counter()
            pending = [
                self.submit(
                    index == 0,
                    (
                        np.zeros(self.geometry.window_samples, np.float32)
                        if index % 2 == 0
                        else 0.1 * rng.standard_normal(self.geometry.window_samples)
                    ).astype(np.float32),
                )
                for index in range(blocks)
            ]
            for future in pending:
                future.result()
            logger.info(
                f"liveavatar warm-up of {blocks} blocks: {time.perf_counter() - start:.1f} s"
            )


def create_scheduler(
    *,
    image: str,
    prompt: str,
    speech_sample_rate_hz: int,
    max_output_lead_ms: float,
    runtime_gpu_ids: list[int],
    gpu_id: int | None = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    render_lead_ms: float = RENDER_LEAD_MS,
    tail_ms: float = 0.0,
    prime_chunks: int = PRIME_CHUNKS,
    input_sample_rate_hz: int = SESSION_INPUT_SAMPLE_RATE_HZ,
) -> SessionScheduler:
    settings = EngineSettings(
        picture=reference_picture(image, width, height),
        prompt=prompt,
        seed=SEED,
        fp8=True,
        compile=True,
        context_samples=round(CONTEXT_MS * AUDIO_SAMPLE_RATE_HZ / 1000),
        lookahead_samples=round(LOOKAHEAD_MS * AUDIO_SAMPLE_RATE_HZ / 1000),
        jpeg_quality=JPEG_QUALITY,
        devices=tuple(runtime_gpu_ids),
    )
    geometry = ChunkGeometry(
        fps=FPS,
        chunk_frames=FRAMES_PER_BLOCK,
        context_samples=settings.context_samples,
        lookahead_samples=settings.lookahead_samples,
    )
    start = time.perf_counter()
    engine = LiveAvatarEngine(settings, STARTUP_TIMEOUT_S)
    logger.info(f"liveavatar loaded in {time.perf_counter() - start:.0f} s")
    renderer = LiveAvatarRenderer(engine, settings, geometry)
    renderer.warm_up()
    return SessionScheduler(
        PipelinedVideoHooks(
            renderer,
            speech_sample_rate_hz,
            prime_chunks=prime_chunks,
            render_lead_ms=render_lead_ms,
            max_output_lead_ms=max_output_lead_ms,
            tail_ms=tail_ms,
            input_sample_rate_hz=input_sample_rate_hz,
        ),
        max_open_sessions=1,
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
    )


__all__ = ["LiveAvatarRenderer", "create_scheduler", "reference_picture"]
