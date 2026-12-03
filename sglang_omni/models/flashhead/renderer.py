# SPDX-License-Identifier: Apache-2.0
# Inference recipe adapted from Soul-AILab/SoulX-FlashHead (Apache-2.0).

from __future__ import annotations

import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from sglang_omni.models.flashhead.model import (
    MOTION_FRAMES,
    SAMPLE_RATE_HZ,
    SEED,
    FlashHeadModel,
    audio_windows,
)
from sglang_omni.models.flashhead.node import (
    DEFAULT_CHUNK_MS,
    FPS,
    render_lead_or_chunk_ms,
)
from sglang_omni.models.flashhead.session import (
    ChunkGeometry,
    FlashHeadState,
    SpeechVideoHooks,
)
from sglang_omni.proto.streams import SESSION_INPUT_SAMPLE_RATE_HZ
from sglang_omni.scheduling.session import DEFAULT_MAX_CONCURRENCY, SessionScheduler
from sglang_omni.utils.device import device_guard, resolve_device_spec

logger = logging.getLogger(__name__)

# Note (Junnan Li): FlashHead's streaming mode encodes the last 8 s of speech for every chunk.
CONTEXT_MS = 8000
JPEG_QUALITY = 80
JPEG_THREADS = 8
WARMUP_CHUNKS = 4


class FlashHeadRenderer:
    def __init__(
        self, model: FlashHeadModel, portrait: Image.Image, geometry: ChunkGeometry
    ) -> None:
        self.model = model
        self.geometry = geometry
        with device_guard(model.device):
            self.portrait, self.reference_latents = model.reference(portrait)
        self.audio_end = geometry.window_samples * FPS // SAMPLE_RATE_HZ
        self.audio_start = self.audio_end - model.frames
        self.pool = ThreadPoolExecutor(max_workers=JPEG_THREADS)
        # Note (Junnan Li): A thread's first chunk on the GPU pays hundreds of ms of setup, so every chunk runs on the one thread the warm-up primed.
        self.device_thread = ThreadPoolExecutor(max_workers=1)
        self.idle_picture = self.encode(
            ((self.portrait[0, :, 0].float() + 1) * 127.5)
            .clamp(0, 255)
            .to(torch.uint8)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )

    def frames(
        self, state: FlashHeadState | None, speech: np.ndarray
    ) -> tuple[FlashHeadState, np.ndarray]:
        model = self.model
        with device_guard(model.device):
            generator = torch.Generator(device=model.device)
            if state is None:
                generator.manual_seed(SEED)
                motion_latents = self.reference_latents[:, :1]
            else:
                generator.set_state(state.generator_state)
                motion_latents = state.motion_latents
            audio = audio_windows(
                model.audio_features(speech), self.audio_start, self.audio_end
            )
            video, motion_latents = model.generate(
                audio, motion_latents, self.reference_latents, self.portrait, generator
            )
            frames = ((video[0].float() + 1) / 2).permute(1, 2, 3, 0).clip(0, 1) * 255
            return (
                FlashHeadState(motion_latents, generator.get_state()),
                frames[MOTION_FRAMES:].to(torch.uint8).cpu().numpy(),
            )

    def encode(self, frame: np.ndarray) -> bytes:
        out = io.BytesIO()
        Image.fromarray(frame).save(out, format="JPEG", quality=JPEG_QUALITY)
        return out.getvalue()

    def render(
        self, state: FlashHeadState | None, speech: np.ndarray
    ) -> tuple[FlashHeadState, list[bytes]]:
        state, frames = self.device_thread.submit(self.frames, state, speech).result()
        return state, list(self.pool.map(self.encode, frames))


def create_scheduler(
    *,
    portrait: str,
    speech_sample_rate_hz: int,
    max_output_lead_ms: float,
    gpu_id: int | None = None,
    chunk_ms: float = DEFAULT_CHUNK_MS,
    render_lead_ms: float | None = None,
    tail_ms: float = 0.0,
    input_sample_rate_hz: int = SESSION_INPUT_SAMPLE_RATE_HZ,
    max_open_sessions: int = 1,
) -> SessionScheduler:
    chunk_frames = round(chunk_ms * FPS / 1000)
    if chunk_frames < 1 or chunk_frames * 1000 / FPS != chunk_ms:
        raise ValueError(
            f"chunk_ms {chunk_ms} is not a whole number of {FPS} fps frames"
        )
    else:
        geometry = ChunkGeometry(
            fps=FPS,
            chunk_frames=chunk_frames,
            context_samples=CONTEXT_MS * SAMPLE_RATE_HZ // 1000
            - chunk_frames * SAMPLE_RATE_HZ // FPS,
            lookahead_samples=0,
        )
    model = FlashHeadModel(
        torch.device(resolve_device_spec(None, gpu_id)), chunk_frames + MOTION_FRAMES
    )
    model.compile()
    renderer = FlashHeadRenderer(model, Image.open(portrait), geometry)
    rng = np.random.default_rng(0)
    state = None
    for index in range(WARMUP_CHUNKS):
        speech = (0.1 * rng.standard_normal(geometry.window_samples)).astype(np.float32)
        start = time.perf_counter()
        state, _ = renderer.render(state, speech)
        logger.info(
            f"flashhead warm-up chunk {index}: {(time.perf_counter() - start) * 1000:.1f} ms"
        )
    return SessionScheduler(
        SpeechVideoHooks(
            renderer,
            speech_sample_rate_hz,
            render_lead_ms=render_lead_or_chunk_ms(chunk_ms, render_lead_ms),
            max_output_lead_ms=max_output_lead_ms,
            tail_ms=tail_ms,
            input_sample_rate_hz=input_sample_rate_hz,
        ),
        max_open_sessions=max_open_sessions,
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
    )


__all__ = ["FlashHeadRenderer", "create_scheduler"]
