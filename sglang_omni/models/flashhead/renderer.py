# SPDX-License-Identifier: Apache-2.0
# Inference recipe adapted from Soul-AILab/SoulX-FlashHead (Apache-2.0).

from __future__ import annotations

import io
import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import torch
from PIL import Image
from torchvision.io import encode_jpeg

from sglang_omni.models.flashhead.model import (
    SAMPLE_RATE_HZ,
    SEED,
    FlashHeadModel,
    audio_windows,
    lab_statistics,
    portrait_tensor,
)
from sglang_omni.models.flashhead.node import (
    AVATAR_SETTINGS,
    CHUNK_FRAMES,
    CHUNK_MS,
    FPS,
    GENERATED_FRAMES,
    MOTION_FRAMES,
    render_lead_or_chunk_ms,
)
from sglang_omni.models.speech_video_common.session import (
    ChunkGeometry,
    ChunkRenderer,
    RendererState,
    SessionSettings,
    SpeechVideoHooks,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto.streams import SESSION_INPUT_SAMPLE_RATE_HZ
from sglang_omni.scheduling.session import DEFAULT_MAX_CONCURRENCY, SessionScheduler
from sglang_omni.utils.device import device_guard, resolve_device_spec

logger = logging.getLogger(__name__)

# Note (Junnan Li): FlashHead's streaming mode encodes the last 8 s of speech for every chunk.
CONTEXT_MS = 8000
JPEG_QUALITY = 80


@dataclass(frozen=True, kw_only=True)
class FlashHeadState(RendererState):
    reference_latents: torch.Tensor
    portrait_colors: tuple[torch.Tensor, torch.Tensor]
    # Note (Junnan Li): The motion latents and the generators after the Session's last chunk.
    motion_latents: torch.Tensor
    noise_generator_state: torch.Tensor
    posterior_generator_state: torch.Tensor


class FlashHeadRenderer(ChunkRenderer):
    avatar_settings = AVATAR_SETTINGS

    def __init__(
        self, model: FlashHeadModel, portrait: Image.Image, geometry: ChunkGeometry
    ) -> None:
        self.model = model
        self.geometry = geometry
        with device_guard(model.device):
            picture, self.first_state = self.encode_portrait(portrait, SEED)
        self.audio_end = geometry.window_samples * FPS // SAMPLE_RATE_HZ
        self.audio_start = self.audio_end - GENERATED_FRAMES
        # Note (Junnan Li): Every chunk runs on the one thread the warm-up primed, as a thread's first chunk on the GPU pays a one-time setup.
        self.device_thread = ThreadPoolExecutor(max_workers=1)
        self.idle_picture = (
            encode_jpeg(
                ((picture[0, :, 0].float() + 1) * 127.5)
                .clamp(0, 255)
                .to(torch.uint8)
                .cpu(),
                quality=JPEG_QUALITY,
            )
            .numpy()
            .tobytes()
        )

    def create_state(self) -> FlashHeadState:
        return self.first_state

    def encode_portrait(
        self, portrait: Image.Image, seed: int
    ) -> tuple[torch.Tensor, FlashHeadState]:
        device = self.model.device
        posterior = torch.Generator(device=device).manual_seed(SEED)
        picture, reference = self.model.reference(portrait, posterior)
        return picture, FlashHeadState(
            reference_latents=reference,
            portrait_colors=lab_statistics(picture),
            motion_latents=reference[:, :1],
            noise_generator_state=torch.Generator(device=device)
            .manual_seed(seed)
            .get_state(),
            posterior_generator_state=posterior.get_state(),
        )

    def idle_picture_for(self, settings: SessionSettings) -> bytes:
        if settings.image is None:
            return self.idle_picture
        else:
            with Image.open(io.BytesIO(settings.image)) as picture:
                pixels = portrait_tensor(picture)[0, :, 0]
            return encode_jpeg(pixels, quality=JPEG_QUALITY).numpy().tobytes()

    def prepare(self, settings: SessionSettings) -> FlashHeadState:
        seed = SEED if settings.seed is None else settings.seed
        with device_guard(self.model.device):
            if settings.image is None:
                noise = torch.Generator(device=self.model.device).manual_seed(seed)
                return replace(
                    self.first_state, noise_generator_state=noise.get_state()
                )
            else:
                with Image.open(io.BytesIO(settings.image)) as picture:
                    _, state = self.encode_portrait(picture, seed)
                return state

    def prepare_state(self, settings: SessionSettings) -> Future[RendererState]:
        if settings.image is None and settings.seed is None:
            return super().prepare_state(settings)
        else:
            return self.device_thread.submit(self.prepare, settings)

    def draw(
        self, state: FlashHeadState, speech: np.ndarray
    ) -> tuple[FlashHeadState, list[bytes]]:
        model = self.model
        with device_guard(model.device):
            noise_generator = torch.Generator(device=model.device)
            noise_generator.set_state(state.noise_generator_state)
            posterior_generator = torch.Generator(device=model.device)
            posterior_generator.set_state(state.posterior_generator_state)
            audio = audio_windows(
                model.audio_features(speech), self.audio_start, self.audio_end
            )
            video, motion_latents = model.generate(
                audio,
                state.motion_latents,
                state.reference_latents,
                state.portrait_colors,
                noise_generator,
                posterior_generator,
            )
            frames = ((video[0].float() + 1) / 2).clip(0, 1) * 255
            pixels = frames[:, MOTION_FRAMES:].to(torch.uint8).transpose(0, 1)
            # note (anupa): torchvision encodes a JPEG on the device through nvjpeg, which only an NVIDIA CUDA build carries, so every other accelerator encodes the chunk's frames on the host.
            if current_platform.is_cuda() and model.device.type == "cuda":
                pass
            else:
                pixels = pixels.cpu()
            jpegs = encode_jpeg(list(pixels), quality=JPEG_QUALITY)
            ends = np.cumsum([len(jpeg) for jpeg in jpegs])[:-1]
            return (
                replace(
                    state,
                    motion_latents=motion_latents,
                    noise_generator_state=noise_generator.get_state(),
                    posterior_generator_state=posterior_generator.get_state(),
                ),
                [
                    jpeg.tobytes()
                    for jpeg in np.split(torch.cat(jpegs).cpu().numpy(), ends)
                ],
            )

    def render(
        self, state: RendererState, speech: np.ndarray
    ) -> tuple[FlashHeadState, list[bytes]]:
        assert isinstance(state, FlashHeadState)
        return self.device_thread.submit(self.draw, state, speech).result()


def create_scheduler(
    *,
    portrait: str,
    speech_sample_rate_hz: int,
    max_output_lead_ms: float,
    gpu_id: int | None = None,
    render_lead_ms: float | None = None,
    tail_ms: float = 0.0,
    input_sample_rate_hz: int = SESSION_INPUT_SAMPLE_RATE_HZ,
    max_open_sessions: int = 1,
) -> SessionScheduler:
    geometry = ChunkGeometry(
        fps=FPS,
        chunk_frames=CHUNK_FRAMES,
        context_samples=CONTEXT_MS * SAMPLE_RATE_HZ // 1000
        - CHUNK_FRAMES * SAMPLE_RATE_HZ // FPS,
        lookahead_samples=0,
    )
    model = FlashHeadModel(torch.device(resolve_device_spec(None, gpu_id)))
    renderer = FlashHeadRenderer(model, Image.open(portrait), geometry)
    speech = (
        0.1 * np.random.default_rng(0).standard_normal(geometry.window_samples)
    ).astype(np.float32)
    start = time.perf_counter()
    # Note (Junnan Li): The first chunk compiles every shape a Session renders and the second records the CUDA graphs, so the chunks after them, from the portrait or from a carried state, run at full speed.
    state, _ = renderer.render(renderer.create_state(), speech)
    renderer.render(state, speech)
    logger.info(
        f"flashhead warm-up chunks: {(time.perf_counter() - start) * 1000:.1f} ms"
    )
    render_lead_ms = render_lead_or_chunk_ms(render_lead_ms)
    return SessionScheduler(
        SpeechVideoHooks(
            renderer,
            speech_sample_rate_hz,
            render_lead_ms=render_lead_ms,
            # note (ratish): A chunk's frames are due from its first, so it starts rendering its render lead before that one.
            max_output_lead_ms=max(max_output_lead_ms, CHUNK_MS + render_lead_ms),
            tail_ms=tail_ms,
            input_sample_rate_hz=input_sample_rate_hz,
        ),
        max_open_sessions=max_open_sessions,
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
    )


__all__ = ["FlashHeadRenderer", "FlashHeadState", "create_scheduler"]
