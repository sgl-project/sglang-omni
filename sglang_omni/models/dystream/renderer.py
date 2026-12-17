# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import io
import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torchvision.io import encode_jpeg

from sglang_omni.models.dystream.model import DyStreamModel, Portrait
from sglang_omni.models.dystream.motion import HISTORY_FRAMES
from sglang_omni.models.dystream.node import (
    AVATAR_SETTINGS,
    CHUNK_FRAMES,
    CHUNK_MS,
    FPS,
    LOOKAHEAD_FRAMES,
    render_lead_or_chunk_ms,
)
from sglang_omni.models.dystream.portrait import portrait_pixels
from sglang_omni.models.musetalk.face_detection import FaceDetector
from sglang_omni.models.speech_video_common.session import (
    ChunkGeometry,
    ChunkRenderer,
    RendererState,
    SessionSettings,
    SpeechVideoHooks,
)
from sglang_omni.models.speech_video_common.timeline import TIMELINE_RATE_HZ
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.session import DEFAULT_MAX_CONCURRENCY, SessionScheduler
from sglang_omni.utils.device import device_guard, resolve_device_spec

logger = logging.getLogger(__name__)

# Note (Junnan Li): The seed of the release's configs/motion_gen/sample.yaml.
SEED = 222
JPEG_QUALITY = 80
FRAME_SAMPLES = TIMELINE_RATE_HZ // FPS
GEOMETRY = ChunkGeometry(
    fps=FPS,
    chunk_frames=CHUNK_FRAMES,
    context_samples=HISTORY_FRAMES * FRAME_SAMPLES,
    lookahead_samples=LOOKAHEAD_FRAMES * FRAME_SAMPLES,
    # Note (Junnan Li): The model reads both parties over windows of one length. The user's ends a render lead before the chunk, as none of it after that has arrived when the chunk starts to render.
    listen_samples=(HISTORY_FRAMES + CHUNK_FRAMES + LOOKAHEAD_FRAMES) * FRAME_SAMPLES,
)
# Note (Junnan Li): The first chunk compiles the per-frame networks and records their CUDA graphs, and the second, whose time is logged, replays them.
WARMUP_CHUNKS = 2


@dataclass(frozen=True, kw_only=True)
class DyStreamState(RendererState):
    # Note (Junnan Li): Every tensor is replaced and never written, so a chunk taken back renders again from the state it rendered from.
    portrait: Portrait
    history: torch.Tensor
    # Note (Junnan Li): The release measures the motion of every frame from the first one it generated, not from the portrait.
    reference_latent: torch.Tensor | None
    generator_state: torch.Tensor


class DyStreamRenderer(ChunkRenderer):
    geometry = GEOMETRY
    avatar_settings = AVATAR_SETTINGS

    def __init__(
        self,
        model: DyStreamModel,
        picture: Image.Image,
        detector: FaceDetector | None,
    ) -> None:
        self.model = model
        self.detector = detector
        # Note (Junnan Li): A thread's first chunk on the GPU pays its setup and CUDA graphs replay on the thread that recorded them, so everything on the GPU runs on this one.
        self.device_thread = ThreadPoolExecutor(max_workers=1)
        pixels = self.device_thread.submit(self.frame_picture, picture).result()
        self.idle_picture = picture_jpeg(pixels)
        self.portrait = self.device_thread.submit(self.open_portrait, pixels).result()

    def frame_picture(self, picture: Image.Image) -> np.ndarray:
        with device_guard(self.model.device):
            return portrait_pixels(picture, self.detector)

    def open_portrait(self, pixels: np.ndarray) -> Portrait:
        with device_guard(self.model.device):
            return self.model.open_portrait(pixels)

    def start(self, portrait: Portrait, seed: int) -> DyStreamState:
        return DyStreamState(
            portrait=portrait,
            history=portrait.latent.repeat(1, HISTORY_FRAMES, 1),
            reference_latent=None,
            generator_state=torch.Generator(device=self.model.device)
            .manual_seed(seed)
            .get_state(),
        )

    def prepare(self, settings: SessionSettings) -> DyStreamState:
        if settings.image is None:
            portrait = self.portrait
        else:
            with Image.open(io.BytesIO(settings.image)) as picture:
                portrait = self.open_portrait(self.frame_picture(picture))
        return self.start(portrait, SEED if settings.seed is None else settings.seed)

    def prepare_state(self, settings: SessionSettings) -> Future[DyStreamState]:
        return self.device_thread.submit(self.prepare, settings)

    def idle_picture_for(self, settings: SessionSettings) -> bytes:
        """The stage's portrait, or the Session's own cut the same way; a Session whose picture shows no face is refused here, at its open."""
        if settings.image is None:
            return self.idle_picture
        else:
            with Image.open(io.BytesIO(settings.image)) as picture:
                return picture_jpeg(
                    self.device_thread.submit(self.frame_picture, picture).result()
                )

    def draw(
        self, state: DyStreamState, speech: np.ndarray, listen: np.ndarray
    ) -> tuple[DyStreamState, list[bytes]]:
        model = self.model
        with device_guard(model.device), torch.inference_mode():
            generator = torch.Generator(device=model.device)
            generator.set_state(state.generator_state)
            latents = model.next_latents(
                state.history, speech, listen, CHUNK_FRAMES, state.portrait, generator
            )
            motion_latents = latents[0, HISTORY_FRAMES:]
            reference_latent = (
                motion_latents[:1]
                if state.reference_latent is None
                else state.reference_latent
            )
            pixels = model.draw(reference_latent, motion_latents, state.portrait)
            # Note (Junnan Li): nvJPEG comes only with NVIDIA CUDA builds, so other accelerators encode on the host.
            if current_platform.is_cuda() and pixels.device.type == "cuda":
                pass
            else:
                pixels = pixels.cpu()
            jpegs = encode_jpeg(list(pixels), quality=JPEG_QUALITY)
            ends = np.cumsum([jpeg.numel() for jpeg in jpegs])[:-1]
            return (
                DyStreamState(
                    portrait=state.portrait,
                    history=latents[:, CHUNK_FRAMES:],
                    reference_latent=reference_latent,
                    generator_state=generator.get_state(),
                ),
                [
                    jpeg.tobytes()
                    for jpeg in np.split(torch.cat(jpegs).cpu().numpy(), ends)
                ],
            )

    def render_listening(
        self, state: RendererState, speech: np.ndarray, listen: np.ndarray
    ) -> tuple[DyStreamState, list[bytes]]:
        assert isinstance(state, DyStreamState)
        return self.device_thread.submit(self.draw, state, speech, listen).result()

    def close(self) -> None:
        self.device_thread.shutdown()


def picture_jpeg(pixels: np.ndarray) -> bytes:
    return (
        encode_jpeg(torch.from_numpy(pixels).permute(2, 0, 1), quality=JPEG_QUALITY)
        .numpy()
        .tobytes()
    )


def create_scheduler(
    *,
    portrait: str,
    speech_sample_rate_hz: int,
    max_output_lead_ms: float,
    gpu_id: int | None = None,
    crop_portrait: bool = True,
    render_lead_ms: float | None = None,
    max_open_sessions: int = 1,
) -> SessionScheduler:
    device = torch.device(resolve_device_spec(None, gpu_id))
    model = DyStreamModel(device)
    model.compile()
    with Image.open(portrait) as picture:
        renderer = DyStreamRenderer(
            model, picture, FaceDetector(device) if crop_portrait else None
        )
    noise = (
        0.1 * np.random.default_rng(0).standard_normal(GEOMETRY.window_samples)
    ).astype(np.float32)
    state = renderer.prepare_state(SessionSettings()).result()
    for index in range(WARMUP_CHUNKS):
        start = time.perf_counter()
        state, _ = renderer.render_listening(state, noise, noise)
        logger.info(
            f"dystream warm-up chunk {index}: {(time.perf_counter() - start) * 1000:.1f} ms"
        )
    render_lead_ms = render_lead_or_chunk_ms(render_lead_ms)
    scheduler = SessionScheduler(
        SpeechVideoHooks(
            renderer,
            speech_sample_rate_hz,
            render_lead_ms=render_lead_ms,
            # Note (Junnan Li): A chunk's frames are due from its first, so it starts rendering its render lead before that one.
            max_output_lead_ms=max(max_output_lead_ms, CHUNK_MS + render_lead_ms),
        ),
        max_open_sessions=max_open_sessions,
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
    )

    def shutdown() -> None:
        try:
            scheduler.release_sessions_on_scheduler_stop()
        finally:
            renderer.close()

    scheduler.shutdown_callback = shutdown
    return scheduler


__all__ = ["DyStreamRenderer", "DyStreamState", "create_scheduler"]
