# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import io
import logging
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.io import encode_jpeg

from sglang_omni.models.avatar_forcing.decoder import DecoderCache
from sglang_omni.models.avatar_forcing.model import (
    SAMPLE_RATE_HZ,
    Avatar,
    AvatarForcingModel,
)
from sglang_omni.models.avatar_forcing.node import (
    AUDIO_CONTEXT_FRAMES,
    AVATAR_SETTINGS,
    CHUNK_FRAMES,
    CHUNK_MS,
    FPS,
    LATENTS_PER_BLOCK,
    LOOKAHEAD_FRAMES,
    RENDER_LEAD_MS,
    WINDOW_BLOCKS,
    frame_size,
)
from sglang_omni.models.avatar_forcing.transformer import (
    LATENT_CHANNELS,
    ROPE_FRAMES,
    LayerKeys,
)
from sglang_omni.models.speech_video_common.session import (
    ChunkGeometry,
    ChunkRenderer,
    RendererState,
    SessionSettings,
    SpeechVideoHooks,
)
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.session import DEFAULT_MAX_CONCURRENCY, SessionScheduler
from sglang_omni.utils.device import device_guard, resolve_device_spec

logger = logging.getLogger(__name__)

# Note (Junnan Li): The seed of the authors' configs/avatarforcing.yaml.
SEED = 42
DEFAULT_PROMPT = "A person is talking to the camera."
JPEG_QUALITY = 80
FRAME_SAMPLES = SAMPLE_RATE_HZ // FPS
# Note (Junnan Li): The authors run wav2vec 2.0 over the whole clip; a chunk runs it over 5 s, the window's four blocks and the speech around them.
AUDIO_WINDOW_FRAMES = 125
GEOMETRY = ChunkGeometry(
    fps=FPS,
    chunk_frames=CHUNK_FRAMES,
    context_samples=(AUDIO_WINDOW_FRAMES - CHUNK_FRAMES - LOOKAHEAD_FRAMES)
    * FRAME_SAMPLES,
    lookahead_samples=LOOKAHEAD_FRAMES * FRAME_SAMPLES,
)
PENDING_SAMPLES = (WINDOW_BLOCKS - 1) * GEOMETRY.chunk_samples
# Note (Junnan Li): One step of 16-bit audio, below which two readings of a reply are the same speech.
SPEECH_TOLERANCE = 2.0**-15
# Note (Junnan Li): Where the second block starts, the first one whose window reads finished frames.
SECOND_BLOCK_FRAME = 1 + LATENTS_PER_BLOCK
# Note (Junnan Li): A Session's first chunk runs eagerly, the second compiles the steady forwards and the third records their CUDA graphs.
WARMUP_CHUNKS = 3

Result = TypeVar("Result")


@dataclass(frozen=True, kw_only=True)
class AvatarForcingState(RendererState):
    # Note (Junnan Li): Every tensor is replaced and never written, so a chunk taken back renders again from the state it rendered from.
    avatar: Avatar
    pending: tuple[torch.Tensor, ...]
    pending_speech: np.ndarray
    recent: list[LayerKeys] | None
    start_frame: int
    generator_state: torch.Tensor
    decoder_cache: DecoderCache


def portrait_pixels(picture: Image.Image, width: int, height: int) -> torch.Tensor:
    """The picture scaled to cover width x height and cropped around its center, (1, 3, height, width) in [-1, 1]."""
    # Note (Junnan Li): A camera stores a picture as its sensor read it and writes which way is up in a tag.
    fitted = ImageOps.fit(
        ImageOps.exif_transpose(picture).convert("RGB"),
        (width, height),
        Image.Resampling.BICUBIC,
    )
    pixels = torch.from_numpy(np.array(fitted)).permute(2, 0, 1).float() / 255
    return ((pixels - 0.5) / 0.5)[None]


def portrait_jpeg(pixels: torch.Tensor) -> bytes:
    picture = ((pixels[0] + 1) * 127.5).round().to(torch.uint8)
    return encode_jpeg(picture, quality=JPEG_QUALITY).numpy().tobytes()


class AvatarForcingRenderer(ChunkRenderer):
    geometry = GEOMETRY
    renders_silence = True
    avatar_settings = AVATAR_SETTINGS

    def __init__(
        self,
        model: AvatarForcingModel,
        picture: Image.Image,
        prompt: str,
        *,
        width: int,
        height: int,
        max_open_sessions: int,
    ) -> None:
        self.model = model
        self.width = width
        self.height = height
        self.pixels = portrait_pixels(picture, width, height)
        self.idle_picture = portrait_jpeg(self.pixels)
        self.prompt = prompt
        # Note (Junnan Li): A thread's first chunk on the GPU pays its setup, so everything on it runs on the thread the warm-up ran on.
        self.device_thread = ThreadPoolExecutor(max_workers=1)
        # Note (Junnan Li): A Session prepares on a thread of its own and takes the device thread a step at a time, so the other Sessions' chunks render in between.
        self.preparing = ThreadPoolExecutor(max_workers=max_open_sessions)
        self.silent_rows = self.run_on_device(
            lambda: self.window_rows(
                np.zeros(GEOMETRY.window_samples, dtype=np.float32)
            )
        )
        self.avatar, self.decoder_cache = self.open_avatar(self.pixels, prompt)
        self.first_state = self.start(self.avatar, self.decoder_cache, SEED)

    def run_on_device(self, step: Callable[[], Result]) -> Result:
        def run() -> Result:
            with device_guard(self.model.device):
                return step()

        return self.device_thread.submit(run).result()

    def window_rows(self, speech: np.ndarray) -> torch.Tensor:
        """The audio rows of a window's four blocks."""
        rows = self.model.audio_rows(speech)[:-AUDIO_CONTEXT_FRAMES]
        return rows[-WINDOW_BLOCKS * CHUNK_FRAMES :]

    def noise(self, generator: torch.Generator, blocks: int) -> list[torch.Tensor]:
        return [
            torch.randn(
                (
                    1,
                    LATENTS_PER_BLOCK,
                    LATENT_CHANNELS,
                    self.height // 8,
                    self.width // 8,
                ),
                device=self.model.device,
                dtype=self.model.dtype,
                generator=generator,
            )
            for _ in range(blocks)
        ]

    def add_block(
        self,
        avatar: Avatar,
        pending: tuple[torch.Tensor, ...],
        rows: torch.Tensor,
        start_frame: int,
        recent: list[LayerKeys] | None,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, ...]:
        """The pending blocks of a window still short of four after it takes one more block from noise."""
        blocks = len(pending) + 1
        _, pending = self.model.denoise(
            avatar,
            pending,
            self.noise(generator, 1 + blocks),
            rows[: blocks * CHUNK_FRAMES],
            start_frame,
            recent,
        )
        return pending

    def open_avatar(
        self, pixels: torch.Tensor, prompt: str
    ) -> tuple[Avatar, DecoderCache]:
        encoded = self.model.encode_prompt(prompt)
        return self.run_on_device(lambda: self.model.open_avatar(pixels, encoded))

    def start(
        self, avatar: Avatar, decoder_cache: DecoderCache, seed: int
    ) -> AvatarForcingState:
        """The state before a Session's first chunk: the three windows over silence that fill the authors' first full one."""
        generator = torch.Generator(device=self.model.device).manual_seed(seed)
        pending: tuple[torch.Tensor, ...] = ()
        while len(pending) < WINDOW_BLOCKS - 1:
            pending = self.run_on_device(
                lambda: self.add_block(
                    avatar, pending, self.silent_rows, 1, None, generator
                )
            )
        return AvatarForcingState(
            avatar=avatar,
            pending=pending,
            pending_speech=np.zeros(PENDING_SAMPLES, dtype=np.float32),
            recent=None,
            start_frame=1,
            generator_state=generator.get_state(),
            decoder_cache=decoder_cache,
        )

    def prepare(self, settings: SessionSettings) -> AvatarForcingState:
        if settings.image is None and settings.prompt is None:
            avatar, decoder_cache = self.avatar, self.decoder_cache
        else:
            avatar, decoder_cache = self.open_avatar(
                self.session_pixels(settings),
                self.prompt if settings.prompt is None else settings.prompt,
            )
        seed = SEED if settings.seed is None else settings.seed
        return self.start(avatar, decoder_cache, seed)

    def prepare_state(self, settings: SessionSettings) -> Future[AvatarForcingState]:
        if settings == SessionSettings():
            prepared: Future[AvatarForcingState] = Future()
            prepared.set_result(self.first_state)
            return prepared
        else:
            return self.preparing.submit(self.prepare, settings)

    def session_pixels(self, settings: SessionSettings) -> torch.Tensor:
        if settings.image is None:
            return self.pixels
        else:
            with Image.open(io.BytesIO(settings.image)) as picture:
                return portrait_pixels(picture, self.width, self.height)

    def idle_picture_for(self, settings: SessionSettings) -> bytes:
        """The stage's portrait, or the Session's own framed the same way."""
        if settings.image is None:
            return self.idle_picture
        else:
            return portrait_jpeg(self.session_pixels(settings))

    def draw(
        self, state: AvatarForcingState, speech: np.ndarray
    ) -> tuple[AvatarForcingState, list[bytes]]:
        model, avatar = self.model, state.avatar
        generator = torch.Generator(device=model.device)
        generator.set_state(state.generator_state)
        rows = self.window_rows(speech)
        start_frame, recent, pending = state.start_frame, state.recent, state.pending
        if start_frame + WINDOW_BLOCKS * LATENTS_PER_BLOCK > ROPE_FRAMES:
            # Note (Junnan Li): Attention reads positions only by their distance, so a Session goes on past the authors' table from an earlier place in it.
            start_frame = SECOND_BLOCK_FRAME
        else:
            pass
        window_speech = speech[GEOMETRY.context_samples :]
        if np.allclose(
            window_speech[:PENDING_SAMPLES],
            state.pending_speech,
            rtol=0,
            atol=SPEECH_TOLERANCE,
        ):
            pass
        else:
            # Note (Junnan Li): The pending blocks were denoised for speech that a reply's start or an interrupt has since changed, so they start from noise again and their mouths follow what is heard.
            pending = ()
            while len(pending) < WINDOW_BLOCKS - 1:
                pending = self.add_block(
                    avatar, pending, rows, start_frame, recent, generator
                )
        finished, pending = model.denoise(
            avatar,
            pending,
            self.noise(generator, WINDOW_BLOCKS),
            rows,
            start_frame,
            recent,
        )
        assert finished is not None
        recent = model.remember(
            avatar, finished, rows[:CHUNK_FRAMES], start_frame, recent
        )
        frames, decoder_cache = model.decoder.decode(finished, state.decoder_cache)
        pixels = (frames * 255).to(torch.uint8)
        # Note (Junnan Li): nvJPEG comes only with NVIDIA CUDA builds, so other accelerators encode on the host.
        if current_platform.is_cuda() and pixels.device.type == "cuda":
            pass
        else:
            pixels = pixels.cpu()
        jpegs = encode_jpeg(list(pixels), quality=JPEG_QUALITY)
        ends = np.cumsum([jpeg.numel() for jpeg in jpegs])[:-1]
        return (
            AvatarForcingState(
                avatar=avatar,
                pending=pending,
                pending_speech=window_speech[
                    GEOMETRY.chunk_samples : GEOMETRY.chunk_samples + PENDING_SAMPLES
                ].copy(),
                recent=recent,
                start_frame=start_frame + LATENTS_PER_BLOCK,
                generator_state=generator.get_state(),
                decoder_cache=decoder_cache,
            ),
            [jpeg.tobytes() for jpeg in np.split(torch.cat(jpegs).cpu().numpy(), ends)],
        )

    def render(
        self, state: RendererState, speech: np.ndarray
    ) -> tuple[AvatarForcingState, list[bytes]]:
        assert isinstance(state, AvatarForcingState)
        return self.run_on_device(lambda: self.draw(state, speech))

    def close(self) -> None:
        # Note (Junnan Li): A preparation waits for its steps on the device thread, so it ends first.
        self.preparing.shutdown()
        self.device_thread.shutdown()


def create_scheduler(
    *,
    image: str,
    speech_sample_rate_hz: int,
    max_output_lead_ms: float,
    gpu_id: int | None = None,
    prompt: str = DEFAULT_PROMPT,
    render_lead_ms: float = RENDER_LEAD_MS,
    tiny_decoder: bool = True,
    max_open_sessions: int = 1,
) -> SessionScheduler:
    model = AvatarForcingModel(
        torch.device(resolve_device_spec(None, gpu_id)), tiny_decoder=tiny_decoder
    )
    width, height = frame_size(image)
    with Image.open(image) as picture:
        renderer = AvatarForcingRenderer(
            model,
            picture,
            prompt,
            width=width,
            height=height,
            max_open_sessions=max_open_sessions,
        )
    # Note (Junnan Li): The same noise for every chunk is new speech to each, so each also denoises its pending blocks again, as a reply's first chunk does.
    speech = (
        0.1 * np.random.default_rng(0).standard_normal(GEOMETRY.window_samples)
    ).astype(np.float32)
    state = renderer.first_state
    for index in range(WARMUP_CHUNKS):
        start = time.perf_counter()
        state, _ = renderer.render(state, speech)
        logger.info(
            f"avatar forcing warm-up chunk {index}: {(time.perf_counter() - start) * 1000:.1f} ms"
        )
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


__all__ = ["AvatarForcingRenderer", "AvatarForcingState", "create_scheduler"]
