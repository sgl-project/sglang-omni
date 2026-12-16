# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import io
import logging
import random
import time
from concurrent.futures import Future
from dataclasses import dataclass, replace

import numpy as np

from sglang_omni.models.liveavatar.engine import (
    BLOCKS_PER_CLIP,
    EngineSettings,
    LiveAvatarEngine,
    SessionJob,
    encode_jpeg,
    reference_picture,
)
from sglang_omni.models.liveavatar.model import AUDIO_SAMPLE_RATE_HZ, REF_DISTANCE
from sglang_omni.models.liveavatar.node import (
    AVATAR_SETTINGS,
    CHUNK_MS,
    CONTEXT_MS,
    FPS,
    FRAMES_PER_BLOCK,
    LOOKAHEAD_MS,
    RENDER_LEAD_MS,
    STEPS,
    frame_size,
)
from sglang_omni.models.speech_video_common.session import (
    ChunkGeometry,
    ChunkRenderer,
    RendererState,
    SessionSettings,
    SpeechVideoHooks,
)
from sglang_omni.proto.streams import SESSION_INPUT_SAMPLE_RATE_HZ
from sglang_omni.scheduling.session import DEFAULT_MAX_CONCURRENCY, SessionScheduler

logger = logging.getLogger(__name__)

JPEG_QUALITY = 80
# Note (Junnan Li): the authors' real-time scripts pass --base_seed 420.
SEED = 420
# Note (Junnan Li): the first warm-up Session is long enough to roll the KV cache and reach the second clip's sink, so every graph compiles before the stage is ready.
WARMUP_BLOCKS = (12, 3)
# Note (Junnan Li): the first block of a Session's second clip refills the attention sink and is slow, so a primed Session renders silent blocks through it before its first reply.
PRIME_BLOCKS = BLOCKS_PER_CLIP + 1


@dataclass(frozen=True, kw_only=True)
class LiveAvatarState(RendererState):
    # Note (Junnan Li): The engine's epoch when the Session opened; a block from an earlier epoch is dropped.
    epoch: int
    block: int
    distance_generator_states: tuple[tuple, ...]


class LiveAvatarRenderer(ChunkRenderer):
    # Note (Junnan Li): The DiT GPUs denoise a block while the decoding GPU decodes the block before it.
    depth = 2
    # Note (Junnan Li): The KV cache, the attention sink and the decoder's causal cache stay on the GPUs, which no state can hand back.
    can_render_again = False
    avatar_settings = AVATAR_SETTINGS

    def __init__(
        self,
        engine: LiveAvatarEngine,
        settings: EngineSettings,
        geometry: ChunkGeometry,
        prime_session: bool,
    ) -> None:
        self.engine = engine
        self.geometry = geometry
        self.idle_picture = encode_jpeg(settings.picture, settings.jpeg_quality)
        self.settings = settings
        self.prime_blocks = PRIME_BLOCKS if prime_session else 0
        self.silence = np.zeros(geometry.window_samples, dtype=np.float32)

    def submit(
        self, state: LiveAvatarState, speech: np.ndarray
    ) -> tuple[LiveAvatarState, Future]:
        distances = []
        generator_states = []
        for generator_state in state.distance_generator_states:
            generator = random.Random()
            generator.setstate(generator_state)
            distances.append(generator.randint(*REF_DISTANCE))
            generator_states.append(generator.getstate())
        return (
            replace(
                state,
                block=state.block + 1,
                distance_generator_states=tuple(generator_states),
            ),
            self.engine.submit(state.epoch, state.block, distances, speech),
        )

    def open_session(self, settings: SessionSettings) -> LiveAvatarState:
        seed = self.settings.seed if settings.seed is None else settings.seed
        epoch = self.engine.open_session(
            SessionJob(image=settings.image, prompt=settings.prompt, seed=seed)
        )
        return LiveAvatarState(
            epoch=epoch,
            block=0,
            distance_generator_states=tuple(
                random.Random(seed * STEPS + step).getstate() for step in range(STEPS)
            ),
        )

    def prepare_state(self, settings: SessionSettings) -> Future[LiveAvatarState]:
        state = self.open_session(settings)
        # Note (Junnan Li): The engine takes the steps in the order they come, so a Session's first chunk follows its avatar's encoding and its silent blocks without waiting on them here.
        for _ in range(self.prime_blocks):
            state, _ = self.submit(state, self.silence)
        prepared: Future[LiveAvatarState] = Future()
        prepared.set_result(state)
        return prepared

    def idle_picture_for(self, settings: SessionSettings) -> bytes:
        """The stage's picture, or the Session's own framed as the stage's is."""
        if settings.image is None:
            return self.idle_picture
        else:
            height, width = self.settings.picture.shape[:2]
            return encode_jpeg(
                reference_picture(io.BytesIO(settings.image), width, height),
                self.settings.jpeg_quality,
            )

    def render(
        self, state: RendererState, speech: np.ndarray
    ) -> tuple[LiveAvatarState, list[bytes]]:
        assert isinstance(state, LiveAvatarState)
        state, result = self.submit(state, speech)
        return state, result.result()

    def warm_up(self) -> None:
        rng = np.random.default_rng(0)
        for blocks in WARMUP_BLOCKS:
            start = time.perf_counter()
            state = self.open_session(SessionSettings())
            pending = []
            for index in range(blocks):
                state, result = self.submit(
                    state,
                    (
                        self.silence
                        if index % 2 == 0
                        else 0.1 * rng.standard_normal(self.geometry.window_samples)
                    ).astype(np.float32),
                )
                pending.append(result)
            for result in pending:
                result.result()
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
    width: int | None = None,
    height: int | None = None,
    render_lead_ms: float = RENDER_LEAD_MS,
    tail_ms: float = 0.0,
    input_sample_rate_hz: int = SESSION_INPUT_SAMPLE_RATE_HZ,
    fp8: bool = True,
    prime_session: bool = True,
    seed: int = SEED,
) -> SessionScheduler:
    settings = EngineSettings(
        picture=reference_picture(image, *frame_size(image, width, height)),
        prompt=prompt,
        seed=seed,
        context_samples=round(CONTEXT_MS * AUDIO_SAMPLE_RATE_HZ / 1000),
        lookahead_samples=round(LOOKAHEAD_MS * AUDIO_SAMPLE_RATE_HZ / 1000),
        jpeg_quality=JPEG_QUALITY,
        devices=tuple(runtime_gpu_ids),
        fp8=fp8,
    )
    geometry = ChunkGeometry(
        fps=FPS,
        chunk_frames=FRAMES_PER_BLOCK,
        context_samples=settings.context_samples,
        lookahead_samples=settings.lookahead_samples,
    )
    start = time.perf_counter()
    engine = LiveAvatarEngine(settings)
    logger.info(f"liveavatar loaded in {time.perf_counter() - start:.0f} s")
    renderer = LiveAvatarRenderer(engine, settings, geometry, prime_session)
    renderer.warm_up()
    scheduler = SessionScheduler(
        SpeechVideoHooks(
            renderer,
            speech_sample_rate_hz,
            render_lead_ms=render_lead_ms,
            # Note (Junnan Li): A chunk's frames are due from its first, so it starts rendering its render lead before that one.
            max_output_lead_ms=max(max_output_lead_ms, CHUNK_MS + render_lead_ms),
            tail_ms=tail_ms,
            input_sample_rate_hz=input_sample_rate_hz,
            # Note (Junnan Li): A block takes longer than its 480 ms to come back through the GPUs, so a reply's second block is on time only if its first starts on the reply's first frame.
            should_start_chunk_at_reply=True,
        ),
        max_open_sessions=1,
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
    )

    def shutdown() -> None:
        try:
            scheduler.release_sessions_on_scheduler_stop()
        finally:
            engine.close()

    scheduler.shutdown_callback = shutdown
    return scheduler


__all__ = [
    "LiveAvatarRenderer",
    "LiveAvatarState",
    "create_scheduler",
]
