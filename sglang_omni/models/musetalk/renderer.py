# SPDX-License-Identifier: Apache-2.0 AND MIT
# Inference recipe adapted from TMElyralab/MuseTalk, Copyright (c) 2024 Tencent Music Entertainment Group.
# See LICENSE for the upstream MIT permission notice.

from __future__ import annotations

import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from sglang_omni.models.musetalk.avatar import PreparedAvatar, check_avatar_size
from sglang_omni.models.musetalk.model import (
    FEATURES_PER_FRAME,
    SAMPLE_RATE_HZ,
    MuseTalkModel,
)
from sglang_omni.models.musetalk.node import (
    AVATAR_SETTINGS,
    DEFAULT_CHUNK_MS,
    DEFAULT_VIDEO_SIZE,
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
from sglang_omni.proto.streams import SESSION_INPUT_SAMPLE_RATE_HZ
from sglang_omni.scheduling.session import DEFAULT_MAX_CONCURRENCY, SessionScheduler
from sglang_omni.utils.device import device_guard, resolve_device_spec

logger = logging.getLogger(__name__)

CONTEXT_MS = 1000
FADE_IN_FRAMES = 3
JPEG_QUALITY = 80
WARMUP_CHUNKS = 4


@dataclass(frozen=True, kw_only=True)
class MuseTalkState(RendererState):
    # note (ratish): The avatar frame a Session's next chunk starts at.
    first_frame: int


class MuseTalkRenderer(ChunkRenderer):
    avatar_settings = AVATAR_SETTINGS

    def __init__(
        self, model: MuseTalkModel, avatar: PreparedAvatar, geometry: ChunkGeometry
    ) -> None:
        self.model = model
        self.avatar = avatar
        self.geometry = geometry
        self.latents = avatar.latents.to(model.device, dtype=model.dtype)
        self.first_feature = (
            geometry.context_samples * FPS // SAMPLE_RATE_HZ * FEATURES_PER_FRAME
        )
        self.pool = ThreadPoolExecutor(max_workers=geometry.chunk_frames)
        # Note (Junnan Li): A thread's first chunk on the GPU pays hundreds of ms of setup, so every chunk runs on the one thread the warm-up primed.
        self.device_thread = ThreadPoolExecutor(max_workers=1)
        self.idle_frame = self.frames(
            0, np.zeros(geometry.window_samples, dtype=np.float32)
        )[0]
        self.idle_picture = self.encode(self.idle_frame)

    def faces(self, first_frame: int, speech: np.ndarray) -> list[np.ndarray]:
        frames = self.geometry.chunk_frames
        indices = [(first_frame + k) % len(self.avatar) for k in range(frames)]
        with device_guard(self.model.device):
            prompts = self.model.audio_prompts(speech, self.first_feature, frames)
            faces = self.model.decode(
                self.model.predict_latents(self.latents[indices], prompts)
            )
            resized = []
            for face, index in zip(faces, indices):
                x1, y1, x2, y2 = self.avatar.face_boxes[index]
                face = F.interpolate(
                    face[None].float(), size=(y2 - y1, x2 - x1), mode="bilinear"
                )
                resized.append(face[0].round().clamp(0, 255).to(torch.uint8))
            return [face.permute(1, 2, 0).cpu().numpy() for face in resized]

    def frames(self, first_frame: int, speech: np.ndarray) -> list[Image.Image]:
        return list(
            self.pool.map(
                lambda k, face: self.avatar.blend(
                    (first_frame + k) % len(self.avatar), face
                ),
                range(self.geometry.chunk_frames),
                self.device_thread.submit(self.faces, first_frame, speech).result(),
            )
        )

    def encode(self, picture: Image.Image) -> bytes:
        out = io.BytesIO()
        picture.save(out, format="JPEG", quality=JPEG_QUALITY)
        return out.getvalue()

    def create_state(self) -> MuseTalkState:
        return MuseTalkState(first_frame=0)

    def render(
        self, state: RendererState, speech: np.ndarray
    ) -> tuple[MuseTalkState, list[bytes]]:
        assert isinstance(state, MuseTalkState)
        first_frame = state.first_frame
        frames = self.frames(first_frame, speech)
        # Note (Junnan Li): the client shows the idle picture until a Session's first chunk, whose mouth would otherwise jump to the generated one.
        fade = FADE_IN_FRAMES if first_frame == 0 else 0
        jpegs = list(
            self.pool.map(
                lambda k, frame: self.encode(
                    Image.blend(self.idle_frame, frame, min(1.0, (k + 1) / (fade + 1)))
                ),
                range(len(frames)),
                frames,
            )
        )
        return (
            MuseTalkState(first_frame=first_frame + self.geometry.chunk_frames),
            jpegs,
        )


def create_scheduler(
    *,
    avatar_dir: str,
    speech_sample_rate_hz: int,
    max_output_lead_ms: float,
    gpu_id: int | None = None,
    width: int = DEFAULT_VIDEO_SIZE,
    height: int = DEFAULT_VIDEO_SIZE,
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
            context_samples=CONTEXT_MS * SAMPLE_RATE_HZ // 1000,
            lookahead_samples=LOOKAHEAD_FRAMES * SAMPLE_RATE_HZ // FPS,
        )
    check_avatar_size(avatar_dir, width, height)
    avatar = PreparedAvatar.load(avatar_dir, width)
    model = MuseTalkModel(torch.device(resolve_device_spec(None, gpu_id)))
    model.compile()
    renderer = MuseTalkRenderer(model, avatar, geometry)
    rng = np.random.default_rng(0)
    state = renderer.create_state()
    for index in range(WARMUP_CHUNKS):
        speech = (0.1 * rng.standard_normal(geometry.window_samples)).astype(np.float32)
        start = time.perf_counter()
        state, _ = renderer.render(state, speech)
        logger.info(
            f"speech_video warm-up chunk {index}: {(time.perf_counter() - start) * 1000:.1f} ms"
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


__all__ = ["MuseTalkRenderer", "create_scheduler"]
