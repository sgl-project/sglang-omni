# SPDX-License-Identifier: Apache-2.0 AND MIT
# Inference recipe adapted from TMElyralab/MuseTalk, Copyright (c) 2024 Tencent Music Entertainment Group.
# See LICENSE for the upstream MIT permission notice.

from __future__ import annotations

import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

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
    was_idle: bool = False


class MuseTalkRenderer(ChunkRenderer):
    def __init__(
        self,
        model: MuseTalkModel,
        avatar: PreparedAvatar,
        geometry: ChunkGeometry,
        *,
        idle_mode: Literal["hold", "loop"] = "hold",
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
        # Preparation appends the reverse sequence, so a portrait can have two identical frames.
        if (
            idle_mode == "loop"
            and len(avatar) > 1
            and (len(avatar) > 2 or avatar.frames[0] != avatar.frames[1])
        ):
            self.idle_loop = list(self.pool.map(self.encode, avatar.frames))
            self.idle_frame = avatar.frames[0]
            self.idle_picture = self.idle_loop[0]
        else:
            self.idle_loop = []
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

    def advance_idle(self, state: RendererState) -> tuple[RendererState, bytes]:
        if not self.idle_loop:
            return super().advance_idle(state)
        else:
            assert isinstance(state, MuseTalkState)
            index = state.first_frame % len(self.idle_loop)
            return (
                MuseTalkState(first_frame=index + 1, was_idle=True),
                self.idle_loop[index],
            )

    def render(
        self, state: RendererState, speech: np.ndarray
    ) -> tuple[MuseTalkState, list[bytes]]:
        assert isinstance(state, MuseTalkState)
        first_frame = state.first_frame
        frames = self.frames(first_frame, speech)
        # Fade from the listening pose, which can be anywhere in the clip.
        fade = FADE_IN_FRAMES if first_frame == 0 or state.was_idle else 0
        for k in range(min(fade, len(frames))):
            if self.idle_loop:
                background = self.avatar.frames[(first_frame + k) % len(self.avatar)]
            else:
                background = self.idle_frame
            frames[k] = Image.blend(background, frames[k], (k + 1) / (fade + 1))
        jpegs = list(self.pool.map(self.encode, frames))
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
    idle_mode: Literal["hold", "loop"] = "hold",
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
    renderer = MuseTalkRenderer(model, avatar, geometry, idle_mode=idle_mode)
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
