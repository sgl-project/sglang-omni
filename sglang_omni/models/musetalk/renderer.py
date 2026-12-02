# SPDX-License-Identifier: Apache-2.0 AND MIT
# Inference recipe adapted from TMElyralab/MuseTalk, Copyright (c) 2024 Tencent Music Entertainment Group.
# See LICENSE for the upstream MIT permission notice.
"""MuseTalk 1.5's realtime inference as the speech_video stage's renderer."""

from __future__ import annotations

import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from sglang_omni.models.musetalk.avatar import PreparedAvatar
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
from sglang_omni.models.musetalk.session import ChunkGeometry, SpeechVideoHooks
from sglang_omni.proto.streams import SESSION_INPUT_SAMPLE_RATE_HZ
from sglang_omni.scheduling.session import DEFAULT_MAX_CONCURRENCY, SessionScheduler
from sglang_omni.utils.device import device_guard, resolve_device_spec

logger = logging.getLogger(__name__)

CONTEXT_MS = 1000
FADE_IN_FRAMES = 3
JPEG_QUALITY = 80
WARMUP_CHUNKS = 4


class MuseTalkRenderer:
    """Each chunk takes one UNet step per frame on the avatar frame's latents, the VAE decoder, and the face blended back into the avatar frame."""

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
        self.idle_frame = self.frames(
            0, np.zeros(geometry.window_samples, dtype=np.float32)
        )[0]
        self.idle_picture = self.encode(self.idle_frame)

    def faces(self, first_frame: int, speech: np.ndarray) -> list[np.ndarray]:
        """The chunk's generated faces, each an RGB array of its avatar frame's face box."""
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
                self.faces(first_frame, speech),
            )
        )

    def encode(self, picture: Image.Image) -> bytes:
        out = io.BytesIO()
        picture.save(out, format="JPEG", quality=JPEG_QUALITY)
        return out.getvalue()

    def render(self, first_frame: int, speech: np.ndarray) -> list[bytes]:
        frames = self.frames(first_frame, speech)
        # Note (Junnan Li): the client shows the idle picture until a Session's first chunk, whose mouth would otherwise jump to the generated one.
        fade = FADE_IN_FRAMES if first_frame == 0 else 0
        return list(
            self.pool.map(
                lambda k, frame: self.encode(
                    Image.blend(
                        self.idle_frame, frame, min(1.0, (k + 1) / (fade + 1))
                    )
                ),
                range(len(frames)),
                frames,
            )
        )


def create_scheduler(
    *,
    avatar_dir: str,
    speech_sample_rate_hz: int,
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
    avatar = PreparedAvatar.load(avatar_dir, width)
    if avatar.size != (width, height):
        raise ValueError(
            f"the avatar at {avatar_dir} is {avatar.size[0]}x{avatar.size[1]} at width {width}, not {width}x{height}"
        )
    else:
        pass
    model = MuseTalkModel(torch.device(resolve_device_spec(None, gpu_id)))
    model.compile()
    renderer = MuseTalkRenderer(model, avatar, geometry)
    rng = np.random.default_rng(0)
    for index in range(WARMUP_CHUNKS):
        speech = (0.1 * rng.standard_normal(geometry.window_samples)).astype(
            np.float32
        )
        start = time.perf_counter()
        renderer.render(index * chunk_frames, speech)
        logger.info(
            "speech_video warm-up chunk %d: %.1f ms",
            index,
            (time.perf_counter() - start) * 1000,
        )
    return SessionScheduler(
        SpeechVideoHooks(
            renderer,
            speech_sample_rate_hz,
            render_lead_ms=render_lead_or_chunk_ms(chunk_ms, render_lead_ms),
            tail_ms=tail_ms,
            input_sample_rate_hz=input_sample_rate_hz,
        ),
        max_open_sessions=max_open_sessions,
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
    )


__all__ = ["MuseTalkRenderer", "create_scheduler"]
