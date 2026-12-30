# SPDX-License-Identifier: Apache-2.0
"""Synthetic camera frames for duplex sessions."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image, ImageChops

from benchmarks.duplex.client import Camera

FRAME_SIZE = (640, 480)
# A coarse random picture stretched to a frame gives a JPEG about as large as a webcam's.
TEXTURE_SIZE = (40, 30)
JPEG_QUALITY = 80
# The scene pans once across the frame in this time, so the frames loop without a jump.
LOOP_S = 4


def synthetic_camera(frames_per_second: int) -> Camera:
    """Encode the frames up front, so that no session pays for it while it paces audio."""
    if frames_per_second < 1:
        raise ValueError("camera frames per second must be at least 1")
    else:
        pass
    texture = np.random.default_rng(0).integers(
        0, 256, (TEXTURE_SIZE[1], TEXTURE_SIZE[0], 3), dtype=np.uint8
    )
    scene = Image.fromarray(texture).resize(FRAME_SIZE, Image.Resampling.BICUBIC)
    frame_count = LOOP_S * frames_per_second
    base64_frames = []
    for frame_index in range(frame_count):
        encoded_frame = io.BytesIO()
        panned_scene = ImageChops.offset(
            scene, frame_index * FRAME_SIZE[0] // frame_count, 0
        )
        panned_scene.save(encoded_frame, format="JPEG", quality=JPEG_QUALITY)
        base64_frames.append(base64.b64encode(encoded_frame.getvalue()).decode("ascii"))
    return Camera(
        frames_per_second=frames_per_second, base64_frames=tuple(base64_frames)
    )
