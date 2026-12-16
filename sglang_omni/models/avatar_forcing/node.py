# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

FPS = 25
# Note (Junnan Li): The authors finish a block of four latent frames per window, 16 video frames, and a window holds four blocks.
LATENTS_PER_BLOCK = 4
WINDOW_BLOCKS = 4
CHUNK_FRAMES = LATENTS_PER_BLOCK * 4

__all__ = ["CHUNK_FRAMES", "FPS", "LATENTS_PER_BLOCK", "WINDOW_BLOCKS"]
