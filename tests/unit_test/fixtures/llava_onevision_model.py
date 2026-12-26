# SPDX-License-Identifier: Apache-2.0
"""A stand-in for the video decoder of LLaVA-OneVision-2.5."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np


class StandInVideoReader:
    """Takes the place of decord, which has no build for some machines; every frame has its own noise."""

    frame_count = 2
    frame_size = (320, 320)

    def __init__(self, path: str, num_threads: int = 0) -> None:
        self.path = path

    def __len__(self) -> int:
        return self.frame_count

    def get_avg_fps(self) -> float:
        return 1.0

    def seek(self, frame_number: int) -> None:
        pass

    def get_batch(self, frame_numbers: list[int]) -> SimpleNamespace:
        noise = [
            np.random.default_rng(number).bytes(3 * math.prod(self.frame_size))
            for number in frame_numbers
        ]
        pixels = np.frombuffer(b"".join(noise), np.uint8).copy()
        frames = pixels.reshape(-1, *self.frame_size, 3)
        return SimpleNamespace(asnumpy=lambda: frames)
