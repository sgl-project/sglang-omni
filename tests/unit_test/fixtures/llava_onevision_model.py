# SPDX-License-Identifier: Apache-2.0
"""LLaVA-OneVision-2.5 without its weights: a small encoder, and a stand-in for the video decoder."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch

from sglang_omni.models.llava_onevision2_5.hf_config import OnevisionEncoderConfig
from sglang_omni.models.llava_onevision2_5.vision_encoder import OnevisionEncoder

# note (Yanchuan): one layer, and another epsilon than the default, so nothing can ignore the config.
SMALL_ENCODER_CONFIG = OnevisionEncoderConfig(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=1,
    num_attention_heads=2,
    out_hidden_size=48,
    layer_norm_eps=1e-3,
)


def small_encoder(**limits: int) -> OnevisionEncoder:
    torch.manual_seed(0)
    return OnevisionEncoder(SMALL_ENCODER_CONFIG, **limits).eval().requires_grad_(False)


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
