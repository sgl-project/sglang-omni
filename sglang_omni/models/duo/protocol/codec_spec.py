# SPDX-License-Identifier: Apache-2.0
"""Frozen Realization codec geometry, identity and frame clock.

Ported from the Duo release (inclusionAI/Duo) torchtitan/models/duo_realization/modules/codec_spec.py and media_clock.py.
"""

import math
from dataclasses import dataclass
from fractions import Fraction

VIDEO_MODE = "duo_5_17"
FPS = 24
SAMPLE_RATE = 32000
AUDIO_HOP = 800


@dataclass(frozen=True)
class VideoSpec:
    name: str
    frame_spans: tuple[int, ...]

    @property
    def frames(self) -> int:
        return sum(self.frame_spans)

    @property
    def latents(self) -> int:
        return len(self.frame_spans)

    @property
    def audio_latents(self) -> int:
        return math.ceil(Fraction(self.frames * SAMPLE_RATE, FPS * AUDIO_HOP))

    def spans(self, frame_start: int) -> list[list[float]]:
        result = []
        for frames in self.frame_spans:
            stop = frame_start + frames
            result.append([frame_start * 1000 / FPS, stop * 1000 / FPS])
            frame_start = stop
        return result

    def identity(self) -> dict[str, object]:
        return dict(
            version=1,
            mode=self.name,
            fps=FPS,
            frames_per_block=self.frames,
            video_latents_per_block=self.latents,
            frame_spans=list(self.frame_spans),
            audio_sample_rate=SAMPLE_RATE,
            audio_hop=AUDIO_HOP,
            audio_latents_per_block=self.audio_latents,
            posterior="mean",
            normalization="duo_channel_mean_std",
            decode_policy="exact_delay_eof_last_two",
        )


def spec(mode: str) -> VideoSpec:
    if mode != VIDEO_MODE:
        raise ValueError(f"Unknown video codec {mode!r}; only {VIDEO_MODE} is served")
    else:
        pass
    return VideoSpec(mode, (1, 4, 4, 4, 4))


def contains(block: dict[str, object], milliseconds: float) -> bool:
    tick = Fraction(str(milliseconds)) * FPS
    return block["frame_start"] * 1000 <= tick < block["frame_stop"] * 1000
