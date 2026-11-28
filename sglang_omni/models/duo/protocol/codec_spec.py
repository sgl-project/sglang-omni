# SPDX-License-Identifier: Apache-2.0
"""Frozen Realization codec geometry, identity and frame clock.

Ported from the Duo release (inclusionAI/Duo) torchtitan/models/duo_realization/modules/codec_spec.py and media_clock.py.
"""

from dataclasses import dataclass
from fractions import Fraction

VIDEO_MODES = ("old", "sana_1_4", "duo_2_5", "duo_5_17")
FPS = 24
SAMPLE_RATE = 32000
AUDIO_HOP = 800


@dataclass(frozen=True)
class VideoSpec:
    name: str
    frame_spans: tuple[int, ...]
    delayed: bool = False

    @property
    def frames(self) -> int:
        return sum(self.frame_spans)

    @property
    def latents(self) -> int:
        return len(self.frame_spans)

    @property
    def audio_latents(self) -> int:
        return ceil_fraction(Fraction(self.frames * SAMPLE_RATE, FPS * AUDIO_HOP))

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
            posterior=(
                "sample"
                if self.name == "old"
                else "deterministic_tae" if self.name == "sana_1_4" else "mean"
            ),
            normalization=(
                "tae_normalized" if self.name == "sana_1_4" else "duo_channel_mean_std"
            ),
            decode_policy={
                "old": "raw_window_last4",
                "sana_1_4": "anchor_continuous_kv4",
                "duo_2_5": "typed_history4_crop17_22",
                "duo_5_17": "exact_delay_eof_last_two",
            }[self.name],
        )


def spec(mode: str = "old") -> VideoSpec:
    if mode not in VIDEO_MODES:
        raise ValueError(f"Unknown video codec {mode!r}; choose {VIDEO_MODES}")
    else:
        pass
    return VideoSpec(
        mode,
        {"old": (4,), "sana_1_4": (4,), "duo_2_5": (1, 4), "duo_5_17": (1, 4, 4, 4, 4)}[
            mode
        ],
        mode == "duo_5_17",
    )


def ceil_fraction(value: Fraction) -> int:
    return -(-value.numerator // value.denominator)


def contains(block: dict[str, object], milliseconds: float) -> bool:
    tick = Fraction(str(milliseconds)) * FPS
    return block["frame_start"] * 1000 <= tick < block["frame_stop"] * 1000
