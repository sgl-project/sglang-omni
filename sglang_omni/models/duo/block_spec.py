# SPDX-License-Identifier: Apache-2.0
"""The Duo block: 17 frames of 24 FPS video with their audio, generated from 5 video latents and 29 audio latents per channel.

The geometry is the duo_5_17 codec of the Duo release (inclusionAI/Duo) duo/models/realization/modules/codec_spec.py, the only codec its releases ship.
"""

import math
from fractions import Fraction

VIDEO_MODE = "duo_5_17"
FRAMES_PER_SECOND = 24
OUTPUT_SAMPLE_RATE_HZ = 32000
AUDIO_HOP = 800
LATENT_FRAME_SPANS = (1, 4, 4, 4, 4)
FRAMES_PER_BLOCK = sum(LATENT_FRAME_SPANS)
VIDEO_LATENTS_PER_BLOCK = len(LATENT_FRAME_SPANS)
AUDIO_LATENTS_PER_BLOCK = math.ceil(
    Fraction(FRAMES_PER_BLOCK * OUTPUT_SAMPLE_RATE_HZ, FRAMES_PER_SECOND * AUDIO_HOP)
)
# Note (Junnan Li): A Realization release records the codec it was trained with; loading checks it against this geometry once.
CODEC_IDENTITY = dict(
    version=1,
    mode=VIDEO_MODE,
    fps=FRAMES_PER_SECOND,
    frames_per_block=FRAMES_PER_BLOCK,
    video_latents_per_block=VIDEO_LATENTS_PER_BLOCK,
    frame_spans=list(LATENT_FRAME_SPANS),
    audio_sample_rate=OUTPUT_SAMPLE_RATE_HZ,
    audio_hop=AUDIO_HOP,
    audio_latents_per_block=AUDIO_LATENTS_PER_BLOCK,
    posterior="mean",
    normalization="duo_channel_mean_std",
    decode_policy="exact_delay_eof_last_two",
)
# Note (Junnan Li): Duo-1.0-distill was distilled at this size; the Duo release serves it with --height 768 --width 576.
VIDEO_HEIGHT = 768
VIDEO_WIDTH = 576
INPUT_SAMPLE_RATE_HZ = 16000
OUTPUT_AUDIO_CHANNELS = 2
BLOCK_MS = 1000 * FRAMES_PER_BLOCK / FRAMES_PER_SECOND
FRAME_MS = 1000 / FRAMES_PER_SECOND
BLOCK_INPUT_SAMPLES = Fraction(
    INPUT_SAMPLE_RATE_HZ * FRAMES_PER_BLOCK, FRAMES_PER_SECOND
)
BLOCK_OUTPUT_SAMPLES = round(
    OUTPUT_SAMPLE_RATE_HZ * FRAMES_PER_BLOCK / FRAMES_PER_SECOND
)


def latent_spans_ms(frame_start: int) -> list[list[float]]:
    """The milliseconds each video latent of the block starting at frame_start covers."""
    result = []
    for frames in LATENT_FRAME_SPANS:
        stop = frame_start + frames
        result.append(
            [frame_start * 1000 / FRAMES_PER_SECOND, stop * 1000 / FRAMES_PER_SECOND]
        )
        frame_start = stop
    return result
