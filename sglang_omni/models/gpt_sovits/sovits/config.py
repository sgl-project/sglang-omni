# SPDX-License-Identifier: Apache-2.0
"""SoVITS checkpoint versions and model hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

SoVITSVersion = Literal["v2", "v2Pro", "v2ProPlus", "v5dev", "v5turbo"]
DEFAULT_SENTENCE_BATCH_SIZE = 4
# note (XXXXRT666): semantic codes advance at 25 Hz, content features at 50 Hz and V5 mel frames at 100 Hz.
SEMANTIC_FRAME_STRIDE = 2
V5_FEATURE_FRAME_STRIDE = 2
V5_REFERENCE_FRAMES = 500
# note (XXXXRT666): on H200, increasing from 8 to 16 rows saved under 2% for V5 and cost another 1.6 GiB.
CUDA_SENTENCE_BATCH_SIZES: dict[SoVITSVersion, int] = {
    "v2Pro": 16,
    "v2ProPlus": 16,
    "v5turbo": 8,
    "v5dev": 8,
}
SOVITS_VERSIONS: tuple[SoVITSVersion, ...] = get_args(SoVITSVersion)
# note (XXXXRT666): V5 replaces the VITS flow and generator with flow-matching mels and a 48 kHz vocoder
VITS_DECODER_VERSIONS: tuple[SoVITSVersion, ...] = ("v2", "v2Pro", "v2ProPlus")
FLOW_MATCHING_VERSIONS: tuple[SoVITSVersion, ...] = ("v5dev", "v5turbo")
# note (XXXXRT666): v2Pro and v2ProPlus add a speaker-verification embedding to the timbre vector
SPEAKER_EMBEDDING_VERSIONS: tuple[SoVITSVersion, ...] = ("v2Pro", "v2ProPlus")


@dataclass(kw_only=True)
class SoVITSConfig:
    """Hyperparameters of one converted checkpoint; field names follow the checkpoint config."""

    version: SoVITSVersion
    sampling_rate: int
    filter_length: int
    hop_length: int
    win_length: int
    inter_channels: int
    hidden_channels: int
    filter_channels: int
    n_heads: int
    n_layers: int
    kernel_size: int
    resblock_kernel_sizes: list[int]
    resblock_dilation_sizes: list[list[int]]
    upsample_rates: list[int]
    upsample_initial_channel: int
    upsample_kernel_sizes: list[int]
    gin_channels: int

    @property
    def uses_speaker_embedding(self) -> bool:
        return self.version in SPEAKER_EMBEDDING_VERSIONS
