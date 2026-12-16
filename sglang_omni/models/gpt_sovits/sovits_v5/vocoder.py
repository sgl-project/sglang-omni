# SPDX-License-Identifier: Apache-2.0
"""Hyperparameters of the 48 kHz HiFi-GAN vocoder that turns V5 log mels into waveforms."""

from __future__ import annotations

from dataclasses import dataclass, field

from sglang_omni.models.gpt_sovits.sovits_v5.mel import MEL_CHANNELS


@dataclass(kw_only=True)
class VocoderConfig:
    """Generator hyperparameters of vocoder/config.json; one mel frame becomes prod(upsample_rates) samples."""

    sampling_rate: int = 48000
    mel_channels: int = MEL_CHANNELS
    resblock_kernel_sizes: list[int] = field(default_factory=lambda: [3, 7, 11])
    resblock_dilation_sizes: list[list[int]] = field(
        default_factory=lambda: [[1, 3, 5], [1, 3, 5], [1, 3, 5]]
    )
    upsample_rates: list[int] = field(default_factory=lambda: [10, 6, 2, 2, 2])
    upsample_initial_channel: int = 512
    upsample_kernel_sizes: list[int] = field(default_factory=lambda: [20, 12, 4, 4, 4])
