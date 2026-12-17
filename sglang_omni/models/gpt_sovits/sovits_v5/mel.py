# SPDX-License-Identifier: Apache-2.0
"""Log-mel spectrogram of 32 kHz audio and the [-1, 1] mel range the flow-matching model works in."""

from __future__ import annotations

import functools

import torch
from librosa.filters import mel as librosa_mel_filterbank

from sglang_omni.models.gpt_sovits.sovits.spectrogram import spectrogram

MEL_SAMPLE_RATE = 32000
MEL_CHANNELS = 100
MEL_FILTER_LENGTH = 1280
MEL_HOP_LENGTH = 320
LOG_MAGNITUDE_FLOOR = 1e-5
# note (XXXXRT666): log mels in [-12, 2] map linearly onto [-1, 1], the range the model was trained in
LOG_MEL_MINIMUM = -12.0
LOG_MEL_MAXIMUM = 2.0
MAX_CACHED_FILTERBANKS = 4


@functools.lru_cache(maxsize=MAX_CACHED_FILTERBANKS)
def mel_filterbank(device: torch.device) -> torch.Tensor:
    """Slaney mel filters [100, 641] over 0-16 kHz in float32."""
    filters = librosa_mel_filterbank(
        sr=MEL_SAMPLE_RATE,
        n_fft=MEL_FILTER_LENGTH,
        n_mels=MEL_CHANNELS,
        fmin=0,
        fmax=None,
    )
    return torch.from_numpy(filters).to(device)


def log_mel_spectrogram(waveform: torch.Tensor) -> torch.Tensor:
    """Float32 waveform [batch, samples] at 32 kHz to natural-log mels [batch, 100, frames], uncentered."""
    magnitudes = spectrogram(
        waveform,
        filter_length=MEL_FILTER_LENGTH,
        hop_length=MEL_HOP_LENGTH,
        win_length=MEL_FILTER_LENGTH,
    )
    mel = torch.matmul(mel_filterbank(waveform.device), magnitudes)
    return torch.log(torch.clamp(mel, min=LOG_MAGNITUDE_FLOOR))


def normalize_mel(log_mel: torch.Tensor) -> torch.Tensor:
    """Log mels to the model range [-1, 1]."""
    return (log_mel - LOG_MEL_MINIMUM) / (LOG_MEL_MAXIMUM - LOG_MEL_MINIMUM) * 2 - 1


def denormalize_mel(normalized_mel: torch.Tensor) -> torch.Tensor:
    """Model-range mels back to natural-log mels for the vocoder."""
    return (normalized_mel + 1) / 2 * (
        LOG_MEL_MAXIMUM - LOG_MEL_MINIMUM
    ) + LOG_MEL_MINIMUM
