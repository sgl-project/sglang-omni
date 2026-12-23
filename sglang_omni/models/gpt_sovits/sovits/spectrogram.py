# SPDX-License-Identifier: Apache-2.0
"""Linear magnitude spectrogram of reference audio for the SoVITS style encoder."""

from __future__ import annotations

import torch
import torch.nn.functional as F

MAGNITUDE_EPSILON = 1e-8


def spectrogram(
    waveform: torch.Tensor, *, filter_length: int, hop_length: int, win_length: int
) -> torch.Tensor:
    """Waveform [batch, samples] to magnitudes [batch, filter_length // 2 + 1, frames], uncentered."""
    window = torch.hann_window(win_length).to(
        dtype=waveform.dtype, device=waveform.device
    )
    padding = (filter_length - hop_length) // 2
    padded = F.pad(waveform.unsqueeze(1), (padding, padding), mode="reflect")
    transform = torch.stft(
        padded.squeeze(1),
        filter_length,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=False,
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    return torch.sqrt(torch.view_as_real(transform).pow(2).sum(-1) + MAGNITUDE_EPSILON)
