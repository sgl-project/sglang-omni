# SPDX-License-Identifier: Apache-2.0
"""SenseVoiceSmall 16 kHz acoustic features."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torchaudio.compliance.kaldi import fbank

from sglang_omni.utils.audio_features import cached_fbank


def load_cmvn(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the AddShift and Rescale vectors from a Kaldi transform."""
    vectors = [
        [float(value) for value in line.split("[", 1)[1].split("]", 1)[0].split()]
        for line in path.read_text().splitlines()
        if line.strip().startswith("<LearnRateCoef>") and "[" in line and "]" in line
    ]
    if len(vectors) != 2 or any(len(vector) != 560 for vector in vectors):
        raise ValueError(f"Expected two 560-element CMVN vectors in {path}")
    else:
        pass
    params = torch.tensor(vectors, dtype=torch.float32)
    if not params.isfinite().all():
        raise ValueError(f"Non-finite CMVN vector in {path}")
    else:
        pass
    return params[0], params[1]


def stack_frames(frames: torch.Tensor) -> torch.Tensor:
    """Stack seven frames centered at every sixth frame, repeating edge frames."""
    padded = F.pad(frames.T, (3, 3), mode="replicate")
    windows = padded.unfold(1, 7, 6)
    return windows.permute(1, 2, 0).flatten(1)


def acoustic_features(
    waveform: torch.Tensor, cmvn: tuple[torch.Tensor, torch.Tensor], dither: float
) -> torch.Tensor | None:
    if waveform.numel() < 400 or not waveform.isfinite().all():
        raise ValueError("expected at least 25 ms of finite audio")
    elif not torch.count_nonzero(waveform):
        # note (Haoyang Ping): Exact digital silence can produce words on its own. Do not apply a loudness threshold to quiet speech.
        return None
    else:
        pass
    pcm = waveform.unsqueeze(0) * 32768.0
    if dither:
        frames = fbank(pcm, num_mel_bins=80, window_type="hamming", dither=dither)
    else:
        frames = cached_fbank(pcm, num_mel_bins=80, window_type="hamming")
    shift, scale = cmvn
    features = (stack_frames(frames) + shift) * scale
    if not features.isfinite().all():
        raise ValueError("non-finite acoustic features")
    else:
        return features
