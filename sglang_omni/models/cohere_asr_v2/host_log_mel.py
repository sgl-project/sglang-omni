# SPDX-License-Identifier: Apache-2.0
"""Host log-mel features of one Cohere ASR v2 clip, bit-identical to its feature extractor."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from transformers.models.cohere_asr.feature_extraction_cohere_asr import (
    EPSILON,
    LOG_ZERO_GUARD_VALUE,
    CohereAsrFeatureExtractor,
)


def max_single_chunk_seconds(feature_extractor: CohereAsrFeatureExtractor) -> float:
    """Longest audio the feature extractor keeps whole instead of splitting into chunks."""
    return float(
        feature_extractor.max_audio_clip_s - feature_extractor.overlap_chunk_second
    )


class HostLogMelExtractor:
    """CohereAsrFeatureExtractor on one unsplit clip, without its batch padding and masking.

    Every rounding step is the extractor's own torch operation on the same values and the
    same operand layouts, so the features match it bit for bit; only the work a lone clip
    does not need (padding, sample masks, copies, the two-element power reduction) is gone.
    """

    def __init__(self, feature_extractor: CohereAsrFeatureExtractor) -> None:
        self.sampling_rate = int(feature_extractor.sampling_rate)
        self.n_fft = int(feature_extractor.n_fft)
        self.hop_length = int(feature_extractor.hop_length)
        self.win_length = int(feature_extractor.win_length)
        self.preemphasis = feature_extractor.preemphasis
        self.dither = feature_extractor.dither
        self.mel_filters = feature_extractor.mel_filters
        self.window = torch.hann_window(self.win_length, periodic=False)
        self.max_duration_s = max_single_chunk_seconds(feature_extractor)

    def mel_frame_count(self, num_samples: int) -> int:
        """Frames the extractor's attention mask keeps: all but the last STFT frame."""
        return (num_samples + self.n_fft // 2 * 2 - self.n_fft) // self.hop_length

    def __call__(self, waveform: NDArray[np.float32]) -> torch.Tensor:
        """Normalized [1, mel_frames, mel_bins] float32 features of a mono waveform."""
        assert waveform.ndim == 1, waveform.shape
        num_samples = int(waveform.shape[0])
        assert num_samples / self.sampling_rate <= self.max_duration_s, num_samples
        samples = torch.from_numpy(waveform).to(torch.float32)
        if self.dither > 0 and num_samples > 0:
            # note (0xjeffro): the extractor seeds its dither with the clip length.
            generator = torch.Generator()
            generator.manual_seed(num_samples)
            noise = torch.randn(num_samples, dtype=torch.float32, generator=generator)
            # Summing into the noise keeps the caller's waveform; addition commutes.
            samples = noise.mul_(self.dither).add_(samples)
        else:
            pass
        if self.preemphasis is not None:
            emphasized = torch.empty(1, num_samples, dtype=torch.float32)
            emphasized[0, :1] = samples[:1]
            torch.sub(
                samples[1:], self.preemphasis * samples[:-1], out=emphasized[0, 1:]
            )
        else:
            emphasized = samples[None]
        spectrum = torch.stft(
            emphasized,
            self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
            pad_mode="constant",
        )
        real_imag = torch.view_as_real(spectrum)
        squares = real_imag * real_imag
        # note (0xjeffro): a contiguous power tensor keeps the mel matmul operands
        # the extractor's, and the magnitude is squared again as it does.
        power = torch.empty(spectrum.shape, dtype=torch.float32)
        torch.add(squares[..., 0], squares[..., 1], out=power)
        power.sqrt_().mul_(power)
        mel = torch.matmul(self.mel_filters, power)
        log_mel = mel.add_(LOG_ZERO_GUARD_VALUE).log_().permute(0, 2, 1)

        mel_frames = self.mel_frame_count(num_samples)
        frame_lengths = torch.tensor([mel_frames])
        # A product with zero, as the extractor's mask takes, keeps its NaN results.
        log_mel[:, mel_frames:].mul_(0.0)
        mean = (log_mel.sum(dim=1) / frame_lengths.unsqueeze(-1)).unsqueeze(1)
        deviation = log_mel - mean
        squared_deviation = deviation**2
        squared_deviation[:, mel_frames:].mul_(0.0)
        variance = squared_deviation.sum(dim=1) / (frame_lengths - 1).unsqueeze(-1)
        std = torch.sqrt(variance).unsqueeze(1)
        return deviation[:, :mel_frames] / (std + EPSILON)
