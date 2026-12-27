"""Spectrograms of 16 kHz samples, with the Fourier transform as a matrix product, so that they are part of the exported programs."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

SAMPLE_RATE = 16000
HOP_LENGTH = 160
WINDOW_LENGTH = 400
PREEMPHASIS = 0.97


def fourier_matrix(window: torch.Tensor, fft_size: int) -> torch.Tensor:
    """[window length, 2 * (fft_size // 2 + 1)]: the cosine and the sine of every frequency, times the window."""
    frequencies = torch.arange(fft_size // 2 + 1, dtype=torch.float64)
    times = torch.arange(len(window), dtype=torch.float64)
    angles = 2 * math.pi * torch.outer(times, frequencies) / fft_size
    return torch.cat((angles.cos(), angles.sin()), 1) * window[:, None]


def hann_window(is_periodic: bool) -> torch.Tensor:
    return torch.hann_window(WINDOW_LENGTH, periodic=is_periodic, dtype=torch.float64)


def slaney_filters(fft_size: int, mel_bins: int) -> torch.Tensor:
    """Triangular filters [fft_size // 2 + 1, mel_bins] on Slaney's scale, linear below 1 kHz, each with an area of 1."""
    top = 15 + math.log(SAMPLE_RATE / 2 / 1000) / (math.log(6.4) / 27)
    mels = torch.linspace(0, top, mel_bins + 2, dtype=torch.float64)
    edges = torch.where(
        mels < 15, mels * 200 / 3, 1000 * torch.exp((mels - 15) * math.log(6.4) / 27)
    )
    return triangles(edges, fft_size) * 2 / (edges[2:] - edges[:-2])


def htk_filters(fft_size: int, mel_bins: int, lowest_hz: float) -> torch.Tensor:
    """Triangular filters [fft_size // 2 + 1, mel_bins] on HTK's scale, each with a peak of 1."""
    low, high = (
        2595 * math.log10(1 + hertz / 700) for hertz in (lowest_hz, SAMPLE_RATE / 2)
    )
    mels = torch.linspace(low, high, mel_bins + 2, dtype=torch.float64)
    return triangles(700 * (10 ** (mels / 2595) - 1), fft_size)


def triangles(edges: torch.Tensor, fft_size: int) -> torch.Tensor:
    frequencies = torch.arange(fft_size // 2 + 1, dtype=torch.float64)[:, None]
    frequencies = frequencies * SAMPLE_RATE / fft_size
    rising = (frequencies - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - frequencies) / (edges[2:] - edges[1:-1])
    return torch.minimum(rising, falling).clamp(min=0)


def cut_windows(samples: torch.Tensor, count: int) -> torch.Tensor:
    """[count, WINDOW_LENGTH]: a window every HOP_LENGTH samples."""
    starts = HOP_LENGTH * torch.arange(count, device=samples.device)
    offsets = torch.arange(WINDOW_LENGTH, device=samples.device)
    return samples[starts[:, None] + offsets]


class PowerSpectrogram(nn.Module):
    """Windows of samples [frames, WINDOW_LENGTH] to filtered powers [frames, mel bins]."""

    def __init__(self, transform: torch.Tensor, filters: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("transform", transform.float())
        self.register_buffer("filters", filters.float())

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        cosines, sines = (windows @ self.transform).chunk(2, -1)
        return (cosines * cosines + sines * sines) @ self.filters


class NemoFeatures(nn.Module):
    """NeMo's log-mel frames, with or without each bin's mean and deviation over the valid ones taken out.

    Takes one sample before the first window as well: HOP_LENGTH * (frames - 1) + WINDOW_LENGTH + 1 samples.
    """

    def __init__(self, mel_bins: int, is_normalized: bool) -> None:
        super().__init__()
        transform = fourier_matrix(hann_window(is_periodic=False), 512)
        self.spectrogram = PowerSpectrogram(transform, slaney_filters(512, mel_bins))
        self.is_normalized = is_normalized

    def forward(
        self, samples: torch.Tensor, frames: int, valid_frames: torch.Tensor
    ) -> torch.Tensor:
        emphasized = samples[1:] - PREEMPHASIS * samples[:-1]
        mel = torch.log(self.spectrogram(cut_windows(emphasized, frames)) + 2.0**-24)
        is_valid = torch.arange(frames, device=mel.device)[:, None] < valid_frames
        if self.is_normalized:
            mel = mel * is_valid
            mean = mel.sum(0, keepdim=True) / valid_frames
            squares = ((mel - mean).square() * is_valid).sum(0, keepdim=True)
            deviation = torch.sqrt(squares / (valid_frames - 1).clamp(min=1))
            mel = (mel - mean) / (deviation + 1e-5)
        return mel * is_valid


class WhisperFeatures(nn.Module):
    """Whisper's log-mel frames of one window of 30 s."""

    FRAMES = 3000

    def __init__(self, mel_bins: int) -> None:
        super().__init__()
        transform = fourier_matrix(hann_window(is_periodic=True), WINDOW_LENGTH)
        filters = slaney_filters(WINDOW_LENGTH, mel_bins)
        self.spectrogram = PowerSpectrogram(transform, filters)

    def forward(self, samples: torch.Tensor) -> torch.Tensor:
        mel = self.spectrogram(cut_windows(samples, self.FRAMES))
        mel = mel.clamp(min=1e-10).log10()
        return (torch.maximum(mel, mel.max() - 8.0) + 4.0) / 4.0


class KaldiFeatures(nn.Module):
    """Kaldi's log-mel frames, of which each row stacks 7 around every sixth one, normalized with the checkpoint's statistics."""

    STACKED = 7
    STEP = 6

    def __init__(
        self, mel_bins: int, means: torch.Tensor, scales: torch.Tensor
    ) -> None:
        super().__init__()
        size = WINDOW_LENGTH
        identity = torch.eye(size, dtype=torch.float64)
        previous = torch.roll(identity, -1, 1)
        previous[:, 0] = identity[:, 0]
        # note (XXXXRT): taking out the mean, preemphasis, window and transform as one matrix.
        prepare = (identity - 1 / size) @ (identity - PREEMPHASIS * previous)
        window = torch.hamming_window(size, periodic=False, dtype=torch.float64)
        transform = 32768 * prepare @ fourier_matrix(window, 512)
        self.spectrogram = PowerSpectrogram(
            transform, htk_filters(512, mel_bins, lowest_hz=20)
        )
        self.register_buffer("means", means)
        self.register_buffer("scales", scales)

    def forward(
        self, samples: torch.Tensor, rows: int, valid_frames: torch.Tensor
    ) -> torch.Tensor:
        frames = self.spectrogram(cut_windows(samples, self.STEP * rows))
        mel = torch.log(frames.clamp(min=1e-10))
        starts = self.STEP * torch.arange(rows, device=mel.device) - self.STACKED // 2
        indices = starts[:, None] + torch.arange(self.STACKED, device=mel.device)
        indices = torch.minimum(indices.clamp(min=0), valid_frames - 1)
        return (mel[indices].reshape(rows, -1) + self.means) * self.scales
