# SPDX-License-Identifier: Apache-2.0
"""The iSTFT head of the Zonos3 codec decoder, which turns trunk states at 240 Hz into internal-rate audio."""

from __future__ import annotations

import torch
from torch import nn

from sglang_omni.models.zonos3.components.codec_decoder_kernels import convnext_stack
from sglang_omni.models.zonos3.components.codec_layers import (
    ConvNeXtBlock,
    TensorCoreLinear,
)

ISTFT_HEAD_DEPTH = 8
ISTFT_HEAD_WIDTH = 768
ISTFT_FFT_SIZES = (736, 2208)
ISTFT_HOP_SAMPLES = 184
ISTFT_MIXER_KERNEL_SIZE = 127
MAX_SPECTRAL_MAGNITUDE = 1e2
ISTFT_HEAD_LAYER_NORM_EPSILON = 1e-6


class IstftHead(nn.Module):
    """ConvNeXt trunk, two-resolution log-magnitude and phase iSTFT, FIR branch mixer."""

    def __init__(self, convnext_hidden_channels: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            ConvNeXtBlock(ISTFT_HEAD_WIDTH, convnext_hidden_channels)
            for _ in range(ISTFT_HEAD_DEPTH)
        )
        self.norm = nn.LayerNorm(ISTFT_HEAD_WIDTH, eps=ISTFT_HEAD_LAYER_NORM_EPSILON)
        self.outs = nn.ModuleList(
            TensorCoreLinear(ISTFT_HEAD_WIDTH, fft_size + 2)
            for fft_size in ISTFT_FFT_SIZES
        )
        # note (zhaochenyang20): The shared single-output convolution clamps the mixed signal before resampling, which changes the waveform.
        self.mixer = nn.Conv1d(
            len(ISTFT_FFT_SIZES),
            1,
            ISTFT_MIXER_KERNEL_SIZE,
            padding=ISTFT_MIXER_KERNEL_SIZE // 2,
            bias=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Map (B, 768, T) states at 240 Hz to a (B, T * 184) waveform at the internal rate."""
        frame_states = convnext_stack(
            self.blocks, hidden_states.to(self.blocks[0].pwconv1.weight.dtype)
        )
        return self.synthesize(
            self.spectra(frame_states), frame_states.shape[1] * ISTFT_HOP_SAMPLES
        )

    def spectra(self, frame_states: torch.Tensor) -> list[torch.Tensor]:
        """Complex (B, bins, T) spectra per resolution of the trunk blocks' frame-major (B, T, 768) output."""
        normalized_states = self.norm(frame_states.float())
        spectra: list[torch.Tensor] = []
        for projection in self.outs:
            log_magnitude, phase = (
                projection(normalized_states).transpose(1, 2).chunk(2, dim=1)
            )
            magnitude = torch.exp(log_magnitude).clamp(max=MAX_SPECTRAL_MAGNITUDE)
            spectra.append(torch.polar(magnitude, phase))
        return spectra

    def synthesize(
        self, spectra: list[torch.Tensor], sample_count: int
    ) -> torch.Tensor:
        """Inverse STFT of each resolution's (B, bins, T) spectrum, mixed to a (B, sample_count) waveform."""
        branch_waveforms: list[torch.Tensor] = []
        for fft_size, spectrum in zip(ISTFT_FFT_SIZES, spectra, strict=True):
            window = torch.hann_window(fft_size, periodic=True, device=spectrum.device)
            branch_waveforms.append(
                torch.istft(
                    spectrum,
                    fft_size,
                    ISTFT_HOP_SAMPLES,
                    fft_size,
                    window,
                    center=True,
                    length=sample_count,
                )
            )
        return self.mixer(torch.stack(branch_waveforms, dim=1))[:, 0]

    def masked_waveforms(
        self, hidden_states: torch.Tensor, frame_counts: torch.Tensor
    ) -> torch.Tensor:
        """Map right-padded (B, 768, T) states to a (B, T * 184) waveform: row b is forward of its first frame_counts[b] frames, then zeros.

        Nothing here reads the device from the host, so a CUDA graph can hold it.
        """
        frame_states = convnext_stack(
            self.blocks, hidden_states.to(self.blocks[0].pwconv1.weight.dtype)
        )
        return self.synthesize_padded(self.spectra(frame_states), frame_counts)

    def synthesize_padded(
        self, spectra: list[torch.Tensor], frame_counts: torch.Tensor
    ) -> torch.Tensor:
        """Mix right-padded spectra with each row's own overlap envelope and zero padding."""
        frame_count = spectra[0].shape[-1]
        device = spectra[0].device
        frame_mask = torch.arange(frame_count, device=device) < frame_counts[:, None]
        sample_mask = (
            torch.arange(frame_count * ISTFT_HOP_SAMPLES, device=device)
            < frame_counts[:, None] * ISTFT_HOP_SAMPLES
        )
        # Past a row's last window the envelope is zero, so those samples are 0 / 0.
        branch_waveforms = [
            torch.where(
                sample_mask,
                masked_istft(
                    spectrum.masked_fill(~frame_mask[:, None], 0), fft_size, frame_mask
                ),
                0.0,
            )
            for fft_size, spectrum in zip(ISTFT_FFT_SIZES, spectra, strict=True)
        ]
        # The mixer reaches past a row's end, where its zero padding would be.
        return self.mixer(torch.stack(branch_waveforms, dim=1))[:, 0] * sample_mask


def masked_istft(
    spectrum: torch.Tensor, fft_size: int, frame_mask: torch.Tensor
) -> torch.Tensor:
    """torch.istft of each (bins, T) row of spectrum over its frames in frame_mask (B, T), centered, cut to T * hop samples.

    torch.istft's steps, with the window envelope summed per row over its own frames and without the envelope check that reads it on the host; samples past a row's frames are not defined.
    """
    window = torch.hann_window(fft_size, periodic=True, device=spectrum.device)
    frames = torch.fft.irfft(spectrum, fft_size, dim=-2) * window[:, None]
    batch_size, _, frame_count = frames.shape
    overlap_sample_count = fft_size + ISTFT_HOP_SAMPLES * (frame_count - 1)
    overlap_added = torch.ops.aten.unfold_backward(
        frames.transpose(1, 2),
        (batch_size, overlap_sample_count),
        1,
        fft_size,
        ISTFT_HOP_SAMPLES,
    )
    envelope = torch.ops.aten.unfold_backward(
        window.pow(2) * frame_mask[:, :, None],
        (batch_size, overlap_sample_count),
        1,
        fft_size,
        ISTFT_HOP_SAMPLES,
    )
    start = fft_size // 2
    stop = start + frame_count * ISTFT_HOP_SAMPLES
    return overlap_added[:, start:stop] / envelope[:, start:stop]
