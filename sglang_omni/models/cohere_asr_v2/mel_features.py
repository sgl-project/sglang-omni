# SPDX-License-Identifier: Apache-2.0
"""Batched log-mel features for Cohere ASR v2, computed in torch on the encoder's device."""

from __future__ import annotations

import numpy as np
import torch
from sglang.srt.utils import async_h2d, is_pin_memory_available
from torch.nn.utils.rnn import pad_sequence
from transformers.models.cohere_asr.feature_extraction_cohere_asr import (
    EPSILON,
    LOG_ZERO_GUARD_VALUE,
    CohereAsrFeatureExtractor,
)

# note (0xjeffro): MPS and some other backends lack float64; they stay in float32.
FLOAT64_DEVICE_TYPES = frozenset({"cpu", "cuda"})


def batch_invariant_dtype(device: torch.device) -> torch.dtype:
    """float64 on devices that have it, else float32, for sums over a padded batch.

    The kernels and summation order of such sums follow the batch's padded shape.
    In float64 the rounding that moves stays far below float32's precision, so
    the result cast back to float32 does not depend on the rest of the batch.
    """
    if torch.device(device).type in FLOAT64_DEVICE_TYPES:
        return torch.float64
    else:
        return torch.float32


def mel_frame_count(
    feature_extractor: CohereAsrFeatureExtractor, num_samples: int
) -> int:
    """Mel frames the extractor's attention mask keeps for a clip of num_samples.

    The extractor returns one more frame than this; its mask leaves out the last.
    """
    n_fft = int(feature_extractor.n_fft)
    return (num_samples + n_fft // 2 * 2 - n_fft) // int(feature_extractor.hop_length)


def dither_noise(
    feature_extractor: CohereAsrFeatureExtractor, num_samples: int
) -> torch.Tensor | None:
    """The extractor's scaled per-clip dither for a clip of num_samples at its rate.

    None when the extractor adds no dither to such a clip.
    """
    dither = float(feature_extractor.dither)
    if dither > 0 and num_samples > 0:
        # note (0xjeffro): the extractor seeds a host generator with the clip's
        # length; a device generator would draw different noise.
        generator = torch.Generator()
        generator.manual_seed(num_samples)
        noise = torch.randn(num_samples, dtype=torch.float32, generator=generator)
        return noise.mul_(dither)
    else:
        return None


def dithered_waveform(
    feature_extractor: CohereAsrFeatureExtractor, waveform: np.ndarray | torch.Tensor
) -> torch.Tensor:
    """1-D float32 host waveform with the extractor's per-clip dither already added.

    The extractor adds dither before preemphasis, so the mel frontend can start
    from this sum; drawing the noise here keeps it off the encoder's thread.
    """
    waveform = torch.as_tensor(waveform, dtype=torch.float32).flatten()
    noise = dither_noise(feature_extractor, waveform.shape[0])
    if noise is None:
        return waveform
    else:
        return noise.add_(waveform)


class CohereAsrV2MelFrontend:
    """CohereAsrFeatureExtractor's single-clip algorithm, run on a padded batch of clips.

    It takes waveforms that already carry the extractor's dither: from
    dithered_waveform, or resampled on the device with dither_noise added. Each
    clip keeps its own preemphasis, STFT frames and normalization statistics.
    The mel matmul and the normalization sums run over the padded batch, so on
    devices with float64 they run in it (batch_invariant_dtype): in float32
    their rounding follows the padded length and moves a clip's features by up
    to about 1e-4 with the rest of its batch. The caller splits long audio
    first; clips are never chunked here.
    """

    def __init__(
        self, feature_extractor: CohereAsrFeatureExtractor, device: torch.device
    ) -> None:
        self.feature_extractor = feature_extractor
        self.device = torch.device(device)
        self.pin_memory = is_pin_memory_available(self.device)
        self.n_fft = int(feature_extractor.n_fft)
        self.hop_length = int(feature_extractor.hop_length)
        self.win_length = int(feature_extractor.win_length)
        self.preemphasis = feature_extractor.preemphasis
        self.window = torch.hann_window(
            self.win_length, periodic=False, device=self.device
        )
        self.reduction_dtype = batch_invariant_dtype(self.device)
        # note (0xjeffro): float64 also keeps the matmul off TF32 or bfloat16 rounding
        # that the serving runtime may allow for float32 matmuls.
        self.mel_filters = feature_extractor.mel_filters.to(
            self.device, self.reduction_dtype
        )

    def to_device(self, tensors: list[torch.Tensor]) -> list[torch.Tensor]:
        """Each tensor flattened on the device; tensors already there stay as they are.

        The host tensors reach the device as float32 together, in one copy
        enqueued on the current stream.
        """
        device_tensors = [tensor.flatten() for tensor in tensors]
        host_rows = [
            row for row, tensor in enumerate(tensors) if tensor.device.type == "cpu"
        ]
        if not host_rows:
            return device_tensors
        else:
            pass
        lengths = [int(tensors[row].numel()) for row in host_rows]
        staged = torch.empty(
            sum(lengths), dtype=torch.float32, pin_memory=self.pin_memory
        )
        torch.cat([device_tensors[row] for row in host_rows], out=staged)
        # note (0xjeffro): the host allocator keeps a pinned block until the copy
        # that reads it has finished, so staged may be dropped once it is enqueued.
        samples = staged.to(self.device, non_blocking=self.pin_memory)
        for row, tensor in zip(host_rows, samples.split(lengths)):
            device_tensors[row] = tensor
        return device_tensors

    def log_mel(self, batch: torch.Tensor) -> torch.Tensor:
        """[clips, frames, mel_bins] log-mel spectrogram of a preemphasized batch.

        It comes back in reduction_dtype, ready for the normalization sums; the
        log itself is taken in float32, as the extractor takes it.
        """
        # Chained so the complex STFT is freed before the wider matmul input exists.
        power = (
            torch.view_as_real(
                torch.stft(
                    batch,
                    self.n_fft,
                    hop_length=self.hop_length,
                    win_length=self.win_length,
                    window=self.window,
                    return_complex=True,
                    pad_mode="constant",
                )
            )
            .pow(2)
            .sum(-1)
            .sqrt()
            .pow(2)
        )
        mel = torch.matmul(self.mel_filters, power.to(self.reduction_dtype))
        log_mel = torch.log(mel.to(torch.float32) + LOG_ZERO_GUARD_VALUE)
        return log_mel.transpose(1, 2).to(self.reduction_dtype)

    def normalized_features(
        self,
        batch: torch.Tensor,
        audio_lengths: torch.Tensor,
        frame_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """[clips, frames, mel_bins] float32 features of a right-padded batch of dithered waveforms.

        Each clip is normalized over its first frame_lengths frames.
        """
        if self.preemphasis is not None:
            batch = torch.cat(
                [batch[:, :1], batch[:, 1:] - self.preemphasis * batch[:, :-1]], dim=1
            )
            sample_mask = (
                torch.arange(batch.shape[1], device=self.device)[None, :]
                < audio_lengths[:, None]
            )
            batch = batch.masked_fill(~sample_mask, 0.0)
        else:
            pass
        log_mel = self.log_mel(batch)

        mask = (
            torch.arange(log_mel.shape[1], device=self.device)[None, :]
            < frame_lengths[:, None]
        ).unsqueeze(-1)
        masked = log_mel * mask
        mean = (masked.sum(dim=1) / frame_lengths.unsqueeze(-1)).unsqueeze(1)
        variance = ((masked - mean) ** 2 * mask).sum(dim=1) / (
            frame_lengths - 1
        ).unsqueeze(-1)
        std = torch.sqrt(variance).unsqueeze(1)
        return ((log_mel - mean) / (std + EPSILON)).to(torch.float32)

    def __call__(
        self, waveforms: list[torch.Tensor], pad_to_samples: int | None = None
    ) -> list[torch.Tensor]:
        """Normalized [mel_frames, mel_bins] float32 features for each dithered waveform.

        Waveforms may be on the host or already on the device (to_device).

        pad_to_samples zero-pads the batch to that width, so the STFT sees one of a few batch shapes; no clip's features change.
        """
        lengths = [int(waveform.numel()) for waveform in waveforms]
        frame_counts = [
            mel_frame_count(self.feature_extractor, length) for length in lengths
        ]
        samples = self.to_device(waveforms)
        audio_lengths, frame_lengths = async_h2d(
            [lengths, frame_counts], dtype=torch.int64, device=self.device
        )
        batch = pad_sequence(samples, batch_first=True)
        if pad_to_samples is not None:
            assert pad_to_samples >= batch.shape[1], (pad_to_samples, batch.shape)
            batch = torch.nn.functional.pad(batch, (0, pad_to_samples - batch.shape[1]))
        else:
            pass
        features = self.normalized_features(batch, audio_lengths, frame_lengths)
        return [
            features[row, :frame_count] for row, frame_count in enumerate(frame_counts)
        ]

    def waveform_samples(self, mel_frames: int) -> int:
        """Padded width of a waveform batch that holds every clip of at most mel_frames frames."""
        return (mel_frames + 1) * self.hop_length

    def encoder_input(
        self,
        waveforms: torch.Tensor,
        audio_lengths: torch.Tensor,
        normalization_frame_lengths: torch.Tensor,
        kept_frame_lengths: torch.Tensor,
        mel_frames: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Contiguous [clips, mel_frames, mel_bins] encoder input of a [clips, waveform_samples(mel_frames)] batch.

        Samples past a clip's audio length may hold anything, as the sample mask follows preemphasis. Frames from kept_frame_lengths on are +0.0, as in a zero-padded batch of each clip's own features.
        """
        assert (
            self.preemphasis is not None
        ), "stale samples are masked after preemphasis"
        features = self.normalized_features(
            waveforms, audio_lengths, normalization_frame_lengths
        )[:, :mel_frames]
        kept = (
            torch.arange(mel_frames, device=self.device)[None, :]
            < kept_frame_lengths[:, None]
        )
        return torch.where(kept[..., None], features, 0.0).to(
            dtype, memory_format=torch.contiguous_format
        )
