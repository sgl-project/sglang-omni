# SPDX-License-Identifier: Apache-2.0
"""torchaudio's sinc resampling of Cohere ASR v2 waveforms, run on the encoder's device."""

from __future__ import annotations

import functools
import math

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from sglang_omni.models.cohere_asr_v2.mel_features import batch_invariant_dtype
from sglang_omni.utils.audio import cached_resample, resample_kernel

HOST_DEVICE = torch.device("cpu")
# note (0xjeffro): standard rates to 16 kHz need at most 291k kernel elements (11.025 kHz); a near-coprime rate such as 16001 Hz needs 256M, which the request builder resamples on the host instead.
MAX_DEVICE_KERNEL_ELEMENTS = 1 << 20
# note (zhaochenyang20): a clip the encoder resamples is staged at its own rate, in pinned host memory and on the device, and every multiple of 16 kHz fits the kernel bound; the request builder resamples uploads above 48 kHz on the host.
MAX_DEVICE_SOURCE_SAMPLE_RATE = 48_000
DEVICE_KERNEL_CACHE_SIZE = 8
# torchaudio.functional.resample's defaults, which the host loader uses.
LOWPASS_FILTER_WIDTH = 6
ROLLOFF = 0.99


def resample_kernel_elements(source_sample_rate: int, target_sample_rate: int) -> int:
    """Elements of the host loader's sinc kernel for the rate pair, without building it."""
    gcd = math.gcd(source_sample_rate, target_sample_rate)
    source = source_sample_rate // gcd
    target = target_sample_rate // gcd
    # Same float arithmetic as torchaudio's kernel width.
    base_freq = min(source, target)
    base_freq *= ROLLOFF
    width = math.ceil(LOWPASS_FILTER_WIDTH * source / base_freq)
    return target * (source + 2 * width)


def fits_device_resample(source_sample_rate: int, target_sample_rate: int) -> bool:
    """Whether the rate pair's kernel is small enough, and its source rate low enough, to resample on the device."""
    kernel_elements = resample_kernel_elements(source_sample_rate, target_sample_rate)
    return (
        source_sample_rate <= MAX_DEVICE_SOURCE_SAMPLE_RATE
        and kernel_elements <= MAX_DEVICE_KERNEL_ELEMENTS
    )


def resampled_length(num_samples: int, orig_freq: int, new_freq: int) -> int:
    """Samples torchaudio's sinc resampling returns for num_samples at orig_freq."""
    if orig_freq == new_freq:
        return num_samples
    else:
        pass
    gcd = math.gcd(orig_freq, new_freq)
    exact_resampled_samples = new_freq // gcd * num_samples / (orig_freq // gcd)
    # note (0xjeffro): torchaudio rounds the ratio to the default float dtype before the ceiling, which on long clips can land one sample below the exact ceiling.
    if torch.get_default_dtype() == torch.float32:
        # note (zhaochenyang20): numpy rounds to float32 as torch does, and skips the torch calls that each release and retake the GIL on the build and encoder threads.
        return math.ceil(float(np.float32(exact_resampled_samples)))
    else:
        return int(torch.ceil(torch.as_tensor(exact_resampled_samples)))


@functools.lru_cache(maxsize=DEVICE_KERNEL_CACHE_SIZE)
def device_resample_kernel(
    source_sample_rate: int,
    target_sample_rate: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, int]:
    """The host loader's float32 kernel and width for the rate pair, on device."""
    kernel, width = resample_kernel(
        source_sample_rate,
        target_sample_rate,
        math.gcd(source_sample_rate, target_sample_rate),
        (),
        HOST_DEVICE,
        torch.float32,
    )
    return kernel.to(device, dtype), width


class CohereAsrV2Resampler:
    """torchaudio.functional.resample with its default sinc_interp_hann filter, on a batch of clips.

    Clips that share a source rate are zero-padded into one batch; torchaudio pads with zeros too, so each clip's samples come from the same products as alone. The convolution's algorithm, and so its summation order, can follow the batch's padded shape; it runs in float64 where the device has it (batch_invariant_dtype), which keeps that below float32's precision.
    A rate pair that fits_device_resample keeps off the device is resampled on the host. The request builder resamples those clips itself, so this fallback does not run on the encoder's thread in serving.
    """

    def __init__(self, device: torch.device, target_sample_rate: int) -> None:
        self.device = torch.device(device)
        self.target_sample_rate = int(target_sample_rate)
        # note (0xjeffro): cuDNN rounds float32 convolutions through TF32 by default; float64 keeps the device result within float32 rounding of the host loader's.
        self.compute_dtype = batch_invariant_dtype(self.device)

    def __call__(
        self, waveforms: list[torch.Tensor], sample_rates: list[int | None]
    ) -> list[torch.Tensor]:
        """Each 1-D float32 waveform at target_sample_rate; a None rate means it already is."""
        resampled = list(waveforms)
        source_sample_rates = {
            sample_rate for sample_rate in sample_rates if sample_rate is not None
        } - {self.target_sample_rate}
        for source_sample_rate in sorted(source_sample_rates):
            rows = [
                row
                for row, sample_rate in enumerate(sample_rates)
                if sample_rate == source_sample_rate
            ]
            if not fits_device_resample(source_sample_rate, self.target_sample_rate):
                group = [
                    cached_resample(
                        waveforms[row].to(HOST_DEVICE),
                        source_sample_rate,
                        self.target_sample_rate,
                        None,
                    )
                    for row in rows
                ]
            else:
                kernel, width = device_resample_kernel(
                    source_sample_rate,
                    self.target_sample_rate,
                    self.device,
                    self.compute_dtype,
                )
                stride_samples = source_sample_rate // math.gcd(
                    source_sample_rate, self.target_sample_rate
                )
                lengths = [int(waveforms[row].numel()) for row in rows]
                batch = pad_sequence(
                    [waveforms[row].to(self.device).flatten() for row in rows],
                    batch_first=True,
                )
                batch = torch.nn.functional.pad(
                    batch.to(self.compute_dtype), (width, width + stride_samples)
                )
                frames = torch.nn.functional.conv1d(
                    batch[:, None], kernel, stride=stride_samples
                )
                samples = frames.transpose(1, 2).reshape(len(rows), -1)
                samples = samples.to(torch.float32)
                group = [
                    samples[
                        index,
                        : resampled_length(
                            length, source_sample_rate, self.target_sample_rate
                        ),
                    ]
                    for index, length in enumerate(lengths)
                ]
            for row, waveform in zip(rows, group):
                resampled[row] = waveform
        return resampled
