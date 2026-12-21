# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang_omni.models.zonos3.backbone_kernels import store_and_mix_values
from sglang_omni.models.zonos3.components.istft_head import (
    ISTFT_FFT_SIZES,
    ISTFT_HOP_SAMPLES,
    IstftHead,
)
from tests.unit_test.fixtures.accelerator import require_cuda


@pytest.mark.accelerator
def test_residual_mix_reads_only_the_written_prefix() -> None:
    require_cuda()
    generator = torch.Generator(device="cuda").manual_seed(42)
    rows = torch.randn(3, 2, 1024, device="cuda", generator=generator).bfloat16()
    values = torch.full_like(rows.transpose(0, 1).contiguous(), torch.nan)
    logits = torch.full((2, 3, 3), torch.nan, device="cuda")
    queries = torch.randn(3, 1024, device="cuda", generator=generator) / 32
    norm_weight = torch.ones(1024, device="cuda")
    for index, row in enumerate(rows):
        actual = store_and_mix_values(
            row,
            values,
            queries,
            logits,
            norm_weight,
            value_index=index,
            store_epsilon=1e-6,
            mix_epsilon=1e-6,
            output_dtype=rows.dtype,
        )
        prefix = rows[: index + 1].float()
        scores = F.rms_norm(prefix, (1024,), eps=1e-6) @ queries[index]
        mixed = (scores.softmax(0).unsqueeze(-1) * prefix).sum(0)
        expected = F.rms_norm(mixed, (1024,), eps=1e-6)
        torch.testing.assert_close(actual, expected.bfloat16())


@torch.inference_mode()
def test_padded_spectra_preserve_the_end_of_each_clip() -> None:
    torch.manual_seed(42)
    head = IstftHead(convnext_hidden_channels=4)
    frame_counts = [12, 32, 20]
    spectra = [
        torch.randn(4, fft_size // 2 + 1, max(frame_counts), dtype=torch.complex64)
        for fft_size in ISTFT_FFT_SIZES
    ]
    for spectrum in spectra:
        for row, length in enumerate([*frame_counts, 0]):
            spectrum[row, :, length:] = torch.nan
    waveforms = head.synthesize_padded(spectra, torch.tensor([*frame_counts, 0]))
    assert not waveforms[-1].count_nonzero()
    for row, frame_count in enumerate(frame_counts):
        sample_count = frame_count * ISTFT_HOP_SAMPLES
        expected = head.synthesize(
            [spectrum[row : row + 1, :, :frame_count] for spectrum in spectra],
            sample_count,
        )
        torch.testing.assert_close(waveforms[row, :sample_count], expected[0])
        assert not waveforms[row, sample_count:].count_nonzero()
