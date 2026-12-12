# SPDX-License-Identifier: Apache-2.0
"""Incremental Music3 resampling with the same samples as a whole-song pass."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torchaudio.functional as AF
from torch import Tensor

from sglang_omni.models.minimax_music3.constants import (
    DAV_SAMPLE_RATE,
    OUTPUT_SAMPLE_RATE,
)

RESAMPLE_RATE_GCD = math.gcd(DAV_SAMPLE_RATE, OUTPUT_SAMPLE_RATE)
RESAMPLE_INPUT_BLOCK_SAMPLES = DAV_SAMPLE_RATE // RESAMPLE_RATE_GCD
RESAMPLE_OUTPUT_BLOCK_SAMPLES = OUTPUT_SAMPLE_RATE // RESAMPLE_RATE_GCD


@contextmanager
def single_intra_op_thread() -> Iterator[None]:
    """Temporarily set PyTorch's process-wide CPU thread count to one."""
    # note (ruiling): waking the default thread pool for each piece slowed eight concurrent songs by 10%.
    previous_thread_count = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous_thread_count)


class StreamingResampler:
    """Resample [channels, samples] from 44.1 kHz to 32 kHz, emitting settled blocks."""

    def __init__(self) -> None:
        self.pending: Tensor | None = None
        self.pending_start = 0
        self.input_samples = 0
        self.output_samples = 0
        self.emitted_blocks = 0

    def push(self, wave: Tensor, *, final: bool) -> Tensor | None:
        """Append input samples; final flushes the filter tail to the exact output length."""
        wave = wave.float()
        self.pending = (
            wave if self.pending is None else torch.cat((self.pending, wave), dim=-1)
        )
        self.input_samples += int(wave.shape[-1])
        if final:
            target_output_samples = math.ceil(
                self.input_samples
                * RESAMPLE_OUTPUT_BLOCK_SAMPLES
                / RESAMPLE_INPUT_BLOCK_SAMPLES
            )
            ready_output_blocks = math.ceil(
                target_output_samples / RESAMPLE_OUTPUT_BLOCK_SAMPLES
            )
        else:
            target_output_samples = None
            ready_output_blocks = max(
                0, self.input_samples // RESAMPLE_INPUT_BLOCK_SAMPLES - 1
            )
        if ready_output_blocks <= self.emitted_blocks and target_output_samples is None:
            return None
        else:
            pass
        # note (ruiling): one 441-sample input block on either side exceeds the filter's reach, preserving the whole-song samples.
        context_blocks = 1 if self.emitted_blocks else 0
        start_input_sample = (
            self.emitted_blocks - context_blocks
        ) * RESAMPLE_INPUT_BLOCK_SAMPLES
        end_input_sample = (
            self.input_samples
            if final
            else (ready_output_blocks + 1) * RESAMPLE_INPUT_BLOCK_SAMPLES
        )
        pending_start_sample = start_input_sample - self.pending_start
        pending_end_sample = end_input_sample - self.pending_start
        input_segment = self.pending[:, pending_start_sample:pending_end_sample]
        with single_intra_op_thread():
            resampled_waveform = AF.resample(
                input_segment, DAV_SAMPLE_RATE, OUTPUT_SAMPLE_RATE
            )
        first_output_sample = context_blocks * RESAMPLE_OUTPUT_BLOCK_SAMPLES
        if target_output_samples is None:
            last_output_sample = (
                first_output_sample
                + (ready_output_blocks - self.emitted_blocks)
                * RESAMPLE_OUTPUT_BLOCK_SAMPLES
            )
        else:
            last_output_sample = (
                first_output_sample + target_output_samples - self.output_samples
            )
        output_piece = resampled_waveform[:, first_output_sample:last_output_sample]
        self.emitted_blocks = ready_output_blocks
        self.output_samples += int(output_piece.shape[-1])
        keep_from_input_sample = (
            self.emitted_blocks - 1
        ) * RESAMPLE_INPUT_BLOCK_SAMPLES
        if keep_from_input_sample > self.pending_start:
            self.pending = self.pending[
                :, keep_from_input_sample - self.pending_start :
            ]
            self.pending_start = keep_from_input_sample
        else:
            pass
        return output_piece if output_piece.shape[-1] else None
