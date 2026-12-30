# SPDX-License-Identifier: Apache-2.0
"""Per-request talker state kept on the GPU, addressed by request pool row, so a decode step starts without a host read of the previous one."""

from __future__ import annotations

from typing import NamedTuple

import torch
from sglang.srt.utils.device import is_pin_memory_available

from sglang_omni.models.qwen3_tts.sampling_kernels import (
    FUSED_SAMPLER_VOCAB_SIZE,
    frame_feedback_kernel,
    next_power_of_2,
    semantic_frame_sample_kernel,
)

MIN_SEMANTIC_CANDIDATES = 64
FEEDBACK_BLOCK = 256


class FrameSamplingValues(NamedTuple):
    """A request's column of the float table."""

    semantic_temperature: float
    semantic_top_p: float
    repetition_penalty: float
    subtalker_temperature: float
    subtalker_top_p: float


class FrameCounters(NamedTuple):
    """A request's column of the integer table; the positions count the sequence, first_position being where the first frame is sampled."""

    position: int
    first_position: int
    minimum_eos_position: int
    silence_end_position: int
    semantic_top_k: int
    semantic_seed: int
    text_row_count: int
    text_row_address: int
    subtalker_top_k: int
    subtalker_seed: int
    subtalker_do_sample: int


def semantic_candidate_count(max_top_k: int) -> int:
    """Codes the semantic draw ranks: a power of two above max_top_k, or the whole codebook."""
    return min(
        next_power_of_2(max(max_top_k + 1, MIN_SEMANTIC_CANDIDATES)),
        FUSED_SAMPLER_VOCAB_SIZE,
    )


class TalkerFrameState:
    """Sampling values, code history, text rows and position of every request pool row.

    Row 0 belongs to no request: the padding rows of a CUDA graph read and write it.
    """

    def __init__(
        self,
        *,
        feedback_embeddings: torch.Tensor,
        max_batch_size: int,
        vocabulary_size: int,
        eos_id: int,
        silence_codec_ids: torch.Tensor,
        pad_text_row: torch.Tensor,
    ) -> None:
        device = feedback_embeddings.device
        self.device = device
        self.feedback_embeddings = feedback_embeddings
        self.pool_row_count = feedback_embeddings.shape[0]
        self.vocabulary_size = vocabulary_size
        self.eos_id = eos_id
        self.pin_memory = is_pin_memory_available(device)
        self.float_table = torch.ones(
            (len(FrameSamplingValues.__annotations__), self.pool_row_count),
            dtype=torch.float32,
            device=device,
        )
        (
            self.semantic_temperatures,
            self.semantic_top_ps,
            self.repetition_penalties,
            self.subtalker_temperatures,
            self.subtalker_top_ps,
        ) = self.float_table.unbind(0)
        self.integer_table = torch.zeros(
            (len(FrameCounters.__annotations__), self.pool_row_count),
            dtype=torch.int64,
            device=device,
        )
        (
            self.positions,
            self.first_positions,
            self.minimum_eos_positions,
            self.silence_end_positions,
            self.semantic_top_ks,
            self.semantic_seeds,
            self.text_row_counts,
            self.text_row_addresses,
            self.subtalker_top_ks,
            self.subtalker_seeds,
            self.subtalker_do_samples,
        ) = self.integer_table.unbind(0)
        self.semantic_top_ks.fill_(1)
        self.subtalker_top_ks.fill_(1)
        self.generated_codes = torch.zeros(
            (self.pool_row_count, vocabulary_size), dtype=torch.uint8, device=device
        )
        self.silence_codes = torch.zeros(
            vocabulary_size, dtype=torch.uint8, device=device
        )
        self.silence_codes[silence_codec_ids] = 1
        assert (
            pad_text_row.is_contiguous()
            and pad_text_row.dtype == feedback_embeddings.dtype == torch.bfloat16
        )
        self.pad_text_row = pad_text_row
        # The position each batch row samples at, read by the kernels after the draw.
        self.position_rows = torch.zeros(
            max_batch_size, dtype=torch.int64, device=device
        )

    def load_requests(
        self,
        pool_rows: torch.Tensor,
        sampling_values: list[FrameSamplingValues],
        counters: list[FrameCounters],
        generated_codes: list[torch.Tensor | None],
    ) -> None:
        """Start the pool rows of a prefill batch; generated_codes holds the semantic codes a request resumed after a retraction already has."""
        for table, columns in (
            (self.float_table, sampling_values),
            (self.integer_table, counters),
        ):
            host_rows = torch.tensor(
                columns, dtype=table.dtype, pin_memory=self.pin_memory
            )
            table.index_copy_(
                1, pool_rows, host_rows.to(self.device, non_blocking=True).t()
            )
        self.generated_codes.index_fill_(0, pool_rows, 0)
        for row_index, codes in enumerate(generated_codes):
            if codes is None:
                pass
            else:
                pool_row = pool_rows[row_index : row_index + 1].expand_as(codes)
                self.generated_codes.index_put_(
                    (pool_row, codes),
                    self.generated_codes.new_ones(()).expand_as(codes),
                )

    def sample_semantic_codes(
        self,
        logits: torch.Tensor,
        pool_rows: torch.Tensor,
        code_rows: torch.Tensor,
        subtalker_rows: tuple[torch.Tensor, ...],
        *,
        candidate_count: int,
    ) -> None:
        """Draw code_rows [requests] from logits [requests, vocabulary], advance the pool rows, and write the batch's subtalker temperature, top-p, top-k, seed and do-sample rows."""
        semantic_frame_sample_kernel[(logits.shape[0],)](
            logits,
            pool_rows,
            self.generated_codes,
            self.silence_codes,
            self.semantic_temperatures,
            self.semantic_top_ps,
            self.repetition_penalties,
            self.positions,
            self.minimum_eos_positions,
            self.silence_end_positions,
            self.semantic_top_ks,
            self.semantic_seeds,
            self.subtalker_temperatures,
            self.subtalker_top_ps,
            self.subtalker_top_ks,
            self.subtalker_seeds,
            self.subtalker_do_samples,
            code_rows,
            self.position_rows,
            *subtalker_rows,
            self.vocabulary_size,
            self.eos_id,
            block_k=candidate_count,
            num_warps=8,
        )

    def store_feedback(
        self, frame_embeddings: torch.Tensor, pool_rows: torch.Tensor
    ) -> None:
        """Write each pool row's next decode input: its frame embedding plus its next text row, or the pad row after the text ends."""
        request_count, hidden_size = frame_embeddings.shape
        frame_feedback_kernel[(request_count, -(-hidden_size // FEEDBACK_BLOCK))](
            frame_embeddings,
            self.pad_text_row,
            pool_rows,
            self.position_rows,
            self.first_positions,
            self.text_row_counts,
            self.text_row_addresses,
            self.feedback_embeddings,
            hidden_size,
            block_size=FEEDBACK_BLOCK,
            num_warps=4,
        )
