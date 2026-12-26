# SPDX-License-Identifier: Apache-2.0
"""Fused text-first feedback for Zonos3 chat requests."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang_omni.platforms import current_platform

# note (zhaochenyang20): The H200 chat benchmark used four warps per 256 hidden columns.
CHAT_EMBEDDING_BLOCK_HIDDEN = 256
CHAT_EMBEDDING_WARPS = 4


class ChatEmbeddingTables:
    """Keep a storage snapshot alive until the runner replaces its address vector."""

    def __init__(self, weights: tuple[torch.Tensor, ...]) -> None:
        assert current_platform.is_cuda() and len(weights) > 1
        assert all(weight.ndim == 2 and weight.shape[0] > 0 for weight in weights)
        assert all(weight.shape == weights[0].shape for weight in weights[:-1])
        assert weights[-1].shape[1] == weights[0].shape[1] > 0
        assert all(
            weight.is_cuda
            and weight.device == weights[0].device
            and weight.dtype == torch.bfloat16
            and not weight.is_neg()
            and weight.is_contiguous()
            for weight in weights
        )
        # note (zhaochenyang20): A detached view keeps the old storage alive across Parameter.data replacement.
        self.weights: tuple[torch.Tensor, ...] = tuple(
            weight.detach() for weight in weights
        )
        # Storage resizing can move every detached view while the device pointer list stays unchanged.
        self.pointers: tuple[int, ...] = tuple(
            weight.data_ptr() for weight in self.weights
        )
        self.addresses: torch.Tensor = torch.tensor(
            self.pointers,
            device=weights[0].device,
            dtype=torch.int64,
        )


# note (zhaochenyang20): Enable the index assertions even when the process has not enabled Triton debugging.
@triton.jit(debug=True)
def chat_embedding_kernel(
    rows_pointer,
    table_addresses_pointer,
    pool_rows_pointer,
    output_pointer,
    HIDDEN_SIZE: tl.constexpr,
    FRAME_WIDTH: tl.constexpr,
    CONTEXT_CODEBOOK_COUNT: tl.constexpr,
    AUDIO_VOCAB_SIZE: tl.constexpr,
    TEXT_VOCAB_SIZE: tl.constexpr,
    POOL_ROW_COUNT: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
):
    """Accumulate text first and write only to the request's feedback row."""
    row_index = tl.program_id(0)
    hidden_index = tl.program_id(1) * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
    hidden_mask = hidden_index < HIDDEN_SIZE
    text_id = tl.load(rows_pointer + row_index * FRAME_WIDTH + FRAME_WIDTH - 1)
    valid_text = (text_id >= 0) & (text_id < TEXT_VOCAB_SIZE)
    tl.device_assert(valid_text, "Invalid feedback text token")
    text_table = tl.load(table_addresses_pointer + CONTEXT_CODEBOOK_COUNT).to(
        tl.pointer_type(tl.bfloat16)
    )
    embeddings = tl.load(
        text_table + text_id * HIDDEN_SIZE + hidden_index,
        mask=hidden_mask & valid_text,
        other=0.0,
    ).to(tl.float32)
    for codebook_index in tl.static_range(CONTEXT_CODEBOOK_COUNT):
        audio_id = tl.load(rows_pointer + row_index * FRAME_WIDTH + codebook_index)
        valid_audio = (audio_id >= 0) & (audio_id < AUDIO_VOCAB_SIZE)
        tl.device_assert(valid_audio, "Invalid feedback audio token")
        audio_table = tl.load(table_addresses_pointer + codebook_index).to(
            tl.pointer_type(tl.bfloat16)
        )
        audio_embedding = tl.load(
            audio_table + audio_id * HIDDEN_SIZE + hidden_index,
            mask=hidden_mask & valid_audio,
            other=0.0,
        ).to(tl.float32)
        # note (zhaochenyang20): Each rounded FP32 sum feeds the next codebook before large terms cancel.
        embeddings = libdevice.add_rn(embeddings, audio_embedding)
    pool_row = tl.load(pool_rows_pointer + row_index).to(tl.int64)
    valid_pool_row = (pool_row >= 0) & (pool_row < POOL_ROW_COUNT)
    tl.device_assert(valid_pool_row, "Invalid feedback pool row")
    tl.store(
        output_pointer + pool_row * HIDDEN_SIZE + hidden_index,
        embeddings.to(output_pointer.dtype.element_ty),
        mask=hidden_mask & valid_pool_row,
    )


def store_chat_embeddings(
    rows: torch.Tensor,
    embedding_tables: ChatEmbeddingTables,
    *,
    pool_rows: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Write text-first feedback for each requested pool row, leaving other rows alone."""
    weights = embedding_tables.weights
    assert rows.ndim == output.ndim == 2 and pool_rows.ndim == 1
    assert rows.is_contiguous() and pool_rows.is_contiguous() and output.is_contiguous()
    assert rows.shape[0] == pool_rows.shape[0]
    assert rows.shape[1] >= len(weights)
    assert output.shape[1] == weights[0].shape[1]
    assert rows.device == pool_rows.device == output.device == weights[0].device
    assert rows.dtype == torch.int64 and pool_rows.dtype in (torch.int32, torch.int64)
    assert output.dtype == torch.bfloat16
    chat_embedding_kernel[
        (rows.shape[0], triton.cdiv(output.shape[1], CHAT_EMBEDDING_BLOCK_HIDDEN))
    ](
        rows,
        embedding_tables.addresses,
        pool_rows,
        output,
        HIDDEN_SIZE=output.shape[1],
        FRAME_WIDTH=rows.shape[1],
        CONTEXT_CODEBOOK_COUNT=len(weights) - 1,
        AUDIO_VOCAB_SIZE=weights[0].shape[0],
        TEXT_VOCAB_SIZE=weights[-1].shape[0],
        POOL_ROW_COUNT=output.shape[0],
        BLOCK_HIDDEN=CHAT_EMBEDDING_BLOCK_HIDDEN,
        num_warps=CHAT_EMBEDDING_WARPS,
    )
