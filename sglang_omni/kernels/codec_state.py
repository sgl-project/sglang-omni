# SPDX-License-Identifier: Apache-2.0
"""In-place exchanges of per-slot codec state: a causal conv's history in front of its new samples,
and a transposed conv's overlap added into its output."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

CHANNEL_BLOCK = 64
NO_PAD_SLOT = -1


@triton.jit
def history_exchange_kernel(
    padded_pointer,
    history_pool_pointer,
    slot_index_pointer,
    valid_sample_counts_pointer,
    slot_index_stride,
    valid_sample_stride,
    history_samples,
    new_samples,
    tail_samples,
    channels,
    padded_row_stride,
    padded_sample_stride,
    padded_channel_stride,
    pool_slot_stride,
    pool_sample_stride,
    pool_channel_stride,
    pad_slot,
    IS_COLD: tl.constexpr,
    IS_SHIFT: tl.constexpr,
    HISTORY_BLOCK: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    CHANNEL_BLOCK: tl.constexpr,
):
    # note (ratish): a program owns a row's channel block, so it reads the old history before
    # writing the new; padding rows share one slot across programs, so they skip the pool.
    row = tl.program_id(0).to(tl.int64)
    channel = tl.program_id(1) * CHANNEL_BLOCK + tl.arange(0, CHANNEL_BLOCK)
    channel_mask = channel < channels
    slot = tl.load(slot_index_pointer + row * slot_index_stride).to(tl.int64)
    sample = tl.arange(0, HISTORY_BLOCK)
    history_mask = (sample < history_samples)[:, None] & channel_mask[None, :]
    pool_mask = history_mask & (slot != pad_slot)
    padded_base = (
        padded_pointer
        + row * padded_row_stride
        + channel[None, :] * padded_channel_stride
    )
    pool_base = (
        history_pool_pointer
        + slot * pool_slot_stride
        + channel[None, :] * pool_channel_stride
    )
    if valid_sample_counts_pointer is None:
        source = sample + new_samples
    else:
        valid_samples = tl.load(valid_sample_counts_pointer + row * valid_sample_stride)
        source = sample + tl.minimum(tl.maximum(valid_samples, 0), new_samples)
    from_new = (source >= history_samples)[:, None] & history_mask
    newest = tl.load(
        padded_base + source[:, None] * padded_sample_stride, mask=from_new, other=0
    )
    if IS_COLD:
        old = tl.zeros(
            [HISTORY_BLOCK, CHANNEL_BLOCK], dtype=padded_pointer.dtype.element_ty
        )
        new_history = newest
    else:
        old = tl.load(
            pool_base + sample[:, None] * pool_sample_stride,
            mask=pool_mask,
            other=0,
        )
        if IS_SHIFT:
            kept = tl.load(
                pool_base + source[:, None] * pool_sample_stride,
                mask=pool_mask & (source < history_samples)[:, None],
                other=0,
            )
            new_history = tl.where(from_new, newest, kept)
            # note (ratish): with fewer new samples than the history, a kept sample is
            # read by one thread and overwritten by another.
            tl.debug_barrier()
        else:
            new_history = newest
    tl.store(
        padded_base + sample[:, None] * padded_sample_stride, old, mask=history_mask
    )
    tl.store(
        pool_base + sample[:, None] * pool_sample_stride,
        new_history,
        mask=pool_mask,
    )
    tail = tl.arange(0, TAIL_BLOCK)
    tl.store(
        padded_base
        + (history_samples + new_samples + tail)[:, None] * padded_sample_stride,
        tl.zeros([TAIL_BLOCK, CHANNEL_BLOCK], dtype=padded_pointer.dtype.element_ty),
        mask=(tail < tail_samples)[:, None] & channel_mask[None, :],
    )


@triton.jit
def overlap_exchange_kernel(
    output_ptr,
    overlap_pool_ptr,
    slot_index_ptr,
    overlap_samples,
    emitted_samples,
    channels,
    output_row_stride,
    output_sample_stride,
    output_channel_stride,
    pool_slot_stride,
    pool_sample_stride,
    pool_channel_stride,
    pad_slot,
    IS_COLD: tl.constexpr,
    OVERLAP_BLOCK: tl.constexpr,
    CHANNEL_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    channel = tl.program_id(1) * CHANNEL_BLOCK + tl.arange(0, CHANNEL_BLOCK)
    channel_mask = channel < channels
    slot = tl.load(slot_index_ptr + row).to(tl.int64)
    sample = tl.arange(0, OVERLAP_BLOCK)
    mask = (sample < overlap_samples)[:, None] & channel_mask[None, :]
    pool_mask = mask & (slot != pad_slot)
    output_base = (
        output_ptr + row * output_row_stride + channel[None, :] * output_channel_stride
    )
    pool_base = (
        overlap_pool_ptr
        + slot * pool_slot_stride
        + channel[None, :] * pool_channel_stride
    )
    tail = tl.load(
        output_base + (emitted_samples + sample)[:, None] * output_sample_stride,
        mask=mask,
        other=0,
    )
    if IS_COLD:
        pass
    else:
        previous = tl.load(
            pool_base + sample[:, None] * pool_sample_stride, mask=pool_mask, other=0
        )
        head = tl.load(
            output_base + sample[:, None] * output_sample_stride, mask=mask, other=0
        )
        tl.store(
            output_base + sample[:, None] * output_sample_stride,
            (head.to(tl.float32) + previous.to(tl.float32)).to(head.dtype),
            mask=mask,
        )
    tl.store(pool_base + sample[:, None] * pool_sample_stride, tail, mask=pool_mask)


@triton.jit
def ring_step_rows_kernel(
    start_position_ptr,
    slot_row_ptr,
    write_row_ptr,
    rotary_row_ptr,
    page_table_ptr,
    window_length_ptr,
    fresh_frames,
    ring_frames,
    retained_frames,
    FRAME_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    start_position = tl.load(start_position_ptr + row)
    slot_row = tl.load(slot_row_ptr + row)
    frame = tl.arange(0, FRAME_BLOCK)
    is_fresh = frame < fresh_frames
    tl.store(
        write_row_ptr + row * fresh_frames + frame,
        slot_row + (start_position + frame) % ring_frames,
        mask=is_fresh,
    )
    tl.store(
        rotary_row_ptr + row * fresh_frames + frame,
        (row * fresh_frames + frame).to(tl.int64),
        mask=is_fresh,
    )
    window_start = tl.maximum(start_position - retained_frames, 0)
    tl.store(
        page_table_ptr + row * ring_frames + frame,
        (slot_row + (window_start + frame) % ring_frames).to(tl.int32),
        mask=frame < ring_frames,
    )
    tl.store(
        window_length_ptr + row,
        (start_position - window_start + fresh_frames).to(tl.int32),
    )


def ring_step_rows(
    start_positions: torch.Tensor,
    slot_rows: torch.Tensor,
    fresh_frames: int,
    ring_frames: int,
    retained_frames: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The ring rows an in-place step writes its (B * fresh_frames) frames to, those frames'
    rotary rows, its int32 (B, ring_frames) page table in window order, and its int32 (B,) window
    lengths, in one launch."""
    batch_size = start_positions.shape[0]
    write_rows = start_positions.new_empty(batch_size * fresh_frames)
    rotary_rows = start_positions.new_empty(batch_size * fresh_frames)
    page_table = start_positions.new_empty(batch_size, ring_frames, dtype=torch.int32)
    window_lengths = start_positions.new_empty(batch_size, dtype=torch.int32)
    ring_step_rows_kernel[(batch_size,)](
        start_positions,
        slot_rows,
        write_rows,
        rotary_rows,
        page_table,
        window_lengths,
        fresh_frames,
        ring_frames,
        retained_frames,
        FRAME_BLOCK=triton.next_power_of_2(ring_frames),
    )
    return write_rows, rotary_rows, page_table, window_lengths


def history_exchange(
    padded: torch.Tensor,
    history_pool: torch.Tensor,
    slot_index: torch.Tensor,
    new_samples: int,
    is_cold: bool,
    pad_slot: int = NO_PAD_SLOT,
) -> None:
    """Fill a causal conv's (rows, history + new + tail, channels) input around the new samples
    a producer already wrote: the slot's history in front (zeros for a cold slot), the dilation's
    zeros after; then keep the last history samples of history and new samples as the slot's
    history. history_pool is (slots, history, channels); slot_index names each row's slot, and
    rows naming pad_slot take zeros in front and leave the pool unwritten.
    """
    # note (zhaochenyang20): The registered custom operator infers its schema from this fixed-length entry point.
    exchange_padded_history(
        padded,
        history_pool,
        slot_index,
        new_samples,
        is_cold,
        pad_slot,
        valid_sample_counts=None,
    )


def exchange_padded_history(
    padded: torch.Tensor,
    history_pool: torch.Tensor,
    slot_index: torch.Tensor,
    new_samples: int,
    is_cold: bool,
    pad_slot: int,
    *,
    valid_sample_counts: torch.Tensor | None,
) -> None:
    """Exchange history in place, advancing each slot only through its valid prefix of the new sample bucket."""
    rows, padded_samples, channels = padded.shape
    if valid_sample_counts is None:
        valid_sample_stride = 0
    else:
        assert valid_sample_counts.shape == (rows,)
        assert valid_sample_counts.dtype in (torch.int32, torch.int64)
        valid_sample_stride = valid_sample_counts.stride(0)
    history_samples = int(history_pool.shape[1])
    tail_samples = padded_samples - history_samples - new_samples
    history_exchange_kernel[(rows, triton.cdiv(channels, CHANNEL_BLOCK))](
        padded,
        history_pool,
        slot_index,
        valid_sample_counts,
        slot_index.stride(0),
        valid_sample_stride,
        history_samples,
        new_samples,
        tail_samples,
        channels,
        *padded.stride(),
        *history_pool.stride(),
        pad_slot,
        IS_COLD=is_cold,
        IS_SHIFT=valid_sample_counts is not None or new_samples < history_samples,
        HISTORY_BLOCK=triton.next_power_of_2(max(history_samples, 1)),
        TAIL_BLOCK=triton.next_power_of_2(max(tail_samples, 1)),
        CHANNEL_BLOCK=CHANNEL_BLOCK,
        num_warps=4,
    )


def overlap_exchange(
    output: torch.Tensor,
    overlap_pool: torch.Tensor,
    slot_index: torch.Tensor,
    emitted_samples: int,
    is_cold: bool,
    pad_slot: int = NO_PAD_SLOT,
) -> None:
    """Add each slot's overlap into the front of a transposed conv's (rows, emitted + overlap,
    channels) output (not for a cold slot) and keep the samples past the emitted ones as the
    slot's overlap; rows naming pad_slot add nothing and leave the pool unwritten. Needs
    emitted_samples >= the overlap, so the two ranges never meet.
    """
    rows, _, channels = output.shape
    overlap_samples = int(overlap_pool.shape[1])
    overlap_exchange_kernel[(rows, triton.cdiv(channels, CHANNEL_BLOCK))](
        output,
        overlap_pool,
        slot_index,
        overlap_samples,
        emitted_samples,
        channels,
        *output.stride(),
        *overlap_pool.stride(),
        pad_slot,
        IS_COLD=is_cold,
        OVERLAP_BLOCK=triton.next_power_of_2(max(overlap_samples, 1)),
        CHANNEL_BLOCK=CHANNEL_BLOCK,
        num_warps=4,
    )
