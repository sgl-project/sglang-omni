# SPDX-License-Identifier: Apache-2.0
"""Time, height and width rotary positions of LLaVA-OneVision-2.5 prompts."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sglang_omni.models.llava_onevision2_5.hf_config import (
    IMAGE_TOKEN_ID,
    SPATIAL_MERGE_SIZE,
)
from sglang_omni.models.llava_onevision2_5.visual_inputs import FrameGrid


@dataclass(frozen=True, kw_only=True)
class RopePositions:
    """axes is [3, tokens]; delta is the text cursor after the last token minus the token count."""

    axes: torch.Tensor
    delta: int


def visual_span_starts(input_ids: list[int], frame_pad_counts: list[int]) -> list[int]:
    """Where the run of image pads of each frame starts, in prompt order."""
    pad_count = input_ids.count(IMAGE_TOKEN_ID)
    assert pad_count == sum(
        frame_pad_counts
    ), f"prompt has {pad_count} pads, its frames need {sum(frame_pad_counts)}"
    span_starts: list[int] = []
    search_start = 0
    for frame_pad_count in frame_pad_counts:
        span_starts.append(input_ids.index(IMAGE_TOKEN_ID, search_start))
        search_start = span_starts[-1] + frame_pad_count
    return span_starts


def prompt_rope_positions(
    input_ids: list[int], frame_grids: list[FrameGrid]
) -> RopePositions:
    """Positions of a prompt whose image pads belong to the frames in order."""
    token_count = len(input_ids)
    pad_counts = [grid.pad_count for grid in frame_grids]
    frame_starts = visual_span_starts(input_ids, pad_counts)
    axes = torch.empty((3, token_count), dtype=torch.int64)
    cursor = 0
    token_start = 0
    visual_base: int | None = None
    first_frame_number = 0
    frame_ranks: dict[int, int] = {}
    largest_offset = 0
    for frame_grid, pad_count, frame_start in zip(
        frame_grids, pad_counts, frame_starts, strict=True
    ):
        axes[:, token_start:frame_start] = torch.arange(
            cursor, cursor + frame_start - token_start
        )
        cursor += frame_start - token_start
        # note (Yanchuan): a later frame of a visual has a larger number than its first, so one that does not starts the next visual.
        if visual_base is None or frame_grid.frame_number <= first_frame_number:
            if visual_base is None:
                pass
            else:
                cursor = max(cursor, visual_base + largest_offset + 1)
            visual_base = cursor
            first_frame_number = frame_grid.frame_number
            frame_ranks = {}
            largest_offset = 0
        else:
            pass
        # note (Yanchuan): frames that share a number share a rank, as when one live step carries several pictures.
        frame_rank = frame_ranks.setdefault(frame_grid.frame_number, len(frame_ranks))
        rows = frame_grid.patch_rows // SPATIAL_MERGE_SIZE
        columns = frame_grid.patch_columns // SPATIAL_MERGE_SIZE
        token_start = frame_start + pad_count
        axes[0, frame_start:token_start] = visual_base + frame_rank
        axes[1, frame_start:token_start] = visual_base + torch.arange(
            rows
        ).repeat_interleave(columns)
        axes[2, frame_start:token_start] = visual_base + torch.arange(columns).repeat(
            rows
        )
        largest_offset = max(largest_offset, frame_rank, rows - 1, columns - 1)
    axes[:, token_start:] = torch.arange(cursor, cursor + token_count - token_start)
    cursor += token_count - token_start
    return RopePositions(axes=axes, delta=cursor - token_count)


class RopePositionBuffer:
    """The positions of a history that grows at its end, in memory for a whole context."""

    def __init__(self, context_length: int) -> None:
        self.axes = torch.empty((3, context_length), dtype=torch.int64)
        self.empty_history = RopePositions(axes=self.axes[:, :0], delta=0)

    def append(
        self,
        history: RopePositions,
        input_ids: list[int],
        frame_grids: list[FrameGrid],
    ) -> RopePositions:
        """Positions after new tokens join a history of this buffer; the new tokens are placed on their own, then shifted. Nothing of the history is copied or changed, so whoever holds it can go on reading it."""
        segment = prompt_rope_positions(input_ids, frame_grids)
        start = history.axes.shape[1]
        end = start + len(input_ids)
        self.axes[:, start:end] = segment.axes + start + history.delta
        return RopePositions(
            axes=self.axes[:, :end], delta=history.delta + segment.delta
        )
