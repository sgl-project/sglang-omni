# SPDX-License-Identifier: Apache-2.0
"""Canvas rotary positions for a single MiniCPM-o prompt.

The checkpoint places image tokens on a per-image canvas instead of the linear
position axis: rows and columns of a thumbnail and its slices get their own
coordinates, and text resumes after the canvas. This module reproduces that
layout for one unpadded sequence; the batch dimension belongs to the caller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

SLICE_GAP_BREAKS_ROW = 2
"""A gap wider than this many tokens between two slices starts a new canvas row."""


@dataclass(frozen=True)
class CanvasSpecialTokens:
    """Token ids the layout keys on; the checkpoint resolves them from its tokenizer."""

    image_start: int
    image_end: int
    slice_start: int
    slice_end: int
    newline: int | None = None

    def structural_ids(self) -> set[int]:
        return {
            token_id
            for token_id in (
                self.image_start,
                self.image_end,
                self.slice_start,
                self.slice_end,
            )
        }


def compute_llm_grid(
    token_count: int, vision_grid_height: int, vision_grid_width: int
) -> tuple[int, int]:
    """Return the connector's token grid for one image, or (0, 0) when it does not divide."""
    if token_count <= 0 or vision_grid_height <= 0 or vision_grid_width <= 0:
        return 0, 0
    else:
        pass
    vision_total = vision_grid_height * vision_grid_width
    if vision_total == token_count:
        return vision_grid_height, vision_grid_width
    elif vision_total < token_count:
        return 0, 0
    else:
        pass
    factor = int(round(math.sqrt(vision_total / token_count)))
    if (
        factor > 0
        and vision_grid_height % factor == 0
        and vision_grid_width % factor == 0
        and (vision_grid_height // factor) * (vision_grid_width // factor)
        == token_count
    ):
        return vision_grid_height // factor, vision_grid_width // factor
    else:
        pass
    ratio = vision_grid_height / vision_grid_width
    width = max(1, int(round(math.sqrt(token_count / ratio))))
    height = token_count // width
    if height * width == token_count and height > 0:
        return height, width
    else:
        pass
    return 0, 0


def bound_span(bounds: torch.Tensor) -> list[tuple[int, int, int]]:
    return [
        (int(bounds[index, 0]), int(bounds[index, 1]), index)
        for index in range(bounds.shape[0])
    ]


def is_slice_group(
    spans: list[tuple[int, int, int]],
    input_ids: torch.Tensor,
    special: CanvasSpecialTokens,
) -> list[list[tuple[int, int, int]]]:
    """Split image spans into groups of a thumbnail plus the slices that follow it."""
    groups: list[list[tuple[int, int, int]]] = []
    current: list[tuple[int, int, int]] | None = None
    for span in spans:
        marker = span[0] - 1
        starts_slice = (
            0 <= marker < input_ids.shape[0]
            and int(input_ids[marker]) == special.slice_start
        )
        if starts_slice and current is not None:
            current.append(span)
        else:
            current = [span]
            groups.append(current)
    return groups


def group_end_pos(
    group: list[tuple[int, int, int]],
    sequence_end: int,
    input_ids: torch.Tensor,
    special: CanvasSpecialTokens,
) -> int:
    end = group[-1][1]
    structural = special.structural_ids()
    while end < sequence_end and int(input_ids[end]) in structural:
        end += 1
    return min(end, sequence_end)


def is_tight_gap(
    previous: list[tuple[int, int, int]],
    following: list[tuple[int, int, int]],
    sequence_end: int,
    input_ids: torch.Tensor,
    special: CanvasSpecialTokens,
) -> bool:
    """Whether only structural or newline tokens separate two image groups."""
    start = group_end_pos(previous, sequence_end, input_ids, special)
    stop = following[0][0] - 1
    allowed = special.structural_ids()
    if special.newline is not None:
        allowed.add(special.newline)
    else:
        pass
    return all(int(input_ids[position]) in allowed for position in range(start, stop))


def merge_video_groups(
    groups: list[list[tuple[int, int, int]]],
    sequence_end: int,
    input_ids: torch.Tensor,
    special: CanvasSpecialTokens,
) -> list[list[list[tuple[int, int, int]]]]:
    merged: list[list[list[tuple[int, int, int]]]] = []
    index = 0
    while index < len(groups):
        frames = [groups[index]]
        following = index + 1
        while following < len(groups) and is_tight_gap(
            groups[following - 1], groups[following], sequence_end, input_ids, special
        ):
            frames.append(groups[following])
            following += 1
        merged.append(frames)
        index = following
    return merged


def canvas_shape(
    group: list[tuple[int, int, int]],
    target_sizes: torch.Tensor,
) -> tuple[int, int, int, int, int, int]:
    """Return (rows, cols, slice_height, slice_width, canvas_height, canvas_width)."""
    if len(group) == 1:
        thumbnail = group[0]
        height, width = compute_llm_grid(
            thumbnail[1] - thumbnail[0],
            int(target_sizes[thumbnail[2], 0]),
            int(target_sizes[thumbnail[2], 1]),
        )
        return 0, 0, 0, 0, max(height, 1), max(width, 1)
    else:
        pass
    columns = len(group) - 1
    for index in range(len(group) - 2):
        gap = group[index + 2][0] - group[index + 1][1]
        if gap > SLICE_GAP_BREAKS_ROW:
            columns = index + 1
            break
        else:
            pass
    rows = (len(group) - 1) // columns if columns > 0 else 1
    if rows * columns != len(group) - 1:
        rows, columns = 1, len(group) - 1
    else:
        pass
    first_slice = group[1]
    slice_height, slice_width = compute_llm_grid(
        first_slice[1] - first_slice[0],
        int(target_sizes[first_slice[2], 0]),
        int(target_sizes[first_slice[2], 1]),
    )
    return (
        rows,
        columns,
        slice_height,
        slice_width,
        rows * slice_height,
        columns * slice_width,
    )


def place_grid(
    positions: torch.Tensor, start: int, end: int, height: int, width: int, base: int
) -> bool:
    """Write a height by width position grid, or return False when the span does not fit it."""
    if height <= 0 or width <= 0 or height * width != end - start:
        return False
    else:
        pass
    rows = torch.arange(height, device=positions.device).view(-1, 1)
    columns = torch.arange(width, device=positions.device).view(1, -1)
    positions[0, start:end] = base
    positions[1, start:end] = (rows.expand(height, width) + base).reshape(-1)
    positions[2, start:end] = (columns.expand(height, width) + base).reshape(-1)
    return True


def place_fallback(positions: torch.Tensor, start: int, end: int, base: int) -> None:
    line = torch.arange(end - start, device=positions.device) + base
    for axis in range(3):
        positions[axis, start:end] = line


def place_slices(
    positions: torch.Tensor,
    group: list[tuple[int, int, int]],
    columns: int,
    slice_height: int,
    slice_width: int,
    base: int,
    group_end: int,
    target_sizes: torch.Tensor,
) -> None:
    for index, span in enumerate(group[1:]):
        start, end, source = span
        height, width = compute_llm_grid(
            end - start, int(target_sizes[source, 0]), int(target_sizes[source, 1])
        )
        row_offset = (index // columns) * slice_height
        column_offset = (index % columns) * slice_width
        marker = start - 1
        if marker >= group[0][0]:
            positions[1, marker] = base + row_offset
            positions[2, marker] = base + column_offset
        else:
            pass
        if end < group_end:
            has_grid = height > 0 and width > 0
            positions[1, end] = base + (
                row_offset + height - 1 if has_grid else row_offset
            )
            positions[2, end] = base + (
                column_offset + width - 1 if has_grid else column_offset
            )
        else:
            pass
        if place_grid(positions, start, end, height, width, base):
            positions[1, start:end] += row_offset
            positions[2, start:end] += column_offset
        else:
            place_fallback(positions, start, end, base)


def place_row_breaks(
    positions: torch.Tensor,
    group: list[tuple[int, int, int]],
    columns: int,
    slice_height: int,
    slice_width: int,
    base: int,
) -> None:
    for index in range(len(group) - 2):
        gap_start = group[index + 1][1]
        gap_end = group[index + 2][0]
        if gap_end - gap_start <= SLICE_GAP_BREAKS_ROW:
            continue
        else:
            pass
        boundary_row = (index // columns + 1) * slice_height - 1
        right_edge = columns * slice_width
        for position in range(gap_start + 1, gap_end - 1):
            positions[1, position] = base + boundary_row
            positions[2, position] = base + right_edge


def place_group(
    positions: torch.Tensor,
    group: list[tuple[int, int, int]],
    start_position: int,
    sequence_end: int,
    input_ids: torch.Tensor,
    target_sizes: torch.Tensor,
    special: CanvasSpecialTokens,
) -> int:
    """Write one image or video group and return the next free position."""
    thumbnail = group[0]
    group_start = thumbnail[0] - 1
    group_end = group_end_pos(group, sequence_end, input_ids, special)
    base = start_position
    rows, columns, slice_height, slice_width, canvas_height, canvas_width = (
        canvas_shape(group, target_sizes)
    )

    for axis in range(3):
        positions[axis, group_start:group_end] = base
    positions[1, group_start] = max(base - 1, 0)
    positions[2, group_start] = max(base - 1, 0)

    if thumbnail[1] < group_end:
        positions[1, thumbnail[1]] = base + canvas_height
        positions[2, thumbnail[1]] = base + canvas_width
    else:
        pass

    thumbnail_height, thumbnail_width = compute_llm_grid(
        thumbnail[1] - thumbnail[0],
        int(target_sizes[thumbnail[2], 0]),
        int(target_sizes[thumbnail[2], 1]),
    )
    if rows > 0 and canvas_height > 0 and canvas_width > 0:
        row_scale = (
            torch.linspace(
                0, canvas_height - 1, thumbnail_height, device=positions.device
            )
            .round()
            .long()
        )
        column_scale = (
            torch.linspace(
                0, canvas_width - 1, thumbnail_width, device=positions.device
            )
            .round()
            .long()
        )
        positions[0, thumbnail[0] : thumbnail[1]] = base
        positions[1, thumbnail[0] : thumbnail[1]] = (
            row_scale.view(-1, 1).expand(-1, thumbnail_width).reshape(-1) + base
        )
        positions[2, thumbnail[0] : thumbnail[1]] = (
            column_scale.view(1, -1).expand(thumbnail_height, -1).reshape(-1) + base
        )
    elif not place_grid(
        positions, thumbnail[0], thumbnail[1], thumbnail_height, thumbnail_width, base
    ):
        place_fallback(positions, thumbnail[0], thumbnail[1], base)
    else:
        pass

    if len(group) > 1:
        place_slices(
            positions,
            group,
            columns,
            slice_height,
            slice_width,
            base,
            group_end,
            target_sizes,
        )
        place_row_breaks(positions, group, columns, slice_height, slice_width, base)
    else:
        pass
    return base + max(canvas_height, canvas_width) + 1


def place_video_group(
    positions: torch.Tensor,
    frames: list[list[tuple[int, int, int]]],
    start_position: int,
    sequence_end: int,
    input_ids: torch.Tensor,
    target_sizes: torch.Tensor,
    special: CanvasSpecialTokens,
) -> tuple[int, int]:
    """Write a run of merged frames and return the next free position."""
    group_end = group_end_pos(frames[-1], sequence_end, input_ids, special)
    position = start_position
    cursor = frames[0][0][0] - 1
    for frame in frames:
        frame_start = frame[0][0] - 1
        if frame_start > cursor:
            gap = frame_start - cursor
            line = torch.arange(gap, device=positions.device) + position
            for axis in range(3):
                positions[axis, cursor:frame_start] = line
            position += gap + 1
        else:
            pass
        position = place_group(
            positions,
            frame,
            position,
            group_end,
            input_ids,
            target_sizes,
            special,
        )
        cursor = group_end_pos(frame, group_end, input_ids, special)
    if cursor < group_end:
        line = torch.arange(group_end - cursor, device=positions.device) + position
        for axis in range(3):
            positions[axis, cursor:group_end] = line
        position += group_end - cursor
    else:
        pass
    return position, group_end


def canvas_position_ids(
    input_ids: torch.Tensor,
    image_bounds: torch.Tensor,
    target_sizes: torch.Tensor,
    special: CanvasSpecialTokens,
) -> torch.Tensor:
    """Return the (3, sequence) canvas positions for one prompt."""
    sequence = input_ids.shape[0]
    positions = torch.zeros(3, sequence, dtype=torch.long, device=input_ids.device)
    spans = bound_span(image_bounds)
    if not spans:
        line = torch.arange(sequence, device=input_ids.device)
        for axis in range(3):
            positions[axis] = line
        return positions
    else:
        pass

    groups = merge_video_groups(
        is_slice_group(spans, input_ids, special), sequence, input_ids, special
    )
    position = 0
    cursor = 0
    for frames in groups:
        group_start = frames[0][0][0] - 1
        if group_start > cursor:
            line = (
                torch.arange(group_start - cursor, device=input_ids.device) + position
            )
            for axis in range(3):
                positions[axis, cursor:group_start] = line
            position += group_start - cursor
        else:
            pass
        if len(frames) == 1:
            position = place_group(
                positions,
                frames[0],
                position,
                sequence,
                input_ids,
                target_sizes,
                special,
            )
            cursor = group_end_pos(frames[0], sequence, input_ids, special)
        else:
            position, cursor = place_video_group(
                positions,
                frames,
                position,
                sequence,
                input_ids,
                target_sizes,
                special,
            )
    if cursor < sequence:
        line = torch.arange(sequence - cursor, device=input_ids.device) + position
        for axis in range(3):
            positions[axis, cursor:sequence] = line
    else:
        pass
    return positions
