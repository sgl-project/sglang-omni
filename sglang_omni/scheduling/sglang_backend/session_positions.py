# SPDX-License-Identifier: Apache-2.0
"""Canvas MRoPE positions across streaming session turns, rewinds and history cuts."""

from __future__ import annotations

import torch

from sglang_omni.scheduling.sglang_backend.history_cut import HistoryCut


def linear_positions(start_position: int, length: int) -> torch.Tensor:
    """Return linear (3, length) positions starting at start_position."""
    line = torch.arange(start_position, start_position + length, dtype=torch.long)
    return line.unsqueeze(0).repeat(3, 1)


def extend_session_positions(positions: torch.Tensor, length: int) -> torch.Tensor:
    """Return (3, length) positions: positions itself up to its length, then linear positions from its maximum."""
    if positions.shape[1] >= length:
        return positions[:, :length]
    else:
        pass
    start_position = int(positions.amax()) + 1 if positions.shape[1] else 0
    return torch.cat(
        (positions, linear_positions(start_position, length - positions.shape[1])),
        dim=1,
    )


def request_positions(
    session_positions: torch.Tensor | None,
    history_length: int,
    prompt_length: int,
    unit_positions: torch.Tensor | None,
) -> tuple[torch.Tensor, int] | None:
    """Return the full (3, history_length + prompt_length) positions and MRoPE delta of one session request, or None when the session and unit carry no positions."""
    if session_positions is None and unit_positions is None:
        return None
    else:
        pass
    base = (
        linear_positions(0, history_length)
        if session_positions is None
        else extend_session_positions(session_positions, history_length)
    )
    next_position = int(base.amax()) + 1 if base.shape[1] else 0
    if unit_positions is None:
        unit_positions = linear_positions(next_position, prompt_length)
    else:
        if tuple(unit_positions.shape) != (3, prompt_length):
            raise ValueError(
                f"unit positions must have shape (3, {prompt_length}), got "
                f"{tuple(unit_positions.shape)}"
            )
        else:
            pass
        unit_positions = unit_positions + next_position
    positions = torch.cat((base, unit_positions), dim=1)
    delta = int(positions.amax()) + 1 - positions.shape[1]
    return positions, delta


def rewind_session_positions(
    positions: torch.Tensor | None, kept_token_count: int
) -> torch.Tensor | None:
    """Return the positions a session rewind keeps; generated tokens past them run linearly from their maximum."""
    if positions is None or positions.shape[1] <= kept_token_count:
        return positions
    else:
        return positions[:, :kept_token_count]


def boundary_position(positions: torch.Tensor, index: int, next_position: int) -> int:
    """The linear-equivalent position of a token index: a text token's scalar canvas position, or the linear position past the stored prompt."""
    prompt_length = positions.shape[1]
    if index < prompt_length:
        column = positions[:, index]
        if not torch.equal(column, column[0].expand(3)):
            raise ValueError(
                "history cut boundary must be a text token with equal canvas axes"
            )
        else:
            return int(column[0])
    else:
        return next_position + (index - prompt_length)


def cut_session_positions(
    positions: torch.Tensor, cut: HistoryCut, total_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the prompt positions kept by a history cut and the per-key position shifts of the retained KV.

    positions covers the session's committed prompt, and total_length its committed KV
    tokens including generated tokens past the prompt. A cut range's increment is the
    difference between its end and start scalar positions, so retained tokens shift by
    the canvas layout of the dropped ranges instead of their token count.
    """
    prompt_length = positions.shape[1]
    if cut.ranges[-1][1] > prompt_length:
        raise ValueError(
            f"history cut {cut.ranges} passes the stored prompt of {prompt_length} tokens"
        )
    else:
        pass
    next_position = int(positions.amax()) + 1 if prompt_length else 0
    increments = [
        boundary_position(positions, end, next_position)
        - boundary_position(positions, start, next_position)
        for start, end in cut.ranges
    ]
    kept_segments: list[torch.Tensor] = []
    cumulative_shift = 0
    cursor = 0
    for (start, end), increment in zip(cut.ranges, increments, strict=True):
        if start > cursor:
            kept_segments.append(positions[:, cursor:start] - cumulative_shift)
        else:
            pass
        cumulative_shift += increment
        cursor = end
    if cursor < prompt_length:
        kept_segments.append(positions[:, cursor:] - cumulative_shift)
    else:
        pass
    kept_positions = (
        torch.cat(kept_segments, dim=1) if kept_segments else positions[:, :0]
    )
    kept_indices: list[torch.Tensor] = []
    previous_end = cut.ranges[0][1]
    for start, end in cut.ranges[1:]:
        kept_indices.append(torch.arange(previous_end, start))
        previous_end = end
    kept_indices.append(torch.arange(previous_end, total_length))
    moved_indices = torch.cat(kept_indices)
    distances = torch.zeros(moved_indices.numel(), dtype=torch.long)
    for (_, end), increment in zip(cut.ranges, increments, strict=True):
        distances[moved_indices >= end] += increment
    return kept_positions, distances
