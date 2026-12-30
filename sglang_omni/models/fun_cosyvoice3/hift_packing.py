# SPDX-License-Identifier: Apache-2.0
"""Several streams' decode windows in one row of a HiFT batch.

The decode only looks left, by less than the context a window carries, and what a
hop's window holds past its emitted frames covers the look right. So a window can follow
another stream's in the same row and emit the samples it emits alone."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(kw_only=True, frozen=True)
class DecodeSpan:
    """One window's frames. A window from its history's start decodes from the row's left
    edge, a last chunk's up to the row's right edge."""

    frames: int
    is_first: bool
    is_last: bool


def minimum_row_count(spans: Sequence[DecodeSpan]) -> int:
    """The fewest rows that give every window the edge it needs."""
    return max(
        1, sum(span.is_first for span in spans), sum(span.is_last for span in spans)
    )


def pack_decode_rows(
    spans: Sequence[DecodeSpan], row_count: int
) -> tuple[list[list[int]], int]:
    """The windows of each row from left to right, and the longest row's frames: the
    longest remaining window goes to the shortest row."""
    assert row_count >= minimum_row_count(spans)
    longest_first = sorted(
        range(len(spans)), key=lambda index: spans[index].frames, reverse=True
    )
    rows = [[index] for index in longest_first if spans[index].is_first]
    rows += [[] for _ in range(row_count - len(rows))]
    row_frames = [sum(spans[index].frames for index in row) for row in rows]
    last_windows = [
        next((index for index in row if spans[index].is_last), None) for row in rows
    ]
    # note (XXXXRT): a lone window with both edges is its whole row.
    closed_rows = {row for row, last in enumerate(last_windows) if last is not None}
    for index in longest_first:
        if spans[index].is_first:
            continue
        else:
            pass
        open_rows = [
            row
            for row in range(row_count)
            if row not in closed_rows
            and not (spans[index].is_last and last_windows[row] is not None)
        ]
        row = min(open_rows, key=row_frames.__getitem__)
        row_frames[row] += spans[index].frames
        if spans[index].is_last:
            last_windows[row] = index
        else:
            rows[row].append(index)
    for row, last in enumerate(last_windows):
        if last is None or row in closed_rows:
            pass
        else:
            rows[row].append(last)
    return rows, max(row_frames)
