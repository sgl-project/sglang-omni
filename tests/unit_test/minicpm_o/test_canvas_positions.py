# SPDX-License-Identifier: Apache-2.0
"""Tests for the canvas rotary positions of a MiniCPM-o prompt."""

from __future__ import annotations

import torch

from sglang_omni.models.minicpm_o.canvas_positions import (
    CanvasSpecialTokens,
    canvas_position_ids,
    compute_llm_grid,
)

IMAGE_START = 1000
IMAGE_END = 1001
SLICE_START = 1002
SLICE_END = 1003
NEWLINE = 1004
TEXT = 1005

SPECIAL = CanvasSpecialTokens(
    image_start=IMAGE_START,
    image_end=IMAGE_END,
    slice_start=SLICE_START,
    slice_end=SLICE_END,
    newline=NEWLINE,
)

# A 256-patch vision grid whose connector emits 64 tokens, so the canvas cell is 4 by 4 patches.
VISION_GRID = (16, 16)
CONNECTOR_TOKENS = 64


def build(blocks: list[tuple]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Turn block descriptions into input ids, image bounds and target patch grids."""
    input_ids: list[int] = []
    bounds: list[list[int]] = []
    grids: list[tuple[int, int]] = []
    for block in blocks:
        if block[0] == "text":
            input_ids.extend([TEXT] * block[1])
            continue
        else:
            pass
        _, tokens, grid, slices = block
        input_ids.append(IMAGE_START)
        start = len(input_ids)
        input_ids.extend([TEXT] * tokens)
        bounds.append([start, len(input_ids)])
        grids.append(grid)
        input_ids.append(IMAGE_END)
        for _ in range(slices):
            input_ids.append(SLICE_START)
            start = len(input_ids)
            input_ids.extend([TEXT] * tokens)
            bounds.append([start, len(input_ids)])
            grids.append(grid)
            input_ids.append(SLICE_END)
        if slices:
            input_ids.append(NEWLINE)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(bounds, dtype=torch.long).reshape(-1, 2),
        torch.tensor(grids, dtype=torch.long).reshape(-1, 2),
    )


def positions(blocks: list[tuple]) -> torch.Tensor:
    input_ids, bounds, grids = build(blocks)
    return canvas_position_ids(input_ids, bounds, grids, SPECIAL)


def test_compute_llm_grid_divides_the_vision_grid() -> None:
    assert compute_llm_grid(64, 16, 16) == (8, 8)


def test_compute_llm_grid_returns_the_vision_grid_when_tokens_match_patches() -> None:
    assert compute_llm_grid(256, 16, 16) == (16, 16)


def test_compute_llm_grid_rejects_impossible_shapes() -> None:
    assert compute_llm_grid(0, 16, 16) == (0, 0)
    assert compute_llm_grid(64, 0, 16) == (0, 0)
    assert compute_llm_grid(300, 16, 16) == (0, 0)


def test_text_without_images_stays_on_the_linear_axis() -> None:
    result = positions([("text", 6)])
    expected = torch.arange(6).unsqueeze(0).expand(3, -1)
    assert torch.equal(result, expected)


def test_one_image_places_its_grid_and_resumes_text_after_it() -> None:
    result = positions(
        [("text", 2), ("image", CONNECTOR_TOKENS, VISION_GRID, 0), ("text", 3)]
    )
    assert result[0, :2].tolist() == [0, 1]
    base = 2
    image_start = 3
    assert result[0, 2:-3].unique().tolist() == [base]
    # The connector grid is 8 by 8, so the first eight tokens share row base and step in column.
    assert result[1, image_start : image_start + 8].tolist() == [base] * 8
    assert result[2, image_start : image_start + 8].tolist() == [
        base + offset for offset in range(8)
    ]
    # Text after the canvas resumes one past its extent and keeps counting.
    assert result[0, -3:].tolist() == [base + 8 + 1, base + 8 + 2, base + 8 + 3]


def test_slices_extend_the_canvas_width() -> None:
    without_slices = positions(
        [("image", CONNECTOR_TOKENS, VISION_GRID, 0), ("text", 1)]
    )
    with_slices = positions([("image", CONNECTOR_TOKENS, VISION_GRID, 2), ("text", 1)])
    assert with_slices.shape[1] > without_slices.shape[1]
    # Two slices sit side by side, so the canvas is twice as wide and the newline before the
    # trailing text starts one past it.
    assert without_slices[0, -1].item() == 8 + 1
    assert with_slices[0, -2].item() == 16 + 1
    assert with_slices[0, -1].item() == 16 + 2


def test_positions_are_monotonic_across_the_text_after_an_image() -> None:
    result = positions(
        [("text", 4), ("image", CONNECTOR_TOKENS, VISION_GRID, 1), ("text", 5)]
    )
    tail = result[0, -5:].tolist()
    assert tail == sorted(tail)
    assert tail[-1] > tail[0]
