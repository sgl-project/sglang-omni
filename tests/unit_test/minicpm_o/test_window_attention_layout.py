# SPDX-License-Identifier: Apache-2.0
"""Window ordering and attention lengths for MiniCPM-o vision slices."""

import pytest
import torch

from sglang_omni.models.minicpm_o.components.vision_insert_merger import (
    window_attention_layout,
)


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.accelerator)])
def device(request: pytest.FixtureRequest) -> str:
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    else:
        return request.param


@pytest.mark.parametrize(
    ("sizes", "kernel"),
    [([(32, 32)] * count, (2, 2)) for count in (1, 4, 16)]
    + [
        ([(24, 40), (32, 32), (40, 24), (20, 20)], (2, 2)),
        ([(6, 8), (9, 4)], (3, 2)),
    ],
)
def test_full_windows_match_partial_window_path_without_scalar_reads(
    device: str, sizes: list[tuple[int, int]], kernel: tuple[int, int]
) -> None:
    """A trailing single patch forces the general path without changing earlier windows."""
    grids = torch.tensor(sizes, dtype=torch.int32, device=device)
    reference = torch.tensor([*sizes, (1, 1)], dtype=torch.int32, device=device)
    expected_indices, expected_lengths, expected_max = window_attention_layout(
        reference, kernel
    )
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as trace:
        indices, lengths, longest = window_attention_layout(grids, kernel)
    assert {"aten::nonzero", "aten::item"}.isdisjoint(
        event.key for event in trace.key_averages()
    )
    torch.testing.assert_close(indices, expected_indices[:-1], rtol=0, atol=0)
    torch.testing.assert_close(lengths, expected_lengths[:-1], rtol=0, atol=0)
    assert isinstance(longest, int) and longest == expected_max


def test_partial_windows_keep_edge_patches(device: str) -> None:
    grids = torch.tensor([[3, 3], [1, 2]], device=device)
    indices, lengths, longest = window_attention_layout(grids)
    assert indices.tolist() == [0, 1, 3, 4, 2, 5, 6, 7, 8, 9, 10]
    assert lengths.tolist() == [4, 2, 2, 1, 2]
    assert longest == 4


@pytest.mark.parametrize("sizes", [[], [(0, 2)], [(2, 0)]])
def test_empty_grids_still_raise(device: str, sizes: list[tuple[int, int]]) -> None:
    grids = torch.tensor(sizes, dtype=torch.int32, device=device).reshape(-1, 2)
    with pytest.raises((RuntimeError, ValueError), match="non-empty|reduction dim"):
        window_attention_layout(grids)
