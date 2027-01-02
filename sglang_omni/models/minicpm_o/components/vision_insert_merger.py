# SPDX-License-Identifier: Apache-2.0
"""Window layout and patch merging for the MiniCPM-o 5.5 vision tower.

The hybrid vision tower attends within small windows and merges every window
into one token, so a slice's patch grid shrinks by the window size at that
point instead of at the end of the tower.
"""

from __future__ import annotations

import torch

WINDOW_KERNEL = (2, 2)
"""Attention window and merge kernel of the inserted vision block."""


def as_int(value: object) -> int:
    return int(value.item() if hasattr(value, "item") else value)


def normalize_window_kernel(raw: object) -> tuple[int, int]:
    """Return a positive (height, width) window kernel from a checkpoint field."""
    if raw is None:
        return WINDOW_KERNEL
    elif not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(
            f"window_kernel_size must be a pair of positive integers, got {raw!r}"
        )
    else:
        pass
    kernel = (as_int(raw[0]), as_int(raw[1]))
    if kernel[0] <= 0 or kernel[1] <= 0:
        raise ValueError(
            f"window_kernel_size must be a pair of positive integers, got {raw!r}"
        )
    else:
        pass
    return kernel


def window_attention_layout(
    tgt_sizes: torch.Tensor,
    window_kernel: tuple[int, int] = WINDOW_KERNEL,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return the reordering index, the real length of each window, and the widest window.

    Each image contributes one segment per window, row by row. A grid that does
    not divide by the window keeps the leftover patches in a shorter final
    window, so the segment lengths are not all equal.
    """
    window_h, window_w = window_kernel
    device = tgt_sizes.device
    sizes = tgt_sizes.tolist()
    if sizes and all(
        height > 0 and width > 0 and height % window_h == 0 and width % window_w == 0
        for height, width in sizes
    ):
        patch_counts = [height * width for height, width in sizes]
        total_patches = sum(patch_counts)
        patches = torch.arange(total_patches, device=device).split(patch_counts)
        window_indices = torch.cat(
            [
                grid.view(height // window_h, window_h, width // window_w, window_w)
                .transpose(1, 2)
                .flatten()
                for grid, (height, width) in zip(patches, sizes)
            ]
        )
        window_area = window_h * window_w
        window_lengths = torch.full(
            (total_patches // window_area,),
            window_area,
            dtype=torch.int32,
            device=device,
        )
        return window_indices, window_lengths, window_area
    else:
        pass

    indices: list[torch.Tensor] = []
    lengths: list[torch.Tensor] = []
    longest_window = 0
    offset = 0
    kernel_rows = torch.arange(window_h, device=device)
    kernel_cols = torch.arange(window_w, device=device)
    for height, width in sizes:
        window_rows = (height + window_h - 1) // window_h
        window_cols = (width + window_w - 1) // window_w
        patch_rows = (torch.arange(window_rows, device=device) * window_h)[
            :, None, None, None
        ] + kernel_rows[None, None, :, None]
        patch_cols = (torch.arange(window_cols, device=device) * window_w)[
            None, :, None, None
        ] + kernel_cols[None, None, None, :]
        in_bounds = (patch_rows < height) & (patch_cols < width)
        patch_indices = offset + patch_rows * width + patch_cols
        indices.append(patch_indices[in_bounds])
        window_lengths = in_bounds.sum(dim=(2, 3), dtype=torch.int32).reshape(-1)
        lengths.append(window_lengths)
        longest_window = max(longest_window, int(window_lengths.max()))
        offset += height * width
    return (
        torch.cat(indices),
        torch.cat(lengths),
        longest_window,
    )


def image_patch_offsets(tgt_sizes: torch.Tensor) -> torch.Tensor:
    """Return the patch offsets between images, one entry more than the image count."""
    counts = tgt_sizes[:, 0].to(torch.int64) * tgt_sizes[:, 1].to(torch.int64)
    return torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=tgt_sizes.device),
            counts.cumsum(0).to(torch.int32),
        ]
    )


def merge_window_patches(
    hidden_states: torch.Tensor,
    tgt_sizes: torch.Tensor,
    image_offsets: torch.Tensor | None,
    merge_kernel: tuple[int, int] = WINDOW_KERNEL,
    *,
    window_index: torch.Tensor | None = None,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Flatten each merge window into one row and return the new patch grids.

    With implicit packed offsets, window_index can supply the attention order.
    The merged row keeps the window mean as a residual, so the block adds
    detail rather than replacing what the tower already encoded.
    """
    merge_h, merge_w = merge_kernel
    sizes = tgt_sizes.tolist()
    if not sizes:
        return [], torch.zeros_like(tgt_sizes)
    else:
        pass
    device = tgt_sizes.device
    hidden_dim = hidden_states.shape[-1]
    row_counts: list[int] = []
    new_grids: list[list[int]] = []
    for height, width in sizes:
        if height % merge_h != 0 or width % merge_w != 0:
            raise ValueError(
                f"patch grid {height}x{width} is not divisible by the merge "
                f"{merge_h}x{merge_w}"
            )
        else:
            pass
        rows = height // merge_h
        columns = width // merge_w
        row_counts.append(rows * columns)
        new_grids.append([rows, columns])
    if (
        image_offsets is None
        and window_index is not None
        and all(height > 0 and width > 0 for height, width in sizes)
    ):
        all_indices = window_index.view(-1, merge_h * merge_w)
    else:
        offsets = (
            image_patch_offsets(tgt_sizes) if image_offsets is None else image_offsets
        ).tolist()
        kernel_rows = torch.arange(merge_h, device=device)
        kernel_cols = torch.arange(merge_w, device=device)
        index_parts: list[torch.Tensor] = []
        for index, (rows, columns) in enumerate(new_grids):
            width = columns * merge_w
            patch_rows = (torch.arange(rows, device=device) * merge_h)[
                :, None, None, None
            ] + kernel_rows[None, None, :, None]
            patch_cols = (torch.arange(columns, device=device) * merge_w)[
                None, :, None, None
            ] + kernel_cols[None, None, None, :]
            patch_indices = offsets[index] + patch_rows * width + patch_cols
            index_parts.append(patch_indices.reshape(rows * columns, merge_h * merge_w))
        all_indices = torch.cat(index_parts, dim=0)
    gathered = hidden_states[0][all_indices]
    flat_rows = gathered.reshape(-1, merge_h * merge_w * hidden_dim)
    residual_rows = gathered.mean(dim=1)
    merged = list(zip(flat_rows.split(row_counts), residual_rows.split(row_counts)))
    new_sizes = torch.tensor(new_grids, dtype=tgt_sizes.dtype, device=tgt_sizes.device)
    return merged, new_sizes
