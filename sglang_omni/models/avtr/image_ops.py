# SPDX-License-Identifier: Apache-2.0
"""Affine crops of a float picture, and the points of a crop taken back to the picture."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def warp_affine(image: np.ndarray, matrix: np.ndarray, size: int) -> np.ndarray:
    """The size x size crop whose pixel (x, y) is the image's bilinear sample at the matrix's inverse of (x, y), zero outside the image."""
    forward = np.vstack([np.asarray(matrix, dtype=np.float64)[:2], (0, 0, 1)])
    inverse = np.linalg.inv(forward)
    rows, columns = image.shape[:2]
    x, y = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size))
    source_x = inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]
    source_y = inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]
    # note (XXXXRT666): With align_corners, -1 and 1 are the centers of the first and last pixels, so a pixel's center sits at its whole coordinate as the matrices assume.
    grid = np.stack(
        [2 * source_x / (columns - 1) - 1, 2 * source_y / (rows - 1) - 1], axis=-1
    )
    pixels = torch.from_numpy(
        np.ascontiguousarray(image, dtype=np.float64).reshape(rows, columns, -1)
    ).permute(2, 0, 1)[None]
    crop = F.grid_sample(
        pixels,
        torch.from_numpy(grid)[None],
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return crop[0].permute(1, 2, 0).reshape((size, size) + image.shape[2:]).numpy()


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:2, :2].T + matrix[:2, 2]


__all__ = ["transform_points", "warp_affine"]
