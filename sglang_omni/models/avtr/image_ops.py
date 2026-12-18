# SPDX-License-Identifier: Apache-2.0
# The interpolation follows OpenCV 4 (Apache-2.0) resize and warpAffine.

from __future__ import annotations

import numpy as np

INTER_BITS = 5
INTER_TABLE = 1 << INTER_BITS
AFFINE_BITS = 10
RESIZE_COEFFICIENT_SCALE = 2048


def linear_taps(
    source_size: int, target_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OpenCV's INTER_LINEAR taps: the first index, the second index and the second tap's float32 weight of each target pixel."""
    scale = source_size / target_size
    position = ((np.arange(target_size) + 0.5) * scale - 0.5).astype(np.float32)
    first = np.floor(position).astype(np.int64)
    fraction = (position - first).astype(np.float32)
    low = first < 0
    high = first >= source_size - 1
    fraction[low | high] = 0
    first = np.clip(first, 0, source_size - 1)
    return first, np.minimum(first + 1, source_size - 1), fraction


def resize_linear_uint8(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """OpenCV's fixed-point INTER_LINEAR resize of a uint8 image, its vertical pass as the SIMD kernel rounds."""
    width, height = size
    x0, x1, fx = linear_taps(image.shape[1], width)
    y0, y1, fy = linear_taps(image.shape[0], height)
    ax1 = np.rint(fx * RESIZE_COEFFICIENT_SCALE).astype(np.int64)
    ax0 = np.rint((np.float32(1) - fx) * RESIZE_COEFFICIENT_SCALE).astype(np.int64)
    by1 = np.rint(fy * RESIZE_COEFFICIENT_SCALE).astype(np.int64)
    by0 = np.rint((np.float32(1) - fy) * RESIZE_COEFFICIENT_SCALE).astype(np.int64)
    pixels = image.astype(np.int64)
    rows = pixels[:, x0] * ax0[None, :, None] + pixels[:, x1] * ax1[None, :, None]
    top = ((rows[y0] >> 4) * by0[:, None, None]) >> 16
    bottom = ((rows[y1] >> 4) * by1[:, None, None]) >> 16
    return np.clip((top + bottom + 2) >> 2, 0, 255).astype(np.uint8)


def resize_linear_float(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """OpenCV's INTER_LINEAR resize of a float64 image, float32 weights summed in float64."""
    width, height = size
    x0, x1, fx = linear_taps(image.shape[1], width)
    y0, y1, fy = linear_taps(image.shape[0], height)
    rows = image[:, x0] * (np.float32(1) - fx)[None, :, None].astype(
        np.float64
    ) + image[:, x1] * fx[None, :, None].astype(np.float64)
    return rows[y0] * (np.float32(1) - fy)[:, None, None].astype(np.float64) + rows[
        y1
    ] * fy[:, None, None].astype(np.float64)


def warp_affine(image: np.ndarray, matrix: np.ndarray, size: int) -> np.ndarray:
    """OpenCV's bilinear warpAffine of a float64 image with a zero border: coordinates in 1/32 pixel, float32 weights."""
    m = np.asarray(matrix, dtype=np.float64)[:2].ravel().copy()
    determinant = m[0] * m[4] - m[1] * m[3]
    determinant = 1.0 / determinant if determinant != 0 else 0.0
    m[0], m[4] = m[4] * determinant, m[0] * determinant
    m[1] *= -determinant
    m[3] *= -determinant
    m[2], m[5] = -m[0] * m[2] - m[1] * m[5], -m[3] * m[2] - m[4] * m[5]
    scale = 1 << AFFINE_BITS
    round_delta = scale // INTER_TABLE // 2
    columns = np.arange(size, dtype=np.float64)
    x = (
        np.rint((m[1] * columns + m[2]) * scale).astype(np.int64)[:, None]
        + round_delta
        + np.rint(m[0] * columns * scale).astype(np.int64)[None, :]
    ) >> (AFFINE_BITS - INTER_BITS)
    y = (
        np.rint((m[4] * columns + m[5]) * scale).astype(np.int64)[:, None]
        + round_delta
        + np.rint(m[3] * columns * scale).astype(np.int64)[None, :]
    ) >> (AFFINE_BITS - INTER_BITS)
    sx, sy = x >> INTER_BITS, y >> INTER_BITS
    fx = (x & (INTER_TABLE - 1)).astype(np.float32) / INTER_TABLE
    fy = (y & (INTER_TABLE - 1)).astype(np.float32) / INTER_TABLE
    rows, cols = image.shape[:2]
    out = np.zeros((size, size) + image.shape[2:], dtype=np.float64)
    for dy, dx, weight in (
        (0, 0, (np.float32(1) - fx) * (np.float32(1) - fy)),
        (0, 1, fx * (np.float32(1) - fy)),
        (1, 0, (np.float32(1) - fx) * fy),
        (1, 1, fx * fy),
    ):
        px, py = sx + dx, sy + dy
        inside = (px >= 0) & (px < cols) & (py >= 0) & (py < rows)
        taps = image[np.clip(py, 0, rows - 1), np.clip(px, 0, cols - 1)]
        taps[~inside] = 0
        out += taps * weight.astype(np.float64)[..., None]
    return out


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:2, :2].T + matrix[:2, 2]
