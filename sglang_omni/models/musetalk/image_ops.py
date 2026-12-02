# SPDX-License-Identifier: Apache-2.0
# Integer arithmetic of OpenCV 4.9 (Apache-2.0) warpAffine, resize and GaussianBlur on uint8 images.
"""The OpenCV image operations MuseTalk's avatar preparation runs, in NumPy, with OpenCV's rounding."""

from __future__ import annotations

import functools
import math
from fractions import Fraction

import numpy as np


def solve_lu(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.copy()
    b = b.copy()
    n = len(b)
    for i in range(n):
        k = i
        for j in range(i + 1, n):
            if abs(a[j, i]) > abs(a[k, i]):
                k = j
            else:
                pass
        if k != i:
            a[[i, k], i:] = a[[k, i], i:]
            b[[i, k]] = b[[k, i]]
        else:
            pass
        d = -1.0 / a[i, i]
        for j in range(i + 1, n):
            alpha = a[j, i] * d
            for c in range(i + 1, n):
                a[j, c] += alpha * a[i, c]
            b[j] += alpha * b[i]
    for i in range(n - 1, -1, -1):
        s = b[i]
        for c in range(i + 1, n):
            s -= a[i, c] * b[c]
        b[i] = s / a[i, i]
    return b


def affine_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    a = np.zeros((6, 6))
    b = np.zeros(6)
    for i in range(3):
        a[2 * i, 0:2] = a[2 * i + 1, 3:5] = src[i]
        a[2 * i, 2] = a[2 * i + 1, 5] = 1
        b[2 * i : 2 * i + 2] = dst[i]
    return solve_lu(a, b).reshape(2, 3)


def warp_affine(
    image: np.ndarray, matrix: np.ndarray, size: tuple[int, int]
) -> np.ndarray:
    m = np.asarray(matrix, dtype=np.float64).ravel().copy()
    d = m[0] * m[4] - m[1] * m[3]
    d = 1.0 / d if d != 0 else 0.0
    m[0], m[4] = m[4] * d, m[0] * d
    m[1] *= -d
    m[3] *= -d
    m[2], m[5] = -m[0] * m[2] - m[1] * m[5], -m[3] * m[2] - m[4] * m[5]
    width, height = size
    xs = np.arange(width, dtype=np.float64)
    ys = np.arange(height, dtype=np.float64)
    adelta = np.rint(m[0] * xs * 1024).astype(np.int64)
    bdelta = np.rint(m[3] * xs * 1024).astype(np.int64)
    x0 = np.rint((m[1] * ys + m[2]) * 1024).astype(np.int64) + 16
    y0 = np.rint((m[4] * ys + m[5]) * 1024).astype(np.int64) + 16
    x = (x0[:, None] + adelta[None, :]) >> 5
    y = (y0[:, None] + bdelta[None, :]) >> 5
    sx = np.clip(x >> 5, -32768, 32767)
    sy = np.clip(y >> 5, -32768, 32767)
    fx = x & 31
    fy = y & 31
    rows, cols = image.shape[:2]
    out = np.zeros((height, width) + image.shape[2:], dtype=np.int64)
    for dy, dx, weight in (
        (0, 0, (32 - fx) * (32 - fy)),
        (0, 1, fx * (32 - fy)),
        (1, 0, (32 - fx) * fy),
        (1, 1, fx * fy),
    ):
        px = sx + dx
        py = sy + dy
        inside = (px >= 0) & (px < cols) & (py >= 0) & (py < rows)
        taps = image[np.clip(py, 0, rows - 1), np.clip(px, 0, cols - 1)].astype(
            np.int64
        )
        taps[~inside] = 0
        weight = weight * 32
        out += taps * (weight[..., None] if image.ndim == 3 else weight)
    return np.clip((out + (1 << 14)) >> 15, 0, 255).astype(np.uint8)


def lanczos4_coefficients(x: np.float32) -> np.ndarray:
    s45 = 0.70710678118654752440084436210485
    cs = (
        (1, 0),
        (-s45, -s45),
        (0, 1),
        (s45, -s45),
        (-1, 0),
        (s45, s45),
        (0, -1),
        (-s45, s45),
    )
    y0 = -float(x + np.float32(3)) * math.pi * 0.25
    s0, c0 = math.sin(y0), math.cos(y0)
    coeffs = np.zeros(8, dtype=np.float32)
    total = np.float32(0)
    for i in range(8):
        offset = np.float32(x + np.float32(3)) - np.float32(i)
        if abs(offset) >= np.float32(1e-6):
            y = -float(offset) * math.pi * 0.25
            coeffs[i] = np.float32((cs[i][0] * s0 + cs[i][1] * c0) / (y * y))
        else:
            coeffs[i] = np.float32(1e30)
        total = np.float32(total + coeffs[i])
    return coeffs * np.float32(np.float32(1) / total)


@functools.lru_cache(maxsize=1024)
def lanczos4_taps(src_size: int, dst_size: int) -> tuple[np.ndarray, np.ndarray]:
    scale = 1.0 / (dst_size / src_size)
    index = np.zeros((dst_size, 8), dtype=np.int64)
    weight = np.zeros((dst_size, 8), dtype=np.int64)
    for d in range(dst_size):
        f = np.float32((d + 0.5) * scale - 0.5)
        s = math.floor(f)
        f = np.float32(f - np.float32(s))
        index[d] = np.clip(np.arange(s - 3, s + 5), 0, src_size - 1)
        weight[d] = np.rint(lanczos4_coefficients(f) * np.float32(2048))
    return index, weight


def resize_lanczos4(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    if image.shape[1] == width and image.shape[0] == height:
        return image.copy()
    else:
        pass
    x_index, x_weight = lanczos4_taps(image.shape[1], width)
    y_index, y_weight = lanczos4_taps(image.shape[0], height)
    pixels = image.astype(np.int64)
    x_weight = x_weight.reshape(x_weight.shape + (1,) * (image.ndim - 2))
    rows = sum(pixels[:, x_index[:, k]] * x_weight[:, k] for k in range(8))
    y_weight = y_weight.reshape(y_weight.shape + (1,) * (image.ndim - 1))
    out = sum(rows[y_index[:, k]] * y_weight[:, k] for k in range(8))
    return np.clip((out + (1 << 21)) >> 22, 0, 255).astype(np.uint8)


SMALL_GAUSSIAN_KERNELS = {
    3: (64, 128, 64),
    5: (16, 64, 96, 64, 16),
    7: (8, 28, 56, 72, 56, 28, 8),
    9: (4, 13, 30, 51, 60, 51, 30, 13, 4),
}


def gaussian_kernel(size: int) -> np.ndarray:
    if size in SMALL_GAUSSIAN_KERNELS:
        return np.array(SMALL_GAUSSIAN_KERNELS[size], dtype=np.int64)
    else:
        pass
    # Note (Junnan Li): OpenCV computes this sigma with one fused multiply-add, so it is rounded once.
    sigma = float(Fraction(size) * Fraction(0.15) + Fraction(0.35))
    scale = -0.125 / (sigma * sigma)
    half = (size - 1) // 2
    values = [
        math.exp(float(x * x) * scale) for x in range(1 - size, 1 - size + 2 * half, 2)
    ]
    total = 2 * sum(values) + 1
    kernel = np.zeros(size, dtype=np.int64)
    error = 0.0
    for i, value in enumerate(values):
        adjusted = value * (1.0 / total) * 256 + error
        kernel[i] = kernel[size - 1 - i] = round(adjusted)
        error = adjusted - kernel[i]
    kernel[half] = 256 - 2 * kernel[:half].sum()
    return kernel


def gaussian_blur(image: np.ndarray, size: int) -> np.ndarray:
    if size == 1:
        return image.copy()
    else:
        pass
    kernel = gaussian_kernel(size)
    half = size // 2
    padded = np.pad(image.astype(np.int64), half, mode="reflect")
    rows = sum(kernel[i] * padded[:, i : i + image.shape[1]] for i in range(size))
    out = sum(kernel[i] * rows[i : i + image.shape[0]] for i in range(size))
    return np.clip((out + (1 << 15)) >> 16, 0, 255).astype(np.uint8)


__all__ = ["affine_transform", "gaussian_blur", "resize_lanczos4", "warp_affine"]
