# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from sglang_omni.models.avtr.image_ops import warp_affine

SIZE = 16


def ramp() -> np.ndarray:
    rows, columns = np.mgrid[0:40, 0:60].astype(np.float64)
    return np.stack([columns, rows], axis=-1)


@pytest.mark.parametrize(
    ("matrix", "source_x", "source_y"),
    [
        (
            [[2.0, 0.0, -10.0], [0.0, 2.0, -6.0]],
            lambda x, y: (x + 10) / 2,
            lambda x, y: (y + 6) / 2,
        ),
        (
            [[0.0, -1.0, 15.0], [1.0, 0.0, 0.0]],
            lambda x, y: y,
            lambda x, y: 15 - x,
        ),
    ],
)
def test_a_crops_pixel_is_the_picture_at_the_matrixs_inverse_of_it(
    matrix, source_x, source_y
):
    crop = warp_affine(ramp(), np.array(matrix), SIZE)
    x, y = np.meshgrid(np.arange(float(SIZE)), np.arange(float(SIZE)))
    assert crop.shape == (SIZE, SIZE, 2)
    assert np.allclose(crop[..., 0], source_x(x, y))
    assert np.allclose(crop[..., 1], source_y(x, y))


def test_a_crop_is_zero_outside_the_picture():
    crop = warp_affine(
        np.ones((40, 60, 1)), np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 0.0]]), SIZE
    )
    assert crop.shape == (SIZE, SIZE, 1)
    assert np.allclose(crop[:, :5], 0.0)
    assert np.allclose(crop[:, 5:], 1.0)
