# SPDX-License-Identifier: Apache-2.0
"""Cache-hit image metadata must reproduce the checkpoint's placeholder schema."""

from __future__ import annotations

import numpy as np

from sglang_omni.models.minicpm_o.components.image_processing import (
    MetadataOnlyImageProcessor,
)


class FakeSliceGeometry:
    def __init__(
        self,
        *,
        overview_size: tuple[int, int],
        grid: list[int] | None,
        refined_size: tuple[int, int],
        patch_size: int = 14,
    ) -> None:
        self.max_slice_nums = 4
        self.scale_resolution = 448
        self.patch_size = patch_size
        self.slice_mode = True
        self.mean = np.zeros(3, dtype=np.float64)
        self.std = np.ones(3, dtype=np.float64)
        self.overview_size = overview_size
        self.grid = grid
        self.refined_size = refined_size

    def get_sliced_grid(
        self, image_size: tuple[int, int], max_slice_nums: int
    ) -> list[int] | None:
        original_width, original_height = image_size
        del original_width, original_height
        return self.grid if max_slice_nums > 1 else None

    def find_best_resize(
        self,
        original_size: tuple[int, int],
        scale_resolution: int,
        patch_size: int,
        allow_upscale: bool = False,
    ) -> tuple[int, int]:
        return self.overview_size

    def get_refine_size(
        self,
        original_size: tuple[int, int],
        grid: list[int],
        scale_resolution: int,
        patch_size: int,
        allow_upscale: bool = False,
    ) -> tuple[int, int]:
        return self.refined_size


class Sized:
    def __init__(self, width: int, height: int) -> None:
        self.size = (width, height)


def test_metadata_only_processor_accepts_downsample_mode_and_reports_schema() -> None:
    geometry = FakeSliceGeometry(
        overview_size=(448, 224),
        grid=[2, 1],
        refined_size=(896, 448),
    )
    processor = MetadataOnlyImageProcessor(geometry)

    features = processor(
        [[Sized(1200, 600)]],
        max_slice_nums=4,
        downsample_mode="4x",
    )

    assert features["pixel_values"] == [[]]
    assert features["grids"] == [[[2, 1]]]
    assert features["source_image_visual_tokens"] == [[128]]
    assert features["patch_visual_tokens"] == [[256]]
    assert features["tgt_sizes"][0].tolist() == [[16, 32], [32, 32], [32, 32]]

    default_features = processor([[Sized(1200, 600)]], max_slice_nums=4)
    assert default_features["source_image_visual_tokens"] == [[32]]
    assert default_features["patch_visual_tokens"] == [[64]]


def test_metadata_only_processor_ignores_tiles_when_grid_is_absent() -> None:
    geometry = FakeSliceGeometry(
        overview_size=(448, 224),
        grid=None,
        refined_size=(896, 448),
    )
    processor = MetadataOnlyImageProcessor(geometry)

    features = processor(
        [[Sized(1200, 600)]],
        max_slice_nums=1,
        downsample_mode="4x",
    )

    assert features["grids"] == [[[0, 0]]]
    assert features["source_image_visual_tokens"] == [[128]]
    assert features["patch_visual_tokens"] == [[0]]
