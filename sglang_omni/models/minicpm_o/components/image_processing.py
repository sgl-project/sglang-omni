# SPDX-License-Identifier: Apache-2.0

"""Pillow-compatible CUDA image resizing and patch packing."""

import math
from functools import lru_cache
from typing import Protocol, TypedDict

import numpy as np
import torch
import triton
import triton.language as tl
from numpy.typing import NDArray
from PIL import Image

RESAMPLE_PRECISION_BITS = 22
RESAMPLE_BLOCK_SIZE = 256


def token_divisor_for(downsample_mode: str | None, default: str = "16x") -> int:
    """Patches per visual token: 4 for 4x, 16 for 16x.

    The prompt expands each image placeholder with this divisor, so it must match
    the encoder's merge factor or the placeholders and embeddings disagree.
    """
    mode = downsample_mode or default
    if mode == "4x":
        return 4
    elif mode == "16x":
        return 16
    else:
        raise ValueError(f"downsample_mode must be '16x' or '4x', got {mode!r}")


class SliceGeometry(Protocol):
    max_slice_nums: int
    scale_resolution: int
    patch_size: int
    slice_mode: bool
    mean: NDArray[np.float64]
    std: NDArray[np.float64]

    def get_sliced_grid(
        self, image_size: tuple[int, int], max_slice_nums: int
    ) -> list[int] | None: ...

    def find_best_resize(
        self,
        original_size: tuple[int, int],
        scale_resolution: int,
        patch_size: int,
        allow_upscale: bool = False,
    ) -> tuple[int, int]: ...

    def get_refine_size(
        self,
        original_size: tuple[int, int],
        grid: list[int],
        scale_resolution: int,
        patch_size: int,
        allow_upscale: bool = False,
    ) -> tuple[int, int]: ...


class SizedImage(Protocol):
    """Anything that reports a frame size, such as a PIL image or a placeholder."""

    @property
    def size(self) -> tuple[int, int]: ...


def normalize_image_batches(
    images: SizedImage | list[SizedImage] | list[list[SizedImage]] | None,
) -> list[list[SizedImage]]:
    """Normalize the checkpoint processor's image argument into image batches."""
    if images is None:
        return [[]]
    elif isinstance(images, (list, tuple)):
        if images and isinstance(images[0], (list, tuple)):
            return [list(image_batch) for image_batch in images]
        else:
            return [list(images)]
    else:
        return [[images]]


def processor_slice_limit(
    geometry: SliceGeometry, max_slice_nums: int | None, return_tensors: str
) -> int:
    """Validate the tensor format and resolve the checkpoint's slice limit."""
    if return_tensors != "pt":
        raise ValueError("MiniCPM-o image preprocessing requires return_tensors='pt'")
    else:
        pass
    return geometry.max_slice_nums if max_slice_nums is None else max_slice_nums


class ImageFeatures(TypedDict):
    pixel_values: list[list[torch.Tensor]]
    image_sizes: list[list[tuple[int, int]]]
    tgt_sizes: list[torch.Tensor]
    grids: list[list[list[int]]]
    source_image_visual_tokens: list[list[int]]
    patch_visual_tokens: list[list[int]]


def slice_output_layout(
    geometry: SliceGeometry,
    image_size: tuple[int, int],
    slice_limit: int,
) -> list[tuple[tuple[int, int], list[int] | None]]:
    """Return each output size and, for a tiled output, its (columns, rows) grid."""
    if geometry.slice_mode:
        grid = geometry.get_sliced_grid(image_size, slice_limit)
        overview_size = geometry.find_best_resize(
            image_size,
            geometry.scale_resolution,
            geometry.patch_size,
            allow_upscale=grid is None,
        )
        output_layout = [(overview_size, None)]
        if grid is not None:
            output_layout.append(
                (
                    geometry.get_refine_size(
                        image_size,
                        grid,
                        geometry.scale_resolution,
                        geometry.patch_size,
                        allow_upscale=True,
                    ),
                    grid,
                )
            )
        else:
            pass
    else:
        output_layout = [(image_size, None)]
    return output_layout


def slice_tile_boxes(
    width: int, height: int, grid: list[int] | None
) -> list[tuple[int, int, int, int]]:
    """Return (top, bottom, left, right) pixel bounds for each tile of one output."""
    if grid is None:
        return [(0, height, 0, width)]
    else:
        tile_columns, tile_rows = grid
        assert tile_columns > 0 and tile_rows > 0, f"Invalid slice grid: {grid}"
        assert (
            width % tile_columns == 0 and height % tile_rows == 0
        ), f"Refined image size {(width, height)} is not divisible by grid {grid}"
        tile_width = width // tile_columns
        tile_height = height // tile_rows
        return [
            (top, top + tile_height, left, left + tile_width)
            for top in range(0, height, tile_height)
            for left in range(0, width, tile_width)
        ]


def slice_patch_grid(
    slice_height: int, slice_width: int, patch_size: int
) -> tuple[int, int]:
    """Return (patch_rows, patch_columns) for one slice, asserting exact divisibility."""
    assert (
        slice_height % patch_size == 0 and slice_width % patch_size == 0
    ), f"Slice size {(slice_height, slice_width)} is not divisible by patch_size {patch_size}"
    return slice_height // patch_size, slice_width // patch_size


def slice_visual_token_counts(
    geometry: SliceGeometry,
    output_layout: list[tuple[tuple[int, int], list[int] | None]],
    token_divisor: int,
) -> tuple[list[int], int, int]:
    """Return one image's (grid, source tokens, per-slice patch tokens)."""
    grid = output_layout[1][1] if len(output_layout) > 1 else None
    grid_record = [int(grid[0]), int(grid[1])] if grid is not None else [0, 0]
    patch_size = geometry.patch_size
    source_width, source_height = output_layout[0][0]
    source_tokens = (
        source_width * source_height // (patch_size * patch_size * token_divisor)
    )
    if len(output_layout) > 1:
        refine_width, refine_height = output_layout[1][0]
        # Each slice of the refined grid has its own placeholder.
        slice_width = refine_width // int(grid[0])
        slice_height = refine_height // int(grid[1])
        patch_tokens = (
            slice_width * slice_height // (patch_size * patch_size * token_divisor)
        )
    else:
        patch_tokens = 0
    return grid_record, source_tokens, patch_tokens


class MetadataOnlyImageProcessor:
    """Report slice geometry and target sizes without reading pixel values."""

    def __init__(self, geometry: SliceGeometry) -> None:
        self.geometry = geometry

    @torch.inference_mode()
    def __call__(
        self,
        images: SizedImage | list[SizedImage] | list[list[SizedImage]] | None = None,
        do_pad: bool = True,
        max_slice_nums: int | None = 1,
        return_tensors: str = "pt",
        downsample_mode: str | None = None,
    ) -> ImageFeatures:
        """Match the checkpoint's image features except for the pixel values.

        do_pad is retained for the checkpoint processor contract. The checkpoint
        processor expands each image placeholder into the visual-token counts
        this feature set carries, so they must match the pixel path.
        """
        geometry = self.geometry
        slice_limit = processor_slice_limit(geometry, max_slice_nums, return_tensors)
        mode = downsample_mode or getattr(geometry, "downsample_mode", "16x")
        token_divisor = token_divisor_for(mode)
        image_batches = normalize_image_batches(images)
        size_batches: list[list[tuple[int, int]]] = []
        target_batches: list[torch.Tensor] = []
        grid_batches: list[list[list[int]]] = []
        source_token_batches: list[list[int]] = []
        patch_token_batches: list[list[int]] = []
        for image_batch in image_batches:
            original_sizes: list[tuple[int, int]] = []
            target_sizes: list[tuple[int, int]] = []
            grids: list[list[int]] = []
            source_visual_tokens: list[int] = []
            patch_visual_tokens: list[int] = []
            for image in image_batch:
                original_sizes.append(image.size)
                output_layout = slice_output_layout(geometry, image.size, slice_limit)
                grid_record, source_tokens, patch_tokens = slice_visual_token_counts(
                    geometry, output_layout, token_divisor
                )
                grids.append(grid_record)
                source_visual_tokens.append(source_tokens)
                patch_visual_tokens.append(patch_tokens)
                for (width, height), grid in output_layout:
                    for top, bottom, left, right in slice_tile_boxes(
                        width, height, grid
                    ):
                        target_sizes.append(
                            slice_patch_grid(
                                bottom - top, right - left, geometry.patch_size
                            )
                        )
            size_batches.append(original_sizes)
            target_batches.append(
                torch.tensor(target_sizes, dtype=torch.int64).reshape(-1, 2)
            )
            grid_batches.append(grids)
            source_token_batches.append(source_visual_tokens)
            patch_token_batches.append(patch_visual_tokens)
        return {
            "pixel_values": [[] for _ in image_batches],
            "image_sizes": size_batches,
            "tgt_sizes": target_batches,
            "grids": grid_batches,
            "source_image_visual_tokens": source_token_batches,
            "patch_visual_tokens": patch_token_batches,
        }


# note (YzXiao101): A live stream can switch resolutions at any frame. Reuse the two axis kernels across image sizes and filter widths.
@triton.jit(
    do_not_specialize=[
        "input_width",
        "input_height",
        "output_width",
        "output_height",
        "taps",
    ]
)
def resize_pass(
    pixels: tl.tensor,
    coefficients: tl.tensor,
    starts: tl.tensor,
    output: tl.tensor,
    input_width: tl.tensor,
    input_height: tl.tensor,
    output_width: tl.tensor,
    output_height: tl.tensor,
    taps: tl.tensor,
    horizontal: tl.constexpr,
    block_size: tl.constexpr,
    precision_bits: tl.constexpr,
) -> None:
    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    valid = offsets < 3 * output_width * output_height
    columns = offsets % output_width
    rows = offsets // output_width % output_height
    channels = offsets // (output_width * output_height)
    coordinate = columns if horizontal else rows
    start = tl.load(starts + coordinate, valid, other=0)
    total = tl.full((block_size,), 1 << (precision_bits - 1), tl.int32)
    for tap in range(taps):
        source_columns = start + tap if horizontal else columns
        source_rows = rows if horizontal else start + tap
        weight = tl.load(coefficients + coordinate * taps + tap, valid, other=0)
        source = (channels * input_height + source_rows) * input_width + source_columns
        value = tl.load(
            pixels + source,
            valid & (source_columns < input_width) & (source_rows < input_height),
            other=0,
        ).to(tl.int32)
        total += value * weight
    tl.store(
        output + offsets,
        tl.minimum(tl.maximum(total >> precision_bits, 0), 255),
        valid,
    )


class CUDAImageProcessor:
    """Reuse device constants and fixed-point bicubic filters across requests."""

    def __init__(self, geometry: SliceGeometry, device: torch.device) -> None:
        self.geometry = geometry
        self.device = device
        values = np.arange(256, dtype=np.float32)[None, :] / np.float32(255)
        normalized = (
            values - np.asarray(geometry.mean, dtype=np.float32)[:, None]
        ) / np.asarray(geometry.std, dtype=np.float32)[:, None]
        self.normalized_pixels = torch.from_numpy(normalized).to(device)

    @lru_cache(maxsize=32)
    def coefficients(
        self, input_length: int, output_length: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale = input_length / output_length
        filter_scale = max(scale, 1.0)
        support = 2.0 * filter_scale
        taps = math.ceil(support) * 2 + 1
        coefficients = np.zeros((output_length, taps), dtype=np.int32)
        starts = np.zeros(output_length, dtype=np.int32)
        for i in range(output_length):
            center = (i + 0.5) * scale
            start = max(int(center - support + 0.5), 0)
            end = min(int(center + support + 0.5), input_length)
            weights: list[float] = []
            for j in range(start, end):
                distance = abs((j - center + 0.5) * (1.0 / filter_scale))
                if distance < 1.0:
                    weight = (1.5 * distance - 2.5) * distance * distance + 1.0
                elif distance < 2.0:
                    weight = (
                        ((distance - 5.0) * distance + 8.0) * distance - 4.0
                    ) * -0.5
                else:
                    weight = 0.0
                weights.append(weight)
            total = sum(weights)
            starts[i] = start
            for j, weight in enumerate(weights):
                scaled_weight = weight / total * (1 << RESAMPLE_PRECISION_BITS)
                coefficients[i, j] = int(
                    scaled_weight + (0.5 if scaled_weight >= 0 else -0.5)
                )
        return torch.from_numpy(coefficients).to(self.device), torch.from_numpy(
            starts
        ).to(self.device)

    def resize(self, pixels: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        output_width, output_height = size
        for horizontal, output_length in ((True, output_width), (False, output_height)):
            input_height, input_width = pixels.shape[-2:]
            input_length = input_width if horizontal else input_height
            if input_length == output_length:
                continue
            else:
                pass
            coefficients, starts = self.coefficients(input_length, output_length)
            shape = (
                (3, input_height, output_length)
                if horizontal
                else (3, output_length, input_width)
            )
            resized = torch.empty(shape, dtype=torch.uint8, device=self.device)
            with torch.cuda.device(self.device):
                resize_pass[(triton.cdiv(resized.numel(), RESAMPLE_BLOCK_SIZE),)](
                    pixels,
                    coefficients,
                    starts,
                    resized,
                    input_width,
                    input_height,
                    shape[2],
                    shape[1],
                    coefficients.shape[1],
                    horizontal,
                    RESAMPLE_BLOCK_SIZE,
                    RESAMPLE_PRECISION_BITS,
                )
            pixels = resized
        return pixels

    @torch.inference_mode()
    def __call__(
        self,
        images: Image.Image | list[Image.Image] | list[list[Image.Image]] | None = None,
        do_pad: bool = True,
        max_slice_nums: int | None = 1,
        return_tensors: str = "pt",
        downsample_mode: str | None = None,
    ) -> ImageFeatures:
        """Pack slices; do_pad and downsample_mode are retained for the checkpoint processor contract. The checkpoint processor expands one image sentinel into patches / divisor tokens, so the per-image grid and visual-token counts travel with the packed slices."""
        geometry = self.geometry
        slice_limit = processor_slice_limit(geometry, max_slice_nums, return_tensors)
        mode = downsample_mode or getattr(geometry, "downsample_mode", "16x")
        token_divisor = token_divisor_for(mode)
        pixel_batches: list[list[torch.Tensor]] = []
        size_batches: list[list[tuple[int, int]]] = []
        target_batches: list[torch.Tensor] = []
        grid_batches: list[list[list[int]]] = []
        source_token_batches: list[list[int]] = []
        patch_token_batches: list[list[int]] = []
        device = self.device
        patch_size = geometry.patch_size
        image_batches = normalize_image_batches(images)
        for image_batch in image_batches:
            packed_slices: list[torch.Tensor] = []
            target_sizes: list[tuple[int, int]] = []
            original_sizes: list[tuple[int, int]] = []
            grids: list[list[int]] = []
            source_visual_tokens: list[int] = []
            patch_visual_tokens: list[int] = []
            for image in image_batch:
                original_sizes.append(image.size)
                pixels = torch.from_numpy(np.array(image.convert("RGB"))).to(device)
                pixels = pixels.permute(2, 0, 1).contiguous()
                output_layout = slice_output_layout(geometry, image.size, slice_limit)
                grid_record, source_tokens, patch_tokens = slice_visual_token_counts(
                    geometry, output_layout, token_divisor
                )
                grids.append(grid_record)
                source_visual_tokens.append(source_tokens)
                patch_visual_tokens.append(patch_tokens)
                for (width, height), grid in output_layout:
                    resized = self.resize(pixels, (width, height))
                    normalized = self.normalized_pixels[
                        torch.arange(3, device=device)[:, None, None], resized.long()
                    ]
                    for top, bottom, left, right in slice_tile_boxes(
                        width, height, grid
                    ):
                        image_slice = normalized[:, top:bottom, left:right]
                        channels, slice_height, slice_width = image_slice.shape
                        patch_rows, patch_columns = slice_patch_grid(
                            slice_height, slice_width, patch_size
                        )
                        packed = (
                            image_slice.reshape(
                                channels,
                                patch_rows,
                                patch_size,
                                patch_columns,
                                patch_size,
                            )
                            .permute(0, 2, 1, 3, 4)
                            .reshape(channels, patch_size, -1)
                        )
                        packed_slices.append(packed)
                        target_sizes.append((patch_rows, patch_columns))
            pixel_batches.append(packed_slices)
            size_batches.append(original_sizes)
            target_batches.append(
                torch.tensor(target_sizes, dtype=torch.int64).reshape(-1, 2)
            )
            grid_batches.append(grids)
            source_token_batches.append(source_visual_tokens)
            patch_token_batches.append(patch_visual_tokens)
        return {
            "pixel_values": pixel_batches,
            "image_sizes": size_batches,
            "tgt_sizes": target_batches,
            "grids": grid_batches,
            "source_image_visual_tokens": source_token_batches,
            "patch_visual_tokens": patch_token_batches,
        }
