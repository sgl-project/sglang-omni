# SPDX-License-Identifier: Apache-2.0
# Portrait preparation adapted from the DyStream release, which has no license. See NOTICE.
"""A picture cut and scaled to the square the head animator reads, the way the DyStream release prepares its reference image."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize

from sglang_omni.models.dystream.node import VIDEO_SIZE
from sglang_omni.models.musetalk.face_detection import FaceDetector

# Note (Junnan Li): The release cuts a square 1.6 times the face's longer side around the face's center.
FACE_BOX_SCALE = 1.6
# Note (Junnan Li): S3FD was trained on 640x640 pictures with anchors of 16 to 512 pixels, so a larger picture is scaled down for it, or a close face would be larger than every anchor.
DETECTION_SIDE = 640


def face_box(picture: Image.Image, detector: FaceDetector) -> tuple[int, int, int, int]:
    """The picture's face as (left, top, right, bottom) in its own pixels."""
    scale = min(DETECTION_SIDE / max(picture.size), 1)
    smaller = picture.resize(
        (
            max(round(picture.width * scale), 1),
            max(round(picture.height * scale), 1),
        ),
        Image.Resampling.BILINEAR,
    )
    box = detector.detect(np.array(smaller))
    if box is None:
        raise ValueError("the portrait shows no face")
    else:
        left, top, right, bottom = box
    return (
        round(left / scale),
        round(top / scale),
        round(right / scale),
        round(bottom / scale),
    )


def face_square(pixels: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """The square around box, black where it leaves the picture."""
    left, top, right, bottom = box
    size = int(max(right - left, bottom - top) * FACE_BOX_SCALE)
    half = size // 2
    first_row = (top + bottom) // 2 - half
    first_column = (left + right) // 2 - half
    height, width = pixels.shape[:2]
    rows = slice(max(first_row, 0), min(first_row + 2 * half, height))
    columns = slice(max(first_column, 0), min(first_column + 2 * half, width))
    square = np.zeros((size, size, 3), dtype=np.uint8)
    square[
        rows.start - first_row : rows.stop - first_row,
        columns.start - first_column : columns.stop - first_column,
    ] = pixels[rows, columns]
    return square


def portrait_pixels(picture: Image.Image, detector: FaceDetector | None) -> np.ndarray:
    """The picture as (VIDEO_SIZE, VIDEO_SIZE, 3) uint8, cut around its face unless detector is None, which takes a square picture whole."""
    # Note (Junnan Li): A camera stores a picture as its sensor read it and writes which way is up in a tag.
    upright = ImageOps.exif_transpose(picture).convert("RGB")
    if detector is not None:
        pixels = face_square(np.array(upright), face_box(upright, detector))
    elif upright.width == upright.height:
        pixels = np.array(upright)
    else:
        raise ValueError(
            f"a portrait that is not cut around its face must be square, not {upright.width}x{upright.height}"
        )
    scaled = resize(
        torch.from_numpy(pixels).permute(2, 0, 1)[None].float().div(255),
        [VIDEO_SIZE, VIDEO_SIZE],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    # Note (Junnan Li): The release takes the scaled picture to [-1, 1] and back and then drops the fraction of each 8-bit value.
    restored = ((scaled - 0.5) / 0.5 + 1) / 2
    return (restored[0].permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8)


__all__ = ["portrait_pixels"]
