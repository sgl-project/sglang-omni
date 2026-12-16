# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from PIL import Image

from sglang_omni.models.dystream.portrait import face_box, face_square, portrait_pixels

EXIF_ORIENTATION = 0x0112


class Detector:
    """Stands in for FaceDetector: the face is the white part of the picture."""

    def __init__(self) -> None:
        self.sizes: list[tuple[int, int]] = []

    def detect(self, image: np.ndarray) -> tuple[int, int, int, int] | None:
        self.sizes.append((image.shape[1], image.shape[0]))
        rows, columns = np.nonzero(image[:, :, 0] > 127)
        if rows.size == 0:
            return None
        else:
            return (
                int(columns.min()),
                int(rows.min()),
                int(columns.max()) + 1,
                int(rows.max()) + 1,
            )


def picture_with_face(
    width: int, height: int, box: tuple[int, int, int, int]
) -> Image.Image:
    picture = Image.new("RGB", (width, height))
    picture.paste((255, 255, 255), box)
    return picture


def official_square(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """The release's process_image crop: generate_crop_bounding_box and crop_from_bbox at union_bbox_scale 1.6."""
    x1, y1, x2, y2 = box
    center = [(y1 + y2) // 2, (x1 + x2) // 2]
    size = int(max(x2 - x1, y2 - y1) * 1.6)
    h, w = image.shape[:2]
    half_size = size // 2
    top = max(center[0] - half_size, 0)
    left = max(center[1] - half_size, 0)
    bottom = min(center[0] + half_size, h)
    right = min(center[1] + half_size, w)
    cropped = np.zeros((size, size, image.shape[2]), dtype=image.dtype)
    cropped[
        top - (center[0] - half_size) : bottom - (center[0] - half_size),
        left - (center[1] - half_size) : right - (center[1] - half_size),
    ] = image[top:bottom, left:right]
    return cropped


@pytest.mark.parametrize(
    "box", [(60, 50, 101, 111), (0, 0, 70, 90), (120, 80, 200, 150)]
)
def test_the_square_around_a_face_is_the_official_one(box):
    """Inside the picture, and past each of its corners, where the square is black."""
    image = np.random.default_rng(0).integers(1, 256, (150, 200, 3), dtype=np.uint8)
    assert np.array_equal(face_square(image, box), official_square(image, box))


def test_a_large_pictures_face_is_found_in_a_smaller_copy():
    detector = Detector()
    picture = picture_with_face(2560, 1280, (800, 400, 1200, 800))
    box = face_box(picture, detector)
    assert detector.sizes == [(640, 320)]
    assert np.allclose(box, (800, 400, 1200, 800), atol=4)
    face_box(picture_with_face(300, 200, (100, 50, 150, 100)), detector)
    assert detector.sizes[1] == (300, 200)


def test_a_portrait_stored_on_its_side_is_cut_upright():
    picture = picture_with_face(400, 300, (250, 100, 350, 200))
    upright = portrait_pixels(picture, Detector())
    stored = picture.transpose(Image.Transpose.ROTATE_90)
    stored.getexif()[EXIF_ORIENTATION] = 6
    assert upright.shape == (512, 512, 3)
    assert np.array_equal(portrait_pixels(stored, Detector()), upright)


def test_a_portrait_without_a_face_is_refused():
    with pytest.raises(ValueError, match="shows no face"):
        portrait_pixels(Image.new("RGB", (64, 64)), Detector())


def test_a_portrait_cut_already_is_taken_whole_and_must_be_square():
    pixels = np.random.default_rng(0).integers(0, 256, (512, 512, 3), dtype=np.uint8)
    taken = portrait_pixels(Image.fromarray(pixels), None)
    # Note (Junnan Li): The release drops the fraction after a round trip through [-1, 1], which can take one off a value.
    assert np.abs(taken.astype(int) - pixels).max() <= 1
    with pytest.raises(ValueError, match="must be square, not 64x48"):
        portrait_pixels(Image.new("RGB", (64, 48)), None)
