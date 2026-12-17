# SPDX-License-Identifier: Apache-2.0 AND MIT
# Face cropping adapted from KwaiVGI/LivePortrait (MIT).
# See LICENSE-LIVEPORTRAIT in this directory for the MIT permission notice.
"""Registers a portrait for AVTR-1: python -m sglang_omni.models.avtr.prepare --image <png> --output <dir>."""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import onnxruntime
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from safetensors.torch import save_file

from sglang_omni.models.avtr import face_insightface, face_mediapipe
from sglang_omni.models.avtr.image_ops import (
    resize_linear_uint8,
    transform_points,
    warp_affine,
)
from sglang_omni.models.avtr.liveportrait import (
    NUM_KEYPOINTS,
    AppearanceFeatureExtractor,
    MotionExtractor,
    head_pose_degrees,
    rotation_matrix,
)
from sglang_omni.models.avtr.node import (
    AVATAR_FILE,
    AVTR_REPO,
    AVTR_REVISION,
    DITTO_REPO,
    DITTO_REVISION,
    FRAME_HEIGHT,
    FRAME_WIDTH,
)

logger = logging.getLogger(__name__)

# Note (Junnan Li): InsightFace is what the authors use, with models for non-commercial research only; MediaPipe's are Apache-2.0.
FACE_FINDERS: dict[str, ModuleType] = {
    "mediapipe": face_mediapipe,
    "insightface": face_insightface,
}

LANDMARK203_FILE = "ditto_onnx/landmark203.onnx"
APPEARANCE_FILE = "ditto_pytorch/models/appearance_extractor.pth"
MOTION_EXTRACTOR_FILE = "ditto_pytorch/models/motion_extractor.pth"
PASTEBACK_FILE = "avatars_artifacts/pasteback_mask.png"
MAX_SIDE = 1280
# Note (Junnan Li): the transparent part of an RGBA portrait is filled with this gray before detection and as the paste-back source.
FILL_GRAY = 200.0
LANDMARK203_SIZE = 224
CROP_SIZE = 512
SOURCE_SIZE = 256
# Note (Junnan Li): the scale the motion model's source portraits were cropped with.
SOURCE_CROP_SCALE = 2.2
CROP_VY_RATIO = -0.1


def crop_matrix(
    points: np.ndarray,
    size: int,
    scale: float,
    eyes: tuple[list[int], list[int]],
    lips: list[int],
) -> np.ndarray:
    """The rotating similarity from the picture to a size x size crop around the landmarks, as LivePortrait's crop_image builds it: float32, 3x3."""
    left_eye = points[eyes[0]].mean(axis=0)
    right_eye = points[eyes[1]].mean(axis=0)
    eye_center = (left_eye + right_eye) / 2
    lip_center = points[lips].mean(axis=0)
    uy = lip_center - eye_center
    length = np.linalg.norm(uy)
    uy = np.array([0, 1], dtype=np.float32) if length <= 1e-3 else uy / length
    ux = np.array((uy[1], -uy[0]), dtype=np.float32)
    angle = math.acos(ux[0]) * (-1 if ux[1] < 0 else 1)
    axes = np.array([ux, uy])
    center0 = points.mean(axis=0)
    rotated = (points - center0) @ axes.T
    low, high = rotated.min(axis=0), rotated.max(axis=0)
    center1 = (low + high) / 2
    side = max(high - low) * scale
    center = center0 + ux * center1[0] + uy * center1[1] + uy * (CROP_VY_RATIO * side)
    s = size / side
    cos, sin = math.cos(angle), math.sin(angle)
    cx, cy = center
    half = size / 2
    return np.array(
        [
            [s * cos, s * sin, half - s * (cos * cx + sin * cy)],
            [-s * sin, s * cos, half - s * (-sin * cx + cos * cy)],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )


def landmarks203(
    session: onnxruntime.InferenceSession, picture: np.ndarray, face_finder: str
) -> np.ndarray:
    finder = FACE_FINDERS[face_finder]
    matrix = crop_matrix(
        finder.crop_landmarks(picture), LANDMARK203_SIZE, 1.5, finder.EYES, finder.LIPS
    )
    crop = warp_affine(picture, matrix, LANDMARK203_SIZE)
    blob = (crop.astype(np.float32) / 255).transpose(2, 0, 1)[None]
    outputs = session.run(
        None, {session.get_inputs()[0].name: np.ascontiguousarray(blob)}
    )
    (points,) = [output for output in outputs if output.size == 2 * 203]
    return transform_points(
        points.reshape(-1, 2) * LANDMARK203_SIZE, np.linalg.inv(matrix)
    )


def normalized_pixels(height: int, width: int) -> np.ndarray:
    return np.array([[2 / (width - 1), 0, -1], [0, 2 / (height - 1), -1], [0, 0, 1]])


def prepare(
    image_path: Path,
    output: Path,
    device: torch.device,
    *,
    face_finder: str,
    pasteback_mask: Path | None,
) -> None:
    with Image.open(image_path) as stored:
        has_matting = stored.mode == "RGBA"
        # Note (Junnan Li): A camera stores a picture as its sensor read it and writes which way is up in a tag.
        picture = ImageOps.exif_transpose(stored).convert(
            "RGBA" if has_matting else "RGB"
        )
    # Note (Junnan Li): The resize below fills the frame, so a picture of another shape gets borders here instead of a stretched face; a side within a pixel of the shape counts as it.
    width = max(picture.width, round(picture.height * FRAME_WIDTH / FRAME_HEIGHT))
    height = max(picture.height, round(picture.width * FRAME_HEIGHT / FRAME_WIDTH))
    if width - picture.width > 1 or height - picture.height > 1:
        framed = Image.new(picture.mode, (width, height))
        framed.paste(picture, ((width - picture.width) // 2, height - picture.height))
        pixels = np.asarray(framed)
    else:
        pixels = np.asarray(picture)
    # note (ratish): The two resizes and their unsmoothed two-tap rule are the reference preparation's; a prepared source that differs from it moves the motion model's identity condition and with it every chunk's motion.
    height, width = pixels.shape[:2]
    if max(height, width) > MAX_SIDE:
        # Note (Junnan Li): the short side is truncated, then each side made even.
        if width >= height:
            size = (MAX_SIDE, int(height * MAX_SIDE / width))
        else:
            size = (int(width * MAX_SIDE / height), MAX_SIDE)
        size = (size[0] - size[0] % 2, size[1] - size[1] % 2)
        pixels = resize_linear_uint8(pixels, size)
    else:
        pass
    if pixels.shape[:2] != (FRAME_HEIGHT, FRAME_WIDTH):
        pixels = resize_linear_uint8(pixels, (FRAME_WIDTH, FRAME_HEIGHT))
    else:
        pass
    if has_matting:
        alpha = pixels[..., 3:].astype(np.float64) / 255
        picture = pixels[..., :3].astype(np.float64) * alpha + FILL_GRAY * (1 - alpha)
    else:
        picture = pixels.astype(np.float64)
    points203 = landmarks203(
        onnxruntime.InferenceSession(
            hf_hub_download(DITTO_REPO, LANDMARK203_FILE, revision=DITTO_REVISION),
            providers=["CPUExecutionProvider"],
        ),
        picture,
        face_finder,
    )
    crop_from_picture = crop_matrix(
        points203,
        CROP_SIZE,
        SOURCE_CROP_SCALE,
        ([0, 6, 12, 18], [24, 30, 36, 42]),
        [48, 66],
    )
    crop = warp_affine(picture, crop_from_picture, CROP_SIZE)
    # Note (Junnan Li): an area downscale by two is the mean of each 2x2 block.
    source_crop = crop.reshape(SOURCE_SIZE, 2, SOURCE_SIZE, 2, 3).mean(axis=(1, 3))
    source_image = (
        torch.from_numpy((source_crop / 255).astype(np.float32))
        .permute(2, 0, 1)[None]
        .to(device)
    )
    appearance = AppearanceFeatureExtractor()
    appearance.load_state_dict(
        torch.load(
            hf_hub_download(DITTO_REPO, APPEARANCE_FILE, revision=DITTO_REVISION),
            map_location="cpu",
            weights_only=True,
        ),
        strict=True,
    )
    motion = MotionExtractor()
    motion.load_state_dict(
        torch.load(
            hf_hub_download(DITTO_REPO, MOTION_EXTRACTOR_FILE, revision=DITTO_REVISION),
            map_location="cpu",
            weights_only=True,
        ),
        strict=True,
    )
    with torch.inference_mode():
        feature_volume = appearance.to(device).eval()(source_image)
        info = motion.to(device).eval()(source_image)
    picture_from_crop = np.linalg.inv(crop_from_picture.astype(np.float64))
    paste = (
        normalized_pixels(FRAME_HEIGHT, FRAME_WIDTH)
        @ picture_from_crop
        @ np.linalg.inv(normalized_pixels(CROP_SIZE, CROP_SIZE))
    )
    paste_affine = torch.from_numpy(np.linalg.inv(paste)[:2]).float()
    template_path = (
        Path(hf_hub_download(AVTR_REPO, PASTEBACK_FILE, revision=AVTR_REVISION))
        if pasteback_mask is None
        else pasteback_mask
    )
    with Image.open(template_path) as template:
        template_pixels = torch.from_numpy(
            np.asarray(template.convert("L")).astype(np.float32) / 255
        )
    grid = F.affine_grid(
        paste_affine[None], [1, 1, FRAME_HEIGHT, FRAME_WIDTH], align_corners=False
    )
    mask = F.grid_sample(
        template_pixels[None, None],
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )[0].clamp(0, 1)
    tensors = {
        "source": torch.from_numpy((picture / 255).astype(np.float32))
        .permute(2, 0, 1)
        .contiguous(),
        "mask": mask.contiguous(),
        "paste_affine": paste_affine.contiguous(),
        "feature_volume": feature_volume.cpu().contiguous(),
        "kp": info["kp"].view(1, NUM_KEYPOINTS, 3).cpu().contiguous(),
        "exp": info["exp"].view(1, NUM_KEYPOINTS, 3).cpu().contiguous(),
        "scale": info["scale"].cpu().contiguous(),
        "t": info["t"].cpu().contiguous(),
        "rotation": rotation_matrix(
            head_pose_degrees(info["pitch"]),
            head_pose_degrees(info["yaw"]),
            head_pose_degrees(info["roll"]),
        )
        .cpu()
        .contiguous(),
        "has_matting": torch.tensor(has_matting),
    }
    output.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output / AVATAR_FILE))
    logger.info(f"prepared {image_path} into {output / AVATAR_FILE}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="the portrait, best a 1920x1080 or 1280x720 RGBA PNG",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="the directory the avatar stage reads as factory.avatar_dir",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--face-finder",
        choices=sorted(FACE_FINDERS),
        default="insightface",
        help="insightface finds the face as the authors do, with models for non-commercial research only; mediapipe's models are Apache-2.0",
    )
    parser.add_argument(
        "--pasteback-mask",
        type=Path,
        default=None,
        help="a grayscale picture of the 512x512 face crop that says how much of the rendered face covers the portrait; the AVTR-1 release's mask by default",
    )
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    prepare(
        arguments.image,
        arguments.output,
        torch.device(arguments.device),
        face_finder=arguments.face_finder,
        pasteback_mask=arguments.pasteback_mask,
    )


if __name__ == "__main__":
    main()
else:
    pass
