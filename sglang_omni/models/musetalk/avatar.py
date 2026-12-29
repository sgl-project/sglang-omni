# SPDX-License-Identifier: Apache-2.0 AND MIT
# Inference recipe adapted from TMElyralab/MuseTalk, Copyright (c) 2024 Tencent Music Entertainment Group.
# See LICENSE for the upstream MIT permission notice.

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

import numpy as np
import torch
from PIL import Image


class BoxUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> NoReturn:
        # note (ratish): A prepared avatar is a directory people pass on, and a pickle that names a class or a function runs it while it loads.
        raise pickle.UnpicklingError(
            f"an avatar's boxes are lists of plain integers, as the preparation writes them, and this file names {module}.{name}"
        )


def load_boxes(path: Path) -> list[tuple[int, int, int, int]]:
    with open(path, "rb") as source:
        return [tuple(int(v) for v in box) for box in BoxUnpickler(source).load()]


def frame_names(directory: Path) -> list[str]:
    return sorted(
        (path.name for path in (directory / "full_imgs").glob("*.png")),
        key=lambda name: int(Path(name).stem),
    )


def scaled_size(size: tuple[int, int], width: int) -> tuple[int, int]:
    return (width, round(size[1] * (width / size[0])))


def check_avatar_size(avatar_dir: str | Path, width: int, height: int) -> None:
    """Refuse an avatar whose frames, scaled to the output width, are not the output height."""
    directory = Path(avatar_dir)
    names = frame_names(directory)
    if not names:
        raise ValueError(f"{avatar_dir} is not a complete prepared MuseTalk avatar")
    else:
        pass
    # note (Wenyao Gao): Opening a frame reads its header alone, so a launch can ask this before it starts anything.
    with Image.open(directory / "full_imgs" / names[0]) as frame:
        size = scaled_size(frame.size, width)
    if size != (width, height):
        raise ValueError(
            f"the avatar at {avatar_dir} is {size[0]}x{size[1]} at width {width}, not {width}x{height}"
        )
    else:
        pass


@dataclass(kw_only=True)
class PreparedAvatar:
    frames: list[Image.Image]
    masks: list[Image.Image]
    face_boxes: list[tuple[int, int, int, int]]
    crop_boxes: list[tuple[int, int, int, int]]
    latents: torch.Tensor

    @classmethod
    def load(cls, directory: str | Path, width: int) -> PreparedAvatar:
        directory = Path(directory)
        names = frame_names(directory)
        frames = [
            Image.open(directory / "full_imgs" / name).convert("RGB") for name in names
        ]
        masks = [Image.open(directory / "mask" / name).convert("L") for name in names]
        face_boxes = load_boxes(directory / "coords.pkl")
        crop_boxes = load_boxes(directory / "mask_coords.pkl")
        latents = torch.cat(
            torch.load(directory / "latents.pt", map_location="cpu", weights_only=True)
        )
        if not (
            len(frames)
            == len(masks)
            == len(face_boxes)
            == len(crop_boxes)
            == latents.shape[0]
        ):
            raise ValueError(f"{directory} is not a complete prepared MuseTalk avatar")
        else:
            pass
        scale = width / frames[0].width
        if scale != 1:
            size = scaled_size(frames[0].size, width)
            frames = [frame.resize(size, Image.BOX) for frame in frames]
            face_boxes = [tuple(round(v * scale) for v in box) for box in face_boxes]
            crop_boxes = [tuple(round(v * scale) for v in box) for box in crop_boxes]
            masks = [
                mask.resize((x2 - x1, y2 - y1), Image.BOX)
                for mask, (x1, y1, x2, y2) in zip(masks, crop_boxes)
            ]
        else:
            pass
        return cls(
            frames=frames,
            masks=masks,
            face_boxes=face_boxes,
            crop_boxes=crop_boxes,
            latents=latents,
        )

    @property
    def size(self) -> tuple[int, int]:
        return self.frames[0].size

    def __len__(self) -> int:
        return len(self.frames)

    def blend(self, index: int, face: np.ndarray) -> Image.Image:
        x1, y1, x2, y2 = self.face_boxes[index]
        crop = self.crop_boxes[index]
        body = self.frames[index].copy()
        face_large = body.crop(crop)
        face_large.paste(
            Image.fromarray(face),
            (x1 - crop[0], y1 - crop[1], x2 - crop[0], y2 - crop[1]),
        )
        body.paste(face_large, crop[:2], self.masks[index])
        return body


__all__ = ["PreparedAvatar", "check_avatar_size"]
