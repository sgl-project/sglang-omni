# SPDX-License-Identifier: Apache-2.0 AND MIT
# Inference recipe adapted from TMElyralab/MuseTalk, Copyright (c) 2024 Tencent Music Entertainment Group.
# See LICENSE for the upstream MIT permission notice.
"""An avatar prepared by MuseTalk's realtime mode: full_imgs/, mask/, coords.pkl, mask_coords.pkl and latents.pt."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image


@dataclass(kw_only=True)
class PreparedAvatar:
    frames: list[Image.Image]
    masks: list[Image.Image]
    face_boxes: list[tuple[int, int, int, int]]
    crop_boxes: list[tuple[int, int, int, int]]
    latents: torch.Tensor

    @classmethod
    def load(cls, directory: str | Path, width: int) -> PreparedAvatar:
        """Load the avatar scaled to `width`, keeping its aspect ratio."""
        directory = Path(directory)
        names = sorted(
            (path.name for path in (directory / "full_imgs").iterdir()),
            key=lambda name: int(Path(name).stem),
        )
        frames = [
            Image.open(directory / "full_imgs" / name).convert("RGB") for name in names
        ]
        masks = [Image.open(directory / "mask" / name).convert("L") for name in names]
        with open(directory / "coords.pkl", "rb") as source:
            face_boxes = [tuple(int(v) for v in box) for box in pickle.load(source)]
        with open(directory / "mask_coords.pkl", "rb") as source:
            crop_boxes = [tuple(int(v) for v in box) for box in pickle.load(source)]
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
            size = (width, round(frames[0].height * scale))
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
        """Avatar frame `index` with `face`, an RGB array of its face box's size, pasted through its mask."""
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


__all__ = ["PreparedAvatar"]
