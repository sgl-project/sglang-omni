# SPDX-License-Identifier: Apache-2.0 AND MIT
# Preparation recipe adapted from TMElyralab/MuseTalk scripts/realtime_inference.py, Copyright (c) 2024 Tencent Music Entertainment Group.
# See LICENSE for the upstream MIT permission notice.

from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

import av
import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image

from sglang_omni.models.musetalk.face_detection import FaceDetector
from sglang_omni.models.musetalk.face_parsing import FaceParser
from sglang_omni.models.musetalk.image_ops import resize_lanczos4
from sglang_omni.models.musetalk.model import VAE_REPO, VAE_REVISION
from sglang_omni.models.musetalk.pose import FaceLandmarker
from sglang_omni.utils.device import resolve_concrete_device

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = (".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp")
CHIN_MARGIN = 10
FACE_SIZE = 256
LATENT_SEED = 0


def read_frames(source: Path) -> list[np.ndarray]:
    if source.is_dir():
        names = sorted(
            path.name for path in source.iterdir() if path.name.split(".")[-1] == "png"
        )
        return [np.array(Image.open(source / name).convert("RGB")) for name in names]
    elif source.suffix.lower() in IMAGE_SUFFIXES:
        return [np.array(Image.open(source).convert("RGB"))]
    else:
        with av.open(str(source)) as container:
            # note (ratish): A phone stores an upright clip as sideways frames with a rotation tag, which the decoder leaves to its caller.
            return [
                np.ascontiguousarray(
                    np.rot90(frame.to_ndarray(format="rgb24"), frame.rotation // 90)
                )
                for frame in container.decode(video=0)
            ]


def face_box(
    landmarks: np.ndarray, detection: tuple[int, int, int, int], height: int
) -> list[int]:
    points = landmarks.astype(np.int32)
    nose = int(points[29, 1])
    chin = int(points[:, 1].max())
    box = [
        int(points[:, 0].min()),
        max(0, nose - (chin - nose)),
        int(points[:, 0].max()),
        chin,
    ]
    if box[3] - box[1] <= 0 or box[2] - box[0] <= 0 or box[0] < 0:
        box = list(detection)
    else:
        pass
    box[3] = min(box[3] + CHIN_MARGIN, height)
    return box


class AvatarPreparer:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.detector = FaceDetector(device)
        self.landmarker = FaceLandmarker(device)
        self.parser = FaceParser(device)
        self.vae = (
            AutoencoderKL.from_pretrained(VAE_REPO, revision=VAE_REVISION)
            .to(device=device, dtype=torch.float16)
            .eval()
        )
        self.upper_half = torch.zeros(FACE_SIZE, FACE_SIZE, dtype=torch.bool)
        self.upper_half[: FACE_SIZE // 2] = True

    @torch.inference_mode()
    def encode(self, pixels: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        pixels = ((pixels - 0.5) / 0.5)[None].to(self.device)
        latents = self.vae.encode(pixels.to(self.vae.dtype)).latent_dist.sample(
            generator=generator
        )
        return self.vae.config.scaling_factor * latents

    def latents(self, face: np.ndarray, generator: torch.Generator) -> torch.Tensor:
        pixels = torch.from_numpy(face / 255.0).float().permute(2, 0, 1)
        masked = self.encode(pixels * self.upper_half, generator)
        whole = self.encode(pixels, generator)
        return torch.cat([masked, whole], dim=1).cpu()

    def prepare(self, source: str | Path, output_dir: str | Path) -> None:
        source, output_dir = Path(source), Path(output_dir)
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"{output_dir} is not empty")
        else:
            pass
        frames = read_frames(source)
        if not frames:
            raise ValueError(f"{source} has no frames")
        else:
            pass
        # Note (Junnan Li): the latents are VAE samples; drawn in MuseTalk's order from one seeded generator, they repeat
        # across runs and equal MuseTalk's own under torch.manual_seed(LATENT_SEED).
        generator = torch.Generator(self.device).manual_seed(LATENT_SEED)
        boxes, latents, masks, crop_boxes = [], [], [], []
        for index, frame in enumerate(frames):
            detection = self.detector.detect(frame)
            if detection is None:
                raise ValueError(f"no face in frame {index} of {source}")
            else:
                pass
            box = face_box(self.landmarker.landmarks(frame), detection, frame.shape[0])
            x1, y1, x2, y2 = box
            face = resize_lanczos4(frame[y1:y2, x1:x2], (FACE_SIZE, FACE_SIZE))
            boxes.append(box)
            latents.append(self.latents(face, generator))
            mask, crop_box = self.parser.blend_mask(Image.fromarray(frame), box)
            masks.append(mask)
            crop_boxes.append(crop_box)
            logger.info(f"Prepared frame {index + 1} of {len(frames)}")
        frames += frames[::-1]
        (output_dir / "full_imgs").mkdir(parents=True, exist_ok=True)
        (output_dir / "mask").mkdir(exist_ok=True)
        for index, (frame, mask) in enumerate(zip(frames, masks + masks[::-1])):
            Image.fromarray(frame).save(
                output_dir / "full_imgs" / f"{index:08d}.png", compress_level=1
            )
            Image.fromarray(mask).save(
                output_dir / "mask" / f"{index:08d}.png", compress_level=1
            )
        with open(output_dir / "coords.pkl", "wb") as sink:
            pickle.dump(boxes + boxes[::-1], sink)
        with open(output_dir / "mask_coords.pkl", "wb") as sink:
            pickle.dump(crop_boxes + crop_boxes[::-1], sink)
        torch.save(latents + latents[::-1], output_dir / "latents.pt")
        info = {
            "avatar_id": output_dir.name,
            "video_path": str(source),
            "bbox_shift": 0,
            "version": "v15",
        }
        (output_dir / "avator_info.json").write_text(json.dumps(info))


def prepare_avatar(
    source: str | Path, output_dir: str | Path, device: torch.device | None = None
) -> None:
    if device is None:
        device = resolve_concrete_device(None)
    else:
        pass
    AvatarPreparer(device).prepare(source, output_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m sglang_omni.models.musetalk.prepare",
        description="Prepare a MuseTalk 1.5 avatar directory for the speech_video stage.",
    )
    parser.add_argument(
        "source", help="a video, an image, or a directory of PNG frames"
    )
    parser.add_argument(
        "output_dir",
        help="the avatar directory to create; it must not exist or be empty",
    )
    parser.add_argument(
        "--device", default=None, help="torch device, the host's accelerator by default"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    prepare_avatar(
        args.source,
        args.output_dir,
        None if args.device is None else torch.device(args.device),
    )


if __name__ == "__main__":
    main()
else:
    pass


__all__ = ["AvatarPreparer", "face_box", "prepare_avatar", "read_frames"]
