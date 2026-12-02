# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# S3FD network and decoding adapted from 1adrianb/face-alignment, Copyright (c) 2017 Adrian Bulat, as vendored by TMElyralab/MuseTalk.
# See LICENSE for the upstream BSD 3-Clause notice.

from __future__ import annotations

import hashlib

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch import nn

S3FD_REPO = "n0x1103/s3fd"
S3FD_REVISION = "7cebac68bfcdf83590c457e8aac5e0ac4b6e3983"
S3FD_FILE = "s3fd-619a316812.pth"
# Note (Junnan Li): the mirror is a third party's; this is the SHA-256 of the file face-alignment releases at
# adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth.
S3FD_SHA256 = "619a31681264d3f7f7fc7a16a42cbbe8b23f31a256f75a366e5a1bcd59b33543"
SCORE_THRESHOLD = 0.5
CANDIDATE_THRESHOLD = 0.05


class L2Norm(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).sum(dim=1, keepdim=True).sqrt() + 1e-10
        return x / norm * self.weight.view(1, -1, 1, 1)


def conv(
    in_channels: int,
    out_channels: int,
    *,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 0,
) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)


class S3FD(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1_1 = conv(3, 64, padding=1)
        self.conv1_2 = conv(64, 64, padding=1)
        self.conv2_1 = conv(64, 128, padding=1)
        self.conv2_2 = conv(128, 128, padding=1)
        self.conv3_1 = conv(128, 256, padding=1)
        self.conv3_2 = conv(256, 256, padding=1)
        self.conv3_3 = conv(256, 256, padding=1)
        self.conv4_1 = conv(256, 512, padding=1)
        self.conv4_2 = conv(512, 512, padding=1)
        self.conv4_3 = conv(512, 512, padding=1)
        self.conv5_1 = conv(512, 512, padding=1)
        self.conv5_2 = conv(512, 512, padding=1)
        self.conv5_3 = conv(512, 512, padding=1)
        self.fc6 = conv(512, 1024, padding=3)
        self.fc7 = conv(1024, 1024, kernel_size=1)
        self.conv6_1 = conv(1024, 256, kernel_size=1)
        self.conv6_2 = conv(256, 512, stride=2, padding=1)
        self.conv7_1 = conv(512, 128, kernel_size=1)
        self.conv7_2 = conv(128, 256, stride=2, padding=1)
        self.conv3_3_norm = L2Norm(256)
        self.conv4_3_norm = L2Norm(512)
        self.conv5_3_norm = L2Norm(512)
        self.conv3_3_norm_mbox_conf = conv(256, 4, padding=1)
        self.conv3_3_norm_mbox_loc = conv(256, 4, padding=1)
        self.conv4_3_norm_mbox_conf = conv(512, 2, padding=1)
        self.conv4_3_norm_mbox_loc = conv(512, 4, padding=1)
        self.conv5_3_norm_mbox_conf = conv(512, 2, padding=1)
        self.conv5_3_norm_mbox_loc = conv(512, 4, padding=1)
        self.fc7_mbox_conf = conv(1024, 2, padding=1)
        self.fc7_mbox_loc = conv(1024, 4, padding=1)
        self.conv6_2_mbox_conf = conv(512, 2, padding=1)
        self.conv6_2_mbox_loc = conv(512, 4, padding=1)
        self.conv7_2_mbox_conf = conv(256, 2, padding=1)
        self.conv7_2_mbox_loc = conv(256, 4, padding=1)

    def forward(self, x: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        h = x
        features = []
        for block in (
            (self.conv1_1, self.conv1_2),
            (self.conv2_1, self.conv2_2),
            (self.conv3_1, self.conv3_2, self.conv3_3),
            (self.conv4_1, self.conv4_2, self.conv4_3),
            (self.conv5_1, self.conv5_2, self.conv5_3),
        ):
            for layer in block:
                h = F.relu(layer(h))
            features.append(h)
            h = F.max_pool2d(h, 2, 2)
        h = F.relu(self.fc7(F.relu(self.fc6(h))))
        f7 = h
        h = F.relu(self.conv6_2(F.relu(self.conv6_1(h))))
        f6_2 = h
        h = F.relu(self.conv7_2(F.relu(self.conv7_1(h))))
        f7_2 = h
        f3_3 = self.conv3_3_norm(features[2])
        f4_3 = self.conv4_3_norm(features[3])
        f5_3 = self.conv5_3_norm(features[4])
        cls1 = self.conv3_3_norm_mbox_conf(f3_3)
        chunk = torch.chunk(cls1, 4, 1)
        cls1 = torch.cat(
            [torch.max(torch.max(chunk[0], chunk[1]), chunk[2]), chunk[3]], dim=1
        )
        return [
            (cls1, self.conv3_3_norm_mbox_loc(f3_3)),
            (self.conv4_3_norm_mbox_conf(f4_3), self.conv4_3_norm_mbox_loc(f4_3)),
            (self.conv5_3_norm_mbox_conf(f5_3), self.conv5_3_norm_mbox_loc(f5_3)),
            (self.fc7_mbox_conf(f7), self.fc7_mbox_loc(f7)),
            (self.conv6_2_mbox_conf(f6_2), self.conv6_2_mbox_loc(f6_2)),
            (self.conv7_2_mbox_conf(f7_2), self.conv7_2_mbox_loc(f7_2)),
        ]


class FaceDetector:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.net = S3FD()
        path = hf_hub_download(S3FD_REPO, S3FD_FILE, revision=S3FD_REVISION)
        with open(path, "rb") as weights:
            digest = hashlib.file_digest(weights, "sha256").hexdigest()
        if digest != S3FD_SHA256:
            raise ValueError(f"{path} is not the released S3FD checkpoint")
        else:
            pass
        self.net.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)
        )
        self.net.to(device).eval()

    @torch.inference_mode()
    def detect(self, image: np.ndarray) -> tuple[int, int, int, int] | None:
        pixels = torch.from_numpy(
            (image - np.array([104, 117, 123])).transpose(2, 0, 1)
        ).float()
        outputs = self.net(pixels[None].to(self.device))
        best_score = CANDIDATE_THRESHOLD
        best = None
        for level, (cls, reg) in enumerate(outputs):
            scores = F.softmax(cls, dim=1)[0, 1].cpu()
            candidates = scores > best_score
            if not candidates.any():
                continue
            else:
                pass
            flat = torch.where(candidates, scores, torch.zeros_like(scores)).flatten()
            index = int(torch.argmax(flat))
            best_score = float(flat[index])
            row, col = divmod(index, scores.shape[1])
            stride = 2 ** (level + 2)
            best = (stride, row, col, reg[0, :, row, col].cpu())
        if best is None or best_score <= SCORE_THRESHOLD:
            return None
        else:
            pass
        stride, row, col, loc = best
        priors = torch.tensor(
            [
                stride / 2 + col * stride,
                stride / 2 + row * stride,
                stride * 4.0,
                stride * 4.0,
            ]
        )
        center = priors[:2] + loc[:2] * 0.1 * priors[2:]
        size = priors[2:] * torch.exp(loc[2:] * 0.2)
        corner = center - size / 2
        box = torch.cat([corner, size + corner]).clamp(min=0)
        return tuple(int(v) for v in box.tolist())


__all__ = ["FaceDetector", "S3FD", "S3FD_REPO"]
