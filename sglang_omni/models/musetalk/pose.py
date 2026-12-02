# SPDX-License-Identifier: Apache-2.0
# CSPNeXt, RTMCCHead and the top-down SimCC inference recipe adapted from open-mmlab/mmdetection 3.1 and mmpose 1.1 (Apache-2.0),
# for the DWPose RTMPose-l 384x288 whole-body checkpoint (yzd-v/DWPose, Apache-2.0) that TMElyralab/MuseTalk runs.

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch import nn

from sglang_omni.models.musetalk.image_ops import affine_transform, warp_affine

DWPOSE_REPO = "yzd-v/DWPose"
DWPOSE_REVISION = "1a7144101628d69ee7a3768d1ee3a094070dc388"
DWPOSE_FILE = "dw-ll_ucoco_384.pth"
INPUT_SIZE = (288, 384)
SIMCC_SPLIT_RATIO = 2.0
FACE_KEYPOINTS = slice(23, 91)
FACE_FLIP = (
    16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 27, 28, 29, 30, 35, 34, 33, 32, 31,
    45, 44, 43, 42, 47, 46, 39, 38, 37, 36, 41, 40,
    54, 53, 52, 51, 50, 49, 48, 59, 58, 57, 56, 55, 64, 63, 62, 61, 60, 67, 66, 65,
)  # fmt: skip
PIXEL_MEAN = (123.675, 116.28, 103.53)
PIXEL_STD = (58.395, 57.12, 57.375)


class ConvModule(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            kernel_size // 2,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.bn(self.conv(x)))


class DepthwiseSeparableConvModule(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.depthwise_conv = ConvModule(
            in_channels, in_channels, kernel_size, groups=in_channels
        )
        self.pointwise_conv = ConvModule(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise_conv(self.depthwise_conv(x))


class CSPNeXtBlock(nn.Module):
    def __init__(self, channels: int, add_identity: bool) -> None:
        super().__init__()
        self.conv1 = ConvModule(channels, channels, 3)
        self.conv2 = DepthwiseSeparableConvModule(channels, channels, 5)
        self.add_identity = add_identity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        return out + x if self.add_identity else out


class ChannelAttention(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.fc = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * F.hardsigmoid(self.fc(F.adaptive_avg_pool2d(x, 1)))


class CSPLayer(nn.Module):
    def __init__(self, channels: int, num_blocks: int, add_identity: bool) -> None:
        super().__init__()
        mid = channels // 2
        self.main_conv = ConvModule(channels, mid, 1)
        self.short_conv = ConvModule(channels, mid, 1)
        self.final_conv = ConvModule(2 * mid, channels, 1)
        self.blocks = nn.Sequential(
            *[CSPNeXtBlock(mid, add_identity) for _ in range(num_blocks)]
        )
        self.attention = ChannelAttention(2 * mid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat((self.blocks(self.main_conv(x)), self.short_conv(x)), dim=1)
        return self.final_conv(self.attention(x))


class SPPBottleneck(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = ConvModule(channels, channels // 2, 1)
        self.conv2 = ConvModule(channels * 2, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        pooled = [F.max_pool2d(x, size, 1, size // 2) for size in (5, 9, 13)]
        return self.conv2(torch.cat([x] + pooled, dim=1))


class CSPNeXt(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvModule(3, 32, 3, stride=2), ConvModule(32, 32, 3), ConvModule(32, 64, 3)
        )
        for index, (
            in_channels,
            out_channels,
            num_blocks,
            add_identity,
            use_spp,
        ) in enumerate(
            (
                (64, 128, 3, True, False),
                (128, 256, 6, True, False),
                (256, 512, 6, True, False),
                (512, 1024, 3, False, True),
            )
        ):
            layers = [ConvModule(in_channels, out_channels, 3, stride=2)]
            if use_spp:
                layers.append(SPPBottleneck(out_channels))
            else:
                pass
            layers.append(CSPLayer(out_channels, num_blocks, add_identity))
            self.add_module(f"stage{index + 1}", nn.Sequential(*layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for index in range(1, 5):
            x = getattr(self, f"stage{index}")(x)
        return x


class ScaleNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale = dim**-0.5
        self.g = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.norm(x, dim=2, keepdim=True) * self.scale
        return x / norm.clamp(min=1e-5) * self.g


class Scale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class GatedAttentionUnit(nn.Module):
    def __init__(self, dim: int = 256, expansion: int = 512, s: int = 128) -> None:
        super().__init__()
        self.e = expansion
        self.s = s
        self.uv = nn.Linear(dim, 2 * expansion + s, bias=False)
        self.gamma = nn.Parameter(torch.ones(2, s))
        self.beta = nn.Parameter(torch.zeros(2, s))
        self.o = nn.Linear(expansion, dim, bias=False)
        self.ln = ScaleNorm(dim)
        self.res_scale = Scale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v, base = torch.split(
            F.silu(self.uv(self.ln(x))), [self.e, self.e, self.s], dim=2
        )
        q, k = torch.unbind(
            base.unsqueeze(2) * self.gamma[None, None, :] + self.beta, dim=2
        )
        kernel = torch.square(
            F.relu(torch.bmm(q, k.permute(0, 2, 1)) / math.sqrt(self.s))
        )
        return self.res_scale(x) + self.o(u * torch.bmm(kernel, v))


class RTMCCHead(nn.Module):
    def __init__(
        self, keypoints: int = 133, feature_tokens: int = 9 * 12, hidden: int = 256
    ) -> None:
        super().__init__()
        self.final_layer = nn.Conv2d(1024, keypoints, 7, padding=3)
        self.mlp = nn.Sequential(
            ScaleNorm(feature_tokens), nn.Linear(feature_tokens, hidden, bias=False)
        )
        self.gau = GatedAttentionUnit(hidden)
        self.cls_x = nn.Linear(
            hidden, int(INPUT_SIZE[0] * SIMCC_SPLIT_RATIO), bias=False
        )
        self.cls_y = nn.Linear(
            hidden, int(INPUT_SIZE[1] * SIMCC_SPLIT_RATIO), bias=False
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.gau(self.mlp(torch.flatten(self.final_layer(features), 2)))
        return self.cls_x(tokens), self.cls_y(tokens)


class DiscardedPickle:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def __setstate__(self, state) -> None:
        pass


def load_dwpose_state_dict(path: str) -> dict[str, torch.Tensor]:
    # Note (Junnan Li): the checkpoint also pickles mmengine's message hub and NumPy dataset metadata; stubbing
    # those globals lets torch.load stay weights_only without importing mmengine.
    stubs = [
        (DiscardedPickle, name)
        for name in torch.serialization.get_unsafe_globals_in_checkpoint(path)
    ]
    with torch.serialization.safe_globals(stubs):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint["state_dict"]


class PoseEstimator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = CSPNeXt()
        self.head = RTMCCHead()

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head(self.backbone(pixels))


class FaceLandmarker:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.net = PoseEstimator()
        self.net.load_state_dict(
            load_dwpose_state_dict(
                hf_hub_download(DWPOSE_REPO, DWPOSE_FILE, revision=DWPOSE_REVISION)
            )
        )
        self.net.to(device).eval()
        self.mean = torch.tensor(PIXEL_MEAN, device=device).view(-1, 1, 1)
        self.std = torch.tensor(PIXEL_STD, device=device).view(-1, 1, 1)

    @torch.inference_mode()
    def landmarks(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        bbox = np.array([[0, 0, width, height]], dtype=np.float32)
        center = (bbox[:, :2] + bbox[:, 2:]) * np.float32(0.5)
        scale = (bbox[:, 2:] - bbox[:, :2]) * np.float32(1.25)
        aspect = np.float32(INPUT_SIZE[0] / INPUT_SIZE[1])
        w, h = scale[:, :1], scale[:, 1:]
        scale = np.where(
            w > h * aspect, np.hstack([w, w / aspect]), np.hstack([h * aspect, h])
        )
        src = np.zeros((3, 2), dtype=np.float32)
        src[0] = center[0]
        src[1] = center[0] + np.array([0.0, scale[0, 0] * np.float32(-0.5)])
        src[2] = src[1] + np.array(
            [src[1, 1] - src[0, 1], src[0, 0] - src[1, 0]], dtype=np.float32
        )
        dst_w, dst_h = INPUT_SIZE
        dst = np.array(
            [
                [dst_w * 0.5, dst_h * 0.5],
                [dst_w * 0.5, dst_h * 0.5 - dst_w * 0.5],
                [0, 0],
            ],
            dtype=np.float32,
        )
        dst[2] = dst[1] + np.array(
            [dst[1, 1] - dst[0, 1], dst[0, 0] - dst[1, 0]], dtype=np.float32
        )
        crop = warp_affine(image, affine_transform(src, dst), INPUT_SIZE)
        pixels = torch.from_numpy(crop).to(self.device).permute(2, 0, 1).float()
        pixels = ((pixels - self.mean) / self.std)[None]
        x, y = self.net(pixels)
        x_flip, y_flip = self.net(pixels.flip(-1))
        flip = [FACE_KEYPOINTS.start + i for i in FACE_FLIP]
        simcc_x = (
            ((x[0, FACE_KEYPOINTS] + x_flip[0, flip].flip(-1)) * 0.5).cpu().numpy()
        )
        simcc_y = ((y[0, FACE_KEYPOINTS] + y_flip[0, flip]) * 0.5).cpu().numpy()
        locs = np.stack(
            (np.argmax(simcc_x, axis=1), np.argmax(simcc_y, axis=1)), axis=-1
        ).astype(np.float32)
        locs[np.minimum(simcc_x.max(axis=1), simcc_y.max(axis=1)) <= 0] = -1
        keypoints = locs / np.float32(SIMCC_SPLIT_RATIO)
        return (
            keypoints / np.array(INPUT_SIZE) * scale + center - np.float32(0.5) * scale
        )


__all__ = [
    "DWPOSE_FILE",
    "DWPOSE_REPO",
    "FaceLandmarker",
    "PoseEstimator",
    "load_dwpose_state_dict",
]
