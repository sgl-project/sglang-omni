# SPDX-License-Identifier: Apache-2.0 AND MIT
# BiSeNet adapted from zllrunning/face-parsing.PyTorch, Copyright (c) 2019 zll, and the blend mask recipe from
# TMElyralab/MuseTalk, Copyright (c) 2024 Tencent Music Entertainment Group. See LICENSE for the upstream MIT notices.
"""BiSeNet face parsing and the blend mask MuseTalk's avatar preparation derives from it."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from torch import nn

from sglang_omni.models.musetalk.image_ops import gaussian_blur

BISENET_REPO = "ManyOtherFunctions/face-parse-bisent"
BISENET_REVISION = "0073b233a5a3c4b1377d4dbf49245017938a72b5"
BISENET_FILE = "79999_iter.pth"
PARSING_SIZE = 512
CHEEK_WIDTH = 90
SKIN, NOSE, MOUTH, UPPER_LIP, LOWER_LIP = 1, 10, 11, 12, 13
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


class ConvBNReLU(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int = 3
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)))


class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if in_channels != out_channels or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        shortcut = x if self.downsample is None else self.downsample(x)
        return F.relu(shortcut + residual)


class ResNet18(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = nn.Sequential(BasicBlock(64, 64), BasicBlock(64, 64))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512))

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.layer1(F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 3, 2, 1))
        feat8 = self.layer2(x)
        feat16 = self.layer3(feat8)
        return feat8, feat16, self.layer4(feat16)


class AttentionRefinementModule(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = ConvBNReLU(in_channels, out_channels)
        self.conv_atten = nn.Conv2d(out_channels, out_channels, 1, bias=False)
        self.bn_atten = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x)
        attention = torch.sigmoid(
            self.bn_atten(self.conv_atten(F.avg_pool2d(feat, feat.shape[2:])))
        )
        return feat * attention


class ContextPath(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.resnet = ResNet18()
        self.arm16 = AttentionRefinementModule(256, 128)
        self.arm32 = AttentionRefinementModule(512, 128)
        self.conv_head32 = ConvBNReLU(128, 128)
        self.conv_head16 = ConvBNReLU(128, 128)
        self.conv_avg = ConvBNReLU(512, 128, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat8, feat16, feat32 = self.resnet(x)
        avg = self.conv_avg(F.avg_pool2d(feat32, feat32.shape[2:]))
        feat32_sum = self.arm32(feat32) + F.interpolate(
            avg, feat32.shape[2:], mode="nearest"
        )
        feat32_up = self.conv_head32(
            F.interpolate(feat32_sum, feat16.shape[2:], mode="nearest")
        )
        feat16_sum = self.arm16(feat16) + feat32_up
        return feat8, self.conv_head16(
            F.interpolate(feat16_sum, feat8.shape[2:], mode="nearest")
        )


class FeatureFusionModule(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.convblk = ConvBNReLU(in_channels, out_channels, kernel_size=1)
        self.conv1 = nn.Conv2d(out_channels, out_channels // 4, 1, bias=False)
        self.conv2 = nn.Conv2d(out_channels // 4, out_channels, 1, bias=False)

    def forward(self, spatial: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        feat = self.convblk(torch.cat([spatial, context], dim=1))
        attention = torch.sigmoid(
            self.conv2(F.relu(self.conv1(F.avg_pool2d(feat, feat.shape[2:]))))
        )
        return feat * attention + feat


class BiSeNetOutput(nn.Module):
    def __init__(self, in_channels: int, mid_channels: int, classes: int) -> None:
        super().__init__()
        self.conv = ConvBNReLU(in_channels, mid_channels)
        self.conv_out = nn.Conv2d(mid_channels, classes, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_out(self.conv(x))


class BiSeNet(nn.Module):
    def __init__(self, classes: int = 19) -> None:
        super().__init__()
        self.cp = ContextPath()
        self.ffm = FeatureFusionModule(256, 256)
        self.conv_out = BiSeNetOutput(256, 256, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat8, context8 = self.cp(x)
        logits = self.conv_out(self.ffm(feat8, context8))
        return F.interpolate(logits, x.shape[2:], mode="bilinear", align_corners=True)


def jaw_kernel() -> np.ndarray:
    cone, tail = 21, 12
    size = cone + tail
    center = size // 2
    kernel = np.zeros((size, size), dtype=np.float32)
    for row in range(cone // 2, cone):
        half = row - cone // 2
        kernel[row, center - half : center + half + 1] = 1
    kernel[cone:, center - cone // 2 : center + cone // 2 + 1] = 1
    return kernel


def cheek_kernel() -> np.ndarray:
    kernel = np.zeros((3, 35), dtype=np.float32)
    kernel[1] = 1
    kernel[:, 17] = 1
    return kernel


def morph(mask: torch.Tensor, kernel: torch.Tensor, erode: bool) -> torch.Tensor:
    pad_y, pad_x = kernel.shape[2] // 2, kernel.shape[3] // 2
    padded = F.pad(
        mask.float(), (pad_x, pad_x, pad_y, pad_y), value=1.0 if erode else 0.0
    )
    hits = F.conv2d(padded, kernel)
    return hits > kernel.sum() - 0.5 if erode else hits > 0.5


class FaceParser:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        state_dict = torch.load(
            hf_hub_download(BISENET_REPO, BISENET_FILE, revision=BISENET_REVISION),
            map_location="cpu",
            weights_only=True,
        )
        self.net = BiSeNet()
        self.net.load_state_dict(
            {
                k: v
                for k, v in state_dict.items()
                if not k.startswith(("conv_out16.", "conv_out32."))
            }
        )
        self.net.to(device).eval()
        self.jaw_kernel = torch.from_numpy(jaw_kernel()).to(device)[None, None]
        self.cheek_kernel = torch.from_numpy(cheek_kernel()).to(device)[None, None]
        columns = torch.arange(PARSING_SIZE, device=device)
        center = PARSING_SIZE // 2
        self.cheeks = (
            (columns <= center - CHEEK_WIDTH) | (columns >= center + CHEEK_WIDTH)
        ).expand(PARSING_SIZE, PARSING_SIZE)

    @torch.inference_mode()
    def parse(self, image: Image.Image) -> Image.Image:
        pixels = torch.from_numpy(
            np.array(image.resize((PARSING_SIZE, PARSING_SIZE), Image.BILINEAR))
        )
        pixels = pixels.permute(2, 0, 1).float().div(255)
        pixels = (pixels - torch.tensor(IMAGE_MEAN).view(-1, 1, 1)) / torch.tensor(
            IMAGE_STD
        ).view(-1, 1, 1)
        parsing = torch.from_numpy(
            self.net(pixels[None].to(self.device))[0].cpu().numpy().argmax(0)
        ).to(self.device)
        skin = (parsing == SKIN)[None, None]
        dilated = morph(skin, self.jaw_kernel, erode=False)
        eroded = morph(
            morph(dilated, self.cheek_kernel, erode=True),
            self.cheek_kernel,
            erode=True,
        )
        jaw = ((eroded & self.cheeks) | (dilated & ~self.cheeks))[0, 0]
        region = (
            (jaw & (parsing != NOSE))
            | (parsing == MOUTH)
            | (parsing == UPPER_LIP)
            | (parsing == LOWER_LIP)
        )
        return Image.fromarray((region.cpu().numpy() * 255).astype(np.uint8))

    def blend_mask(
        self, frame: Image.Image, face_box: list[int]
    ) -> tuple[np.ndarray, list[int]]:
        x, y, x1, y1 = face_box
        half = int(max(x1 - x, y1 - y) // 2 * 1.5)
        cx, cy = (x + x1) // 2, (y + y1) // 2
        crop_box = [cx - half, cy - half, cx + half, cy + half]
        face_large = frame.crop(crop_box)
        width, height = face_large.size
        face_in_crop = (
            x - crop_box[0],
            y - crop_box[1],
            x1 - crop_box[0],
            y1 - crop_box[1],
        )
        parsed = self.parse(face_large).resize(face_large.size, Image.BICUBIC)
        mask = Image.new("L", face_large.size, 0)
        mask.paste(parsed.crop(face_in_crop), face_in_crop)
        top = int(height * 0.5)
        lower = Image.new("L", face_large.size, 0)
        lower.paste(mask.crop((0, top, width, height)), (0, top))
        return gaussian_blur(np.array(lower), int(0.1 * width // 2 * 2) + 1), crop_box


__all__ = ["BISENET_FILE", "BISENET_REPO", "BiSeNet", "FaceParser"]
