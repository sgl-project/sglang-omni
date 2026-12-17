# SPDX-License-Identifier: Apache-2.0 AND MIT AND CC-BY-NC-4.0
# Head animator adapted from the DyStream release, which has no license. Its motion encoder and flow estimator follow wyhsirius/LIA (CC BY-NC 4.0), whose layers follow rosinality/stylegan2-pytorch (MIT); its face encoder and SPADE decoder follow KwaiVGI/LivePortrait (MIT). See NOTICE.
"""The DyStream head animator: a portrait's motion latent and appearance volume, and frames from motion latents."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang_omni.models.dystream.motion import MOTION_DIM

MOTION_DIRECTIONS = 64
APPEARANCE_CHANNELS = 32
APPEARANCE_DEPTH = 16
APPEARANCE_SIZE = 64
LEAKY_SLOPE = 0.2
NETWORKS = ("motion_encoder.", "flow_estimator.", "face_generator.", "face_encoder.")
DIRECTION_KEY = "flow_estimator.direction.weight"
ANIMATOR_KEYS = (
    ("face_generator.G_middle_", "face_generator.middle."),
    ("face_encoder.resblocks_3d.3dr", "face_encoder.resblocks_3d."),
)


class Blur(nn.Module):
    def __init__(self, low: int, high: int) -> None:
        super().__init__()
        self.register_buffer("kernel", torch.empty(4, 4))
        self.low = low
        self.high = high

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padded = F.pad(x, [self.low, self.high, self.low, self.high])
        blurred = F.conv2d(
            padded.flatten(0, 1)[:, None], self.kernel.flip(0, 1)[None, None]
        )
        return blurred.reshape(x.size(0), x.size(1), *blurred.shape[2:])


class EqualConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        padding: int = 0,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, kernel_size)
        )
        self.scale = 1 / math.sqrt(in_channels * kernel_size**2)
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            x, self.weight * self.scale, stride=self.stride, padding=self.padding
        )


class EqualLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.scale = 1 / math.sqrt(in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.scale, bias=self.bias)


class ScaledLeakyReLU(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.empty(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(x + self.bias, LEAKY_SLOPE) * 2**0.5


class DownResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            EqualConv2d(in_channels, in_channels, 3, padding=1),
            ScaledLeakyReLU(in_channels),
        )
        self.conv2 = nn.Sequential(
            Blur(2, 2),
            EqualConv2d(in_channels, out_channels, 3, stride=2),
            ScaledLeakyReLU(out_channels),
        )
        self.skip = nn.Sequential(
            Blur(1, 1), EqualConv2d(in_channels, out_channels, 1, stride=2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.conv2(self.conv1(x)) + self.skip(x)) / math.sqrt(2)


class MotionEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.convs = nn.Sequential(
            nn.Sequential(EqualConv2d(3, 32, 1), ScaledLeakyReLU(32)),
            DownResBlock(32, 64),
            DownResBlock(64, 128),
            DownResBlock(128, 256),
            DownResBlock(256, 512),
            DownResBlock(512, 512),
            DownResBlock(512, 512),
            DownResBlock(512, 512),
            EqualConv2d(512, MOTION_DIM, 4),
        )

    def forward(self, picture: torch.Tensor) -> torch.Tensor:
        return self.convs(picture).flatten(1)


class FlowEstimator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            EqualLinear(MOTION_DIM, MOTION_DIM),
            EqualLinear(MOTION_DIM, MOTION_DIM),
            EqualLinear(MOTION_DIM, MOTION_DIM),
            EqualLinear(MOTION_DIM, MOTION_DIM),
            EqualLinear(MOTION_DIM, MOTION_DIRECTIONS),
        )
        self.register_buffer("directions", torch.empty(MOTION_DIM, MOTION_DIRECTIONS))

    def forward(
        self, reference_latent: torch.Tensor, motion_latents: torch.Tensor
    ) -> torch.Tensor:
        magnitudes = torch.diag_embed(self.fc(motion_latents))
        return reference_latent + torch.matmul(magnitudes, self.directions.T).sum(dim=1)


class ConvNormBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, activation: nn.Module
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.norm(self.conv(x)))


class DownBlock(ConvNormBlock):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(in_channels, out_channels, nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(super().forward(x), kernel_size=2)


class ResBlock3d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.norm1 = nn.BatchNorm3d(channels)
        self.norm2 = nn.BatchNorm3d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.norm1(x)))
        return self.conv2(F.relu(self.norm2(out))) + x


class FaceEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = ConvNormBlock(3, 64, nn.ReLU())
        self.down_blocks = nn.Sequential(
            DownBlock(64, 128), DownBlock(128, 256), DownBlock(256, 512)
        )
        self.second = nn.Conv2d(512, 512, kernel_size=1)
        self.resblocks_3d = nn.Sequential(
            *[ResBlock3d(APPEARANCE_CHANNELS) for _ in range(6)]
        )

    def forward(self, picture: torch.Tensor) -> torch.Tensor:
        features = self.second(self.down_blocks(self.first(picture)))
        return self.resblocks_3d(
            features.unflatten(1, (APPEARANCE_CHANNELS, APPEARANCE_DEPTH))
        )


class AdaptiveGroupNorm(nn.GroupNorm):
    def __init__(self, channels: int) -> None:
        super().__init__(channels // 32, channels, affine=False)
        self.u = nn.Parameter(torch.empty(channels, 512))
        self.v = nn.Parameter(torch.empty(16, 2))

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        scale, shift = (
            self.u[None].matmul(condition).matmul(self.v[None]).split(1, dim=2)
        )
        return (
            super().forward(x) * scale[:, :, :, None, None] + shift[:, :, :, None, None]
        )


class MotionResBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.skip_layer = nn.Conv3d(
            in_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.agn1 = AdaptiveGroupNorm(in_channels)
        self.conv1 = nn.Conv3d(
            in_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.agn2 = AdaptiveGroupNorm(out_channels)
        self.conv2 = nn.Conv3d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False
        )

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.agn1(x, condition)))
        out = self.conv2(F.relu(self.agn2(out, condition)))
        return self.skip_layer(x) + out


class SPADE(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.mlp_shared = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1), nn.ReLU()
        )
        self.mlp_gamma = nn.Conv2d(128, channels, kernel_size=3, padding=1)
        self.mlp_beta = nn.Conv2d(128, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, warped: torch.Tensor) -> torch.Tensor:
        shared = self.mlp_shared(F.interpolate(warped, size=x.shape[2:]))
        return F.instance_norm(x) * (1 + self.mlp_gamma(shared)) + self.mlp_beta(shared)


class SPADEResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.has_shortcut = in_channels != out_channels
        # Note (Junnan Li): Every block of this generator has no more output channels than input ones, so its middle has the output's.
        self.conv_0 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv_1 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm_0 = SPADE(in_channels)
        self.norm_1 = SPADE(out_channels)
        if self.has_shortcut:
            self.conv_s = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, bias=False
            )
            self.norm_s = SPADE(in_channels)
        else:
            pass

    def forward(self, x: torch.Tensor, warped: torch.Tensor) -> torch.Tensor:
        shortcut = self.conv_s(self.norm_s(x, warped)) if self.has_shortcut else x
        out = self.conv_0(F.leaky_relu(self.norm_0(x, warped), LEAKY_SLOPE))
        return shortcut + self.conv_1(
            F.leaky_relu(self.norm_1(out, warped), LEAKY_SLOPE)
        )


class FaceGenerator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.extend_layer = nn.Linear(MOTION_DIM, 512 * 4 * 4, bias=False)
        self.conv1 = nn.Conv2d(512, 2048, kernel_size=1, bias=False)
        self.resblock1 = MotionResBlock3d(512, 256)
        self.resblock2 = MotionResBlock3d(256, 128)
        self.resblock3 = MotionResBlock3d(128, 64)
        self.resblock4 = MotionResBlock3d(64, 32)
        self.gn = nn.GroupNorm(1, 32)
        self.conv2 = nn.Conv3d(32, 3, kernel_size=3, padding=1, bias=False)
        grid = torch.meshgrid(
            torch.linspace(-1, 1, APPEARANCE_DEPTH),
            torch.linspace(-1, 1, APPEARANCE_SIZE),
            torch.linspace(-1, 1, APPEARANCE_SIZE),
            indexing="ij",
        )
        self.register_buffer(
            "identity_grid", torch.stack(grid, dim=-1).flip(-1)[None], persistent=False
        )
        self.occlusion = nn.Conv2d(
            APPEARANCE_CHANNELS * APPEARANCE_DEPTH, 1, kernel_size=7, padding=3
        )
        self.projection = nn.Sequential(
            nn.Flatten(1, 2),
            ConvNormBlock(APPEARANCE_CHANNELS * APPEARANCE_DEPTH, 256, nn.LeakyReLU()),
            nn.Conv2d(256, 256, kernel_size=1),
        )
        self.fc = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.middle = nn.ModuleList([SPADEResBlock(512, 512) for _ in range(6)])
        self.up_0 = SPADEResBlock(512, 256)
        self.up_1 = SPADEResBlock(256, 64)
        self.conv_img = nn.Sequential(
            nn.Conv2d(64, 12, kernel_size=3, padding=1), nn.PixelShuffle(2)
        )

    def forward(self, target: torch.Tensor, appearance: torch.Tensor) -> torch.Tensor:
        embedding = self.extend_layer(target).unflatten(1, (512, 4, 4))
        condition = embedding.flatten(2)
        volume = self.conv1(embedding).unflatten(1, (512, 4))
        volume = self.resblock1(F.interpolate(volume, scale_factor=2), condition)
        volume = self.resblock2(F.interpolate(volume, scale_factor=2), condition)
        volume = self.resblock3(
            F.interpolate(volume, scale_factor=(1, 2, 2)), condition
        )
        volume = self.resblock4(
            F.interpolate(volume, scale_factor=(1, 2, 2)), condition
        )
        offsets = torch.tanh(self.conv2(F.relu(self.gn(volume)))).permute(0, 2, 3, 4, 1)
        volume = F.grid_sample(
            appearance,
            self.identity_grid + offsets,
            mode="bilinear",
            align_corners=False,
        )
        warped = self.projection(volume) * torch.sigmoid(
            self.occlusion(volume.flatten(1, 2))
        )
        x = self.fc(warped)
        for block in self.middle:
            x = block(x, warped)
        x = self.up_0(F.interpolate(x, scale_factor=2), warped)
        x = self.up_1(F.interpolate(x, scale_factor=2), warped)
        return torch.tanh(self.conv_img(F.leaky_relu(x, LEAKY_SLOPE)))


class HeadAnimator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.motion_encoder = MotionEncoder()
        self.flow_estimator = FlowEstimator()
        self.face_generator = FaceGenerator()
        self.face_encoder = FaceEncoder()

    def forward(
        self,
        reference_latent: torch.Tensor,
        motion_latents: torch.Tensor,
        appearance: torch.Tensor,
    ) -> torch.Tensor:
        """Frames in [-1, 1], (frames, 3, 512, 512), of motion_latents (frames, MOTION_DIM) against the latent (1, MOTION_DIM) the motion is measured from."""
        return self.face_generator(
            self.flow_estimator(reference_latent, motion_latents),
            appearance.expand(motion_latents.size(0), -1, -1, -1, -1),
        )


def standardized(weight: torch.Tensor) -> torch.Tensor:
    mean = weight.mean(dim=1, keepdim=True).mean(dim=2, keepdim=True)
    weight = weight - mean.mean(dim=3, keepdim=True).mean(dim=4, keepdim=True)
    return weight / (weight.flatten(1).std(dim=1).view(-1, 1, 1, 1, 1) + 1e-5)


def animator_weights(
    state_dict: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    """The released weights under this module's names on device, with what the release derives from a weight on every call derived once."""
    weights = {}
    for name, weight in state_dict.items():
        if not name.startswith(NETWORKS) or name.endswith((".weight_u", ".weight_v")):
            continue
        else:
            weight = weight.to(device)
        if name == DIRECTION_KEY:
            name = "flow_estimator.directions"
            weight = torch.linalg.qr(weight + 1e-8).Q
        elif name.endswith(".weight_orig"):
            name = name.removesuffix("_orig")
            u = state_dict[f"{name}_u"].to(device)
            v = state_dict[f"{name}_v"].to(device)
            # Note (Junnan Li): The spectral norm of PyTorch in eval mode, from the stored vectors without another power iteration.
            weight = weight / torch.dot(u, torch.mv(weight.flatten(1), v))
        elif name.startswith("face_generator.resblock") and name.endswith(
            ".conv1.weight"
        ):
            weight = standardized(weight)
        else:
            pass
        for released, native in ANIMATOR_KEYS:
            name = name.replace(released, native)
        weights[name] = weight
    return weights


__all__ = ["HeadAnimator", "animator_weights"]
