# SPDX-License-Identifier: Apache-2.0 AND MIT
# Appearance extractor, motion extractor, warping network, SPADE decoder and stitching network adapted from KwaiVGI/LivePortrait, Copyright (c) 2024 Kuaishou Visual Generation and Interaction Center.
# See LICENSE-LIVEPORTRAIT in this directory for the upstream MIT permission notice.

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

NUM_KEYPOINTS = 21
FEATURE_CHANNELS = 32
FEATURE_DEPTH = 16
HEAD_POSE_BINS = 66
KEYPOINT_VARIANCE = 0.01


def coordinate_grid(
    depth: int, height: int, width: int, like: torch.Tensor
) -> torch.Tensor:
    def axis(size: int) -> torch.Tensor:
        return (
            2 * (torch.arange(size, dtype=like.dtype, device=like.device) / (size - 1))
            - 1
        )

    z, y, x = torch.meshgrid(axis(depth), axis(height), axis(width), indexing="ij")
    return torch.stack([x, y, z], dim=-1)


class SameBlock2d(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, *, leaky: bool = False
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm = nn.BatchNorm2d(out_channels)
        self.leaky = leaky

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(self.conv(x))
        return F.leaky_relu(x) if self.leaky else F.relu(x)


class DownBlock2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(F.relu(self.norm(self.conv(x))), 2)


class ResBlock3d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm1 = nn.BatchNorm3d(channels)
        self.norm2 = nn.BatchNorm3d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.norm1(x)))
        return x + self.conv2(F.relu(self.norm2(out)))


class DownBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.norm = nn.BatchNorm3d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool3d(F.relu(self.norm(self.conv(x))), (1, 2, 2))


class UpBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.norm = nn.BatchNorm3d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=(1, 2, 2))
        return F.relu(self.norm(self.conv(x)))


class AppearanceFeatureExtractor(nn.Module):
    """The 3D appearance feature volume of a 256x256 source image: [B, 32, 16, 64, 64]."""

    def __init__(self) -> None:
        super().__init__()
        self.first = SameBlock2d(3, 64)
        self.down_blocks = nn.ModuleList([DownBlock2d(64, 128), DownBlock2d(128, 256)])
        self.second = nn.Conv2d(256, 512, 1)
        self.resblocks_3d = nn.Sequential()
        for index in range(6):
            self.resblocks_3d.add_module(f"3dr{index}", ResBlock3d(FEATURE_CHANNELS))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        out = self.first(image)
        for block in self.down_blocks:
            out = block(out)
        out = self.second(out)
        return self.resblocks_3d(out.unflatten(1, (FEATURE_CHANNELS, FEATURE_DEPTH)))


class ChannelsFirstLayerNorm(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(1, keepdim=True)
        variance = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(variance + 1e-6)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class GlobalResponseNorm(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, channels))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        return (
            self.gamma * (x * norm / (norm.mean(dim=-1, keepdim=True) + 1e-6))
            + self.beta
            + x
        )


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.pwconv1 = nn.Linear(channels, 4 * channels)
        self.grn = GlobalResponseNorm(4 * channels)
        self.pwconv2 = nn.Linear(4 * channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dwconv(x).permute(0, 2, 3, 1)
        out = self.pwconv2(self.grn(F.gelu(self.pwconv1(self.norm(out)))))
        return x + out.permute(0, 3, 1, 2)


class MotionDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        depths = (3, 3, 9, 3)
        dims = (96, 192, 384, 768)
        self.downsample_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(3, dims[0], 4, stride=4), ChannelsFirstLayerNorm(dims[0])
                )
            ]
            + [
                nn.Sequential(
                    ChannelsFirstLayerNorm(dims[i]),
                    nn.Conv2d(dims[i], dims[i + 1], 2, stride=2),
                )
                for i in range(3)
            ]
        )
        self.stages = nn.ModuleList(
            nn.Sequential(*(ConvNeXtBlock(dims[i]) for _ in range(depths[i])))
            for i in range(4)
        )
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.fc_kp = nn.Linear(dims[-1], 3 * NUM_KEYPOINTS)
        self.fc_scale = nn.Linear(dims[-1], 1)
        self.fc_pitch = nn.Linear(dims[-1], HEAD_POSE_BINS)
        self.fc_yaw = nn.Linear(dims[-1], HEAD_POSE_BINS)
        self.fc_roll = nn.Linear(dims[-1], HEAD_POSE_BINS)
        self.fc_t = nn.Linear(dims[-1], 3)
        self.fc_exp = nn.Linear(dims[-1], 3 * NUM_KEYPOINTS)


class MotionExtractor(nn.Module):
    """The canonical keypoints, head pose bins, translation, expression and scale of a 256x256 source image."""

    def __init__(self) -> None:
        super().__init__()
        self.detector = MotionDetector()

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        detector = self.detector
        x = image
        for downsample, stage in zip(detector.downsample_layers, detector.stages):
            x = stage(downsample(x))
        x = detector.norm(x.mean([-2, -1]))
        return {
            "pitch": detector.fc_pitch(x),
            "yaw": detector.fc_yaw(x),
            "roll": detector.fc_roll(x),
            "t": detector.fc_t(x),
            "exp": detector.fc_exp(x),
            "scale": detector.fc_scale(x),
            "kp": detector.fc_kp(x),
        }


class Hourglass(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        block_expansion, in_channels, num_blocks, max_features = (
            32,
            (NUM_KEYPOINTS + 1) * 5,
            5,
            1024,
        )
        self.encoder = nn.Module()
        self.encoder.down_blocks = nn.ModuleList(
            DownBlock3d(
                in_channels if i == 0 else min(max_features, block_expansion * 2**i),
                min(max_features, block_expansion * 2 ** (i + 1)),
            )
            for i in range(num_blocks)
        )
        self.decoder = nn.Module()
        self.decoder.up_blocks = nn.ModuleList(
            UpBlock3d(
                (1 if i == num_blocks - 1 else 2)
                * min(max_features, block_expansion * 2 ** (i + 1)),
                min(max_features, block_expansion * 2**i),
            )
            for i in reversed(range(num_blocks))
        )
        self.out_channels = block_expansion + in_channels
        self.decoder.conv = nn.Conv3d(
            self.out_channels, self.out_channels, 3, padding=1
        )
        self.decoder.norm = nn.BatchNorm3d(self.out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [x]
        for block in self.encoder.down_blocks:
            skips.append(block(skips[-1]))
        out = skips.pop()
        for block in self.decoder.up_blocks:
            out = torch.cat([block(out), skips.pop()], dim=1)
        return F.relu(self.decoder.norm(self.decoder.conv(out)))


class DenseMotionNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hourglass = Hourglass()
        self.mask = nn.Conv3d(
            self.hourglass.out_channels, NUM_KEYPOINTS + 1, 7, padding=3
        )
        self.compress = nn.Conv3d(FEATURE_CHANNELS, 4, 1)
        self.norm = nn.BatchNorm3d(4)
        self.occlusion = nn.Conv2d(
            self.hourglass.out_channels * FEATURE_DEPTH, 1, 7, padding=3
        )

    def forward(
        self, feature: torch.Tensor, kp_driving: torch.Tensor, kp_source: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = feature.shape[0]
        feature = F.relu(self.norm(self.compress(feature)))
        depth, height, width = feature.shape[2:]
        identity = coordinate_grid(depth, height, width, kp_source)
        # Note (Junnan Li): the first motion is the background's identity, then one per keypoint that moves it from its driving place to its source place.
        sparse_motion = torch.cat(
            [
                identity.expand(batch, 1, depth, height, width, 3),
                identity
                - kp_driving.view(batch, NUM_KEYPOINTS, 1, 1, 1, 3)
                + kp_source.view(batch, NUM_KEYPOINTS, 1, 1, 1, 3),
            ],
            dim=1,
        )
        deformed = F.grid_sample(
            feature[:, None]
            .expand(-1, NUM_KEYPOINTS + 1, -1, -1, -1, -1)
            .flatten(0, 1),
            sparse_motion.flatten(0, 1),
            align_corners=False,
        ).unflatten(0, (batch, NUM_KEYPOINTS + 1))

        def gaussian(keypoints: torch.Tensor) -> torch.Tensor:
            offset = identity - keypoints.view(batch, NUM_KEYPOINTS, 1, 1, 1, 3)
            return torch.exp(-0.5 * offset.square().sum(-1) / KEYPOINT_VARIANCE)

        heatmap = gaussian(kp_driving) - gaussian(kp_source)
        heatmap = torch.cat(
            [heatmap.new_zeros(batch, 1, depth, height, width), heatmap], dim=1
        )
        prediction = self.hourglass(
            torch.cat([heatmap[:, :, None], deformed], dim=2).flatten(1, 2)
        )
        mask = F.softmax(self.mask(prediction), dim=1)
        deformation = (sparse_motion.permute(0, 1, 5, 2, 3, 4) * mask[:, :, None]).sum(
            dim=1
        )
        occlusion = torch.sigmoid(self.occlusion(prediction.flatten(1, 2)))
        return deformation.permute(0, 2, 3, 4, 1), occlusion


class WarpingNetwork(nn.Module):
    """The source feature volume warped from the source keypoints to the driving keypoints: [B, 256, 64, 64]."""

    def __init__(self) -> None:
        super().__init__()
        self.dense_motion_network = DenseMotionNetwork()
        self.third = SameBlock2d(512, 256, leaky=True)
        self.fourth = nn.Conv2d(256, 256, 1)

    def forward(
        self, feature: torch.Tensor, kp_driving: torch.Tensor, kp_source: torch.Tensor
    ) -> torch.Tensor:
        deformation, occlusion = self.dense_motion_network(
            feature, kp_driving, kp_source
        )
        out = F.grid_sample(feature, deformation, align_corners=False)
        return self.fourth(self.third(out.flatten(1, 2))) * occlusion


class Spade(nn.Module):
    def __init__(self, channels: int, label_channels: int) -> None:
        super().__init__()
        self.mlp_shared = nn.Sequential(
            nn.Conv2d(label_channels, 128, 3, padding=1), nn.ReLU()
        )
        self.mlp_gamma = nn.Conv2d(128, channels, 3, padding=1)
        self.mlp_beta = nn.Conv2d(128, channels, 3, padding=1)

    def forward(self, x: torch.Tensor, segmentation: torch.Tensor) -> torch.Tensor:
        segmentation = F.interpolate(segmentation, size=x.shape[2:], mode="nearest")
        shared = self.mlp_shared(segmentation)
        return F.instance_norm(x) * (1 + self.mlp_gamma(shared)) + self.mlp_beta(shared)


class SpadeResnetBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, label_channels: int
    ) -> None:
        super().__init__()
        middle = min(in_channels, out_channels)
        self.conv_0 = nn.Conv2d(in_channels, middle, 3, padding=1)
        self.conv_1 = nn.Conv2d(middle, out_channels, 3, padding=1)
        self.norm_0 = Spade(in_channels, label_channels)
        self.norm_1 = Spade(middle, label_channels)
        if in_channels != out_channels:
            self.conv_s = nn.Conv2d(in_channels, out_channels, 1, bias=False)
            self.norm_s = Spade(in_channels, label_channels)
        else:
            self.conv_s = None

    def forward(self, x: torch.Tensor, segmentation: torch.Tensor) -> torch.Tensor:
        shortcut = (
            x if self.conv_s is None else self.conv_s(self.norm_s(x, segmentation))
        )
        dx = self.conv_0(F.leaky_relu(self.norm_0(x, segmentation), 0.2))
        dx = self.conv_1(F.leaky_relu(self.norm_1(dx, segmentation), 0.2))
        return shortcut + dx


class SpadeDecoder(nn.Module):
    """The 512x512 face of a warped feature map, in [0, 1]."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Conv2d(256, 512, 3, padding=1)
        for index in range(6):
            self.add_module(f"G_middle_{index}", SpadeResnetBlock(512, 512, 256))
        self.up_0 = SpadeResnetBlock(512, 256, 256)
        self.up_1 = SpadeResnetBlock(256, 64, 256)
        self.conv_img = nn.Sequential(
            nn.Conv2d(64, 12, 3, padding=1), nn.PixelShuffle(2)
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        x = self.fc(feature)
        for index in range(6):
            x = self.get_submodule(f"G_middle_{index}")(x, feature)
        x = self.up_1(
            F.interpolate(
                self.up_0(F.interpolate(x, scale_factor=2), feature), scale_factor=2
            ),
            feature,
        )
        return torch.sigmoid(self.conv_img(F.leaky_relu(x, 0.2)))


class StitchingNetwork(nn.Module):
    """Offsets for the 21 driving keypoints and their x, y shift from the source and driving keypoints."""

    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(126, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 65),
        )

    def forward(
        self, kp_source: torch.Tensor, kp_driving: torch.Tensor
    ) -> torch.Tensor:
        delta = self.mlp(
            torch.cat([kp_source.flatten(1), kp_driving.flatten(1)], dim=1)
        )
        stitched = kp_driving + delta[:, : 3 * NUM_KEYPOINTS].view(-1, NUM_KEYPOINTS, 3)
        return torch.cat(
            [
                stitched[..., :2] + delta[:, None, 3 * NUM_KEYPOINTS :],
                stitched[..., 2:],
            ],
            dim=-1,
        )


def fold_spectral_norm(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A checkpoint saved with spectral normalization, its weights divided by the spectral norm its stored vectors give, as evaluation does."""
    folded = {}
    for name, tensor in state_dict.items():
        if name.endswith(".weight_orig"):
            prefix = name[: -len("weight_orig")]
            u = state_dict[prefix + "weight_u"]
            v = state_dict[prefix + "weight_v"]
            sigma = torch.dot(u, tensor.flatten(1) @ v)
            folded[prefix + "weight"] = tensor / sigma
        elif name.endswith((".weight_u", ".weight_v")) or name.endswith(
            "num_batches_tracked"
        ):
            pass
        else:
            folded[name.removeprefix("module.")] = tensor
    return folded


def head_pose_degrees(bins: torch.Tensor) -> torch.Tensor:
    index = torch.arange(HEAD_POSE_BINS, dtype=bins.dtype, device=bins.device)
    return (F.softmax(bins, dim=1) * index).sum(dim=1) * 3 - 97.5


def rotation_matrix(
    pitch: torch.Tensor, yaw: torch.Tensor, roll: torch.Tensor
) -> torch.Tensor:
    """(Rz(roll) Ry(yaw) Rx(pitch)) transposed, from angles in degrees, for points that are row vectors."""
    x, y, z = (torch.deg2rad(angle) for angle in (pitch, yaw, roll))
    ones, zeros = torch.ones_like(x), torch.zeros_like(x)
    rot_x = torch.stack(
        [ones, zeros, zeros, zeros, x.cos(), -x.sin(), zeros, x.sin(), x.cos()], -1
    )
    rot_y = torch.stack(
        [y.cos(), zeros, y.sin(), zeros, ones, zeros, -y.sin(), zeros, y.cos()], -1
    )
    rot_z = torch.stack(
        [z.cos(), -z.sin(), zeros, z.sin(), z.cos(), zeros, zeros, zeros, ones], -1
    )
    matrix = (
        rot_z.unflatten(-1, (3, 3))
        @ rot_y.unflatten(-1, (3, 3))
        @ rot_x.unflatten(-1, (3, 3))
    )
    return matrix.transpose(-1, -2)


__all__ = [
    "AppearanceFeatureExtractor",
    "MotionExtractor",
    "NUM_KEYPOINTS",
    "SpadeDecoder",
    "StitchingNetwork",
    "WarpingNetwork",
    "fold_spectral_norm",
    "head_pose_degrees",
    "rotation_matrix",
]
