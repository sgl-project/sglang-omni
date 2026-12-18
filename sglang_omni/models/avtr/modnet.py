# SPDX-License-Identifier: Apache-2.0
# MODNet portrait matting adapted from ZHKKKe/MODNet (Apache-2.0), with its MobileNetV2 backbone's batch norms folded into the convolutions as the AVTR-1 release exports it.

from __future__ import annotations

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper
from torch import nn

HR_CHANNELS = 32
# Note (Junnan Li): MobileNetV2 with width 1.0: expansion, output channels, repeats, first stride.
INVERTED_RESIDUAL_SETTING = (
    (1, 16, 1, 1),
    (6, 24, 2, 2),
    (6, 32, 3, 2),
    (6, 64, 4, 2),
    (6, 96, 3, 1),
    (6, 160, 3, 2),
    (6, 320, 1, 1),
)
LAST_CHANNELS = 1280


class InvertedResidual(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, stride: int, expansion: int
    ) -> None:
        super().__init__()
        hidden = in_channels * expansion
        layers = [] if expansion == 1 else [nn.Conv2d(in_channels, hidden, 1)]
        layers += [
            nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden),
            nn.Conv2d(hidden, out_channels, 1),
        ]
        self.convs = nn.ModuleList(layers)
        self.has_residual = stride == 1 and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for index, conv in enumerate(self.convs):
            out = conv(out)
            out = out if index == len(self.convs) - 1 else out.clamp(0, 6)
        return x + out if self.has_residual else out


class Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        features: list[nn.Module] = [nn.Conv2d(3, 32, 3, 2, 1)]
        in_channels = 32
        for expansion, out_channels, repeats, stride in INVERTED_RESIDUAL_SETTING:
            for index in range(repeats):
                features.append(
                    InvertedResidual(
                        in_channels,
                        out_channels,
                        stride if index == 0 else 1,
                        expansion,
                    )
                )
                in_channels = out_channels
        features.append(nn.Conv2d(in_channels, LAST_CHANNELS, 1))
        self.features = nn.ModuleList(features)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """The encodings at 1/2, 1/4 and 1/32 of the input size."""
        encodings = []
        for index, feature in enumerate(self.features):
            x = feature(x)
            x = x.clamp(0, 6) if isinstance(feature, nn.Conv2d) else x
            if index in (1, 3):
                encodings.append(x)
            else:
                pass
        return encodings + [x]


class IBNorm(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.batch_channels = channels // 2
        self.bnorm = nn.BatchNorm2d(self.batch_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, instance = x.split(
            [self.batch_channels, x.shape[1] - self.batch_channels], dim=1
        )
        return torch.cat([self.bnorm(batch), F.instance_norm(instance)], dim=1)


class ConvNormRelu(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        with_norm: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, kernel_size // 2)
        ]
        if with_norm:
            layers += [IBNorm(out_channels), nn.ReLU()]
        else:
            pass
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def resize(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class Modnet(nn.Module):
    """The alpha matte of a portrait image in [-1, 1]: [B, 1, H, W] in [0, 1]."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = Backbone()
        self.se_fc1 = nn.Linear(LAST_CHANNELS, LAST_CHANNELS // 4, bias=False)
        self.se_fc2 = nn.Linear(LAST_CHANNELS // 4, LAST_CHANNELS, bias=False)
        self.lr_branch = nn.Module()
        self.lr_branch.conv_lr16x = ConvNormRelu(LAST_CHANNELS, 96, 5)
        self.lr_branch.conv_lr8x = ConvNormRelu(96, 32, 5)
        hr = HR_CHANNELS
        self.hr_branch = nn.Module()
        self.hr_branch.tohr_enc2x = ConvNormRelu(16, hr, 1)
        self.hr_branch.conv_enc2x = ConvNormRelu(hr + 3, hr, 3, stride=2)
        self.hr_branch.tohr_enc4x = ConvNormRelu(24, hr, 1)
        self.hr_branch.conv_enc4x = ConvNormRelu(2 * hr, 2 * hr, 3)
        self.hr_branch.conv_hr4x = nn.Sequential(
            ConvNormRelu(3 * hr + 3, 2 * hr, 3),
            ConvNormRelu(2 * hr, 2 * hr, 3),
            ConvNormRelu(2 * hr, hr, 3),
        )
        self.hr_branch.conv_hr2x = nn.Sequential(
            ConvNormRelu(2 * hr, 2 * hr, 3),
            ConvNormRelu(2 * hr, hr, 3),
            ConvNormRelu(hr, hr, 3),
            ConvNormRelu(hr, hr, 3),
        )
        self.f_branch = nn.Module()
        self.f_branch.conv_lr4x = ConvNormRelu(32, hr, 5)
        self.f_branch.conv_f2x = ConvNormRelu(2 * hr, hr, 3)
        self.f_branch.conv_f = nn.Sequential(
            ConvNormRelu(hr + 3, hr // 2, 3),
            ConvNormRelu(hr // 2, 1, 1, with_norm=False),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        height, width = image.shape[2:]
        enc2x, enc4x, enc32x = self.backbone(image)
        weights = torch.sigmoid(
            self.se_fc2(F.relu(self.se_fc1(enc32x.mean(dim=(2, 3)))))
        )
        enc32x = enc32x * weights[:, :, None, None]
        lr = self.lr_branch
        lr16x = lr.conv_lr16x(
            resize(enc32x, (2 * enc32x.shape[2], 2 * enc32x.shape[3]))
        )
        lr8x = lr.conv_lr8x(resize(lr16x, (2 * lr16x.shape[2], 2 * lr16x.shape[3])))
        hr = self.hr_branch
        image2x = resize(image, (height // 2, width // 2))
        image4x = resize(image, (height // 4, width // 4))
        enc2x = hr.tohr_enc2x(enc2x)
        hr4x = hr.conv_enc2x(torch.cat([image2x, enc2x], dim=1))
        hr4x = hr.conv_enc4x(torch.cat([hr4x, hr.tohr_enc4x(enc4x)], dim=1))
        lr4x = resize(lr8x, hr4x.shape[2:])
        hr4x = hr.conv_hr4x(torch.cat([hr4x, lr4x, image4x], dim=1))
        hr2x = hr.conv_hr2x(torch.cat([resize(hr4x, enc2x.shape[2:]), enc2x], dim=1))
        fusion = self.f_branch
        lr2x = resize(fusion.conv_lr4x(lr4x), hr2x.shape[2:])
        f2x = fusion.conv_f2x(torch.cat([lr2x, hr2x], dim=1))
        return torch.sigmoid(
            fusion.conv_f(torch.cat([resize(f2x, (height, width)), image], dim=1))
        )

    def load_onnx(self, path: str) -> None:
        """Weights from the release's ONNX export, whose backbone convolutions carry their folded batch norms in execution order and whose SE block keeps transposed linear weights."""
        graph = onnx.load(path).graph
        initializers = {
            tensor.name: numpy_helper.to_array(tensor) for tensor in graph.initializer
        }
        state_dict = {
            name: torch.from_numpy(np.array(value))
            for name, value in initializers.items()
            if not name.startswith("onnx::")
        }
        backbone_convs = [
            node.input[1:3]
            for node in graph.node
            if node.op_type == "Conv" and node.input[1].startswith("onnx::")
        ]
        backbone_names = [
            name.removesuffix(".weight")
            for name in self.state_dict()
            if name.startswith("backbone.") and name.endswith(".weight")
        ]
        if len(backbone_convs) != len(backbone_names):
            raise ValueError(
                f"{path} has {len(backbone_convs)} backbone convolutions where MODNet has {len(backbone_names)}"
            )
        else:
            pass
        for name, (weight, bias) in zip(backbone_names, backbone_convs):
            state_dict[f"{name}.weight"] = torch.from_numpy(
                np.array(initializers[weight])
            )
            state_dict[f"{name}.bias"] = torch.from_numpy(np.array(initializers[bias]))
        se_weights = [
            node.input[1]
            for node in graph.node
            if node.op_type == "MatMul" and node.input[1].startswith("onnx::")
        ]
        for name, weight in zip(
            ("se_fc1.weight", "se_fc2.weight"), se_weights, strict=True
        ):
            state_dict[name] = torch.from_numpy(np.array(initializers[weight]).T.copy())
        for name, buffer in self.state_dict().items():
            if name.endswith("num_batches_tracked"):
                state_dict[name] = buffer
            else:
                pass
        self.load_state_dict(state_dict, strict=True)


__all__ = ["Modnet"]
