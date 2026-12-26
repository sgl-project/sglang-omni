# SPDX-License-Identifier: Apache-2.0
# Copyright 3D-Speaker (https://github.com/alibaba-damo-academy/3D-Speaker). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
"""ERes2NetV2 speaker embedding: the time-averaged fused stage-3/4 feature map, 20480 values."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import ReplayableGraph
from sglang_omni.utils.audio_features import cached_fbank

SPEAKER_SAMPLE_RATE = 16000
# note (XXXXRT666): The 10 ms filter bank hop gives at most 1,000 frames for a ten-second reference. Capture the largest graph first to share its workspace.
SPEAKER_GRAPH_FRAMES = (1000, 512)
# note (XXXXRT666): Stages two through four halve time with stride-two convolutions.
SPEAKER_FRAME_STRIDE = 8
# note (XXXXRT666): the blocks clip activations at this value instead of a plain ReLU
BLOCK_ACTIVATION_CEILING = 20.0
# note (XXXXRT666): the fusion gate's hidden layer has this many times fewer channels than its inputs
FUSION_CHANNEL_REDUCTION = 4
# note (XXXXRT666): Res2Net branch widths scale with base_width relative to this width
BASE_WIDTH_REFERENCE = 64.0


@dataclass(frozen=True, kw_only=True)
class ERes2NetV2Config:
    base_width: int
    scale: int
    expansion: int
    blocks_per_stage: list[int]
    stem_channels: int
    mel_bins: int


@dataclass(kw_only=True)
class SpeakerGraph:
    features: torch.Tensor
    valid_frames: torch.Tensor
    hidden_states: torch.Tensor
    graph: ReplayableGraph


def clipped_relu(x: torch.Tensor) -> torch.Tensor:
    return F.hardtanh(x, 0.0, BLOCK_ACTIVATION_CEILING)


def fold_batch_norm(convolution: nn.Conv2d, norm: nn.BatchNorm2d) -> nn.Identity:
    """Folds an inference BatchNorm into the convolution before it; returns the Identity that takes the norm's place."""
    scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
    bias = norm.bias - norm.running_mean * scale
    if convolution.bias is not None:
        bias = bias + convolution.bias * scale
    else:
        pass
    convolution.weight = nn.Parameter(
        convolution.weight * scale.view(-1, 1, 1, 1), requires_grad=False
    )
    convolution.bias = nn.Parameter(bias, requires_grad=False)
    return nn.Identity()


class AttentionalFeatureFusion(nn.Module):
    """Blends two feature maps with a learned per-position gate in [0, 2]."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        inner_channels = channels // FUSION_CHANNEL_REDUCTION
        self.local_att = nn.Sequential(
            nn.Conv2d(channels * 2, inner_channels, kernel_size=1),
            nn.BatchNorm2d(inner_channels),
            nn.SiLU(),
            nn.Conv2d(inner_channels, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        gate = 1.0 + torch.tanh(self.local_att(torch.cat((x, y), dim=1)))
        return x * gate + y * (2.0 - gate)


class ERes2NetV2Block(nn.Module):
    """Res2Net block whose split branches are merged by addition or by attentional fusion."""

    def __init__(
        self,
        in_channels: int,
        stage_channels: int,
        stride: int,
        *,
        config: ERes2NetV2Config,
        uses_fusion: bool,
    ) -> None:
        super().__init__()
        self.branch_channels = int(
            math.floor(stage_channels * (config.base_width / BASE_WIDTH_REFERENCE))
        )
        out_channels = stage_channels * config.expansion
        self.conv1 = nn.Conv2d(
            in_channels,
            self.branch_channels * config.scale,
            kernel_size=1,
            stride=stride,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(self.branch_channels * config.scale)
        self.convs = nn.ModuleList(
            nn.Conv2d(
                self.branch_channels,
                self.branch_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            )
            for _ in range(config.scale)
        )
        self.bns = nn.ModuleList(
            nn.BatchNorm2d(self.branch_channels) for _ in range(config.scale)
        )
        fusion_count = config.scale - 1 if uses_fusion else 0
        self.fuse_models = nn.ModuleList(
            AttentionalFeatureFusion(self.branch_channels) for _ in range(fusion_count)
        )
        self.conv3 = nn.Conv2d(
            self.branch_channels * config.scale, out_channels, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Sequential()

    def forward(
        self, x: torch.Tensor, valid_frames: torch.Tensor | None = None
    ) -> torch.Tensor:
        splits = torch.split(
            clipped_relu(self.bn1(self.conv1(x))), self.branch_channels, 1
        )
        branches = []
        for i, (conv, norm) in enumerate(zip(self.convs, self.bns)):
            if i == 0:
                branch = splits[0]
            elif len(self.fuse_models) > 0:
                branch = self.fuse_models[i - 1](branch, splits[i])
            else:
                branch = branch + splits[i]
            if valid_frames is not None:
                # note (XXXXRT666): Pointwise biases and fusion repopulate padding. Clear it before each convolution that mixes neighboring frames.
                branch = branch * valid_frames
            else:
                pass
            branch = clipped_relu(norm(conv(branch)))
            branches.append(branch)
        hidden_states = self.bn3(self.conv3(torch.cat(branches, dim=1)))
        return clipped_relu(hidden_states + self.shortcut(x))


class ERes2NetV2(nn.Module):
    """Speaker encoder trunk; the pooling and projection head are not used by GPT-SoVITS."""

    def __init__(self, config: ERes2NetV2Config) -> None:
        super().__init__()
        self.config = config
        self.graphs: list[SpeakerGraph] = []
        channels = config.stem_channels
        self.conv1 = nn.Conv2d(1, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        in_channels = channels
        stages = []
        for stage_index, block_count in enumerate(config.blocks_per_stage):
            stage_channels = channels * 2**stage_index
            blocks = []
            for block_index in range(block_count):
                stride = 2 if stage_index > 0 and block_index == 0 else 1
                blocks.append(
                    ERes2NetV2Block(
                        in_channels,
                        stage_channels,
                        stride,
                        config=config,
                        uses_fusion=stage_index >= 2,
                    )
                )
                in_channels = stage_channels * config.expansion
            stages.append(nn.Sequential(*blocks))
        self.layer1, self.layer2, self.layer3, self.layer4 = stages
        self.layer3_ds = nn.Conv2d(
            channels * 4 * config.expansion,
            channels * 8 * config.expansion,
            kernel_size=3,
            padding=1,
            stride=2,
            bias=False,
        )
        self.fuse34 = AttentionalFeatureFusion(channels * 8 * config.expansion)

    @classmethod
    def from_directory(
        cls, directory: Path, *, device: torch.device, dtype: torch.dtype
    ) -> ERes2NetV2:
        config = ERes2NetV2Config(
            **json.loads((directory / "config.json").read_text(encoding="utf-8"))
        )
        model = cls(config)
        model.load_state_dict(load_file(directory / "model.safetensors"))
        model.fold_batch_norms()
        return model.to(device=device, dtype=dtype).eval()

    @torch.no_grad()
    def fold_batch_norms(self) -> None:
        """Folds every BatchNorm into its convolution in float32, so each pair runs as one kernel."""
        self.bn1 = fold_batch_norm(self.conv1, self.bn1)
        for module in list(self.modules()):
            if isinstance(module, ERes2NetV2Block):
                module.bn1 = fold_batch_norm(module.conv1, module.bn1)
                for index, convolution in enumerate(module.convs):
                    module.bns[index] = fold_batch_norm(convolution, module.bns[index])
                module.bn3 = fold_batch_norm(module.conv3, module.bn3)
            elif isinstance(module, nn.Sequential):
                # note (XXXXRT666): the shortcut and the fusion gate are Sequential conv, norm pairs
                for index in range(len(module) - 1):
                    if isinstance(module[index], nn.Conv2d) and isinstance(
                        module[index + 1], nn.BatchNorm2d
                    ):
                        module[index + 1] = fold_batch_norm(
                            module[index], module[index + 1]
                        )
                    else:
                        pass
            else:
                pass

    def forward(self, filter_bank_features: torch.Tensor) -> torch.Tensor:
        """[batch, frames, mel_bins] log-mel features -> [batch, embedding_size] embeddings."""
        return self.frame_features(filter_bank_features).mean(-1)

    def frame_features(
        self, features: torch.Tensor, valid_frames: torch.Tensor | None = None
    ) -> torch.Tensor:
        def stage(layer: nn.Sequential, x: torch.Tensor, stride: int) -> torch.Tensor:
            if valid_frames is None:
                return layer(x)
            else:
                mask = valid_frames[::stride]
                for block in layer:
                    x = block(x, mask)
                return x * mask

        x = features.transpose(1, 2).unsqueeze(1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = stage(self.layer1, x, 1)
        x = stage(self.layer2, x, 2)
        stage3 = stage(self.layer3, x, 4)
        stage4 = stage(self.layer4, stage3, SPEAKER_FRAME_STRIDE)
        fused = self.fuse34(stage4, self.layer3_ds(stage3))
        return fused.flatten(start_dim=1, end_dim=2)

    @torch.no_grad()
    def capture_graphs(self, stream: torch.Stream, pool: tuple[int, int]) -> None:
        """Record single-reference graphs on the frontend's serial stream."""
        self.graphs.clear()
        backend = current_platform.get_device_graph_backend(stream.device)
        assert backend is not None
        with torch.get_device_module(stream.device).stream(stream):
            for frames in SPEAKER_GRAPH_FRAMES:
                features = self.conv1.weight.new_zeros(
                    (1, frames, self.config.mel_bins)
                )
                valid = features.new_ones(frames)
                self.frame_features(features, valid)
                with backend.capture(
                    stream=stream, pool=pool, thread_local_errors=True
                ) as graph:
                    hidden_states = self.frame_features(features, valid)
                self.graphs.insert(
                    0,
                    SpeakerGraph(
                        features=features,
                        valid_frames=valid,
                        hidden_states=hidden_states,
                        graph=graph,
                    ),
                )

    @torch.no_grad()
    def embed(self, waveform: torch.Tensor) -> torch.Tensor:
        """[1, samples] float32 audio at 16 kHz -> [1, embedding_size] float32 embedding."""
        filter_bank_features = cached_fbank(
            waveform.float(),
            num_mel_bins=self.config.mel_bins,
            sample_frequency=SPEAKER_SAMPLE_RATE,
        )
        frames = filter_bank_features.shape[0]
        for captured in self.graphs:
            if frames > captured.features.shape[1]:
                continue
            else:
                captured.features[0, :frames].copy_(filter_bank_features)
                captured.features[0, frames:].zero_()
                captured.valid_frames[:frames].fill_(1)
                captured.valid_frames[frames:].zero_()
                captured.graph.replay()
                # note (XXXXRT666): Pool only valid frames into independent storage before the next replay reuses this workspace.
                length = (frames + SPEAKER_FRAME_STRIDE - 1) // SPEAKER_FRAME_STRIDE
                return captured.hidden_states[..., :length].mean(-1).float()
        return self(
            filter_bank_features.unsqueeze(0).to(self.conv1.weight.dtype)
        ).float()
