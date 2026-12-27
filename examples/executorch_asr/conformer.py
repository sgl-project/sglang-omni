"""NVIDIA's FastConformer encoder as Parakeet, Cohere Transcribe and Nemotron use it."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from features import NemoFeatures

MEL_BINS = 128
# note (XXXXRT): the mel frames that one encoder row stands for.
SUBSAMPLING = 8


@dataclass(kw_only=True)
class ConformerConfig:
    size: int
    heads: int
    layers: int
    channels: int
    kernel_size: int
    has_bias: bool
    is_causal: bool


def sinusoids(positions: torch.Tensor, size: int) -> torch.Tensor:
    """[positions, size]: sines and cosines by turns."""
    step = -math.log(10000.0) / size
    angles = torch.outer(positions.float(), torch.exp(torch.arange(0, size, 2) * step))
    return torch.stack((angles.sin(), angles.cos()), -1).flatten(1)


def convolve_channels(
    x: torch.Tensor, weight: torch.Tensor, before: int, after: int
) -> torch.Tensor:
    """Rows [batch, rows, channels], each channel convolved with its own row of weight, as one sum, because that is a single small kernel."""
    rows, size = x.shape[1], weight.shape[1]
    padded = F.pad(x, (0, 0, before, after))
    rows = rows + before + after - size + 1
    terms = [padded[:, i : i + rows] * weight[:, i] for i in range(size)]
    return sum(terms[1:], terms[0])


class Subsampling(nn.Module):
    """Mel frames [frames, bins] to an eighth as many rows [1, rows, size]."""

    def __init__(self, config: ConformerConfig) -> None:
        super().__init__()
        channels = config.channels
        # note (XXXXRT): a causal convolution reads two frames before and one after in place of one on each side.
        self.padding = (2, 1) if config.is_causal else (1, 1)
        self.first = nn.Linear(9, channels)
        self.spread = nn.ParameterList(torch.empty(channels, 9) for _ in range(2))
        self.spread_bias = nn.ParameterList(torch.empty(channels) for _ in range(2))
        self.mix = nn.ModuleList(nn.Linear(channels, channels) for _ in range(2))
        bins = MEL_BINS
        for _ in range(3):
            bins = self.reduced(bins)
        self.out = nn.Linear(channels * bins, config.size)

    def reduced(self, count: int) -> int:
        return (count + sum(self.padding) - 3) // 2 + 1

    def neighbors(self, x: torch.Tensor) -> list[torch.Tensor]:
        """The 3x3 frames and bins around every second one of x [frames, bins, channels]."""
        x = F.pad(x, (0, 0, *self.padding, *self.padding))
        frames, bins = (x.shape[0] - 1) // 2 * 2 - 1, (x.shape[1] - 1) // 2 * 2 - 1
        return [
            x[row : row + frames : 2, column : column + bins : 2]
            for row in range(3)
            for column in range(3)
        ]

    def forward(self, mel: torch.Tensor, valid_frames: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.first(torch.cat(self.neighbors(mel[..., None]), -1)))
        for spread, bias, mix in zip(
            self.spread, self.spread_bias, self.mix, strict=True
        ):
            # note (XXXXRT): rows past the end must be as empty as the padding of a shorter recording is.
            valid_frames = self.reduced(valid_frames)
            is_valid = torch.arange(x.shape[0], device=x.device) < valid_frames
            parts = self.neighbors(x * is_valid[:, None, None])
            terms = [part * spread[:, i] for i, part in enumerate(parts)]
            x = F.relu(mix(sum(terms[1:], terms[0]) + bias))
        return self.out(x.transpose(1, 2).flatten(1))[None]


class ConformerFeedForward(nn.Module):
    def __init__(self, config: ConformerConfig) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(config.size)
        self.linear1 = nn.Linear(config.size, 4 * config.size, bias=config.has_bias)
        self.linear2 = nn.Linear(4 * config.size, config.size, bias=config.has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.5 * self.linear2(F.silu(self.linear1(self.norm(x))))


class RelativeAttention(nn.Module):
    """Attention whose scores also depend on the distance between query and key."""

    def __init__(self, config: ConformerConfig) -> None:
        super().__init__()
        self.heads, self.head_size = config.heads, config.size // config.heads
        self.norm = nn.LayerNorm(config.size)
        self.qkv = nn.Linear(config.size, 3 * config.size, bias=config.has_bias)
        self.positions = nn.Linear(config.size, config.size, bias=False)
        self.out = nn.Linear(config.size, config.size, bias=config.has_bias)
        shape = (config.heads, 1, self.head_size)
        self.content_bias = nn.Parameter(torch.empty(shape))
        self.position_bias = nn.Parameter(torch.empty(shape))

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], -1, self.heads, self.head_size).transpose(1, 2)

    def project(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        queries, keys, values = self.qkv(self.norm(x)).chunk(3, -1)
        return tuple(self.split_heads(part) for part in (queries, keys, values))

    def attend(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        distances: torch.Tensor,
        is_visible: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """distances [queries + keys - 1, size]: the last key seen from the first query comes last."""
        batch, _, rows, _ = queries.shape
        distances = self.positions(distances.to(queries.dtype))[None]
        distances = self.split_heads(distances).transpose(2, 3)
        by_content = (queries + self.content_bias) @ keys.transpose(2, 3)
        by_distance = (queries + self.position_bias) @ distances
        scores = by_content.float() + shift(by_distance, keys.shape[2]).float()
        scores = scores / math.sqrt(self.head_size)
        if is_visible is not None:
            scores = scores.masked_fill(~is_visible, -torch.inf)
        attended = scores.softmax(-1).to(values.dtype) @ values
        return self.out(attended.transpose(1, 2).reshape(batch, rows, -1))


def shift(scores: torch.Tensor, keys: int) -> torch.Tensor:
    """Row i of [..., rows, distances] from its column rows - 1 - i on, [..., rows, keys]."""
    rows = scores.shape[2]
    starts = rows - 1 - torch.arange(rows, device=scores.device)
    columns = starts[:, None] + torch.arange(keys, device=scores.device)
    return scores.gather(3, columns.expand(*scores.shape[:2], rows, keys))


class ConformerConvolution(nn.Module):
    def __init__(self, config: ConformerConfig) -> None:
        super().__init__()
        self.is_causal = config.is_causal
        self.norm = nn.LayerNorm(config.size)
        self.expand = nn.Linear(config.size, 2 * config.size, bias=config.has_bias)
        self.spread = nn.Parameter(torch.empty(config.size, config.kernel_size))
        # note (XXXXRT): the streaming model normalizes here; the batch norm of the others is part of these weights.
        if config.is_causal:
            self.inner_norm = nn.LayerNorm(config.size)
        else:
            self.spread_bias = nn.Parameter(torch.empty(config.size))
        self.reduce = nn.Linear(config.size, config.size, bias=config.has_bias)

    def gate(self, x: torch.Tensor) -> torch.Tensor:
        return F.glu(self.expand(self.norm(x)), -1)

    def convolve(self, gated: torch.Tensor) -> torch.Tensor:
        """Without padding if causal: the first rows are only read."""
        padding = 0 if self.is_causal else self.spread.shape[1] // 2
        x = convolve_channels(gated, self.spread, padding, padding)
        x = self.inner_norm(x) if self.is_causal else x + self.spread_bias
        return self.reduce(F.silu(x))


class ConformerLayer(nn.Module):
    def __init__(self, config: ConformerConfig) -> None:
        super().__init__()
        self.feed_forward1 = ConformerFeedForward(config)
        self.attention = RelativeAttention(config)
        self.convolution = ConformerConvolution(config)
        self.feed_forward2 = ConformerFeedForward(config)
        self.norm_out = nn.LayerNorm(config.size)

    def forward(self, x: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
        x = self.feed_forward1(x)
        x = x + self.attention.attend(*self.attention.project(x), distances)
        x = x + self.convolution.convolve(self.convolution.gate(x))
        return self.norm_out(self.feed_forward2(x))


class ConformerEncoder(nn.Module):
    """Samples of one recording to rows of 80 ms [1, rows, size].

    The samples start 201 before those of the recording, as zeros, and end with zeros so that there are 1280 * rows + 241.
    """

    def __init__(self, config: ConformerConfig, max_rows: int) -> None:
        super().__init__()
        self.max_rows = max_rows
        self.features = NemoFeatures(MEL_BINS, is_normalized=True)
        self.subsampling = Subsampling(config)
        self.layers = nn.ModuleList(
            ConformerLayer(config) for _ in range(config.layers)
        )
        positions = torch.arange(max_rows - 1, -max_rows, -1)
        self.register_buffer("distances", sinusoids(positions, config.size))

    def forward(
        self, samples: torch.Tensor, valid_frames: torch.Tensor
    ) -> torch.Tensor:
        rows = (samples.shape[0] - 241) // 1280
        mel = self.features(samples, SUBSAMPLING * rows, valid_frames)
        x = self.subsampling(mel.to(torch.bfloat16), valid_frames)
        columns = torch.arange(2 * rows - 1, device=x.device) + self.max_rows - rows
        distances = self.distances[columns]
        for layer in self.layers:
            x = layer(x, distances)
        return x


def conformer_weights(
    weights: dict[str, torch.Tensor], config: ConformerConfig, rename: Callable
) -> dict[str, torch.Tensor]:
    """The weights of a ConformerEncoder from a checkpoint whose names rename turns into NeMo's."""
    source = {rename(name): weight for name, weight in weights.items()}
    result = {}
    for name in ("weight", "bias"):
        first = source[f"encoder.pre_encode.conv.0.{name}"]
        result[f"subsampling.first.{name}"] = first.reshape(config.channels, -1)
        if name == "bias":
            result["subsampling.first.bias"] = first
        for i, spread, mix in ((0, 2, 3), (1, 5, 6)):
            weight = source[f"encoder.pre_encode.conv.{spread}.{name}"]
            part = "spread" if name == "weight" else "spread_bias"
            shape = (config.channels, -1) if name == "weight" else (-1,)
            result[f"subsampling.{part}.{i}"] = weight.reshape(shape)
            weight = source[f"encoder.pre_encode.conv.{mix}.{name}"]
            shape = (config.channels, config.channels) if name == "weight" else (-1,)
            result[f"subsampling.mix.{i}.{name}"] = weight.reshape(shape)
        result[f"subsampling.out.{name}"] = source[f"encoder.pre_encode.out.{name}"]
    for i in range(config.layers):
        result |= layer_weights(source, f"encoder.layers.{i}.", f"layers.{i}.", config)
    return result


def layer_weights(
    source: dict[str, torch.Tensor], prefix: str, target: str, config: ConformerConfig
) -> dict[str, torch.Tensor]:
    result = {}
    kinds = ("weight", "bias") if config.has_bias else ("weight",)
    size = config.size
    for name in ("weight", "bias"):
        for norm, module in (
            ("norm_feed_forward1", "feed_forward1.norm"),
            ("norm_self_att", "attention.norm"),
            ("norm_conv", "convolution.norm"),
            ("norm_feed_forward2", "feed_forward2.norm"),
            ("norm_out", "norm_out"),
        ):
            result[f"{target}{module}.{name}"] = source[f"{prefix}{norm}.{name}"]
    for name in kinds:
        for part in ("feed_forward1", "feed_forward2"):
            for linear in ("linear1", "linear2"):
                key = f"{part}.{linear}.{name}"
                result[target + key] = source[prefix + key]
        attention = f"{prefix}self_attn."
        joined = source.get(f"{attention}linear_qkv.{name}")
        if joined is None:
            joined = torch.cat(
                [source[f"{attention}linear_{part}.{name}"] for part in "qkv"]
            )
        result[f"{target}attention.qkv.{name}"] = joined
        result[f"{target}attention.out.{name}"] = source[
            f"{attention}linear_out.{name}"
        ]
        for part, module, rows in (
            ("pointwise_conv1", "expand", 2 * size),
            ("pointwise_conv2", "reduce", size),
        ):
            weight = source[f"{prefix}conv.{part}.{name}"]
            shape = (rows, size) if name == "weight" else (rows,)
            result[f"{target}convolution.{module}.{name}"] = weight.reshape(shape)
    result[f"{target}attention.positions.weight"] = source[
        f"{prefix}self_attn.linear_pos.weight"
    ]
    for part, module in (("u", "content_bias"), ("v", "position_bias")):
        bias = source[f"{prefix}self_attn.pos_bias_{part}"]
        result[f"{target}attention.{module}"] = bias[:, None]
    spread = source[f"{prefix}conv.depthwise_conv.weight"].reshape(size, -1)
    norm = f"{prefix}conv.batch_norm."
    if config.is_causal:
        for name in ("weight", "bias"):
            result[f"{target}convolution.inner_norm.{name}"] = source[norm + name]
    else:
        scale = source[f"{norm}weight"].double()
        scale = scale / (source[f"{norm}running_var"].double() + 1e-5).sqrt()
        bias = source.get(f"{prefix}conv.depthwise_conv.bias", torch.zeros(size))
        shifted = (bias.double() - source[f"{norm}running_mean"].double()) * scale
        spread = spread.double() * scale[:, None]
        shifted = shifted + source[f"{norm}bias"].double()
        result[f"{target}convolution.spread_bias"] = shifted
    result[f"{target}convolution.spread"] = spread
    return result
