# SPDX-License-Identifier: Apache-2.0
"""FastConformer audio encoder of Cohere ASR v2."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from sglang_omni.models.cohere_asr_v2.configuration_cohere_asr_v2 import (
    CohereAsrV2EncoderConfig,
)


def encoder_output_lengths(
    config: CohereAsrV2EncoderConfig, mel_lengths: torch.Tensor
) -> torch.Tensor:
    """Encoder frames left from each mel length after the strided subsampling convolutions."""
    padding = (config.subsampling_conv_kernel_size - 1) // 2
    lengths = mel_lengths
    for _ in range(int(math.log2(config.subsampling_factor))):
        lengths = (
            lengths + 2 * padding - config.subsampling_conv_kernel_size
        ) // config.subsampling_conv_stride + 1
    return lengths


def frame_mask(lengths: torch.Tensor, num_frames: int) -> torch.Tensor:
    """Boolean [batch, frames] mask that is True on each row's valid frames."""
    return torch.arange(num_frames, device=lengths.device) < lengths[:, None]


class CohereAsrV2Subsampling(nn.Module):
    """Three stride-2 convolutions over time and mel bins, then a linear to the model width."""

    def __init__(self, config: CohereAsrV2EncoderConfig) -> None:
        super().__init__()
        channels = config.subsampling_conv_channels
        kernel_size = config.subsampling_conv_kernel_size
        stride = config.subsampling_conv_stride
        padding = (kernel_size - 1) // 2
        num_strided_layers = int(math.log2(config.subsampling_factor))
        # note (0xjeffro): activations stay in the list so indices match the checkpoint keys.
        layers: list[nn.Module] = [
            nn.Conv2d(1, channels, kernel_size, stride=stride, padding=padding),
            nn.SiLU(),
        ]
        for _ in range(num_strided_layers - 1):
            layers.extend(
                [
                    nn.Conv2d(
                        channels,
                        channels,
                        kernel_size,
                        stride=stride,
                        padding=padding,
                        groups=channels,
                    ),
                    nn.Conv2d(channels, channels, kernel_size=1),
                    nn.SiLU(),
                ]
            )
        self.conv = nn.ModuleList(layers)
        mel_bins_out = config.num_mel_bins // (stride**num_strided_layers)
        self.out = nn.Linear(channels * mel_bins_out, config.hidden_size)

    def forward(
        self, input_features: torch.Tensor, mel_lengths: torch.Tensor
    ) -> torch.Tensor:
        """Map [batch, mel_frames, mel_bins] features to [batch, frames, hidden]."""
        lengths = mel_lengths
        hidden_states = input_features.unsqueeze(1)
        hidden_states = (
            hidden_states
            * frame_mask(lengths, hidden_states.shape[2])[:, None, :, None]
        )
        for layer in self.conv:
            hidden_states = layer(hidden_states)
            if isinstance(layer, nn.Conv2d):
                lengths = (
                    lengths + 2 * layer.padding[0] - layer.kernel_size[0]
                ) // layer.stride[0] + 1
                hidden_states = (
                    hidden_states
                    * frame_mask(lengths, hidden_states.shape[2])[:, None, :, None]
                )
            else:
                pass
        batch_size, channels, num_frames, mel_bins = hidden_states.shape
        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch_size, num_frames, channels * mel_bins
        )
        return self.out(hidden_states)


class CohereAsrV2FeedForward(nn.Module):
    """SwiGLU feed-forward shared by the encoder and the decoder."""

    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        )


def rotate_half(states: torch.Tensor) -> torch.Tensor:
    first_half, second_half = states.chunk(2, dim=-1)
    return torch.cat((-second_half, first_half), dim=-1)


class CohereAsrV2SelfAttention(nn.Module):
    """Bidirectional attention with per-head query/key RMSNorm applied before rotary embeddings."""

    def __init__(self, config: CohereAsrV2EncoderConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        width = self.num_heads * self.head_dim
        self.linear_q = nn.Linear(config.hidden_size, width, bias=config.attention_bias)
        self.linear_k = nn.Linear(config.hidden_size, width, bias=config.attention_bias)
        self.linear_v = nn.Linear(config.hidden_size, width, bias=config.attention_bias)
        self.linear_out = nn.Linear(
            width, config.hidden_size, bias=config.attention_output_bias
        )
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        key_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, num_frames, _ = hidden_states.shape
        head_shape = (batch_size, num_frames, self.num_heads, self.head_dim)
        query = self.q_norm(self.linear_q(hidden_states).view(head_shape)).transpose(
            1, 2
        )
        key = self.k_norm(self.linear_k(hidden_states).view(head_shape)).transpose(1, 2)
        value = self.linear_v(hidden_states).view(head_shape).transpose(1, 2)
        query = query * rotary_cos + rotate_half(query) * rotary_sin
        key = key * rotary_cos + rotate_half(key) * rotary_sin
        attention_output = F.scaled_dot_product_attention(
            query, key, value, attn_mask=key_mask
        )
        attention_output = attention_output.transpose(1, 2).reshape(
            batch_size, num_frames, self.num_heads * self.head_dim
        )
        return self.linear_out(attention_output)


class CohereAsrV2ConvolutionModule(nn.Module):
    def __init__(self, config: CohereAsrV2EncoderConfig) -> None:
        super().__init__()
        channels = config.hidden_size
        self.pointwise_conv1 = nn.Conv1d(
            channels, 2 * channels, kernel_size=1, bias=config.convolution_bias
        )
        self.depthwise_conv = nn.Conv1d(
            channels,
            channels,
            config.conv_kernel_size,
            padding=(config.conv_kernel_size - 1) // 2,
            groups=channels,
            bias=config.convolution_bias,
        )
        self.batch_norm = nn.BatchNorm1d(channels)
        self.pointwise_conv2 = nn.Conv1d(
            channels, channels, kernel_size=1, bias=config.convolution_bias
        )

    def forward(
        self, hidden_states: torch.Tensor, valid_frames: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = F.glu(
            self.pointwise_conv1(hidden_states.transpose(1, 2)), dim=1
        )
        hidden_states = hidden_states.masked_fill(~valid_frames[:, None, :], 0.0)
        hidden_states = self.depthwise_conv(hidden_states)
        # note (0xjeffro): always inference statistics, whatever the module's train flag.
        hidden_states = F.batch_norm(
            hidden_states,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.weight,
            self.batch_norm.bias,
            training=False,
            eps=self.batch_norm.eps,
        )
        hidden_states = self.pointwise_conv2(F.silu(hidden_states))
        return hidden_states.transpose(1, 2)


class CohereAsrV2ConformerLayer(nn.Module):
    """Macaron conformer block: half feed-forward, attention, convolution, half feed-forward."""

    def __init__(self, config: CohereAsrV2EncoderConfig) -> None:
        super().__init__()
        self.feed_forward_residual_scale = config.feed_forward_residual_scale
        self.norm_feed_forward1 = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.feed_forward1 = CohereAsrV2FeedForward(
            config.hidden_size, config.intermediate_size, config.mlp_bias
        )
        self.norm_self_att = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = CohereAsrV2SelfAttention(config)
        self.norm_conv = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.conv = CohereAsrV2ConvolutionModule(config)
        self.norm_feed_forward2 = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.feed_forward2 = CohereAsrV2FeedForward(
            config.hidden_size, config.intermediate_size, config.mlp_bias
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        key_mask: torch.Tensor,
        valid_frames: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = (
            hidden_states
            + self.feed_forward_residual_scale
            * self.feed_forward1(self.norm_feed_forward1(hidden_states))
        )
        hidden_states = hidden_states + self.self_attn(
            self.norm_self_att(hidden_states), rotary_cos, rotary_sin, key_mask
        )
        hidden_states = hidden_states + self.conv(
            self.norm_conv(hidden_states), valid_frames
        )
        return hidden_states + self.feed_forward_residual_scale * self.feed_forward2(
            self.norm_feed_forward2(hidden_states)
        )


class CohereAsrV2Encoder(nn.Module):
    """Mel features to encoder states; module names follow the checkpoint's encoder keys."""

    def __init__(self, config: CohereAsrV2EncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.pre_encode = CohereAsrV2Subsampling(config)
        self.layers = nn.ModuleList(
            [CohereAsrV2ConformerLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.final_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        rotary_dimensions = torch.arange(0, config.head_dim, 2, dtype=torch.float32)
        self.register_buffer(
            "rotary_inverse_frequencies",
            1.0
            / (
                config.rope_parameters["rope_theta"]
                ** (rotary_dimensions / config.head_dim)
            ),
            persistent=False,
        )

    def forward(
        self, input_features: torch.Tensor, mel_lengths: torch.Tensor
    ) -> torch.Tensor:
        """Encode [batch, mel_frames, mel_bins] features with valid mel_lengths per row.

        The feature extractor's attention mask counts one frame fewer than it returns,
        so mel_lengths must come from that mask even for an unpadded single row.
        """
        hidden_states = self.pre_encode(input_features, mel_lengths)
        num_frames = hidden_states.shape[1]

        positions = torch.arange(
            num_frames, device=hidden_states.device, dtype=torch.float32
        )
        angles = positions[:, None] * self.rotary_inverse_frequencies[None, :]
        angles = torch.cat((angles, angles), dim=-1)
        rotary_cos = angles.cos().to(hidden_states.dtype)
        rotary_sin = angles.sin().to(hidden_states.dtype)

        valid_frames = frame_mask(
            encoder_output_lengths(self.config, mel_lengths), num_frames
        )
        key_mask = valid_frames[:, None, None, :]

        for layer in self.layers:
            hidden_states = layer(
                hidden_states, rotary_cos, rotary_sin, key_mask, valid_frames
            )
        return self.final_norm(hidden_states)
