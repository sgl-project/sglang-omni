# SPDX-License-Identifier: Apache-2.0
"""Shared SAN-M acoustic encoder for Fun-ASR Nano and SenseVoiceSmall."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN


def sanm_mask_from_lengths(
    lengths: torch.Tensor, max_len: int, *, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    # note (guozhihao): SenseVoice pad mask [B, 1, T], 1=valid.
    idx = torch.arange(max_len, device=device).unsqueeze(0)
    return (idx < lengths.unsqueeze(1)).to(dtype=dtype).unsqueeze(1)


def apply_time_mask(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return x
    else:
        pass
    return x * mask.transpose(1, 2)


def additive_key_pad_mask(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    # note (guozhihao): SenseVoice [B, 1, T] (1=valid) -> SDPA additive [B, 1, 1, T].
    return torch.zeros(
        mask.shape[0], 1, 1, mask.shape[-1], device=mask.device, dtype=dtype
    ).masked_fill(mask.unsqueeze(1).eq(0), torch.finfo(dtype).min)


def fused_qkv_project(
    x: torch.Tensor,
    q_proj: nn.Linear,
    k_proj: nn.Linear,
    v_proj: nn.Linear,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # note (guozhihao): Keep separate Q, K and V layers for checkpoint naming but use a single fused projection.
    weight = torch.cat([q_proj.weight, k_proj.weight, v_proj.weight], dim=0)
    bias = None
    if q_proj.bias is not None:
        bias = torch.cat([q_proj.bias, k_proj.bias, v_proj.bias], dim=0)
    else:
        pass
    return F.linear(x, weight, bias).chunk(3, dim=-1)


class SinusoidalPositionEncoder(nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, timesteps, input_dim = x.size()
        positions = torch.arange(1, timesteps + 1, device=x.device, dtype=x.dtype)
        log_timescale_increment = math.log(10000.0) / (input_dim / 2 - 1)
        inv_timescales = torch.exp(
            torch.arange(input_dim / 2, device=x.device, dtype=x.dtype)
            * (-log_timescale_increment)
        )
        scaled_time = positions.view(1, -1, 1) * inv_timescales.view(1, 1, -1)
        encoding = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=2)
        return x + encoding


class MultiHeadedAttentionSANM(nn.Module):

    def __init__(
        self,
        n_head: int,
        in_feat: int,
        n_feat: int,
        dropout_rate: float,
    ) -> None:
        super().__init__()
        assert n_feat % n_head == 0
        self.d_k = n_feat // n_head
        self.h = n_head
        self.q_proj = nn.Linear(in_feat, n_feat)
        self.k_proj = nn.Linear(in_feat, n_feat)
        self.v_proj = nn.Linear(in_feat, n_feat)
        self.o_proj = nn.Linear(n_feat, n_feat)
        self.attn_dropout_p = float(dropout_rate)
        self.register_buffer("qkv_weight", None, persistent=False)
        self.register_buffer("qkv_bias", None, persistent=False)

    def stack_qkv(self) -> None:
        """Move the q/k/v weights into one tensor for a single GEMM. The projections become views of it, so a weight update reaches both."""
        projections = (self.q_proj, self.k_proj, self.v_proj)
        self.qkv_weight = torch.cat(
            [projection.weight for projection in projections]
        ).detach()
        self.qkv_bias = torch.cat(
            [projection.bias for projection in projections]
        ).detach()
        for projection, weight, bias in zip(
            projections, self.qkv_weight.chunk(3), self.qkv_bias.chunk(3)
        ):
            projection.weight.data = weight
            projection.bias.data = bias

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # note (guozhihao): FSMN reuses the value projection.
        b, t, _ = x.size()
        if self.qkv_weight is None:
            q, k, v = fused_qkv_project(x, self.q_proj, self.k_proj, self.v_proj)
        else:
            q, k, v = F.linear(x, self.qkv_weight, self.qkv_bias).chunk(3, dim=-1)
        q_h = q.view(b, t, self.h, self.d_k).transpose(1, 2)
        k_h = k.view(b, t, self.h, self.d_k).transpose(1, 2)
        v_h = v.view(b, t, self.h, self.d_k).transpose(1, 2)

        attn_mask = None if mask is None else additive_key_pad_mask(mask, q.dtype)
        dropout_p = self.attn_dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q_h,
            k_h,
            v_h,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, self.h * self.d_k)
        return self.o_proj(out), v


class SANMMemory(nn.Module):

    def __init__(self, size: int, kernel_size: int, dropout_rate: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            size,
            size,
            kernel_size,
            stride=1,
            padding=0,
            groups=size,
            bias=False,
        )
        left_padding = (kernel_size - 1) // 2
        right_padding = kernel_size - 1 - left_padding
        self.pad = nn.ConstantPad1d((left_padding, right_padding), 0.0)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(
        self, value_states: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # note (guozhihao): Mask both sides of convolution to keep padding out of neighboring frames.
        value_states = apply_time_mask(value_states, mask)
        hidden_states = self.conv(self.pad(value_states.transpose(1, 2)))
        hidden_states = hidden_states.transpose(1, 2) + value_states
        hidden_states = self.dropout(hidden_states)
        return apply_time_mask(hidden_states, mask)


class SANMFeedForward(nn.Module):
    def __init__(self, size: int, intermediate_size: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, size)


class EncoderLayerSANM(nn.Module):

    def __init__(
        self,
        in_size: int,
        size: int,
        attention_heads: int,
        linear_units: int,
        kernel_size: int,
        dropout_rate: float,
        attention_dropout_rate: float,
        activation_dropout_rate: float,
        activation_function: str,
        layer_norm_eps: float = 1e-5,
        add_norm: bool = False,
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadedAttentionSANM(
            attention_heads, in_size, size, attention_dropout_rate
        )
        self.input_layernorm = nn.LayerNorm(in_size, eps=layer_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(size, eps=layer_norm_eps)
        self.mlp = SANMFeedForward(size, linear_units)
        self.self_attn.fsmn = SANMMemory(size, kernel_size, attention_dropout_rate)
        self.final_layernorm = (
            nn.LayerNorm(size, eps=layer_norm_eps) if add_norm else nn.Identity()
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.activation_dropout = nn.Dropout(activation_dropout_rate)
        self.activation = ACT2FN[activation_function]
        self.in_size = in_size
        self.size = size

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        residual = x
        x = self.input_layernorm(x)
        # note (guozhihao): attn returns v so FSMN does not recompute v_proj.
        attn_out, value_states = self.self_attn(x, mask)
        x = self.dropout(attn_out + self.self_attn.fsmn(value_states, mask))
        x = apply_time_mask(x, mask)
        if self.in_size == self.size:
            x = residual + x
        else:
            pass
        residual = x
        x = self.post_attention_layernorm(x)
        x = self.activation_dropout(self.activation(self.mlp.fc1(x)))
        x = residual + self.dropout(self.mlp.fc2(x))
        x = apply_time_mask(x, mask)
        if x.dtype == torch.float16:
            clamp_value = torch.finfo(x.dtype).max - 1000
            x = torch.clamp(x, min=-clamp_value, max=clamp_value)
        else:
            pass
        return apply_time_mask(self.final_layernorm(x), mask)


class SANMEncoder(nn.Module):

    def __init__(
        self,
        input_size: int = 560,
        output_size: int = 512,
        attention_heads: int = 4,
        linear_units: int = 2048,
        num_blocks: int = 50,
        tp_blocks: int = 20,
        kernel_size: int = 11,
        dropout_rate: float = 0.1,
        attention_dropout_rate: float = 0.1,
        activation_dropout_rate: float = 0.1,
        activation_function: str = "relu",
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.encoder_width = output_size
        self.embed = SinusoidalPositionEncoder()

        if num_blocks < 1 or tp_blocks < 0:
            raise ValueError(
                "Fun-ASR requires positive transcription blocks and nonnegative timestamp blocks"
            )
        else:
            pass

        def make_layer(index: int) -> EncoderLayerSANM:
            return EncoderLayerSANM(
                input_size if index == 0 else output_size,
                output_size,
                attention_heads,
                linear_units,
                kernel_size,
                dropout_rate,
                attention_dropout_rate,
                activation_dropout_rate,
                activation_function,
                layer_norm_eps,
                index in {num_blocks - 1, num_blocks + tp_blocks - 1},
            )

        self.layers = nn.ModuleList(
            [make_layer(i) for i in range(num_blocks + tp_blocks)]
        )

    def output_size(self) -> int:
        return self.encoder_width

    def forward(
        self,
        xs: torch.Tensor,
        mask: torch.Tensor | None = None,
        layers: Iterable[nn.Module] | None = None,
    ) -> torch.Tensor:
        xs = xs * (self.encoder_width**0.5)
        xs = self.embed(xs)
        for layer in self.layers if layers is None else layers:
            xs = layer(xs, mask)
        return xs
