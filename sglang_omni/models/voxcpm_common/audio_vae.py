# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-compatible causal AudioVAEs used by VoxCPM1.5 and VoxCPM2."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import remove_weight_norm, weight_norm
from transformers import PretrainedConfig

from sglang_omni.models.voxcpm_common.kernels import HAS_TRITON, apply_fused_snake1d
from sglang_omni.models.voxcpm_common.streaming_vae import BatchedStreamingVAEDecoder
from sglang_omni.utils.json import JsonValue

DEFAULT_ENCODER_CHUNK_SAMPLES = 163840


def config_value(
    config: PretrainedConfig | dict[str, JsonValue] | None,
    name: str,
    default: JsonValue,
) -> JsonValue | PretrainedConfig:
    if config is None:
        return default
    else:
        pass
    if isinstance(config, dict):
        return config.get(name, default)
    else:
        pass
    return getattr(config, name, default)


class CausalConv1d(nn.Conv1d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        output_padding: int = 0,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.causal_padding_samples = padding
        self.causal_output_padding_samples = output_padding

    @property
    def history_frames(self) -> int:
        return self.causal_padding_samples * 2 - self.causal_output_padding_samples

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padding = self.history_frames
        padded = F.pad(x, (padding, 0))
        return super().forward(padded)

    def forward_step(
        self,
        hidden_states: torch.Tensor,
        history: torch.Tensor,
        *,
        clone_history: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self, "weight_g"):
            weight = torch._weight_norm(  # noqa: leading-underscore
                self.weight_v, self.weight_g, 0
            )
        else:
            weight = self.weight
        history_frames = self.history_frames
        conv_input = (
            hidden_states
            if history_frames == 0
            else torch.cat((history, hidden_states), dim=-1)
        )
        output = F.conv1d(
            conv_input,
            weight,
            self.bias,
            stride=self.stride,
            padding=0,
            dilation=self.dilation,
            groups=self.groups,
        )
        if history_frames == 0:
            return output, history
        else:
            trailing_history = conv_input[..., -history_frames:]
            if clone_history:
                trailing_history = trailing_history.clone()
            else:
                pass
            return output, trailing_history


class CausalTransposeConv1d(nn.ConvTranspose1d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        output_padding: int = 0,
        groups: int = 1,
        bias: bool = True,
        dilation: int = 1,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            groups=groups,
            bias=bias,
            dilation=dilation,
        )
        self.causal_padding_samples = padding
        self.causal_output_padding_samples = output_padding

    @property
    def trim_frames(self) -> int:
        return self.causal_padding_samples * 2 - self.causal_output_padding_samples

    @property
    def context_frames(self) -> int:
        return (self.kernel_size[0] - 1) * self.dilation[0] // self.stride[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trim = self.trim_frames
        output = super().forward(x)
        return output[..., :-trim] if trim else output

    def forward_step(
        self, hidden_states: torch.Tensor, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        context = self.context_frames
        trim = self.trim_frames
        if context == 0:
            output = nn.ConvTranspose1d.forward(self, hidden_states)
            trimmed = output[..., :-trim] if trim else output
            return trimmed, history
        else:
            combined = torch.cat((history, hidden_states), dim=-1)
            output = nn.ConvTranspose1d.forward(self, combined)
            left = context * self.stride[0]
            sliced = output[..., left:-trim] if trim else output[..., left:]
            return sliced, combined[..., -context:]


def weight_normalized_conv(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
    bias: bool = True,
    output_padding: int = 0,
) -> CausalConv1d:
    return weight_norm(
        CausalConv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            output_padding=output_padding,
        )
    )


def weight_normalized_transpose(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
    output_padding: int = 0,
    groups: int = 1,
    bias: bool = True,
    dilation: int = 1,
) -> CausalTransposeConv1d:
    return weight_norm(
        CausalTransposeConv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
            bias=bias,
            dilation=dilation,
        )
    )


def snake(x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).square()
    return x.reshape(shape)


class Snake1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))
        self.register_buffer("alpha_flat", None, persistent=False)
        self.register_buffer("reciprocal_alpha_flat", None, persistent=False)

    def fuse_parameters(self) -> None:
        alpha_flat = self.alpha.detach().float().reshape(-1).contiguous()
        reciprocal_alpha = (alpha_flat + 1e-9).reciprocal().contiguous()
        self.register_buffer("alpha_flat", alpha_flat, persistent=False)
        self.register_buffer(
            "reciprocal_alpha_flat", reciprocal_alpha, persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            HAS_TRITON
            and self.alpha_flat is not None
            and self.reciprocal_alpha_flat is not None
            and x.device.type in ("cuda", "xpu")
            and x.ndim == 3
        ):
            return apply_fused_snake1d(x, self.alpha_flat, self.reciprocal_alpha_flat)
        else:
            return snake(x, self.alpha)


class CausalResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int, groups: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            Snake1d(dim),
            weight_normalized_conv(
                dim,
                dim,
                kernel_size=7,
                dilation=dilation,
                padding=3 * dilation,
                groups=groups,
            ),
            Snake1d(dim),
            weight_normalized_conv(dim, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)

    def state_shapes(self) -> list[tuple[int, int]]:
        shapes: list[tuple[int, int]] = []
        for layer in self.block:
            if isinstance(layer, CausalConv1d) and layer.history_frames > 0:
                shapes.append((layer.in_channels, layer.history_frames))
            else:
                pass
        return shapes

    def forward_step(
        self,
        hidden_states: torch.Tensor,
        history_slices: list[torch.Tensor],
        cursor: int,
        *,
        clone_history: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor], int]:
        residual = hidden_states
        next_histories: list[torch.Tensor] = []
        for layer in self.block:
            if isinstance(layer, CausalConv1d) and layer.history_frames > 0:
                hidden_states, updated = layer.forward_step(
                    hidden_states,
                    history_slices[cursor],
                    clone_history=clone_history,
                )
                next_histories.append(updated)
                cursor += 1
            else:
                hidden_states = layer(hidden_states)
        return residual + hidden_states, next_histories, cursor


class CausalEncoderBlock(nn.Module):
    def __init__(self, output_dim: int, stride: int, *, groups: int, v2: bool) -> None:
        super().__init__()
        input_dim = output_dim // 2
        self.block = nn.Sequential(
            *(
                CausalResidualUnit(input_dim, dilation, groups)
                for dilation in (1, 3, 9)
            ),
            Snake1d(input_dim),
            weight_normalized_conv(
                input_dim,
                output_dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
                output_padding=stride % 2 if v2 else 0,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

    def state_shapes(self) -> list[tuple[int, int]]:
        shapes: list[tuple[int, int]] = []
        for layer in self.block:
            if isinstance(layer, CausalResidualUnit):
                shapes.extend(layer.state_shapes())
            elif isinstance(layer, CausalConv1d) and layer.history_frames > 0:
                shapes.append((layer.in_channels, layer.history_frames))
            else:
                pass
        return shapes

    def forward_step(
        self,
        hidden_states: torch.Tensor,
        history_slices: list[torch.Tensor],
        cursor: int,
    ) -> tuple[torch.Tensor, list[torch.Tensor], int]:
        next_histories: list[torch.Tensor] = []
        for layer in self.block:
            if isinstance(layer, CausalResidualUnit):
                hidden_states, child_histories, cursor = layer.forward_step(
                    hidden_states,
                    history_slices,
                    cursor,
                    clone_history=True,
                )
                next_histories.extend(child_histories)
            elif isinstance(layer, CausalConv1d) and layer.history_frames > 0:
                hidden_states, updated = layer.forward_step(
                    hidden_states,
                    history_slices[cursor],
                    clone_history=True,
                )
                next_histories.append(updated)
                cursor += 1
            else:
                hidden_states = layer(hidden_states)
        return hidden_states, next_histories, cursor


class CausalEncoder(nn.Module):
    def __init__(
        self,
        dim: int,
        latent_dim: int,
        rates: list[int],
        *,
        depthwise: bool,
        v2: bool,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            weight_normalized_conv(1, dim, kernel_size=7, padding=3)
        ]
        for stride in rates:
            dim *= 2
            layers.append(
                CausalEncoderBlock(
                    dim,
                    stride,
                    groups=dim // 2 if depthwise else 1,
                    v2=v2,
                )
            )
        self.block = nn.Sequential(*layers)
        self.fc_mu = weight_normalized_conv(dim, latent_dim, kernel_size=3, padding=1)
        self.fc_logvar = weight_normalized_conv(
            dim, latent_dim, kernel_size=3, padding=1
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.block(x)
        return {
            "hidden_state": hidden,
            "mu": self.fc_mu(hidden),
            "logvar": self.fc_logvar(hidden),
        }

    def state_shapes(self) -> list[tuple[int, int]]:
        shapes: list[tuple[int, int]] = []
        for layer in self.block:
            if isinstance(layer, CausalEncoderBlock):
                shapes.extend(layer.state_shapes())
            elif isinstance(layer, CausalConv1d) and layer.history_frames > 0:
                shapes.append((layer.in_channels, layer.history_frames))
            else:
                pass
        shapes.append((self.fc_mu.in_channels, self.fc_mu.history_frames))
        return shapes

    def encode_mu(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.fc_mu(self.block(waveform))

    def forward_step_mu(
        self,
        hidden_states: torch.Tensor,
        history_slices: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        cursor = 0
        next_histories: list[torch.Tensor] = []
        for layer in self.block:
            if isinstance(layer, CausalEncoderBlock):
                hidden_states, child_histories, cursor = layer.forward_step(
                    hidden_states, history_slices, cursor
                )
                next_histories.extend(child_histories)
            elif isinstance(layer, CausalConv1d) and layer.history_frames > 0:
                hidden_states, updated = layer.forward_step(
                    hidden_states,
                    history_slices[cursor],
                    clone_history=True,
                )
                next_histories.append(updated)
                cursor += 1
            else:
                hidden_states = layer(hidden_states)
        mu, updated = self.fc_mu.forward_step(
            hidden_states,
            history_slices[cursor],
            clone_history=True,
        )
        next_histories.append(updated)
        assert cursor + 1 == len(history_slices)
        return mu, next_histories

    def encode_mu_chunked(
        self,
        waveform: torch.Tensor,
        *,
        chunk_samples: int,
    ) -> torch.Tensor:
        total_samples = int(waveform.shape[-1])
        if total_samples <= chunk_samples:
            return self.encode_mu(waveform)
        else:
            pass
        batch_size = int(waveform.shape[0])
        history_slices = [
            torch.zeros(
                (batch_size, channels, frames),
                device=waveform.device,
                dtype=waveform.dtype,
            )
            for channels, frames in self.state_shapes()
        ]
        chunk_outputs: list[torch.Tensor] = []
        for offset in range(0, total_samples, chunk_samples):
            chunk_mu, history_slices = self.forward_step_mu(
                waveform[..., offset : offset + chunk_samples], history_slices
            )
            chunk_outputs.append(chunk_mu)
        return torch.cat(chunk_outputs, dim=-1)


class NoiseBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = weight_normalized_conv(dim, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        noise = torch.randn((x.shape[0], 1, x.shape[2]), device=x.device, dtype=x.dtype)
        return x + noise * self.linear(x)


class CausalDecoderBlock(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        stride: int,
        *,
        groups: int,
        use_noise_block: bool,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            Snake1d(input_dim),
            weight_normalized_transpose(
                input_dim,
                output_dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
                output_padding=stride % 2,
            ),
        ]
        if use_noise_block:
            layers.append(NoiseBlock(output_dim))
        else:
            pass
        layers.extend(
            CausalResidualUnit(output_dim, dilation, groups) for dilation in (1, 3, 9)
        )
        self.block = nn.Sequential(*layers)
        self.input_channels = input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

    def state_shapes(self) -> list[tuple[int, int]]:
        shapes: list[tuple[int, int]] = []
        for layer in self.block:
            if isinstance(layer, CausalTransposeConv1d) and layer.context_frames > 0:
                shapes.append((layer.in_channels, layer.context_frames))
            elif isinstance(layer, CausalResidualUnit):
                shapes.extend(layer.state_shapes())
            elif isinstance(layer, CausalConv1d) and layer.history_frames > 0:
                shapes.append((layer.in_channels, layer.history_frames))
            else:
                pass
        return shapes

    def forward_step(
        self,
        hidden_states: torch.Tensor,
        history_slices: list[torch.Tensor],
        cursor: int,
    ) -> tuple[torch.Tensor, list[torch.Tensor], int]:
        next_histories: list[torch.Tensor] = []
        for layer in self.block:
            if isinstance(layer, CausalTransposeConv1d) and layer.context_frames > 0:
                hidden_states, updated = layer.forward_step(
                    hidden_states, history_slices[cursor]
                )
                next_histories.append(updated)
                cursor += 1
            elif isinstance(layer, CausalResidualUnit):
                hidden_states, child_histories, cursor = layer.forward_step(
                    hidden_states, history_slices, cursor
                )
                next_histories.extend(child_histories)
            elif isinstance(layer, CausalConv1d) and layer.history_frames > 0:
                hidden_states, updated = layer.forward_step(
                    hidden_states, history_slices[cursor]
                )
                next_histories.append(updated)
                cursor += 1
            else:
                hidden_states = layer(hidden_states)
        return hidden_states, next_histories, cursor


class SampleRateConditionLayer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        buckets: int,
        *,
        cond_type: str,
        cond_dim: int,
        out_layer: bool,
    ) -> None:
        super().__init__()
        self.cond_type = cond_type
        output_input = input_dim
        if cond_type in {"scale_bias", "scale_bias_init"}:
            self.scale_embed = nn.Embedding(buckets, input_dim)
            self.bias_embed = nn.Embedding(buckets, input_dim)
            if cond_type == "scale_bias":
                nn.init.ones_(self.scale_embed.weight)
                nn.init.zeros_(self.bias_embed.weight)
            else:
                nn.init.normal_(self.scale_embed.weight, mean=1)
                nn.init.normal_(self.bias_embed.weight)
        elif cond_type == "add":
            self.cond_embed = nn.Embedding(buckets, input_dim)
        elif cond_type == "concat":
            if not out_layer:
                raise ValueError("concat sample-rate conditioning needs out_layer")
            else:
                pass
            self.cond_embed = nn.Embedding(buckets, cond_dim)
            output_input += cond_dim
        else:
            raise ValueError(f"invalid AudioVAE conditioning type: {cond_type}")
        self.out_layer = (
            nn.Sequential(
                Snake1d(output_input),
                weight_normalized_conv(output_input, input_dim, 1),
            )
            if out_layer
            else nn.Identity()
        )
        self.register_buffer("folded_scale", None, persistent=False)
        self.register_buffer("folded_bias", None, persistent=False)

    def fold_sample_rate_bin(self, sample_rate_bin: int) -> None:
        if self.cond_type not in {"scale_bias", "scale_bias_init"}:
            return
        else:
            pass
        scale = (
            self.scale_embed.weight[sample_rate_bin]
            .detach()
            .view(1, -1, 1)
            .contiguous()
        )
        bias = (
            self.bias_embed.weight[sample_rate_bin].detach().view(1, -1, 1).contiguous()
        )
        self.register_buffer("folded_scale", scale, persistent=False)
        self.register_buffer("folded_bias", bias, persistent=False)

    def forward(
        self, x: torch.Tensor, condition: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.folded_scale is not None and self.folded_bias is not None:
            return self.out_layer(x * self.folded_scale + self.folded_bias)
        else:
            pass
        assert condition is not None
        if self.cond_type in {"scale_bias", "scale_bias_init"}:
            x = x * self.scale_embed(condition).unsqueeze(-1) + self.bias_embed(
                condition
            ).unsqueeze(-1)
        elif self.cond_type == "add":
            x = x + self.cond_embed(condition).unsqueeze(-1)
        else:
            cond = self.cond_embed(condition).unsqueeze(-1).expand(-1, -1, x.shape[-1])
            x = torch.cat((x, cond), 1)
        return self.out_layer(x)


class CausalDecoder(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        channels: int,
        rates: list[int],
        *,
        depthwise: bool,
        use_noise_block: bool,
        sr_boundaries: list[int] | None,
        cond_type: str,
        cond_dim: int,
        cond_out_layer: bool,
    ) -> None:
        super().__init__()
        if depthwise:
            layers: list[nn.Module] = [
                weight_normalized_conv(
                    latent_dim,
                    latent_dim,
                    kernel_size=7,
                    padding=3,
                    groups=latent_dim,
                ),
                weight_normalized_conv(latent_dim, channels, kernel_size=1),
            ]
        else:
            layers = [
                weight_normalized_conv(latent_dim, channels, kernel_size=7, padding=3)
            ]
        for index, stride in enumerate(rates):
            input_dim = channels // 2**index
            output_dim = channels // 2 ** (index + 1)
            layers.append(
                CausalDecoderBlock(
                    input_dim,
                    output_dim,
                    stride,
                    groups=output_dim if depthwise else 1,
                    use_noise_block=use_noise_block,
                )
            )
        layers.extend(
            (
                Snake1d(output_dim),
                weight_normalized_conv(output_dim, 1, kernel_size=7, padding=3),
                nn.Tanh(),
            )
        )
        if sr_boundaries is None:
            self.sr_bin_boundaries = None
            self.sr_bin_buckets = None
            self.model: nn.Module = nn.Sequential(*layers)
            self.sr_cond_model = None
        else:
            self.model = nn.ModuleList(layers)
            self.register_buffer(
                "sr_bin_boundaries",
                torch.tensor(sr_boundaries, dtype=torch.int32),
            )
            buckets = len(sr_boundaries) + 1
            self.sr_bin_buckets = buckets
            self.sr_cond_model = nn.ModuleList(
                [
                    (
                        SampleRateConditionLayer(
                            layer.input_channels,
                            buckets,
                            cond_type=cond_type,
                            cond_dim=cond_dim,
                            out_layer=cond_out_layer,
                        )
                        if isinstance(layer, CausalDecoderBlock)
                        else None
                    )
                    for layer in layers
                ]
            )

        self.is_sample_rate_folded = False

    def fold_sample_rate(self, sample_rate: int) -> None:
        if self.sr_bin_boundaries is None or self.sr_cond_model is None:
            return
        else:
            pass
        sample_rate_tensor = torch.tensor(
            [sample_rate], dtype=torch.int32, device=self.sr_bin_boundaries.device
        )
        sample_rate_bin = int(
            torch.bucketize(sample_rate_tensor, self.sr_bin_boundaries).item()
        )
        all_folded = True
        for conditioner in self.sr_cond_model:
            if conditioner is None:
                continue
            else:
                conditioner.fold_sample_rate_bin(sample_rate_bin)
                if conditioner.folded_scale is None:
                    all_folded = False
                else:
                    pass
        self.is_sample_rate_folded = all_folded

    def state_shapes(self) -> list[tuple[int, int]]:
        shapes: list[tuple[int, int]] = []
        for layer in self.model:
            if isinstance(layer, CausalConv1d) and layer.history_frames > 0:
                shapes.append((layer.in_channels, layer.history_frames))
            elif isinstance(layer, CausalTransposeConv1d) and layer.context_frames > 0:
                shapes.append((layer.in_channels, layer.context_frames))
            elif isinstance(layer, CausalDecoderBlock):
                shapes.extend(layer.state_shapes())
            else:
                pass
        return shapes

    def forward(
        self, x: torch.Tensor, sr_cond: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.sr_bin_boundaries is None:
            return self.model(x)
        else:
            pass
        if self.is_sample_rate_folded:
            sample_rate_bins: torch.Tensor | None = None
        else:
            assert sr_cond is not None
            sample_rate_bins = torch.bucketize(sr_cond, self.sr_bin_boundaries)
        for layer, conditioner in zip(self.model, self.sr_cond_model):
            if conditioner is not None:
                x = conditioner(x, sample_rate_bins)
            else:
                pass
            x = layer(x)
        return x

    def forward_step(
        self,
        hidden_states: torch.Tensor,
        history_slices: list[torch.Tensor],
        sample_rate_bins: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        next_histories: list[torch.Tensor] = []
        cursor = 0
        conditioners = (
            self.sr_cond_model
            if self.sr_cond_model is not None
            else [None] * len(self.model)
        )
        for layer, conditioner in zip(self.model, conditioners, strict=True):
            if conditioner is not None:
                hidden_states = conditioner(hidden_states, sample_rate_bins)
            else:
                pass
            if isinstance(layer, CausalConv1d) and layer.history_frames > 0:
                hidden_states, updated = layer.forward_step(
                    hidden_states, history_slices[cursor]
                )
                next_histories.append(updated)
                cursor += 1
            elif isinstance(layer, CausalTransposeConv1d) and layer.context_frames > 0:
                hidden_states, updated = layer.forward_step(
                    hidden_states, history_slices[cursor]
                )
                next_histories.append(updated)
                cursor += 1
            elif isinstance(layer, CausalDecoderBlock):
                hidden_states, child_histories, cursor = layer.forward_step(
                    hidden_states, history_slices, cursor
                )
                next_histories.extend(child_histories)
            else:
                hidden_states = layer(hidden_states)
        assert cursor == len(history_slices)
        return hidden_states, next_histories


class AudioVAE(nn.Module):
    """V1 AudioVAE. Defaults match the official VoxCPM1.5 checkpoint."""

    def __init__(
        self,
        config: PretrainedConfig | dict[str, JsonValue] | None = None,
        **kwargs: JsonValue,
    ) -> None:
        super().__init__()
        values = dict(kwargs)
        encoder_dim = int(
            values.get("encoder_dim", config_value(config, "encoder_dim", 128))
        )
        encoder_rates = list(
            values.get(
                "encoder_rates", config_value(config, "encoder_rates", [2, 5, 8, 8])
            )
        )
        self.latent_dim = int(
            values.get("latent_dim", config_value(config, "latent_dim", 64))
        )
        decoder_dim = int(
            values.get("decoder_dim", config_value(config, "decoder_dim", 1536))
        )
        decoder_rates = list(
            values.get(
                "decoder_rates", config_value(config, "decoder_rates", [8, 8, 5, 2])
            )
        )
        depthwise = bool(
            values.get("depthwise", config_value(config, "depthwise", True))
        )
        use_noise = bool(
            values.get(
                "use_noise_block", config_value(config, "use_noise_block", False)
            )
        )
        self.sample_rate = int(
            values.get("sample_rate", config_value(config, "sample_rate", 16000))
        )
        self.out_sample_rate = self.sample_rate
        self.encoder_chunk_size = math.prod(encoder_rates)
        self.hop_length = self.encoder_chunk_size
        self.decoder_chunk_size = math.prod(decoder_rates)
        self.chunk_size = self.decoder_chunk_size
        self.encoder = CausalEncoder(
            encoder_dim,
            self.latent_dim,
            encoder_rates,
            depthwise=depthwise,
            v2=False,
        )
        self.decoder = CausalDecoder(
            self.latent_dim,
            decoder_dim,
            decoder_rates,
            depthwise=depthwise,
            use_noise_block=use_noise,
            sr_boundaries=None,
            cond_type="scale_bias",
            cond_dim=128,
            cond_out_layer=False,
        )

    def preprocess(self, audio: torch.Tensor, sample_rate: int | None) -> torch.Tensor:
        if sample_rate is not None and int(sample_rate) != self.sample_rate:
            raise ValueError(f"AudioVAE expects {self.sample_rate} Hz audio")
        else:
            pass
        pad = (-audio.shape[-1]) % self.encoder_chunk_size
        return F.pad(audio, (0, pad))

    @torch.inference_mode()
    def encode(
        self, audio: torch.Tensor, sample_rate: int | None = None
    ) -> torch.Tensor:
        if audio.ndim == 2:
            audio = audio.unsqueeze(1)
        else:
            pass
        return self.encoder(self.preprocess(audio, sample_rate))["mu"]

    def optimize_for_inference(self, *, cast_decoder_bf16: bool = False) -> None:
        """Fold weight_norm and constant sample-rate affine layers, and fuse Snake1d."""
        for module in self.modules():
            if hasattr(module, "weight_g"):
                remove_weight_norm(module)
            else:
                pass
        self.decoder.fold_sample_rate(self.out_sample_rate)
        if cast_decoder_bf16:
            # note (0xtoward): keep the encoder in FP32 so reference latents preserve speaker similarity.
            self.decoder.to(dtype=torch.bfloat16)
        else:
            pass
        for module in self.modules():
            if isinstance(module, Snake1d):
                module.fuse_parameters()
            else:
                pass

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        decoder_dtype = next(self.decoder.parameters()).dtype
        return self.decoder(latents.to(dtype=decoder_dtype))

    def streaming_decoder(self) -> BatchedStreamingVAEDecoder:
        return BatchedStreamingVAEDecoder(self, CausalConv1d, CausalTransposeConv1d)


class AudioVAEV2(AudioVAE):
    """V2 AudioVAE with 48 kHz sample-rate-conditioned decoder."""

    def __init__(
        self,
        config: PretrainedConfig | dict[str, JsonValue] | None = None,
        **kwargs: JsonValue,
    ) -> None:
        nn.Module.__init__(self)
        values = dict(kwargs)
        encoder_dim = int(
            values.get("encoder_dim", config_value(config, "encoder_dim", 128))
        )
        encoder_rates = list(
            values.get(
                "encoder_rates", config_value(config, "encoder_rates", [2, 5, 8, 8])
            )
        )
        self.latent_dim = int(
            values.get("latent_dim", config_value(config, "latent_dim", 64))
        )
        decoder_dim = int(
            values.get("decoder_dim", config_value(config, "decoder_dim", 2048))
        )
        decoder_rates = list(
            values.get(
                "decoder_rates",
                config_value(config, "decoder_rates", [8, 6, 5, 2, 2, 2]),
            )
        )
        depthwise = bool(
            values.get("depthwise", config_value(config, "depthwise", True))
        )
        use_noise = bool(
            values.get(
                "use_noise_block", config_value(config, "use_noise_block", False)
            )
        )
        self.sample_rate = int(
            values.get("sample_rate", config_value(config, "sample_rate", 16000))
        )
        self.out_sample_rate = int(
            values.get(
                "out_sample_rate", config_value(config, "out_sample_rate", 48000)
            )
        )
        self.sr_bin_boundaries = values.get(
            "sr_bin_boundaries",
            config_value(config, "sr_bin_boundaries", [20000, 30000, 40000]),
        )
        self.encoder_chunk_size = math.prod(encoder_rates)
        self.hop_length = self.encoder_chunk_size
        self.decoder_chunk_size = math.prod(decoder_rates)
        self.chunk_size = self.encoder_chunk_size
        self.decode_chunk_size = self.decoder_chunk_size
        self.encoder = CausalEncoder(
            encoder_dim,
            self.latent_dim,
            encoder_rates,
            depthwise=depthwise,
            v2=True,
        )
        self.decoder = CausalDecoder(
            self.latent_dim,
            decoder_dim,
            decoder_rates,
            depthwise=depthwise,
            use_noise_block=use_noise,
            sr_boundaries=self.sr_bin_boundaries,
            cond_type=str(
                values.get("cond_type", config_value(config, "cond_type", "scale_bias"))
            ),
            cond_dim=int(values.get("cond_dim", config_value(config, "cond_dim", 128))),
            cond_out_layer=bool(
                values.get(
                    "cond_out_layer", config_value(config, "cond_out_layer", False)
                )
            ),
        )

    @torch.inference_mode()
    def encode(
        self,
        audio: torch.Tensor,
        sample_rate: int | None = None,
        *,
        chunk_samples: int = DEFAULT_ENCODER_CHUNK_SAMPLES,
    ) -> torch.Tensor:
        if chunk_samples <= 0:
            raise ValueError(f"chunk_samples must be positive, got {chunk_samples}")
        else:
            pass
        if audio.ndim == 2:
            audio = audio.unsqueeze(1)
        else:
            pass
        preprocessed = self.preprocess(audio, sample_rate)
        effective_chunk_samples = max(
            self.encoder_chunk_size,
            (chunk_samples // self.encoder_chunk_size) * self.encoder_chunk_size,
        )
        return self.encoder.encode_mu_chunked(
            preprocessed,
            chunk_samples=effective_chunk_samples,
        )

    @torch.inference_mode()
    def decode(
        self, latents: torch.Tensor, sr_cond: torch.Tensor | None = None
    ) -> torch.Tensor:
        decoder_dtype = next(self.decoder.parameters()).dtype
        if (
            not self.decoder.is_sample_rate_folded
            and sr_cond is None
            and self.sr_bin_boundaries is not None
        ):
            sr_cond = torch.full(
                (latents.size(0),),
                self.out_sample_rate,
                dtype=torch.int32,
                device=latents.device,
            )
        else:
            pass
        return self.decoder(latents.to(dtype=decoder_dtype), sr_cond)


def create_audio_vae(
    config: PretrainedConfig | dict[str, JsonValue], *, version: str
) -> AudioVAE:
    """Construct the checkpoint-native VAE from a top-level official config."""

    vae_config = config_value(config, "audio_vae_config", None)
    if version == "v1":
        return AudioVAE(config=vae_config)
    else:
        pass
    if version == "v2":
        return AudioVAEV2(config=vae_config)
    else:
        pass
    raise ValueError(f"unsupported VoxCPM version: {version!r}")


__all__ = [
    "AudioVAE",
    "AudioVAEV2",
    "CausalConv1d",
    "CausalTransposeConv1d",
    "DEFAULT_ENCODER_CHUNK_SAMPLES",
    "create_audio_vae",
]
