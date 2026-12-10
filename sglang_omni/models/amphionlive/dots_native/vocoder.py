# SPDX-License-Identifier: Apache-2.0
"""Self-contained 48 kHz AudioVAE, cached StreamingVocoder, and CUDA-graphed BatchVocoder."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from sglang_omni.models.amphionlive.dots_native.config import DotsVocoderConfig

BATCH_VOCODER_BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
SNAKE_EPS = 1e-9


def kaiser_sinc_filter1d(
    cutoff: float, half_width: float, kernel_size: int
) -> torch.Tensor:
    is_even = kernel_size % 2 == 0
    half_size = kernel_size // 2
    delta_freq = 4.0 * half_width
    attenuation = 2.285 * (half_size - 1) * math.pi * delta_freq + 7.95
    if attenuation > 50.0:
        beta = 0.1102 * (attenuation - 8.7)
    elif attenuation >= 21.0:
        beta = 0.5842 * (attenuation - 21.0) ** 0.4 + 0.07886 * (attenuation - 21.0)
    else:
        beta = 0.0
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False)
    if is_even:
        time_axis = torch.arange(-half_size, half_size) + 0.5
    else:
        time_axis = torch.arange(kernel_size) - half_size
    if cutoff == 0.0:
        filter_weights = torch.zeros_like(time_axis)
    else:
        filter_weights = 2.0 * cutoff * window * torch.sinc(2.0 * cutoff * time_axis)
        filter_weights = filter_weights / filter_weights.sum()
    return filter_weights.view(1, 1, kernel_size)


class LowPassFilter1d(nn.Module):
    def __init__(
        self,
        cutoff: float = 0.5,
        half_width: float = 0.6,
        stride: int = 1,
        padding: bool = True,
        padding_mode: str = "replicate",
        kernel_size: int = 12,
        channels: int = 1,
        causal: bool = True,
        fixed_filter: bool = False,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        if causal:
            self.pad_left = kernel_size - 1
            self.pad_right = 0
        else:
            is_even = kernel_size % 2 == 0
            self.pad_left = kernel_size // 2 - int(is_even)
            self.pad_right = kernel_size // 2
        self.stride = stride
        self.padding = padding
        self.padding_mode = padding_mode
        self.fixed_filter = fixed_filter
        kernel = kaiser_sinc_filter1d(cutoff, half_width, kernel_size)
        if fixed_filter:
            self.register_buffer("filter", kernel)
        else:
            self.filter = nn.Parameter(kernel.expand(channels, -1, -1).clone())

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        channel_count = inputs.shape[1]
        if self.padding:
            inputs = F.pad(
                inputs, (self.pad_left, self.pad_right), mode=self.padding_mode
            )
        else:
            pass
        if self.fixed_filter:
            filter_tensor = self.filter.expand(channel_count, -1, -1)
        else:
            filter_tensor = self.filter
        return F.conv1d(
            inputs,
            filter_tensor.to(inputs.dtype),
            stride=self.stride,
            groups=channel_count,
        )


class UpSample1d(nn.Module):
    def __init__(
        self,
        ratio: int = 2,
        kernel_size: int | None = None,
        channels: int = 1,
        causal: bool = True,
        fixed_filter: bool = False,
    ) -> None:
        super().__init__()
        self.ratio = ratio
        self.kernel_size = (
            int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        )
        self.stride = ratio
        self.channels = channels
        self.causal = causal
        self.fixed_filter = fixed_filter
        if causal:
            self.pad = 0
            self.pad_left = 0
            self.pad_right = 0
        else:
            self.pad = self.kernel_size // ratio - 1
            self.pad_left = (
                self.pad * self.stride + (self.kernel_size - self.stride) // 2
            )
            self.pad_right = (
                self.pad * self.stride + (self.kernel_size - self.stride + 1) // 2
            )
        kernel = kaiser_sinc_filter1d(
            cutoff=0.5 / ratio,
            half_width=0.6 / ratio,
            kernel_size=self.kernel_size,
        )
        if fixed_filter:
            self.register_buffer("filter", kernel)
        else:
            self.filter = nn.Parameter(kernel.expand(channels, -1, -1).clone())

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        channel_count = inputs.shape[1]
        padded = F.pad(inputs, (self.pad, self.pad), mode="replicate")
        if self.fixed_filter:
            filter_tensor = self.filter.expand(channel_count, -1, -1)
        else:
            filter_tensor = self.filter
        upsampled = self.ratio * F.conv_transpose1d(
            padded,
            filter_tensor.to(padded.dtype),
            stride=self.stride,
            groups=channel_count,
        )
        if self.causal:
            return upsampled[..., : -(self.kernel_size - self.stride)]
        else:
            return upsampled[..., self.pad_left : -self.pad_right]


class DownSample1d(nn.Module):
    def __init__(
        self,
        ratio: int = 2,
        kernel_size: int | None = None,
        channels: int = 1,
        causal: bool = True,
        fixed_filter: bool = False,
    ) -> None:
        super().__init__()
        self.ratio = ratio
        self.kernel_size = (
            int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        )
        self.lowpass = LowPassFilter1d(
            cutoff=0.5 / ratio,
            half_width=0.6 / ratio,
            stride=ratio,
            kernel_size=self.kernel_size,
            channels=channels,
            causal=causal,
            fixed_filter=fixed_filter,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.lowpass(inputs)


class Snake(nn.Module):
    def __init__(self, in_features: int, alpha_logscale: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.alpha_logscale = alpha_logscale
        if alpha_logscale:
            self.alpha = nn.Parameter(torch.zeros(in_features))
        else:
            self.alpha = nn.Parameter(torch.ones(in_features))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
        else:
            pass
        return inputs + (1.0 / (alpha + SNAKE_EPS)) * torch.pow(
            torch.sin(inputs * alpha), 2
        )


class SnakeBeta(nn.Module):
    def __init__(self, in_features: int, alpha_logscale: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.alpha_logscale = alpha_logscale
        if alpha_logscale:
            self.alpha = nn.Parameter(torch.zeros(in_features))
            self.beta = nn.Parameter(torch.zeros(in_features))
        else:
            self.alpha = nn.Parameter(torch.ones(in_features))
            self.beta = nn.Parameter(torch.ones(in_features))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        beta = self.beta.unsqueeze(0).unsqueeze(-1)
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
            beta = torch.exp(beta)
        else:
            pass
        return inputs + (1.0 / (beta + SNAKE_EPS)) * torch.pow(
            torch.sin(inputs * alpha), 2
        )


class Activation1d(nn.Module):
    def __init__(
        self,
        activation: Snake | SnakeBeta,
        up_ratio: int = 2,
        down_ratio: int = 2,
        up_kernel_size: int = 12,
        down_kernel_size: int = 12,
        causal: bool = True,
        fixed_filter: bool = False,
    ) -> None:
        super().__init__()
        self.up_ratio = up_ratio
        self.down_ratio = down_ratio
        self.act = activation
        self.upsample = UpSample1d(
            ratio=up_ratio,
            kernel_size=up_kernel_size,
            channels=activation.in_features,
            causal=causal,
            fixed_filter=fixed_filter,
        )
        self.downsample = DownSample1d(
            ratio=down_ratio,
            kernel_size=down_kernel_size,
            channels=activation.in_features,
            causal=causal,
            fixed_filter=fixed_filter,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.downsample(self.act(self.upsample(inputs)))


class VocoderConv1d(nn.Conv1d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        causal: bool = False,
    ) -> None:
        self.causal = causal
        if causal:
            padding = 0
            self.left_padding = dilation * (kernel_size - 1)
        else:
            padding = (kernel_size * dilation - dilation) // 2
            self.left_padding = 0
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.causal and self.left_padding > 0:
            inputs = F.pad(inputs, (self.left_padding, 0))
        else:
            pass
        return super().forward(inputs)


class VocoderConvTranspose1d(nn.ConvTranspose1d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        bias: bool = True,
        causal: bool = False,
    ) -> None:
        if causal:
            assert kernel_size == 2 * stride
            padding = 0
        else:
            padding = (kernel_size - stride) // 2
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )
        self.causal = causal
        self.causal_stride = stride

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = super().forward(inputs)
        if self.causal:
            return output[:, :, : -self.causal_stride]
        else:
            return output


class EncoderConv1dBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        dilation: int = 1,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.causal = causal
        pad = 0 if causal else dilation * (kernel_size - 1) // 2
        self.causal_pad = dilation * (kernel_size - 1) if causal else 0
        self.layer = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            dilation=dilation,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.causal and self.causal_pad > 0:
            inputs = F.pad(inputs, (self.causal_pad, 0))
        else:
            pass
        return self.layer(inputs)


class EncoderResStack(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation_base: int = 2,
        num_layers: int = 6,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for layer_index in range(num_layers):
            dilation = dilation_base**layer_index
            pad_first = dilation * (kernel_size - 1) if causal else dilation
            pad_second = (kernel_size - 1) if causal else 1
            modules: list[nn.Module] = [nn.LeakyReLU()]
            if causal and pad_first > 0:
                modules.append(nn.ConstantPad1d((pad_first, 0), 0.0))
            else:
                pass
            modules.append(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    padding=0 if causal else pad_first,
                )
            )
            modules.append(nn.LeakyReLU())
            if causal and pad_second > 0:
                modules.append(nn.ConstantPad1d((pad_second, 0), 0.0))
            else:
                pass
            modules.append(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size=kernel_size,
                    dilation=1,
                    padding=0 if causal else pad_second,
                )
            )
            self.layers.append(nn.Sequential(*modules))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = inputs
        for layer in self.layers:
            hidden = hidden + layer(hidden)
        return hidden


class AudioVaeEncoder(nn.Module):
    def __init__(
        self,
        out_channels: int,
        channels: tuple[int, ...],
        downsample_factors: tuple[int, ...],
        causal: bool,
        lookahead: int,
    ) -> None:
        super().__init__()
        act_slope = 0.2
        layers: list[nn.Module] = [
            EncoderConv1dBlock(1, channels[0], kernel_size=3, stride=1, causal=causal),
            nn.LeakyReLU(act_slope, inplace=True),
        ]
        for (in_ch, out_ch), down_factor in zip(
            itertools.pairwise(channels), downsample_factors, strict=True
        ):
            layers.append(
                EncoderConv1dBlock(
                    in_ch,
                    out_ch,
                    kernel_size=down_factor * 2,
                    stride=down_factor,
                    causal=causal,
                )
            )
            layers.append(
                EncoderResStack(
                    out_ch,
                    kernel_size=3,
                    dilation_base=2,
                    num_layers=6,
                    causal=causal,
                )
            )
            layers.append(nn.LeakyReLU(act_slope, inplace=True))
        if lookahead > 0:
            layers.append(
                EncoderConv1dBlock(
                    channels[-1],
                    out_channels,
                    kernel_size=lookahead * 2 + 1,
                    stride=1,
                    causal=False,
                )
            )
        else:
            layers.append(
                EncoderConv1dBlock(
                    channels[-1],
                    out_channels,
                    kernel_size=3,
                    stride=1,
                    causal=causal,
                )
            )
        self.generator = nn.Sequential(*layers)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.generator(waveform)


class ResidualLstm(nn.Module):
    def __init__(self, dimension: int, num_layers: int = 4, skip: bool = True) -> None:
        super().__init__()
        self.skip = skip
        self.lstm = nn.LSTM(
            input_size=dimension,
            hidden_size=dimension,
            num_layers=num_layers,
            bidirectional=False,
            batch_first=True,
        )

    def forward(
        self,
        inputs: torch.Tensor,
        hidden_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        outputs, next_state = self.lstm(inputs, hidden_state)
        if self.skip:
            outputs = outputs + inputs
        else:
            pass
        return outputs, next_state


def build_vocoder_activation(
    activation_name: str,
    channels: int,
    snake_logscale: bool,
    causal: bool,
    fixed_filter: bool,
) -> Activation1d:
    if activation_name == "snake":
        periodic: Snake | SnakeBeta = Snake(channels, alpha_logscale=snake_logscale)
    elif activation_name == "snakebeta":
        periodic = SnakeBeta(channels, alpha_logscale=snake_logscale)
    else:
        raise ValueError(f"Unsupported vocoder activation: {activation_name}")
    return Activation1d(activation=periodic, causal=causal, fixed_filter=fixed_filter)


class AmpBlock1(nn.Module):
    def __init__(
        self,
        config: DotsVocoderConfig,
        channels: int,
        kernel_size: int,
        dilations: tuple[int, ...],
    ) -> None:
        super().__init__()
        causal = config.causal
        self.convs1 = nn.ModuleList(
            [
                VocoderConv1d(
                    channels,
                    channels,
                    kernel_size=kernel_size,
                    stride=1,
                    dilation=dilation,
                    causal=causal,
                )
                for dilation in dilations
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                VocoderConv1d(
                    channels,
                    channels,
                    kernel_size=kernel_size,
                    stride=1,
                    dilation=1,
                    causal=causal,
                )
                for _ in dilations
            ]
        )
        total_activations = len(self.convs1) + len(self.convs2)
        self.activations = nn.ModuleList(
            [
                build_vocoder_activation(
                    config.activation,
                    channels,
                    config.snake_logscale,
                    causal=causal,
                    fixed_filter=True,
                )
                for _ in range(total_activations)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = inputs
        acts_first = self.activations[::2]
        acts_second = self.activations[1::2]
        for conv1, conv2, act1, act2 in zip(
            self.convs1, self.convs2, acts_first, acts_second, strict=True
        ):
            branch = conv1(act1(hidden))
            branch = conv2(act2(branch))
            hidden = hidden + branch
        return hidden


class AudioVaeDecoder(nn.Module):
    def __init__(self, config: DotsVocoderConfig) -> None:
        super().__init__()
        self.config = config
        self.num_kernels = len(config.resblock_kernel_sizes)
        self.num_upsamples = len(config.upsample_rates)
        self.use_tanh_at_final = config.use_tanh_at_final
        self.conv_pre = VocoderConv1d(
            config.latent_dim,
            config.upsample_initial_channel,
            kernel_size=2 * config.num_decoder_lookahead + 1,
            stride=1,
            causal=False,
        )
        self.ups = nn.ModuleList()
        for stage_index, (rate, kernel_size) in enumerate(
            zip(config.upsample_rates, config.upsample_kernel_sizes, strict=True)
        ):
            in_ch = config.upsample_initial_channel // (2**stage_index)
            out_ch = config.upsample_initial_channel // (2 ** (stage_index + 1))
            self.ups.append(
                nn.ModuleList(
                    [
                        VocoderConvTranspose1d(
                            in_ch,
                            out_ch,
                            kernel_size=kernel_size,
                            stride=rate,
                            causal=config.causal,
                        )
                    ]
                )
            )
        self.resblocks = nn.ModuleList()
        final_channels = config.upsample_initial_channel
        for stage_index in range(self.num_upsamples):
            final_channels = config.upsample_initial_channel // (2 ** (stage_index + 1))
            for kernel_size, dilations in zip(
                config.resblock_kernel_sizes,
                config.resblock_dilation_sizes,
                strict=True,
            ):
                self.resblocks.append(
                    AmpBlock1(config, final_channels, kernel_size, dilations)
                )
        self.activation_post = build_vocoder_activation(
            config.activation,
            final_channels,
            config.snake_logscale,
            causal=config.causal,
            fixed_filter=False,
        )
        self.conv_post = VocoderConv1d(
            final_channels,
            1,
            kernel_size=7,
            stride=1,
            causal=config.causal,
            bias=config.use_bias_at_final,
        )

    def forward(self, decoder_inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.conv_pre(decoder_inputs)
        for stage_index in range(self.num_upsamples):
            for upsample_layer in self.ups[stage_index]:
                hidden = upsample_layer(hidden)
            accumulated: torch.Tensor | None = None
            for kernel_index in range(self.num_kernels):
                block_output = self.resblocks[
                    stage_index * self.num_kernels + kernel_index
                ](hidden)
                if accumulated is None:
                    accumulated = block_output
                else:
                    accumulated = accumulated + block_output
            assert accumulated is not None
            hidden = accumulated / self.num_kernels
        hidden = self.conv_post(self.activation_post(hidden))
        if self.use_tanh_at_final:
            return torch.tanh(hidden)
        else:
            return torch.clamp(hidden, min=-1.0, max=1.0)


class AudioVaeModel(nn.Module):
    """Full 48 kHz AudioVAE matching vocoder.safetensors weights."""

    def __init__(self, config: DotsVocoderConfig) -> None:
        super().__init__()
        self.config = config
        self.sample_rate = config.sample_rate
        self.hop_size = math.prod(config.downsample_rates)
        self.decoder_lookahead = config.num_decoder_lookahead
        self.audio_encoder = AudioVaeEncoder(
            out_channels=config.latent_dim,
            channels=config.downsample_channels,
            downsample_factors=config.downsample_rates,
            causal=config.causal_encoder,
            lookahead=config.num_encoder_lookahead,
        )
        intermediate_size = config.latent_dim * 4
        self.enc_mi_layer = nn.Sequential(
            nn.Linear(config.latent_dim, intermediate_size),
            ResidualLstm(intermediate_size, num_layers=config.mi_num_layers),
            nn.Linear(intermediate_size, config.latent_dim),
        )
        self.dec_mi_layer = nn.Sequential(
            nn.Linear(config.latent_dim, intermediate_size),
            ResidualLstm(intermediate_size, num_layers=config.mi_num_layers),
            nn.Linear(intermediate_size, config.latent_dim),
        )
        self.pre_proj = VocoderConv1d(
            config.latent_dim, config.latent_dim * 2, kernel_size=1, stride=1
        )
        self.post_proj = VocoderConv1d(
            config.latent_dim, config.latent_dim, kernel_size=1, stride=1
        )
        self.decoder = AudioVaeDecoder(config)

    @torch.inference_mode()
    @torch.autocast(enabled=False, device_type="cuda")
    def extract_latents(self, waveform: torch.Tensor) -> torch.Tensor:
        encoded = self.audio_encoder(waveform.float())
        hidden = encoded.permute(0, 2, 1)
        hidden = self.enc_mi_layer[0](hidden)
        hidden, _ = self.enc_mi_layer[1](hidden)
        hidden = self.enc_mi_layer[2](hidden)
        return self.pre_proj(hidden.permute(0, 2, 1))

    @torch.inference_mode()
    @torch.autocast(enabled=False, device_type="cuda")
    def decode_latents_full(self, latents: torch.Tensor) -> torch.Tensor:
        hidden = self.post_proj(latents.transpose(1, 2).float())
        hidden = hidden.permute(0, 2, 1)
        hidden = self.dec_mi_layer[0](hidden)
        hidden, _ = self.dec_mi_layer[1](hidden)
        hidden = self.dec_mi_layer[2](hidden)
        decoder_dtype = self.decoder.conv_pre.weight.dtype
        return self.decoder(hidden.permute(0, 2, 1).to(dtype=decoder_dtype))

    @torch.inference_mode()
    @torch.autocast(enabled=False, device_type="cuda")
    def decode_stream_front(
        self,
        latents_channel_first: torch.Tensor,
        lstm_state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        hidden = self.post_proj(latents_channel_first.float())
        hidden = hidden.permute(0, 2, 1)
        hidden = self.dec_mi_layer[0](hidden)
        hidden, next_state = self.dec_mi_layer[1](hidden, lstm_state)
        hidden = self.dec_mi_layer[2](hidden)
        decoder_dtype = self.decoder.conv_pre.weight.dtype
        return hidden.permute(0, 2, 1).to(dtype=decoder_dtype), next_state

    def init_lstm_state(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        lstm_module = self.dec_mi_layer[1]
        assert isinstance(lstm_module, ResidualLstm)
        weight = lstm_module.lstm.weight_ih_l0
        shape = (
            lstm_module.lstm.num_layers,
            batch_size,
            lstm_module.lstm.hidden_size,
        )
        return (
            torch.zeros(shape, dtype=weight.dtype, device=weight.device),
            torch.zeros(shape, dtype=weight.dtype, device=weight.device),
        )


def fold_weight_norm_state_dict(
    raw_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Fold legacy weight_g and weight_v pairs into plain convolution weight tensors."""
    folded: dict[str, torch.Tensor] = {}
    consumed_v_keys: set[str] = set()
    for key, tensor in raw_state.items():
        if key.endswith(".weight_g"):
            prefix = key[: -len(".weight_g")]
            v_key = f"{prefix}.weight_v"
            weight_v = raw_state[v_key]
            consumed_v_keys.add(v_key)
            reduce_dims = list(range(1, weight_v.ndim))
            norm_v = torch.linalg.vector_norm(weight_v, dim=reduce_dims, keepdim=True)
            folded[f"{prefix}.weight"] = tensor * (weight_v / norm_v)
        elif key.endswith(".weight_v"):
            continue
        else:
            folded[key] = tensor
    for key, tensor in raw_state.items():
        if key.endswith(".weight_v") and key not in consumed_v_keys:
            folded[key] = tensor
        else:
            pass
    return folded


def load_audio_vae(
    vocoder_config: DotsVocoderConfig,
    vocoder_weights_path: Path,
    device: torch.device,
) -> AudioVaeModel:
    model = AudioVaeModel(vocoder_config)
    raw_state = load_file(str(vocoder_weights_path), device="cpu")
    folded_state = fold_weight_norm_state_dict(raw_state)
    model.load_state_dict(folded_state, strict=True)
    return model.to(device=device, dtype=torch.float32).eval()


@torch.inference_mode()
def compute_initial_silence_patches(
    vocoder_model: AudioVaeModel,
    global_mean: torch.Tensor,
    global_std: torch.Tensor,
    patch_size: int,
    count: int,
) -> tuple[torch.Tensor, ...]:
    """Encode 10 patches of digital silence and return the first count normalized patches."""
    if count <= 0:
        return ()
    else:
        pass
    device = vocoder_model.post_proj.weight.device
    sample_count = 10 * patch_size * vocoder_model.hop_size
    silence = torch.zeros(1, 1, sample_count, device=device, dtype=torch.float32)
    latent_dist = vocoder_model.extract_latents(silence)
    means, _ = latent_dist.chunk(2, dim=1)
    latents = means[:, :, : count * patch_size].transpose(1, 2)
    normalized = (latents - global_mean.to(device)) / global_std.to(device)
    return tuple(normalized.split(patch_size, dim=1))


def keep_layer_cache(
    cache: dict[str, torch.Tensor], key: str, value: torch.Tensor
) -> None:
    existing = cache.get(key)
    if existing is not None and existing.shape == value.shape:
        existing.copy_(value)
    else:
        cache[key] = value.clone()


class StreamingDecoder:
    """Cached frame-incremental forward pass for AudioVaeDecoder."""

    def __init__(self, decoder: AudioVaeDecoder) -> None:
        self.decoder = decoder
        self.lookahead = (decoder.conv_pre.kernel_size[0] - 1) // 2

    def step_causal_conv(
        self,
        layer: VocoderConv1d,
        inputs: torch.Tensor,
        cache: dict[str, torch.Tensor],
        cache_key: str,
    ) -> torch.Tensor:
        context_frames = layer.left_padding
        if context_frames == 0:
            return layer(inputs)
        else:
            pass
        previous = cache.get(cache_key)
        if previous is None:
            previous = inputs.new_zeros(
                inputs.shape[0], inputs.shape[1], context_frames
            )
        else:
            pass
        combined = torch.cat([previous, inputs], dim=-1)
        keep_layer_cache(cache, cache_key, combined[..., -context_frames:])
        return layer(combined)[..., -inputs.shape[-1] :]

    def step_conv_transpose(
        self,
        layer: VocoderConvTranspose1d,
        inputs: torch.Tensor,
        cache: dict[str, torch.Tensor],
        cache_key: str,
    ) -> torch.Tensor:
        stride = layer.causal_stride
        previous = cache.get(cache_key)
        if previous is None:
            previous = inputs.new_zeros(inputs.shape[0], inputs.shape[1], 1)
        else:
            pass
        combined = torch.cat([previous, inputs], dim=-1)
        keep_layer_cache(cache, cache_key, combined[..., -1:])
        return layer(combined)[..., stride : stride + inputs.shape[-1] * stride]

    def step_upsample(
        self,
        upsample: UpSample1d,
        inputs: torch.Tensor,
        cache: dict[str, torch.Tensor],
        cache_key: str,
    ) -> torch.Tensor:
        ratio = upsample.ratio
        keep_frames = upsample.kernel_size // ratio - 1
        previous = cache.get(cache_key)
        if previous is None:
            previous = inputs.new_zeros(inputs.shape[0], inputs.shape[1], keep_frames)
        else:
            pass
        combined = torch.cat([previous, inputs], dim=-1)
        keep_layer_cache(cache, cache_key, combined[..., -keep_frames:])
        channel_count = inputs.shape[1]
        if upsample.fixed_filter:
            filter_tensor = upsample.filter.expand(channel_count, -1, -1)
        else:
            filter_tensor = upsample.filter
        upsampled = ratio * F.conv_transpose1d(
            combined,
            filter_tensor.to(combined.dtype),
            stride=ratio,
            groups=channel_count,
        )
        start = keep_frames * ratio
        return upsampled[..., start : start + inputs.shape[-1] * ratio]

    def step_lowpass(
        self,
        lowpass: LowPassFilter1d,
        inputs: torch.Tensor,
        cache: dict[str, torch.Tensor],
        cache_key: str,
    ) -> torch.Tensor:
        keep_frames = lowpass.kernel_size - 1
        previous = cache.get(cache_key)
        if previous is None:
            previous = inputs[..., :1].expand(-1, -1, keep_frames)
        else:
            pass
        combined = torch.cat([previous, inputs], dim=-1)
        keep_layer_cache(cache, cache_key, combined[..., -keep_frames:])
        channel_count = inputs.shape[1]
        if lowpass.fixed_filter:
            filter_tensor = lowpass.filter.expand(channel_count, -1, -1)
        else:
            filter_tensor = lowpass.filter
        return F.conv1d(
            combined,
            filter_tensor.to(combined.dtype),
            stride=lowpass.stride,
            groups=channel_count,
        )

    def step_activation(
        self,
        activation: Activation1d,
        inputs: torch.Tensor,
        cache: dict[str, torch.Tensor],
        cache_key: str,
    ) -> torch.Tensor:
        upsampled = self.step_upsample(
            activation.upsample, inputs, cache, f"{cache_key}.up"
        )
        activated = activation.act(upsampled)
        return self.step_lowpass(
            activation.downsample.lowpass, activated, cache, f"{cache_key}.down"
        )

    def step_amp_block(
        self,
        block: AmpBlock1,
        inputs: torch.Tensor,
        cache: dict[str, torch.Tensor],
        cache_key: str,
    ) -> torch.Tensor:
        hidden = inputs
        acts_first = block.activations[::2]
        acts_second = block.activations[1::2]
        for layer_index, (conv1, conv2, act1, act2) in enumerate(
            zip(block.convs1, block.convs2, acts_first, acts_second, strict=True)
        ):
            branch = self.step_activation(
                act1, hidden, cache, f"{cache_key}.{layer_index}.a1"
            )
            branch = self.step_causal_conv(
                conv1, branch, cache, f"{cache_key}.{layer_index}.c1"
            )
            branch = self.step_activation(
                act2, branch, cache, f"{cache_key}.{layer_index}.a2"
            )
            branch = self.step_causal_conv(
                conv2, branch, cache, f"{cache_key}.{layer_index}.c2"
            )
            hidden = hidden + branch
        return hidden

    @torch.inference_mode()
    def step(
        self,
        frames: torch.Tensor,
        cache: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        decoder = self.decoder
        lookahead = self.lookahead
        frames = frames.to(dtype=decoder.conv_pre.weight.dtype)
        pre_buffer = cache.get("pre")
        if pre_buffer is None:
            pre_buffer = frames.new_zeros(frames.shape[0], frames.shape[1], lookahead)
        else:
            pass
        combined_pre = torch.cat([pre_buffer, frames], dim=-1)
        output_frames = combined_pre.shape[-1] - 2 * lookahead
        if output_frames <= 0:
            cache["pre"] = combined_pre.clone()
            return frames.new_zeros(frames.shape[0], 1, 0)
        else:
            pass
        hidden = decoder.conv_pre(combined_pre)[
            ..., lookahead : lookahead + output_frames
        ]
        keep_layer_cache(cache, "pre", combined_pre[..., -2 * lookahead :])
        for stage_index in range(decoder.num_upsamples):
            for up_index, upsample_layer in enumerate(decoder.ups[stage_index]):
                assert isinstance(upsample_layer, VocoderConvTranspose1d)
                hidden = self.step_conv_transpose(
                    upsample_layer, hidden, cache, f"ups.{stage_index}.{up_index}"
                )
            accumulated: torch.Tensor | None = None
            for kernel_index in range(decoder.num_kernels):
                block = decoder.resblocks[
                    stage_index * decoder.num_kernels + kernel_index
                ]
                assert isinstance(block, AmpBlock1)
                block_output = self.step_amp_block(
                    block, hidden, cache, f"res.{stage_index}.{kernel_index}"
                )
                if accumulated is None:
                    accumulated = block_output
                else:
                    accumulated = accumulated + block_output
            assert accumulated is not None
            hidden = accumulated / decoder.num_kernels
        hidden = self.step_activation(decoder.activation_post, hidden, cache, "post")
        hidden = self.step_causal_conv(decoder.conv_post, hidden, cache, "conv_post")
        if decoder.use_tanh_at_final:
            return torch.tanh(hidden)
        else:
            return torch.clamp(hidden, min=-1.0, max=1.0)


class GraphedDecoder:
    """CUDA-graphed steady-state StreamingDecoder backed by one flat state buffer."""

    def __init__(
        self,
        streaming_decoder: StreamingDecoder,
        template_cache: dict[str, torch.Tensor],
        sample_frames: torch.Tensor,
    ) -> None:
        self.streaming_decoder = streaming_decoder
        keys = list(template_cache.keys())
        state_dtype = template_cache[keys[0]].dtype
        sizes = [template_cache[key].numel() for key in keys]
        self.flat_state = torch.zeros(
            sum(sizes), dtype=state_dtype, device=sample_frames.device
        )
        self.state_views: dict[str, torch.Tensor] = {}
        offset = 0
        for key, num_elements in zip(keys, sizes, strict=True):
            self.state_views[key] = self.flat_state[
                offset : offset + num_elements
            ].view(template_cache[key].shape)
            offset += num_elements
        self.layout: list[tuple[str, tuple[int, ...]]] = [
            (key, tuple(int(dim) for dim in template_cache[key].shape)) for key in keys
        ]
        self.input_frames = sample_frames.clone()
        side_stream = torch.cuda.Stream(sample_frames.device)
        side_stream.wait_stream(torch.cuda.current_stream(sample_frames.device))
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                streaming_decoder.step(self.input_frames, self.state_views)
        torch.cuda.current_stream(sample_frames.device).wait_stream(side_stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, capture_error_mode="thread_local"):
            self.output_audio = streaming_decoder.step(
                self.input_frames, self.state_views
            )

    def pack(self, cache: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat(
            [cache[key].reshape(-1).to(self.flat_state.dtype) for key, _ in self.layout]
        )

    def run(self, frames: torch.Tensor, flat_state: torch.Tensor) -> torch.Tensor:
        self.flat_state.copy_(flat_state)
        self.input_frames.copy_(frames)
        self.graph.replay()
        flat_state.copy_(self.flat_state)
        return self.output_audio.clone()


class StreamingVocoder:
    """Per-reply streaming 48 kHz vocoder combining stateful LSTM front and cached decoder."""

    def __init__(
        self,
        vocoder_model: AudioVaeModel,
        streaming_decoder: StreamingDecoder,
        *,
        single_graphs: (
            dict[tuple[tuple[int, ...], torch.dtype], GraphedDecoder] | None
        ) = None,
        enable_cuda_graph: bool = True,
    ) -> None:
        self.vocoder_model = vocoder_model
        self.streaming_decoder = streaming_decoder
        self.single_graphs = single_graphs if single_graphs is not None else {}
        self.lstm_state = vocoder_model.init_lstm_state(batch_size=1)
        self.layer_cache: dict[str, torch.Tensor] = {}
        self.frames_seen = 0
        self.flat_state: torch.Tensor | None = None
        self.enable_cuda_graph = enable_cuda_graph

    @property
    def is_batchable(self) -> bool:
        return self.flat_state is not None

    def single_graph(self, frames: torch.Tensor) -> GraphedDecoder:
        graph_key = (tuple(int(dim) for dim in frames.shape), frames.dtype)
        cached = self.single_graphs.get(graph_key)
        if cached is None:
            scratch = {key: tensor.clone() for key, tensor in self.layer_cache.items()}
            cached = GraphedDecoder(self.streaming_decoder, scratch, frames)
            self.single_graphs[graph_key] = cached
        else:
            pass
        return cached

    @torch.inference_mode()
    @torch.autocast(enabled=False, device_type="cuda")
    def front(self, latent_patch: torch.Tensor) -> torch.Tensor:
        decoder_frames, self.lstm_state = self.vocoder_model.decode_stream_front(
            latent_patch.transpose(1, 2), self.lstm_state
        )
        return decoder_frames

    @torch.inference_mode()
    @torch.autocast(enabled=False, device_type="cuda")
    def decode(self, decoder_frames: torch.Tensor) -> torch.Tensor:
        if self.flat_state is not None:
            self.frames_seen += int(decoder_frames.shape[-1])
            return self.single_graph(decoder_frames).run(
                decoder_frames, self.flat_state
            )
        else:
            pass
        audio = self.streaming_decoder.step(decoder_frames, self.layer_cache)
        self.frames_seen += int(decoder_frames.shape[-1])
        if (
            self.enable_cuda_graph
            and decoder_frames.is_cuda
            and self.frames_seen > 2 * self.streaming_decoder.lookahead
            and "conv_post" in self.layer_cache
        ):
            self.flat_state = self.single_graph(decoder_frames).pack(self.layer_cache)
        else:
            pass
        return audio

    @torch.inference_mode()
    @torch.autocast(enabled=False, device_type="cuda")
    def step(self, latent_patch: torch.Tensor) -> torch.Tensor:
        return self.decode(self.front(latent_patch))

    def state_bytes(self) -> int:
        lstm_bytes = sum(
            tensor.numel() * tensor.element_size() for tensor in self.lstm_state
        )
        if self.flat_state is not None:
            return lstm_bytes + self.flat_state.numel() * self.flat_state.element_size()
        else:
            cache_bytes = sum(
                tensor.numel() * tensor.element_size()
                for tensor in self.layer_cache.values()
            )
            return lstm_bytes + cache_bytes


class BatchVocoder:
    """Batched CUDA-graphed 48 kHz streaming vocoder across multiple active replies."""

    def __init__(
        self,
        vocoder_model: AudioVaeModel,
        *,
        enable_cuda_graph: bool = True,
    ) -> None:
        self.vocoder_model = vocoder_model
        self.streaming_decoder = StreamingDecoder(vocoder_model.decoder)
        self.enable_cuda_graph = enable_cuda_graph
        self.single_graphs: dict[
            tuple[tuple[int, ...], torch.dtype], GraphedDecoder
        ] = {}
        self.batch_graphs: dict[
            tuple[int, tuple[int, ...], torch.dtype],
            tuple[GraphedDecoder, torch.Tensor, int],
        ] = {}

    def create_stream(self) -> StreamingVocoder:
        return StreamingVocoder(
            self.vocoder_model,
            self.streaming_decoder,
            single_graphs=self.single_graphs,
            enable_cuda_graph=self.enable_cuda_graph,
        )

    def get_batch_graph(
        self,
        batch_bucket: int,
        sample_frames: torch.Tensor,
    ) -> tuple[GraphedDecoder, torch.Tensor, int]:
        frame_shape = tuple(int(dim) for dim in sample_frames.shape[1:])
        graph_key = (batch_bucket, frame_shape, sample_frames.dtype)
        cached = self.batch_graphs.get(graph_key)
        if cached is not None:
            return cached
        else:
            pass
        probe_cache: dict[str, torch.Tensor] = {}
        probe_frames = (
            torch.randn(
                batch_bucket,
                *frame_shape,
                device=sample_frames.device,
                dtype=sample_frames.dtype,
            )
            * 0.1
        )
        for _ in range(3):
            self.streaming_decoder.step(probe_frames, probe_cache)
        batch_graph = GraphedDecoder(
            self.streaming_decoder,
            {key: tensor.clone() for key, tensor in probe_cache.items()},
            probe_frames,
        )
        single_key = (
            (1, *frame_shape),
            sample_frames.dtype,
        )
        single_graph = self.single_graphs.get(single_key)
        if single_graph is None:
            single_graph = GraphedDecoder(
                self.streaming_decoder,
                {key: tensor[:1].clone() for key, tensor in probe_cache.items()},
                probe_frames[:1],
            )
            self.single_graphs[single_key] = single_graph
        else:
            pass
        elements_per_stream = single_graph.flat_state.numel()
        gather_chunks: list[torch.Tensor] = []
        offset = 0
        for (key_one, shape_one), (key_batch, shape_batch) in zip(
            single_graph.layout, batch_graph.layout, strict=True
        ):
            assert key_one == key_batch and shape_one[1:] == shape_batch[1:]
            layer_elements = math.prod(shape_one)
            row_offsets = (
                torch.arange(batch_bucket, device=sample_frames.device)[:, None]
                * elements_per_stream
                + offset
                + torch.arange(layer_elements, device=sample_frames.device)[None, :]
            ).reshape(-1)
            gather_chunks.append(row_offsets)
            offset += layer_elements
        entry = (batch_graph, torch.cat(gather_chunks), elements_per_stream)
        self.batch_graphs[graph_key] = entry
        return entry

    @torch.inference_mode()
    @torch.autocast(enabled=False, device_type="cuda")
    def run(
        self, items: list[tuple[StreamingVocoder, torch.Tensor]]
    ) -> list[torch.Tensor]:
        """Decode one patch of decoder frames per active reply, batching ready CUDA streams."""
        outputs: list[torch.Tensor | None] = [None] * len(items)
        ready_indices = [
            index
            for index, (stream, _) in enumerate(items)
            if stream.is_batchable and self.enable_cuda_graph
        ]
        ready_set = set(ready_indices)
        for index, (stream, frames) in enumerate(items):
            if index not in ready_set:
                outputs[index] = stream.decode(frames)
            else:
                pass
        max_bucket = BATCH_VOCODER_BUCKETS[-1]
        for start in range(0, len(ready_indices), max_bucket):
            group = ready_indices[start : start + max_bucket]
            group_size = len(group)
            batch_bucket = next(
                bucket for bucket in BATCH_VOCODER_BUCKETS if bucket >= group_size
            )
            first_stream, first_frames = items[group[0]]
            assert first_stream.flat_state is not None
            batch_graph, gather_index, elements_per_stream = self.get_batch_graph(
                batch_bucket, first_frames
            )
            row_states = [items[item_index][0].flat_state for item_index in group] + [
                first_stream.flat_state
            ] * (batch_bucket - group_size)
            packed_states: list[torch.Tensor] = []
            for state_tensor in row_states:
                assert state_tensor is not None
                packed_states.append(state_tensor)
            stacked = torch.stack(packed_states).reshape(-1)
            padded_frames = [items[item_index][1] for item_index in group] + [
                first_frames
            ] * (batch_bucket - group_size)
            batch_graph.flat_state.copy_(stacked[gather_index])
            batch_graph.input_frames.copy_(torch.cat(padded_frames, dim=0))
            batch_graph.graph.replay()
            restored = stacked.clone()
            restored[gather_index] = batch_graph.flat_state
            restored = restored.view(batch_bucket, elements_per_stream)
            for position, item_index in enumerate(group):
                stream_state = items[item_index][0].flat_state
                assert stream_state is not None
                stream_state.copy_(restored[position])
                items[item_index][0].frames_seen += int(items[item_index][1].shape[-1])
                outputs[item_index] = batch_graph.output_audio[
                    position : position + 1
                ].clone()
        final_outputs: list[torch.Tensor] = []
        for audio_tensor in outputs:
            assert audio_tensor is not None
            final_outputs.append(audio_tensor)
        return final_outputs
