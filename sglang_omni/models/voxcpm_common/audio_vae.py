# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-compatible causal AudioVAEs used by VoxCPM1.5 and VoxCPM2."""

from __future__ import annotations

import io
import math
import os

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import weight_norm
from transformers import PretrainedConfig

from sglang_omni.models.voxcpm_common.streaming_vae import BatchedStreamingVAEDecoder
from sglang_omni.utils.json import JsonValue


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
        self.project_windows = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padding = self.causal_padding_samples * 2 - self.causal_output_padding_samples
        padded = F.pad(x, (padding, 0))
        if not self.project_windows:
            return super().forward(padded)
        else:
            # Keep reference projections independent of cuDNN convolution selection.
            windows = padded.unfold(-1, self.kernel_size[0], self.stride[0])
            projected = windows.transpose(1, 2).flatten(2) @ self.weight.flatten(1).T
            return projected.transpose(1, 2).contiguous() + self.bias[None, :, None]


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trim = self.causal_padding_samples * 2 - self.causal_output_padding_samples
        output = super().forward(x)
        return output[..., :-trim] if trim else output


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


@torch.jit.script
def scripted_snake(x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    return x.reshape(shape)


compiled_snake = (
    torch.compile(
        snake,
        dynamic=True,
        mode="max-autotune-no-cudagraphs",
    )
    if os.environ.get("SGLANG_VOXCPM_ENABLE_VAE_COMPILE") == "1"
    else None
)


class Snake1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))
        self.request_local_numerics = False
        self.encoder_script: torch.jit.ScriptModule | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.encoder_script is not None:
            return self.encoder_script(x, self.alpha)
        elif self.request_local_numerics:
            return scripted_snake(x, self.alpha)
        elif x.device.type == "cuda" and compiled_snake is not None:
            return compiled_snake(x, self.alpha)
        else:
            return snake(x, self.alpha)


def isolate_encoder_snake(encoder: nn.Module) -> None:
    """Give the reference encoder a separate JIT executor before warmup."""
    archive = io.BytesIO()
    torch.jit.save(scripted_snake, archive)
    archive.seek(0)
    script = torch.jit.load(archive)
    for module in encoder.modules():
        if isinstance(module, Snake1d):
            module.encoder_script = script
        else:
            pass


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

    def enable_window_projections(self) -> None:
        """Use explicit windows for dense downsampling and reference projections."""
        for module in self.modules():
            if isinstance(module, CausalConv1d):
                module.project_windows = (
                    module.groups == 1
                    and module.dilation == (1,)
                    and module.bias is not None
                    and (
                        module.stride[0] > 1
                        or module.kernel_size == (1,)
                        or module is self.fc_mu
                    )
                )
            else:
                pass

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.block(x)
        return {
            "hidden_state": hidden,
            "mu": self.fc_mu(hidden),
            "logvar": self.fc_logvar(hidden),
        }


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

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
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

    def forward(
        self, x: torch.Tensor, sr_cond: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.sr_bin_boundaries is None:
            return self.model(x)
        else:
            pass
        assert sr_cond is not None
        sample_rate_bins = torch.bucketize(sr_cond, self.sr_bin_boundaries)
        for layer, conditioner in zip(self.model, self.sr_cond_model):
            if conditioner is not None:
                x = conditioner(x, sample_rate_bins)
            else:
                pass
            x = layer(x)
        return x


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

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decoder(latents)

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
    def decode(
        self, latents: torch.Tensor, sr_cond: torch.Tensor | None = None
    ) -> torch.Tensor:
        if sr_cond is None and self.sr_bin_boundaries is not None:
            sr_cond = torch.full(
                (latents.size(0),),
                self.out_sample_rate,
                dtype=torch.int32,
                device=latents.device,
            )
        else:
            pass
        return self.decoder(latents, sr_cond)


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
    "create_audio_vae",
]
