"""Qwen3-ASR and MOSS-Transcribe-Diarize written so that ExecuTorch's CUDA backend takes every operator."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

import executorch.backends.cuda.triton.kernels.sdpa  # noqa: F401  (registers torch.ops.triton.sdpa)
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


@dataclass(kw_only=True)
class DecoderConfig:
    """The fields of a Qwen3 text config that shape its layers."""

    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    head_dim: int
    rms_norm_eps: float
    vocab_size: int

    @classmethod
    def from_checkpoint(cls, text_config: Mapping[str, int | float]) -> "DecoderConfig":
        return cls(**{field.name: text_config[field.name] for field in fields(cls)})


@dataclass(kw_only=True)
class EncoderConfig:
    """The fields that the audio configs of both models share."""

    d_model: int
    encoder_attention_heads: int
    encoder_ffn_dim: int
    encoder_layers: int

    @classmethod
    def from_checkpoint(
        cls, audio_config: Mapping[str, int | float]
    ) -> "EncoderConfig":
        return cls(**{field.name: audio_config[field.name] for field in fields(cls)})


class RMSNorm(nn.Module):
    """RMS normalization computed in float32 whatever the weight's dtype is."""

    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(hidden_states.dtype)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    first_half, second_half = x.float().chunk(2, -1)
    turned = torch.cat((-second_half, first_half), -1)
    return (x.float() * cos + turned * sin).to(x.dtype)


class KeyValueCache(nn.Module):
    def __init__(self, heads: int, cache_length: int, head_dim: int) -> None:
        super().__init__()
        shape = (1, heads, cache_length, head_dim)
        self.register_buffer("keys", torch.zeros(shape, dtype=torch.bfloat16))
        self.register_buffer("values", torch.zeros(shape, dtype=torch.bfloat16))

    def update(
        self, positions: torch.Tensor, keys: torch.Tensor, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.keys.index_copy_(2, positions, keys)
        self.values.index_copy_(2, positions, values)
        return self.keys, self.values


class DecoderAttention(nn.Module):
    """Causal attention over a cache of fixed length, of which only the filled rows are read."""

    def __init__(self, config: DecoderConfig, cache_length: int) -> None:
        super().__init__()
        self.heads = config.num_attention_heads
        self.key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        query_size = self.heads * self.head_dim
        key_value_size = self.key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, query_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, key_value_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, key_value_size, bias=False)
        self.o_proj = nn.Linear(query_size, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.cache = KeyValueCache(self.key_value_heads, cache_length, self.head_dim)

    def store(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write the keys and values of hidden_states to the cache and return the whole cache."""
        batch, rows, _ = hidden_states.shape
        shape = (batch, rows, self.key_value_heads, self.head_dim)
        keys = self.k_norm(self.k_proj(hidden_states).view(shape)).transpose(1, 2)
        values = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        return self.cache.update(positions, apply_rotary(keys, cos, sin), values)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        filled_rows: torch.Tensor,
    ) -> torch.Tensor:
        batch, rows, _ = hidden_states.shape
        queries = self.q_proj(hidden_states).view(batch, rows, self.heads, -1)
        queries = apply_rotary(self.q_norm(queries).transpose(1, 2), cos, sin)
        keys, values = self.store(hidden_states, positions, cos, sin)
        attended = torch.ops.triton.sdpa(
            queries, keys, values, None, 0.0, True, 0.0, True, filled_rows
        )
        return self.o_proj(attended.transpose(1, 2).reshape(batch, rows, -1))


class GatedMLP(nn.Module):
    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(hidden_states))
        return self.down_proj(gate * self.up_proj(hidden_states))


class DecoderLayer(nn.Module):
    def __init__(self, config: DecoderConfig, cache_length: int) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = DecoderAttention(config, cache_length)
        self.mlp = GatedMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        filled_rows: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), positions, cos, sin, filled_rows
        )
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class Decoder(nn.Module):
    def __init__(
        self, config: DecoderConfig, rope_theta: float, cache_length: int
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            DecoderLayer(config, cache_length) for _ in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        exponents = torch.arange(0, config.head_dim, 2).float() / config.head_dim
        angles = torch.outer(torch.arange(cache_length).float(), rope_theta**-exponents)
        self.register_buffer("cos", angles.repeat(1, 2).cos())
        self.register_buffer("sin", angles.repeat(1, 2).sin())

    def embed(
        self, token_ids: torch.Tensor, audio: torch.Tensor, audio_rows: torch.Tensor
    ) -> torch.Tensor:
        """Token embeddings, with row audio_rows[i] of the audio at each position i where that is not negative."""
        embeddings = self.embed_tokens(token_ids)
        audio_embeddings = audio[audio_rows.clamp(min=0)].unsqueeze(0)
        return torch.where(
            (audio_rows >= 0)[None, :, None],
            audio_embeddings.to(embeddings.dtype),
            embeddings,
        )

    def predict(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.norm(hidden_states)).argmax(-1)


class EncoderAttention(nn.Module):
    def __init__(self, config: EncoderConfig, has_key_bias: bool) -> None:
        super().__init__()
        self.heads = config.encoder_attention_heads
        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=has_key_bias)
        self.v_proj = nn.Linear(config.d_model, config.d_model)
        self.out_proj = nn.Linear(config.d_model, config.d_model)

    def forward(
        self, hidden_states: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        batch, rows, size = hidden_states.shape
        queries, keys, values = (
            projection(hidden_states).view(batch, rows, self.heads, -1).transpose(1, 2)
            for projection in (self.q_proj, self.k_proj, self.v_proj)
        )
        attended = F.scaled_dot_product_attention(queries, keys, values, attn_mask=mask)
        return self.out_proj(attended.transpose(1, 2).reshape(batch, rows, size))


class EncoderLayer(nn.Module):
    def __init__(self, config: EncoderConfig, has_key_bias: bool) -> None:
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(config.d_model)
        self.self_attn = EncoderAttention(config, has_key_bias)
        self.final_layer_norm = nn.LayerNorm(config.d_model)
        self.fc1 = nn.Linear(config.d_model, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, config.d_model)

    def forward(
        self, hidden_states: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.self_attn_layer_norm(hidden_states), mask
        )
        x = F.gelu(self.fc1(self.final_layer_norm(hidden_states)))
        return hidden_states + self.fc2(x)


def convolve_patches(convolution: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """A 3x3 convolution of stride 2 and padding 1 as a matrix product, because the exported Triton convolution is several times slower when the batch size is dynamic."""
    x = F.pad(x, (1, 1, 1, 1))
    channels, padded_height, padded_width = x.shape[1:]
    row_stop = (padded_height - 1) // 2 * 2 - 1
    column_stop = (padded_width - 1) // 2 * 2 - 1
    patches = torch.cat(
        [
            x[:, :, row : row + row_stop : 2, column : column + column_stop : 2]
            for row in range(3)
            for column in range(3)
        ],
        1,
    )
    weight = convolution.weight.permute(0, 2, 3, 1).reshape(-1, 9 * channels)
    convolved = F.linear(patches.permute(0, 2, 3, 1), weight, convolution.bias)
    return convolved.permute(0, 3, 1, 2)


class QwenEncoder(nn.Module):
    """Mel windows of 8 s [windows, 128, 800] and their row counts [windows] to [windows * 104, hidden size]."""

    def __init__(
        self, config: EncoderConfig, convolution_channels: int, output_size: int
    ) -> None:
        super().__init__()
        size = config.d_model
        self.conv2d1 = nn.Conv2d(1, convolution_channels, 3, 2, 1)
        self.conv2d2 = nn.Conv2d(convolution_channels, convolution_channels, 3, 2, 1)
        self.conv2d3 = nn.Conv2d(convolution_channels, convolution_channels, 3, 2, 1)
        self.conv_out = nn.Linear(convolution_channels * 16, size, bias=False)
        self.layers = nn.ModuleList(
            EncoderLayer(config, has_key_bias=True)
            for _ in range(config.encoder_layers)
        )
        self.ln_post = nn.LayerNorm(size)
        self.proj1 = nn.Linear(size, size)
        self.proj2 = nn.Linear(size, output_size)
        step = math.log(10000.0) / (size // 2 - 1)
        angles = torch.outer(
            torch.arange(13).float(), torch.exp(-step * torch.arange(size // 2).float())
        )
        self.register_buffer("positions", torch.cat((angles.sin(), angles.cos()), 1))

    def forward(self, mel: torch.Tensor, row_counts: torch.Tensor) -> torch.Tensor:
        windows = mel.shape[0]
        chunks = windows * 8
        x = mel.view(windows, 128, 8, 100).transpose(1, 2).reshape(chunks, 1, 128, 100)
        for convolution in (self.conv2d1, self.conv2d2, self.conv2d3):
            x = F.gelu(convolve_patches(convolution, x))
        x = self.conv_out(x.permute(0, 3, 1, 2).reshape(chunks, 13, -1))
        x = (x + self.positions.to(mel.dtype)).reshape(windows, 104, -1)
        is_valid = torch.arange(104, device=mel.device)[None] < row_counts[:, None]
        mask = is_valid[:, None, None].expand(windows, 1, 104, 104)
        for layer in self.layers:
            x = layer(x, mask)
        x = self.proj2(F.gelu(self.proj1(self.ln_post(x))))
        return x.reshape(windows * 104, -1)


class MossEncoder(nn.Module):
    """Mel windows of 30 s [windows, 80, 3000] to [windows * 375, hidden size]."""

    def __init__(
        self,
        config: EncoderConfig,
        mel_bins: int,
        source_positions: int,
        output_size: int,
        output_norm_eps: float,
    ) -> None:
        super().__init__()
        size = config.d_model
        self.conv1 = nn.Conv1d(mel_bins, size, 3, 1, 1)
        self.conv2 = nn.Conv1d(size, size, 3, 2, 1)
        self.embed_positions = nn.Embedding(source_positions, size)
        self.layers = nn.ModuleList(
            EncoderLayer(config, has_key_bias=False)
            for _ in range(config.encoder_layers)
        )
        self.layer_norm = nn.LayerNorm(size)
        self.adaptor = nn.Sequential(
            nn.Linear(4 * size, output_size),
            nn.SiLU(),
            nn.Linear(output_size, output_size),
            nn.LayerNorm(output_size, eps=output_norm_eps),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.conv2(F.gelu(self.conv1(mel)))).transpose(1, 2)
        x = x + self.embed_positions.weight
        for layer in self.layers:
            x = layer(x)
        windows, _, size = x.shape
        return self.adaptor(self.layer_norm(x).reshape(windows * 375, 4 * size))


def with_prefix(
    weights: Mapping[str, torch.Tensor], prefix: str, replacement: str = ""
) -> dict[str, torch.Tensor]:
    return {
        replacement + name.removeprefix(prefix): weight
        for name, weight in weights.items()
        if name.startswith(prefix)
    }


def load_weights(module: nn.Module, weights: Mapping[str, torch.Tensor]) -> nn.Module:
    """Load a checkpoint in which only the buffers that the module computes itself may be missing."""
    buffers = {name for name, _ in module.named_buffers()}
    missing, unexpected = module.load_state_dict(weights, strict=False)
    assert not unexpected and set(missing) <= buffers, (missing, unexpected)
    return module.eval().requires_grad_(False)


def load_checkpoint(
    checkpoint: Path, cache_length: int
) -> tuple[QwenEncoder | MossEncoder, Decoder]:
    """The encoder and the decoder of a checkpoint on the CPU, with bfloat16 weights and float32 rotary tables."""
    config = json.loads((checkpoint / "config.json").read_text())
    weights: dict[str, torch.Tensor] = {}
    for file in checkpoint.glob("*.safetensors"):
        weights.update(load_file(file))
    if config["model_type"] == "moss_transcribe_diarize":
        text_config, audio_config = config["text_config"], config["audio_config"]
        encoder = MossEncoder(
            EncoderConfig.from_checkpoint(audio_config),
            audio_config["num_mel_bins"],
            audio_config["max_source_positions"],
            text_config["hidden_size"],
            text_config["rms_norm_eps"],
        )
        encoder_weights = with_prefix(weights, "model.whisper_encoder.")
        encoder_weights |= with_prefix(weights, "model.vq_adaptor.layers.", "adaptor.")
        decoder_weights = with_prefix(weights, "model.language_model.")
        output_weight = decoder_weights["embed_tokens.weight"].clone()
    else:
        text_config = config["thinker_config"]["text_config"]
        audio_config = config["thinker_config"]["audio_config"]
        encoder = QwenEncoder(
            EncoderConfig.from_checkpoint(audio_config),
            audio_config["downsample_hidden_size"],
            audio_config["output_dim"],
        )
        encoder_weights = with_prefix(weights, "thinker.audio_tower.")
        decoder_weights = with_prefix(weights, "thinker.model.")
        output_weight = weights["thinker.lm_head.weight"]
    decoder = Decoder(
        DecoderConfig.from_checkpoint(text_config),
        text_config["rope_theta"],
        cache_length,
    )
    cos, sin = decoder.cos, decoder.sin
    load_weights(encoder, encoder_weights).to(torch.bfloat16)
    load_weights(decoder, decoder_weights | {"lm_head.weight": output_weight})
    decoder.to(torch.bfloat16)
    decoder.cos, decoder.sin = cos, sin
    return encoder, decoder
