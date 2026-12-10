# SPDX-License-Identifier: Apache-2.0
"""Self-contained PatchEncoder, FlowMatching DiT, and CUDA-graphed batched runners."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from sglang_omni.models.amphionlive.dots_native.config import (
    DotsDiTConfig,
    DotsModelConfig,
    DotsPatchEncoderConfig,
)
from sglang_omni.models.amphionlive.dots_native.llm import (
    DotsCoreProjections,
    DotsQwen2Model,
    build_row_buckets,
    rotate_half,
    select_bucket,
)

DIT_HEAD_SLOTS = 16
DIT_DEFAULT_LENGTH_BUCKETS = (64, 128, 256)
ENCODER_DEFAULT_LENGTH_BUCKETS = (64, 128, 256, 512)


class RowAllocator:
    """Lowest-index-first row pool keeping active rows packed near index zero."""

    def __init__(self, max_rows: int) -> None:
        self.max_rows = int(max_rows)
        self.used_rows: set[int] = set()

    def alloc(self) -> int | None:
        for row_index in range(self.max_rows):
            if row_index not in self.used_rows:
                self.used_rows.add(row_index)
                return row_index
            else:
                pass
        return None

    def release(self, row_index: int | None) -> None:
        if row_index is not None:
            self.used_rows.discard(row_index)
        else:
            pass

    @property
    def free_count(self) -> int:
        return self.max_rows - len(self.used_rows)


def build_norm_layer(norm_name: str, hidden_size: int) -> nn.Module:
    if norm_name == "RMSNorm":
        return nn.RMSNorm(hidden_size)
    elif norm_name == "LayerNorm":
        return nn.LayerNorm(hidden_size)
    else:
        raise ValueError(f"Unsupported norm layer: {norm_name}")


def apply_modulate(
    hidden_states: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    return hidden_states * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class CausalDownsampleConv1d(nn.Conv1d):
    """Causal 1D convolution matching patch_encoder.ds_proj checkpoint keys."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        dilation: int = 1,
    ) -> None:
        self.left_padding = dilation * (kernel_size - 1)
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            bias=True,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        padded = F.pad(inputs, (self.left_padding, 0))
        return super().forward(padded)


class DotsRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rotary_theta: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.rotary_theta = float(rotary_theta)
        inv_freq = self.build_inv_freq(torch.device("cpu"))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def build_inv_freq(self, device: torch.device) -> torch.Tensor:
        return 1.0 / (
            self.rotary_theta
            ** (
                torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32)
                / self.head_dim
            )
        )

    @torch.autocast(enabled=False, device_type="cuda")
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        inv_freq = self.inv_freq
        if inv_freq.device != positions.device or inv_freq.dtype != torch.float32:
            inv_freq = self.build_inv_freq(positions.device)
            self.inv_freq = inv_freq
        else:
            pass
        positions_float = positions.to(dtype=torch.float32)
        if positions_float.dim() == 1:
            freqs = torch.einsum("i,j->ij", positions_float, inv_freq)
        else:
            freqs = torch.einsum("bi,j->bij", positions_float, inv_freq)
        return torch.cat((freqs, freqs), dim=-1)


class DotsAttentionModule(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        *,
        qkv_bias: bool,
        qk_norm: bool,
        norm_layer: str,
        rotary_bias: bool,
        rotary_theta: float,
    ) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.rotary_bias = rotary_bias
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        if qk_norm:
            self.q_norm: nn.Module = build_norm_layer(norm_layer, self.head_dim)
            self.k_norm: nn.Module = build_norm_layer(norm_layer, self.head_dim)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        if rotary_bias:
            self.rotary: DotsRotaryEmbedding | None = DotsRotaryEmbedding(
                self.head_dim, rotary_theta=rotary_theta
            )
        else:
            self.rotary = None

    def fused_qkv_weights(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        weight = torch.cat(
            [
                self.q_proj.weight.detach(),
                self.k_proj.weight.detach(),
                self.v_proj.weight.detach(),
            ],
            dim=0,
        )
        if self.q_proj.bias is not None:
            assert self.k_proj.bias is not None and self.v_proj.bias is not None
            bias: torch.Tensor | None = torch.cat(
                [
                    self.q_proj.bias.detach(),
                    self.k_proj.bias.detach(),
                    self.v_proj.bias.detach(),
                ],
                dim=0,
            )
        else:
            bias = None
        return weight, bias


class DotsFeedForward(nn.Module):
    def __init__(
        self, hidden_size: int, ffn_hidden_size: int, activation: nn.Module
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, ffn_hidden_size)
        self.act = activation
        self.fc2 = nn.Linear(ffn_hidden_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(hidden_states)))


class PatchEncoderLayer(nn.Module):
    def __init__(self, config: DotsPatchEncoderConfig) -> None:
        super().__init__()
        self.attn = DotsAttentionModule(
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            qkv_bias=config.qkv_bias,
            qk_norm=config.qk_norm,
            norm_layer=config.norm_layer,
            rotary_bias=config.rotary_bias,
            rotary_theta=config.rotary_theta,
        )
        self.attn_norm = build_norm_layer(config.norm_layer, config.hidden_size)
        self.ffn = DotsFeedForward(
            config.hidden_size, config.ffn_hidden_size, nn.SiLU()
        )
        self.ffn_norm = build_norm_layer(config.norm_layer, config.hidden_size)


class PatchTransformerEncoder(nn.Module):
    def __init__(self, config: DotsPatchEncoderConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [PatchEncoderLayer(config) for _ in range(config.num_layers)]
        )
        self.causal = config.causal


class PatchEncoderModel(nn.Module):
    """24-layer causal patch encoder matching checkpoint keys under patch_encoder.*."""

    def __init__(self, config: DotsModelConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.in_downsample_rate = 2
        self.out_downsample_rate = self.patch_size // self.in_downsample_rate
        self.ds_proj = CausalDownsampleConv1d(
            in_channels=config.latent_dim,
            out_channels=config.latent_dim,
            kernel_size=self.in_downsample_rate,
            stride=self.in_downsample_rate,
        )
        self.in_proj = nn.Linear(config.latent_dim, config.patch_encoder.hidden_size)
        self.encoder = PatchTransformerEncoder(config.patch_encoder)
        self.out_proj = nn.Linear(
            config.patch_encoder.hidden_size * self.out_downsample_rate,
            config.llm.hidden_size,
        )


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.frequency_embedding_size // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(0, half_dim, device=timesteps.device, dtype=torch.float32)
            / half_dim
        )
        angles = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        if self.frequency_embedding_size % 2 == 1:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        else:
            pass
        target_dtype = self.mlp[0].weight.dtype
        return self.mlp(embedding.to(dtype=target_dtype))


class DiTBlock(nn.Module):
    def __init__(self, config: DotsDiTConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(
            config.hidden_size, elementwise_affine=not config.modulation, eps=1e-5
        )
        self.norm2 = nn.LayerNorm(
            config.hidden_size, elementwise_affine=not config.modulation, eps=1e-5
        )
        self.attn = DotsAttentionModule(
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            qkv_bias=config.qkv_bias,
            qk_norm=config.qk_norm,
            norm_layer=config.norm_layer,
            rotary_bias=config.rotary_bias,
            rotary_theta=config.rotary_theta,
        )
        self.ffn = DotsFeedForward(
            config.hidden_size,
            config.ffn_hidden_size,
            nn.GELU(approximate="tanh"),
        )
        self.modulation = config.modulation
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(config.hidden_size, 6 * config.hidden_size, bias=True),
        )


class DiTFinalLayer(nn.Module):
    def __init__(self, hidden_size: int, output_size: int) -> None:
        super().__init__()
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-5)
        self.linear = nn.Linear(hidden_size, output_size, bias=True)


class DiTModel(nn.Module):
    """18-layer flow-matching DiT matching checkpoint keys under velocity_field_predictor.*."""

    def __init__(self, config: DotsModelConfig) -> None:
        super().__init__()
        dit_config = config.dit
        self.config = dit_config
        self.num_layers = dit_config.num_layers
        self.hidden_size = dit_config.hidden_size
        self.output_dim = config.latent_dim
        self.input_layer = nn.Linear(dit_config.hidden_size, dit_config.hidden_size)
        self.time_embedder = TimestepEmbedder(dit_config.hidden_size)
        self.blocks = nn.ModuleList(
            [DiTBlock(dit_config) for _ in range(dit_config.num_layers)]
        )
        self.output_layer = DiTFinalLayer(dit_config.hidden_size, config.latent_dim)


@dataclass(frozen=True, kw_only=True)
class DiTLayerWeights:
    qkv_weight: torch.Tensor
    qkv_bias: torch.Tensor | None
    q_norm_weight: torch.Tensor | None
    k_norm_weight: torch.Tensor | None
    o_weight: torch.Tensor
    o_bias: torch.Tensor | None
    fc1_weight: torch.Tensor
    fc1_bias: torch.Tensor | None
    fc2_weight: torch.Tensor
    fc2_bias: torch.Tensor | None


@dataclass(frozen=True, kw_only=True)
class PatchEncoderLayerWeights:
    attn_norm_weight: torch.Tensor
    qkv_weight: torch.Tensor
    qkv_bias: torch.Tensor | None
    o_weight: torch.Tensor
    o_bias: torch.Tensor | None
    ffn_norm_weight: torch.Tensor
    fc1_weight: torch.Tensor
    fc1_bias: torch.Tensor | None
    fc2_weight: torch.Tensor
    fc2_bias: torch.Tensor | None


@dataclass(frozen=True, kw_only=True)
class DiTDecodeRequest:
    row_index: int
    fm_sequence: torch.Tensor
    fm_cfg_sequence: torch.Tensor
    fm_sequence_length: int
    noise_patch: torch.Tensor


@dataclass(frozen=True, kw_only=True)
class PatchEncodeRequest:
    row_index: int
    latent_patch: torch.Tensor


def extract_rms_norm_weight(module: nn.Module) -> torch.Tensor | None:
    if isinstance(module, nn.RMSNorm):
        return module.weight.detach()
    else:
        return None


def apply_optional_rms_norm(
    tensor: torch.Tensor, weight: torch.Tensor | None, head_dim: int
) -> torch.Tensor:
    if weight is not None:
        return F.rms_norm(tensor, (head_dim,), weight)
    else:
        return tensor


def linear_padded(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    padded_rows: int,
) -> torch.Tensor:
    """Compute F.linear with zero-padded row count for cuBLAS batch invariance."""
    original_shape = inputs.shape
    flat = inputs.reshape(-1, original_shape[-1])
    total_rows = flat.shape[0]
    if padded_rows > total_rows:
        pad = flat.new_zeros(padded_rows - total_rows, original_shape[-1])
        flat_padded = torch.cat([flat, pad], dim=0)
    else:
        flat_padded = flat
    projected = F.linear(flat_padded, weight, bias)[:total_rows]
    return projected.view(*original_shape[:-1], weight.shape[0])


def compute_invariant_rows(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    unit_rows: int,
    batch_rows: int,
    *,
    search_limit: int = 64,
) -> int:
    """Find smallest multiple of unit_rows >= unit_rows * batch_rows with batch-invariant bf16 GEMM."""
    base_rows = unit_rows * batch_rows
    if weight.device.type != "cuda":
        return base_rows
    else:
        pass
    generator = torch.Generator(device=weight.device).manual_seed(0)
    probe = torch.randn(
        unit_rows * (batch_rows + search_limit),
        weight.shape[1],
        generator=generator,
        device=weight.device,
        dtype=weight.dtype,
    )
    single_outputs = [
        F.linear(probe[idx * unit_rows : (idx + 1) * unit_rows], weight, bias)
        for idx in range(batch_rows)
    ]
    for candidate_blocks in range(batch_rows, batch_rows + search_limit):
        candidate_rows = unit_rows * candidate_blocks
        batched = F.linear(probe[:candidate_rows], weight, bias)
        all_equal = True
        for idx in range(batch_rows):
            if not torch.equal(
                batched[idx * unit_rows : (idx + 1) * unit_rows], single_outputs[idx]
            ):
                all_equal = False
                break
            else:
                pass
        if all_equal:
            return candidate_rows
        else:
            pass
    return base_rows


def compile_kernel_piece(fn: object, enabled: bool) -> object:
    """Wrap a pure functional kernel boundary with torch.compile(fullgraph=True) on CUDA."""
    if not enabled:
        return fn
    else:
        pass
    import torch._dynamo as dynamo

    dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 64)
    dynamo.config.accumulated_cache_size_limit = max(
        dynamo.config.accumulated_cache_size_limit, 1024
    )
    return torch.compile(fn, dynamic=False, fullgraph=True)


def project_qkv_rope(
    hidden_states: torch.Tensor,
    qkv_weight: torch.Tensor,
    qkv_bias: torch.Tensor | None,
    q_norm_weight: torch.Tensor | None,
    k_norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    has_rotary: bool,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV linear + optional Q/K RMSNorm + optional RoPE."""
    batch_size, seq_len, _ = hidden_states.shape
    qkv = (
        F.linear(hidden_states, qkv_weight, qkv_bias)
        .view(batch_size, seq_len, 3, num_heads, head_dim)
        .permute(2, 0, 3, 1, 4)
    )
    query = apply_optional_rms_norm(qkv[0], q_norm_weight, head_dim)
    key = apply_optional_rms_norm(qkv[1], k_norm_weight, head_dim)
    value = qkv[2]
    if has_rotary:
        query = (query * cos + rotate_half(query) * sin).to(dtype=query.dtype)
        key = (key * cos + rotate_half(key) * sin).to(dtype=key.dtype)
    else:
        pass
    return query, key, value


def dit_pre_attn(
    hidden_states: torch.Tensor,
    mods: tuple[torch.Tensor, ...],
    layer_tuple: tuple[torch.Tensor | None, ...],
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    norm_shape = (hidden_states.shape[-1],)
    normed = apply_modulate(
        F.layer_norm(hidden_states, norm_shape, None, None, 1e-5),
        mods[0],
        mods[1],
    )
    return project_qkv_rope(
        normed,
        layer_tuple[0],
        layer_tuple[1],
        layer_tuple[2],
        layer_tuple[3],
        cos,
        sin,
        True,
        num_heads,
        head_dim,
    )


def dit_post_attn(
    hidden_states: torch.Tensor,
    attn_output: torch.Tensor,
    mods: tuple[torch.Tensor, ...],
    layer_tuple: tuple[torch.Tensor | None, ...],
    padded_rows: int,
) -> torch.Tensor:
    batch_size, num_heads, seq_len, head_dim = attn_output.shape
    merged = attn_output.permute(0, 2, 1, 3).reshape(
        batch_size, seq_len, num_heads * head_dim
    )
    hidden_states = hidden_states + mods[2].unsqueeze(1) * F.linear(
        merged, layer_tuple[4], layer_tuple[5]
    )
    norm_shape = (hidden_states.shape[-1],)
    normed_ffn = apply_modulate(
        F.layer_norm(hidden_states, norm_shape, None, None, 1e-5),
        mods[3],
        mods[4],
    )
    ffn_hidden = F.gelu(
        F.linear(normed_ffn, layer_tuple[6], layer_tuple[7]),
        approximate="tanh",
    )
    ffn_out = linear_padded(ffn_hidden, layer_tuple[8], layer_tuple[9], padded_rows)
    return hidden_states + mods[5].unsqueeze(1) * ffn_out


def dit_enter_piece(
    latent_state: torch.Tensor,
    context_tokens: torch.Tensor,
    mods_first: tuple[torch.Tensor, ...],
    layer_first: tuple[torch.Tensor | None, ...],
    cos: torch.Tensor,
    sin: torch.Tensor,
    coord_weight: torch.Tensor,
    coord_bias: torch.Tensor | None,
    input_weight: torch.Tensor,
    input_bias: torch.Tensor | None,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project noise, merge context, run input_layer and layer 0 pre-attention."""
    batch_bucket, branches, _, hidden_size = context_tokens.shape
    projected_noise = F.linear(latent_state, coord_weight, coord_bias)
    combined = torch.cat(
        [
            context_tokens,
            projected_noise[:, None]
            .expand(
                batch_bucket,
                branches,
                projected_noise.shape[1],
                projected_noise.shape[2],
            )
            .to(context_tokens.dtype),
        ],
        dim=2,
    )
    hidden_states = F.linear(
        combined.reshape(batch_bucket * branches, -1, hidden_size),
        input_weight,
        input_bias,
    )
    query, key, value = dit_pre_attn(
        hidden_states, mods_first, layer_first, cos, sin, num_heads, head_dim
    )
    return hidden_states, query, key, value


def dit_mid_piece(
    hidden_states: torch.Tensor,
    attn_output: torch.Tensor,
    mods_cur: tuple[torch.Tensor, ...],
    layer_cur: tuple[torch.Tensor | None, ...],
    mods_next: tuple[torch.Tensor, ...],
    layer_next: tuple[torch.Tensor | None, ...],
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
    padded_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run layer l post-attention + FFN and layer l+1 pre-attention."""
    hidden_states = dit_post_attn(
        hidden_states, attn_output, mods_cur, layer_cur, padded_rows
    )
    query, key, value = dit_pre_attn(
        hidden_states, mods_next, layer_next, cos, sin, num_heads, head_dim
    )
    return hidden_states, query, key, value


def dit_exit_piece(
    hidden_states: torch.Tensor,
    attn_output: torch.Tensor,
    mods_last: tuple[torch.Tensor, ...],
    layer_last: tuple[torch.Tensor | None, ...],
    final_shift: torch.Tensor,
    final_scale: torch.Tensor,
    output_weight: torch.Tensor,
    output_bias: torch.Tensor | None,
    latent_state: torch.Tensor,
    guidance_scale: torch.Tensor,
    step_dt: torch.Tensor,
    latent_start: int,
    latent_patch_size: int,
    padded_rows: int,
) -> torch.Tensor:
    """Run last DiT block post-attention, final AdaLN linear, CFG, and one Euler step."""
    hidden_states = dit_post_attn(
        hidden_states, attn_output, mods_last, layer_last, padded_rows
    )
    norm_shape = (hidden_states.shape[-1],)
    final_tokens = hidden_states[:, latent_start : latent_start + latent_patch_size]
    velocity = F.linear(
        apply_modulate(
            F.layer_norm(final_tokens, norm_shape, None, None, 1e-5),
            final_shift,
            final_scale,
        ),
        output_weight,
        output_bias,
    )
    batch_bucket = latent_state.shape[0]
    velocity = velocity.view(batch_bucket, 2, latent_patch_size, velocity.shape[-1])
    cond_velocity = velocity[:, 0]
    uncond_velocity = velocity[:, 1]
    guided_velocity = cond_velocity + guidance_scale.to(
        device=cond_velocity.device, dtype=cond_velocity.dtype
    ) * (cond_velocity - uncond_velocity)
    return latent_state + step_dt * guided_velocity


def enc_pre_attn(
    hidden_states: torch.Tensor,
    layer_tuple: tuple[torch.Tensor | None, ...],
    cos: torch.Tensor,
    sin: torch.Tensor,
    has_rotary: bool,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    norm_shape = (hidden_states.shape[-1],)
    normed = F.rms_norm(hidden_states, norm_shape, layer_tuple[0])
    return project_qkv_rope(
        normed,
        layer_tuple[1],
        layer_tuple[2],
        layer_tuple[3],
        layer_tuple[4],
        cos,
        sin,
        has_rotary,
        num_heads,
        head_dim,
    )


def enc_post_attn(
    hidden_states: torch.Tensor,
    attn_output: torch.Tensor,
    layer_tuple: tuple[torch.Tensor | None, ...],
    padded_rows: int,
) -> torch.Tensor:
    batch_size, num_heads, seq_len, head_dim = attn_output.shape
    merged = attn_output.permute(0, 2, 1, 3).reshape(
        batch_size, seq_len, num_heads * head_dim
    )
    hidden_states = hidden_states + F.linear(merged, layer_tuple[5], layer_tuple[6])
    norm_shape = (hidden_states.shape[-1],)
    ffn_normed = F.rms_norm(hidden_states, norm_shape, layer_tuple[7])
    ffn_hidden = F.silu(F.linear(ffn_normed, layer_tuple[8], layer_tuple[9]))
    return hidden_states + linear_padded(
        ffn_hidden, layer_tuple[10], layer_tuple[11], padded_rows
    )


def enc_enter_piece(
    latents: torch.Tensor,
    conv_tails: torch.Tensor,
    participating: torch.Tensor,
    ds_weight: torch.Tensor,
    ds_bias: torch.Tensor | None,
    conv_stride: int,
    conv_dilation: int,
    conv_groups: int,
    keep_padding: int,
    in_weight: torch.Tensor,
    in_bias: torch.Tensor | None,
    layer_first: tuple[torch.Tensor | None, ...],
    cos: torch.Tensor,
    sin: torch.Tensor,
    has_rotary: bool,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Causal downsampling conv, tail update, in_proj, and layer 0 pre-attention."""
    raw_latents = latents.transpose(1, 2)
    downsampled = F.conv1d(
        torch.cat([conv_tails, raw_latents], dim=-1),
        ds_weight,
        ds_bias,
        stride=conv_stride,
        padding=0,
        dilation=conv_dilation,
        groups=conv_groups,
    ).transpose(1, 2)
    updated_tails = torch.where(
        participating[:, None, None],
        raw_latents[..., -keep_padding:].to(conv_tails.dtype),
        conv_tails,
    )
    hidden_states = F.linear(downsampled, in_weight, in_bias)
    query, key, value = enc_pre_attn(
        hidden_states, layer_first, cos, sin, has_rotary, num_heads, head_dim
    )
    return hidden_states, updated_tails, query, key, value


def enc_mid_piece(
    hidden_states: torch.Tensor,
    attn_output: torch.Tensor,
    layer_cur: tuple[torch.Tensor | None, ...],
    layer_next: tuple[torch.Tensor | None, ...],
    cos: torch.Tensor,
    sin: torch.Tensor,
    has_rotary: bool,
    num_heads: int,
    head_dim: int,
    padded_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run patch encoder layer l post-attention + FFN and layer l+1 pre-attention."""
    hidden_states = enc_post_attn(hidden_states, attn_output, layer_cur, padded_rows)
    query, key, value = enc_pre_attn(
        hidden_states, layer_next, cos, sin, has_rotary, num_heads, head_dim
    )
    return hidden_states, query, key, value


def enc_exit_piece(
    hidden_states: torch.Tensor,
    attn_output: torch.Tensor,
    layer_last: tuple[torch.Tensor | None, ...],
    out_weight: torch.Tensor,
    out_bias: torch.Tensor | None,
    padded_rows: int,
) -> torch.Tensor:
    """Run last patch encoder layer post-attention and output projection."""
    hidden_states = enc_post_attn(hidden_states, attn_output, layer_last, padded_rows)
    batch_bucket, seq_len, hidden_size = hidden_states.shape
    return F.linear(
        hidden_states.reshape(batch_bucket, 1, seq_len * hidden_size),
        out_weight,
        out_bias,
    )


class BatchedDiT:
    """Multi-session CUDA-graphed Euler ODE DiT with configurable ode_steps."""

    def __init__(
        self,
        dit_model: DiTModel,
        coordinate_proj: nn.Linear,
        *,
        latent_patch_size: int = 4,
        max_rows: int = 8,
        max_patches: int = 128,
        length_buckets: tuple[int, ...] = DIT_DEFAULT_LENGTH_BUCKETS,
        ode_steps: int = 10,
        guidance_scale: float = 1.2,
        enable_cuda_graph: bool = True,
        enable_compile: bool = True,
    ) -> None:
        if ode_steps < 1:
            raise ValueError(f"ode_steps must be >= 1, got {ode_steps}")
        else:
            pass
        self.dit_model = dit_model
        self.coordinate_proj = coordinate_proj
        self.hidden_patch_size = 1
        self.latent_patch_size = int(latent_patch_size)
        self.unit_length = self.hidden_patch_size + self.latent_patch_size
        self.query_length = 2 * self.unit_length
        self.hidden_size = dit_model.hidden_size
        self.latent_dim = dit_model.output_dim
        self.num_layers = dit_model.num_layers
        first_attn = dit_model.blocks[0].attn
        self.num_heads = first_attn.num_heads
        self.head_dim = first_attn.head_dim
        self.device = dit_model.input_layer.weight.device
        self.dtype = dit_model.input_layer.weight.dtype
        self.ode_steps = int(ode_steps)
        self.max_patches = int(max_patches)
        self.length_buckets = tuple(
            sorted(bucket for bucket in length_buckets if bucket < self.max_patches)
        ) + (self.max_patches,)
        self.max_rows = int(max_rows)
        self.row_buckets = build_row_buckets(self.max_rows)
        self.cache_slots = DIT_HEAD_SLOTS + self.max_patches * self.unit_length
        self.allocator = RowAllocator(self.max_rows)

        self.key_cache = torch.zeros(
            self.ode_steps,
            self.num_layers,
            self.max_rows,
            2,
            self.num_heads,
            self.cache_slots,
            self.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        self.value_cache = torch.zeros_like(self.key_cache)

        adaln_linears = [block.adaLN_modulation[1] for block in dit_model.blocks]
        adaln_linears.append(dit_model.output_layer.adaLN_modulation[1])
        self.fused_adaln_weight = torch.cat(
            [linear.weight.detach() for linear in adaln_linears], dim=0
        )
        self.fused_adaln_bias = torch.cat(
            [linear.bias.detach() for linear in adaln_linears], dim=0
        )
        self.modulation_dim = int(self.fused_adaln_weight.shape[0])
        self.row_modulations = torch.zeros(
            self.ode_steps,
            self.max_rows,
            2,
            self.modulation_dim,
            dtype=self.dtype,
            device=self.device,
        )
        self.modulation_cache: dict[
            tuple[int, tuple[int, ...]] | None, torch.Tensor
        ] = {}

        assert first_attn.rotary is not None
        rotary_positions = torch.arange(
            -self.unit_length,
            self.max_patches * self.unit_length + self.query_length,
            dtype=torch.float32,
            device=self.device,
        )
        rotary_angles = first_attn.rotary(rotary_positions)
        self.rotary_cos = rotary_angles.cos()
        self.rotary_sin = rotary_angles.sin()

        self.step_noise = torch.zeros(
            self.max_rows,
            self.latent_patch_size,
            self.latent_dim,
            dtype=self.dtype,
            device=self.device,
        )
        self.step_context = torch.zeros(
            self.max_rows,
            2,
            self.unit_length + 1,
            self.hidden_size,
            dtype=self.dtype,
            device=self.device,
        )
        self.step_history_offsets = torch.zeros(
            self.max_rows, dtype=torch.long, device=self.device
        )
        self.step_has_previous = torch.zeros(
            self.max_rows, dtype=torch.bool, device=self.device
        )
        self.guidance_scale_tensor = torch.tensor(
            float(guidance_scale), dtype=self.dtype, device=self.device
        )
        self.step_dt_tensor = torch.tensor(
            1.0 / self.ode_steps, dtype=self.dtype, device=self.device
        )

        self.layer_weights: list[DiTLayerWeights] = []
        for block in dit_model.blocks:
            qkv_weight, qkv_bias = block.attn.fused_qkv_weights()
            self.layer_weights.append(
                DiTLayerWeights(
                    qkv_weight=qkv_weight,
                    qkv_bias=qkv_bias,
                    q_norm_weight=extract_rms_norm_weight(block.attn.q_norm),
                    k_norm_weight=extract_rms_norm_weight(block.attn.k_norm),
                    o_weight=block.attn.o_proj.weight.detach(),
                    o_bias=(
                        block.attn.o_proj.bias.detach()
                        if block.attn.o_proj.bias is not None
                        else None
                    ),
                    fc1_weight=block.ffn.fc1.weight.detach(),
                    fc1_bias=(
                        block.ffn.fc1.bias.detach()
                        if block.ffn.fc1.bias is not None
                        else None
                    ),
                    fc2_weight=block.ffn.fc2.weight.detach(),
                    fc2_bias=(
                        block.ffn.fc2.bias.detach()
                        if block.ffn.fc2.bias is not None
                        else None
                    ),
                )
            )
        self.coord_weight = coordinate_proj.weight.detach()
        self.coord_bias = (
            coordinate_proj.bias.detach() if coordinate_proj.bias is not None else None
        )
        self.input_weight = dit_model.input_layer.weight.detach()
        self.input_bias = (
            dit_model.input_layer.bias.detach()
            if dit_model.input_layer.bias is not None
            else None
        )
        self.output_weight = dit_model.output_layer.linear.weight.detach()
        self.output_bias = (
            dit_model.output_layer.linear.bias.detach()
            if dit_model.output_layer.linear.bias is not None
            else None
        )

        self.layer_weight_tuples: list[tuple[torch.Tensor | None, ...]] = [
            (
                lw.qkv_weight,
                lw.qkv_bias,
                lw.q_norm_weight,
                lw.k_norm_weight,
                lw.o_weight,
                lw.o_bias,
                lw.fc1_weight,
                lw.fc1_bias,
                lw.fc2_weight,
                lw.fc2_bias,
            )
            for lw in self.layer_weights
        ]
        self.enable_cuda_graph = enable_cuda_graph and self.device.type == "cuda"
        self.enable_compile = enable_compile and self.device.type == "cuda"
        self.dit_enter_fn = compile_kernel_piece(dit_enter_piece, self.enable_compile)
        self.dit_mid_fn = compile_kernel_piece(dit_mid_piece, self.enable_compile)
        self.dit_exit_fn = compile_kernel_piece(dit_exit_piece, self.enable_compile)
        self.fc2_padded_rows: dict[int, int] = {}
        self.graphs: dict[
            tuple[int, int], tuple[torch.cuda.CUDAGraph, torch.Tensor]
        ] = {}
        self.graph_pool: tuple[int, int] | None = None

    def resolve_fc2_rows(self, batch_bucket: int) -> int:
        cached = self.fc2_padded_rows.get(batch_bucket)
        if cached is None:
            first_lw = self.layer_weights[0]
            cached = compute_invariant_rows(
                first_lw.fc2_weight,
                first_lw.fc2_bias,
                2 * self.query_length,
                batch_bucket,
            )
            self.fc2_padded_rows[batch_bucket] = cached
        else:
            pass
        return cached

    @torch.no_grad()
    def compute_modulations(
        self, speaker_conditioning: torch.Tensor | None
    ) -> torch.Tensor:
        cache_key = (
            None
            if speaker_conditioning is None
            else (
                speaker_conditioning.data_ptr(),
                tuple(int(dim) for dim in speaker_conditioning.shape),
            )
        )
        cached = self.modulation_cache.get(cache_key)
        if cached is not None:
            return cached
        else:
            pass
        if speaker_conditioning is None:
            cond_vector = torch.zeros(
                1, self.hidden_size, dtype=self.dtype, device=self.device
            )
        else:
            cond_vector = speaker_conditioning.to(device=self.device, dtype=self.dtype)
        branches = torch.cat([cond_vector, torch.zeros_like(cond_vector)], dim=0)
        timesteps = (
            torch.arange(self.ode_steps, device=self.device, dtype=self.dtype)
            / self.ode_steps
        )
        timestep_grid = timesteps[:, None].expand(self.ode_steps, 2).reshape(-1)
        branch_grid = (
            branches[None].expand(self.ode_steps, 2, -1).reshape(self.ode_steps * 2, -1)
        )
        combined = self.dit_model.time_embedder(timestep_grid) + branch_grid
        modulations = F.linear(
            F.silu(combined), self.fused_adaln_weight, self.fused_adaln_bias
        ).reshape(self.ode_steps, 2, self.modulation_dim)
        self.modulation_cache[cache_key] = modulations
        return modulations

    def alloc_row(self, speaker_conditioning: torch.Tensor | None) -> int | None:
        row_index = self.allocator.alloc()
        if row_index is None:
            return None
        else:
            self.row_modulations[:, row_index].copy_(
                self.compute_modulations(speaker_conditioning)
            )
            return row_index

    def release_row(self, row_index: int | None) -> None:
        self.allocator.release(row_index)

    def split_modulations(
        self, all_modulations: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, torch.Tensor]]:
        block_width = 6 * self.hidden_size
        final_start = block_width * self.num_layers
        block_modulations = all_modulations[:, :final_start].split(block_width, dim=1)
        final_shift, final_scale = all_modulations[
            :, final_start : final_start + 2 * self.hidden_size
        ].chunk(2, dim=1)
        return block_modulations, (final_shift, final_scale)

    def run_body(self, batch_bucket: int, length_bucket: int) -> torch.Tensor:
        unit_length = self.unit_length
        query_length = self.query_length
        device = self.device
        total_slots = DIT_HEAD_SLOTS + length_bucket * unit_length

        history_offsets = self.step_history_offsets[:batch_bucket]
        has_previous = self.step_has_previous[:batch_bucket]
        query_indices = torch.arange(query_length, device=device)
        key_indices = torch.arange(total_slots, device=device)[None, None, :]
        query_grid = query_indices[None, :, None]
        is_current = (query_indices >= unit_length)[None, :, None]
        offset_grid = history_offsets[:, None, None]
        prev_grid = has_previous[:, None, None]
        history_coord = key_indices - DIT_HEAD_SLOTS

        visible = (
            ((key_indices < unit_length) & is_current)
            | (
                (key_indices >= unit_length)
                & (key_indices < 2 * unit_length)
                & ~prev_grid
                & ~is_current
                & (key_indices - unit_length <= query_grid)
            )
            | (
                (key_indices >= DIT_HEAD_SLOTS)
                & prev_grid
                & (
                    (history_coord < offset_grid)
                    | (
                        (history_coord < offset_grid + unit_length)
                        & (is_current | (history_coord - offset_grid <= query_grid))
                    )
                )
            )
        )
        attn_mask = visible.repeat_interleave(2, dim=0).unsqueeze(1)

        unit_arange = torch.arange(unit_length, device=device)
        write_indices = torch.where(
            has_previous[:, None],
            DIT_HEAD_SLOTS + history_offsets[:, None] + unit_arange,
            unit_length + unit_arange,
        ).repeat_interleave(2, dim=0)
        branch_arange = torch.arange(2 * batch_bucket, device=device)[:, None]
        rotary_indices = (
            torch.where(
                has_previous[:, None],
                history_offsets[:, None] + query_indices,
                query_indices - unit_length,
            )
            + unit_length
        )
        cos = self.rotary_cos[rotary_indices].repeat_interleave(2, dim=0).unsqueeze(1)
        sin = self.rotary_sin[rotary_indices].repeat_interleave(2, dim=0).unsqueeze(1)

        latent_state = self.step_noise[:batch_bucket]
        context_tokens = self.step_context[:batch_bucket]
        current_latent_start = unit_length + self.hidden_patch_size
        padded_rows = self.resolve_fc2_rows(batch_bucket)

        for ode_index in range(self.ode_steps):
            all_modulations = self.row_modulations[ode_index, :batch_bucket].reshape(
                2 * batch_bucket, self.modulation_dim
            )
            block_modulations, (final_shift, final_scale) = self.split_modulations(
                all_modulations
            )
            layer_mods = [block.chunk(6, dim=1) for block in block_modulations]
            hidden_states, query, key, value = self.dit_enter_fn(
                latent_state,
                context_tokens,
                layer_mods[0],
                self.layer_weight_tuples[0],
                cos,
                sin,
                self.coord_weight,
                self.coord_bias,
                self.input_weight,
                self.input_bias,
                self.num_heads,
                self.head_dim,
            )

            for layer_index in range(self.num_layers):
                layer_k = self.key_cache[ode_index, layer_index, :batch_bucket].view(
                    2 * batch_bucket, self.num_heads, self.cache_slots, self.head_dim
                )
                layer_v = self.value_cache[ode_index, layer_index, :batch_bucket].view(
                    2 * batch_bucket, self.num_heads, self.cache_slots, self.head_dim
                )
                layer_k[:, :, :unit_length] = key[:, :, unit_length:]
                layer_v[:, :, :unit_length] = value[:, :, unit_length:]
                layer_k[branch_arange, :, write_indices] = key[
                    :, :, :unit_length
                ].transpose(1, 2)
                layer_v[branch_arange, :, write_indices] = value[
                    :, :, :unit_length
                ].transpose(1, 2)

                attn_output = F.scaled_dot_product_attention(
                    query,
                    layer_k[:, :, :total_slots],
                    layer_v[:, :, :total_slots],
                    attn_mask=attn_mask,
                )
                if layer_index + 1 < self.num_layers:
                    hidden_states, query, key, value = self.dit_mid_fn(
                        hidden_states,
                        attn_output,
                        layer_mods[layer_index],
                        self.layer_weight_tuples[layer_index],
                        layer_mods[layer_index + 1],
                        self.layer_weight_tuples[layer_index + 1],
                        cos,
                        sin,
                        self.num_heads,
                        self.head_dim,
                        padded_rows,
                    )
                else:
                    latent_state = self.dit_exit_fn(
                        hidden_states,
                        attn_output,
                        layer_mods[layer_index],
                        self.layer_weight_tuples[layer_index],
                        final_shift,
                        final_scale,
                        self.output_weight,
                        self.output_bias,
                        latent_state,
                        self.guidance_scale_tensor,
                        self.step_dt_tensor,
                        current_latent_start,
                        self.latent_patch_size,
                        padded_rows,
                    )

        return latent_state

    def capture_graph(
        self, batch_bucket: int, length_bucket: int
    ) -> tuple[torch.cuda.CUDAGraph, torch.Tensor]:
        saved_offsets = self.step_history_offsets[:batch_bucket].clone()
        saved_prev = self.step_has_previous[:batch_bucket].clone()
        self.step_has_previous[:batch_bucket].fill_(False)
        self.step_history_offsets[:batch_bucket].zero_()
        side_stream = torch.cuda.Stream(self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                self.run_body(batch_bucket, length_bucket)
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        graph = torch.cuda.CUDAGraph()
        if self.graph_pool is None:
            self.graph_pool = torch.cuda.graph_pool_handle()
        else:
            pass
        with torch.cuda.graph(
            graph, pool=self.graph_pool, capture_error_mode="thread_local"
        ):
            output_buffer = self.run_body(batch_bucket, length_bucket)
        self.step_history_offsets[:batch_bucket].copy_(saved_offsets)
        self.step_has_previous[:batch_bucket].copy_(saved_prev)
        entry = (graph, output_buffer)
        self.graphs[(batch_bucket, length_bucket)] = entry
        return entry

    def capture_all(self) -> int:
        captured_count = 0
        if not self.enable_cuda_graph:
            return captured_count
        else:
            pass
        for batch_bucket in self.row_buckets:
            for length_bucket in self.length_buckets:
                if (batch_bucket, length_bucket) not in self.graphs:
                    self.capture_graph(batch_bucket, length_bucket)
                    captured_count += 1
                else:
                    pass
        return captured_count

    @torch.no_grad()
    def decode(self, requests: list[DiTDecodeRequest]) -> torch.Tensor:
        """Decode one latent patch [batch, patch_size, latent_dim] per request."""
        row_indices = [request.row_index for request in requests]
        if len(set(row_indices)) != len(row_indices):
            raise ValueError("Duplicate DiT row_index in decode batch")
        else:
            pass
        batch_bucket = select_bucket(max(row_indices) + 1, self.row_buckets)
        offsets = [0] * batch_bucket
        has_previous = [False] * batch_bucket
        context_list: list[torch.Tensor] = []
        noise_list: list[torch.Tensor] = []
        max_history_patches = 1
        zero_prefix: torch.Tensor | None = None

        for request in requests:
            prefix_length = request.fm_sequence_length - self.hidden_patch_size
            patch_count, remainder = divmod(prefix_length, self.unit_length)
            if remainder != 0 or patch_count > self.max_patches:
                raise RuntimeError(
                    f"DiT row {request.row_index} prefix_length={prefix_length} exceeds capacity {self.max_patches}"
                )
            else:
                pass
            if patch_count == 0:
                if zero_prefix is None:
                    zero_prefix = torch.zeros(
                        2,
                        self.unit_length,
                        self.hidden_size,
                        dtype=self.dtype,
                        device=self.device,
                    )
                else:
                    pass
                current_hidden = torch.stack(
                    [request.fm_sequence[0, :1], request.fm_cfg_sequence[0, :1]]
                ).to(self.dtype)
                context_list.append(torch.cat([zero_prefix, current_hidden], dim=1))
            else:
                slice_start = prefix_length - self.unit_length
                slice_end = prefix_length + 1
                context_list.append(
                    torch.stack(
                        [
                            request.fm_sequence[0, slice_start:slice_end],
                            request.fm_cfg_sequence[0, slice_start:slice_end],
                        ]
                    ).to(self.dtype)
                )
                offsets[request.row_index] = slice_start
                has_previous[request.row_index] = True
                max_history_patches = max(max_history_patches, patch_count)
            noise_list.append(
                request.noise_patch.reshape(
                    1, self.latent_patch_size, self.latent_dim
                ).to(device=self.device, dtype=self.dtype)
            )

        length_bucket = select_bucket(max_history_patches, self.length_buckets)
        row_tensor = torch.tensor(row_indices, dtype=torch.long, device=self.device)
        self.step_context.index_copy_(0, row_tensor, torch.stack(context_list))
        self.step_noise.index_copy_(0, row_tensor, torch.cat(noise_list, dim=0))
        self.step_history_offsets[:batch_bucket].copy_(
            torch.tensor(offsets, dtype=torch.long), non_blocking=True
        )
        self.step_has_previous[:batch_bucket].copy_(
            torch.tensor(has_previous, dtype=torch.bool), non_blocking=True
        )
        if self.enable_cuda_graph:
            cached = self.graphs.get((batch_bucket, length_bucket))
            if cached is None:
                graph, output_buffer = self.capture_graph(batch_bucket, length_bucket)
            else:
                graph, output_buffer = cached
            graph.replay()
            result = output_buffer.index_select(0, row_tensor).clone()
        else:
            output_buffer = self.run_body(batch_bucket, length_bucket)
            result = output_buffer.index_select(0, row_tensor).clone()
        return result

    @torch.inference_mode()
    def decode_eager_single(
        self,
        fm_sequence: torch.Tensor,
        fm_cfg_sequence: torch.Tensor,
        fm_sequence_length: int,
        noise_patch: torch.Tensor,
        speaker_conditioning: torch.Tensor | None,
    ) -> torch.Tensor:
        """Unbounded eager fallback for replies exceeding max_patches."""
        prefix_length = fm_sequence_length - self.hidden_patch_size
        total_length = fm_sequence_length + self.latent_patch_size
        modulations = self.compute_modulations(speaker_conditioning)
        latent_state = noise_patch.reshape(
            1, self.latent_patch_size, self.latent_dim
        ).to(device=self.device, dtype=self.dtype)
        prefix_cond = fm_sequence[:, :fm_sequence_length].to(
            device=self.device, dtype=self.dtype
        )
        prefix_uncond = fm_cfg_sequence[:, :fm_sequence_length].to(
            device=self.device, dtype=self.dtype
        )
        prefix_branches = torch.cat([prefix_cond, prefix_uncond], dim=0)

        first_attn = self.dit_model.blocks[0].attn
        assert first_attn.rotary is not None
        positions = torch.arange(total_length, dtype=torch.float32, device=self.device)
        rotary_angles = first_attn.rotary(positions)
        cos = rotary_angles.cos()[None, None, :, :]
        sin = rotary_angles.sin()[None, None, :, :]

        attn_mask = torch.zeros(
            (total_length, total_length), dtype=torch.bool, device=self.device
        )
        if prefix_length > 0:
            attn_mask[:prefix_length, :prefix_length] = torch.tril(
                torch.ones(
                    (prefix_length, prefix_length),
                    dtype=torch.bool,
                    device=self.device,
                )
            )
            attn_mask[prefix_length:, :prefix_length] = True
        else:
            pass
        attn_mask[prefix_length:, prefix_length:] = True
        attn_mask_4d = attn_mask[None, None, :, :]
        norm_shape = (self.hidden_size,)

        for ode_index in range(self.ode_steps):
            block_modulations, (final_shift, final_scale) = self.split_modulations(
                modulations[ode_index]
            )
            projected_noise = F.linear(latent_state, self.coord_weight, self.coord_bias)
            noise_branches = projected_noise.expand(2, -1, -1)
            hidden_states = F.linear(
                torch.cat([prefix_branches, noise_branches], dim=1),
                self.input_weight,
                self.input_bias,
            )
            for layer_index in range(self.num_layers):
                weights = self.layer_weights[layer_index]
                shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = block_modulations[
                    layer_index
                ].chunk(6, dim=1)
                normed_attn = apply_modulate(
                    F.layer_norm(hidden_states, norm_shape, None, None, 1e-5),
                    shift_a,
                    scale_a,
                )
                qkv = (
                    F.linear(normed_attn, weights.qkv_weight, weights.qkv_bias)
                    .view(2, total_length, 3, self.num_heads, self.head_dim)
                    .permute(2, 0, 3, 1, 4)
                )
                query = apply_optional_rms_norm(
                    qkv[0], weights.q_norm_weight, self.head_dim
                )
                key = apply_optional_rms_norm(
                    qkv[1], weights.k_norm_weight, self.head_dim
                )
                value = qkv[2]
                query = (query * cos + rotate_half(query) * sin).to(dtype=query.dtype)
                key = (key * cos + rotate_half(key) * sin).to(dtype=key.dtype)
                attn_output = F.scaled_dot_product_attention(
                    query, key, value, attn_mask=attn_mask_4d
                )
                attn_projected = F.linear(
                    attn_output.permute(0, 2, 1, 3).reshape(
                        2, total_length, self.hidden_size
                    ),
                    weights.o_weight,
                    weights.o_bias,
                )
                hidden_states = hidden_states + gate_a.unsqueeze(1) * attn_projected
                normed_ffn = apply_modulate(
                    F.layer_norm(hidden_states, norm_shape, None, None, 1e-5),
                    shift_f,
                    scale_f,
                )
                ffn_output = F.linear(
                    F.gelu(
                        F.linear(normed_ffn, weights.fc1_weight, weights.fc1_bias),
                        approximate="tanh",
                    ),
                    weights.fc2_weight,
                    weights.fc2_bias,
                )
                hidden_states = hidden_states + gate_f.unsqueeze(1) * ffn_output
            final_tokens = hidden_states[:, -self.latent_patch_size :]
            velocity = F.linear(
                apply_modulate(
                    F.layer_norm(final_tokens, norm_shape, None, None, 1e-5),
                    final_shift,
                    final_scale,
                ),
                self.output_weight,
                self.output_bias,
            )
            cond_velocity = velocity[0:1]
            uncond_velocity = velocity[1:2]
            guided_velocity = cond_velocity + self.guidance_scale_tensor * (
                cond_velocity - uncond_velocity
            )
            latent_state = latent_state + self.step_dt_tensor * guided_velocity

        return latent_state

    def row_cache_bytes(self) -> int:
        elements_per_row = (
            2
            * self.ode_steps
            * self.num_layers
            * 2
            * self.num_heads
            * self.cache_slots
            * self.head_dim
        )
        return elements_per_row * self.key_cache.element_size()


class BatchedPatchEncoder:
    """Multi-session CUDA-graphed causal 24-layer patch encoder with static KV rows."""

    def __init__(
        self,
        patch_encoder: PatchEncoderModel,
        *,
        max_rows: int = 8,
        max_patches: int = 512,
        length_buckets: tuple[int, ...] = ENCODER_DEFAULT_LENGTH_BUCKETS,
        enable_cuda_graph: bool = True,
        enable_compile: bool = True,
    ) -> None:
        self.patch_encoder = patch_encoder
        layers = patch_encoder.encoder.layers
        first_attn = layers[0].attn
        self.num_heads = first_attn.num_heads
        self.head_dim = first_attn.head_dim
        self.hidden_size = self.num_heads * self.head_dim
        self.num_layers = len(layers)
        self.out_downsample_rate = patch_encoder.out_downsample_rate
        self.patch_size = patch_encoder.patch_size
        self.latent_dim = patch_encoder.ds_proj.in_channels
        self.conv_left_padding = patch_encoder.ds_proj.left_padding
        self.conv_stride = patch_encoder.ds_proj.stride[0]
        self.conv_dilation = patch_encoder.ds_proj.dilation[0]
        self.conv_groups = patch_encoder.ds_proj.groups
        self.device = patch_encoder.in_proj.weight.device
        self.dtype = patch_encoder.in_proj.weight.dtype

        self.max_patches = int(max_patches)
        self.length_buckets = tuple(
            sorted(bucket for bucket in length_buckets if bucket < self.max_patches)
        ) + (self.max_patches,)
        self.max_tokens = self.max_patches * self.out_downsample_rate
        self.max_rows = int(max_rows)
        self.row_buckets = build_row_buckets(self.max_rows)
        self.allocator = RowAllocator(self.max_rows)
        self.row_positions = [0] * self.max_rows

        self.key_cache = torch.zeros(
            self.num_layers,
            self.max_rows,
            self.num_heads,
            self.max_tokens + self.out_downsample_rate,
            self.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        self.value_cache = torch.zeros_like(self.key_cache)
        self.conv_tails = torch.zeros(
            self.max_rows,
            self.latent_dim,
            self.conv_left_padding,
            dtype=self.dtype,
            device=self.device,
        )

        self.step_latents = torch.zeros(
            self.max_rows,
            self.patch_size,
            self.latent_dim,
            dtype=self.dtype,
            device=self.device,
        )
        self.step_positions = torch.zeros(
            self.max_rows, dtype=torch.long, device=self.device
        )
        self.step_participating = torch.zeros(
            self.max_rows, dtype=torch.bool, device=self.device
        )

        self.ds_weight = patch_encoder.ds_proj.weight.detach()
        self.ds_bias = (
            patch_encoder.ds_proj.bias.detach()
            if patch_encoder.ds_proj.bias is not None
            else None
        )
        self.in_weight = patch_encoder.in_proj.weight.detach()
        self.in_bias = (
            patch_encoder.in_proj.bias.detach()
            if patch_encoder.in_proj.bias is not None
            else None
        )
        self.out_weight = patch_encoder.out_proj.weight.detach()
        self.out_bias = (
            patch_encoder.out_proj.bias.detach()
            if patch_encoder.out_proj.bias is not None
            else None
        )

        self.layer_weights: list[PatchEncoderLayerWeights] = []
        for layer in layers:
            qkv_weight, qkv_bias = layer.attn.fused_qkv_weights()
            assert isinstance(layer.attn_norm, nn.RMSNorm)
            assert isinstance(layer.ffn_norm, nn.RMSNorm)
            self.layer_weights.append(
                PatchEncoderLayerWeights(
                    attn_norm_weight=layer.attn_norm.weight.detach(),
                    qkv_weight=qkv_weight,
                    qkv_bias=qkv_bias,
                    o_weight=layer.attn.o_proj.weight.detach(),
                    o_bias=(
                        layer.attn.o_proj.bias.detach()
                        if layer.attn.o_proj.bias is not None
                        else None
                    ),
                    ffn_norm_weight=layer.ffn_norm.weight.detach(),
                    fc1_weight=layer.ffn.fc1.weight.detach(),
                    fc1_bias=(
                        layer.ffn.fc1.bias.detach()
                        if layer.ffn.fc1.bias is not None
                        else None
                    ),
                    fc2_weight=layer.ffn.fc2.weight.detach(),
                    fc2_bias=(
                        layer.ffn.fc2.bias.detach()
                        if layer.ffn.fc2.bias is not None
                        else None
                    ),
                )
            )

        self.has_rotary = bool(first_attn.rotary_bias and first_attn.rotary is not None)
        if self.has_rotary and first_attn.rotary is not None:
            rot_positions = torch.arange(
                self.max_tokens + self.out_downsample_rate,
                dtype=torch.float32,
                device=self.device,
            )
            rot_angles = first_attn.rotary(rot_positions[None])[0]
            self.rotary_cos = rot_angles.cos()
            self.rotary_sin = rot_angles.sin()
        else:
            self.rotary_cos = torch.ones(
                self.max_tokens + self.out_downsample_rate,
                self.head_dim,
                dtype=torch.float32,
                device=self.device,
            )
            self.rotary_sin = torch.zeros_like(self.rotary_cos)

        self.layer_weight_tuples: list[tuple[torch.Tensor | None, ...]] = [
            (
                lw.attn_norm_weight,
                lw.qkv_weight,
                lw.qkv_bias,
                extract_rms_norm_weight(layer.attn.q_norm),
                extract_rms_norm_weight(layer.attn.k_norm),
                lw.o_weight,
                lw.o_bias,
                lw.ffn_norm_weight,
                lw.fc1_weight,
                lw.fc1_bias,
                lw.fc2_weight,
                lw.fc2_bias,
            )
            for layer, lw in zip(layers, self.layer_weights, strict=True)
        ]
        self.enable_cuda_graph = enable_cuda_graph and self.device.type == "cuda"
        self.enable_compile = enable_compile and self.device.type == "cuda"
        self.enc_enter_fn = compile_kernel_piece(enc_enter_piece, self.enable_compile)
        self.enc_mid_fn = compile_kernel_piece(enc_mid_piece, self.enable_compile)
        self.enc_exit_fn = compile_kernel_piece(enc_exit_piece, self.enable_compile)
        self.fc2_padded_rows: dict[int, int] = {}
        self.graphs: dict[
            tuple[int, int], tuple[torch.cuda.CUDAGraph, torch.Tensor]
        ] = {}
        self.graph_pool: tuple[int, int] | None = None

    def resolve_fc2_rows(self, batch_bucket: int) -> int:
        cached = self.fc2_padded_rows.get(batch_bucket)
        if cached is None:
            first_lw = self.layer_weights[0]
            cached = compute_invariant_rows(
                first_lw.fc2_weight,
                first_lw.fc2_bias,
                self.out_downsample_rate,
                batch_bucket,
            )
            self.fc2_padded_rows[batch_bucket] = cached
        else:
            pass
        return cached

    def alloc_row(self) -> int | None:
        row_index = self.allocator.alloc()
        if row_index is not None:
            self.row_positions[row_index] = 0
            self.conv_tails[row_index].zero_()
        else:
            pass
        return row_index

    def release_row(self, row_index: int | None) -> None:
        self.allocator.release(row_index)

    def run_body(self, batch_bucket: int, length_bucket: int) -> torch.Tensor:
        device = self.device
        out_ds = self.out_downsample_rate
        positions = self.step_positions[:batch_bucket]
        participating = self.step_participating[:batch_bucket]
        query_offsets = torch.arange(out_ds, device=device)
        token_positions = positions[:, None] + query_offsets
        write_positions = torch.where(
            participating[:, None], token_positions, self.max_tokens + query_offsets
        )
        attn_mask = (
            torch.arange(length_bucket * out_ds, device=device)[None, None, :]
            <= token_positions[:, :, None]
        ).unsqueeze(1)
        row_arange = torch.arange(batch_bucket, device=device)[:, None]

        rotary_table_idx = torch.where(
            participating[:, None], token_positions, query_offsets
        )
        cos = self.rotary_cos[rotary_table_idx].unsqueeze(1)
        sin = self.rotary_sin[rotary_table_idx].unsqueeze(1)
        padded_rows = self.resolve_fc2_rows(batch_bucket)

        hidden_states, updated_tails, query, key, value = self.enc_enter_fn(
            self.step_latents[:batch_bucket],
            self.conv_tails[:batch_bucket],
            participating,
            self.ds_weight,
            self.ds_bias,
            self.conv_stride,
            self.conv_dilation,
            self.conv_groups,
            self.conv_left_padding,
            self.in_weight,
            self.in_bias,
            self.layer_weight_tuples[0],
            cos,
            sin,
            self.has_rotary,
            self.num_heads,
            self.head_dim,
        )
        self.conv_tails[:batch_bucket].copy_(updated_tails)

        for layer_index in range(self.num_layers):
            layer_k = self.key_cache[layer_index, :batch_bucket]
            layer_v = self.value_cache[layer_index, :batch_bucket]
            layer_k[row_arange, :, write_positions] = key.transpose(1, 2)
            layer_v[row_arange, :, write_positions] = value.transpose(1, 2)
            attn_output = F.scaled_dot_product_attention(
                query,
                layer_k[:, :, : length_bucket * out_ds],
                layer_v[:, :, : length_bucket * out_ds],
                attn_mask=attn_mask,
            )
            if layer_index + 1 < self.num_layers:
                hidden_states, query, key, value = self.enc_mid_fn(
                    hidden_states,
                    attn_output,
                    self.layer_weight_tuples[layer_index],
                    self.layer_weight_tuples[layer_index + 1],
                    cos,
                    sin,
                    self.has_rotary,
                    self.num_heads,
                    self.head_dim,
                    padded_rows,
                )
            else:
                return self.enc_exit_fn(
                    hidden_states,
                    attn_output,
                    self.layer_weight_tuples[layer_index],
                    self.out_weight,
                    self.out_bias,
                    padded_rows,
                )
        raise RuntimeError("BatchedPatchEncoder must have at least one layer")

    def capture_graph(
        self, batch_bucket: int, length_bucket: int
    ) -> tuple[torch.cuda.CUDAGraph, torch.Tensor]:
        saved_positions = self.step_positions[:batch_bucket].clone()
        saved_participating = self.step_participating[:batch_bucket].clone()
        self.step_participating[:batch_bucket].fill_(False)
        self.step_positions[:batch_bucket].zero_()
        side_stream = torch.cuda.Stream(self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                self.run_body(batch_bucket, length_bucket)
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        graph = torch.cuda.CUDAGraph()
        if self.graph_pool is None:
            self.graph_pool = torch.cuda.graph_pool_handle()
        else:
            pass
        with torch.cuda.graph(
            graph, pool=self.graph_pool, capture_error_mode="thread_local"
        ):
            output_buffer = self.run_body(batch_bucket, length_bucket)
        self.step_positions[:batch_bucket].copy_(saved_positions)
        self.step_participating[:batch_bucket].copy_(saved_participating)
        entry = (graph, output_buffer)
        self.graphs[(batch_bucket, length_bucket)] = entry
        return entry

    def capture_all(self) -> int:
        captured_count = 0
        if not self.enable_cuda_graph:
            return captured_count
        else:
            pass
        for batch_bucket in self.row_buckets:
            for length_bucket in self.length_buckets:
                if (batch_bucket, length_bucket) not in self.graphs:
                    self.capture_graph(batch_bucket, length_bucket)
                    captured_count += 1
                else:
                    pass
        return captured_count

    @torch.no_grad()
    def decode(self, requests: list[PatchEncodeRequest]) -> torch.Tensor:
        """Encode one denormalized latent patch per request into LLM embeddings [batch, 1, llm_hidden]."""
        row_indices = [request.row_index for request in requests]
        if len(set(row_indices)) != len(row_indices):
            raise ValueError("Duplicate PatchEncoder row_index in decode batch")
        else:
            pass
        batch_bucket = select_bucket(max(row_indices) + 1, self.row_buckets)
        positions = [0] * batch_bucket
        participating = [False] * batch_bucket
        for row_index in row_indices:
            if (
                self.row_positions[row_index] + self.out_downsample_rate
                > self.max_tokens
            ):
                raise RuntimeError(
                    f"PatchEncoder row {row_index} exceeded max_patches={self.max_patches}"
                )
            else:
                pass
            positions[row_index] = self.row_positions[row_index]
            participating[row_index] = True

        max_patches_needed = max(
            (
                positions[row_index]
                + self.out_downsample_rate
                + self.out_downsample_rate
                - 1
            )
            // self.out_downsample_rate
            for row_index in row_indices
        )
        length_bucket = select_bucket(max_patches_needed, self.length_buckets)
        row_tensor = torch.tensor(row_indices, dtype=torch.long, device=self.device)
        stacked_patches = torch.cat(
            [
                request.latent_patch.reshape(1, self.patch_size, self.latent_dim)
                for request in requests
            ],
            dim=0,
        ).to(device=self.device, dtype=self.dtype)
        self.step_latents.index_copy_(0, row_tensor, stacked_patches)
        self.step_positions[:batch_bucket].copy_(
            torch.tensor(positions, dtype=torch.long), non_blocking=True
        )
        self.step_participating[:batch_bucket].copy_(
            torch.tensor(participating, dtype=torch.bool), non_blocking=True
        )
        if self.enable_cuda_graph:
            cached = self.graphs.get((batch_bucket, length_bucket))
            if cached is None:
                graph, output_buffer = self.capture_graph(batch_bucket, length_bucket)
            else:
                graph, output_buffer = cached
            graph.replay()
            result = output_buffer.index_select(0, row_tensor).clone()
        else:
            output_buffer = self.run_body(batch_bucket, length_bucket)
            result = output_buffer.index_select(0, row_tensor).clone()
        for row_index in row_indices:
            self.row_positions[row_index] += self.out_downsample_rate
        return result

    def row_cache_bytes(self) -> int:
        elements_per_row = (
            2
            * self.num_layers
            * self.num_heads
            * (self.max_tokens + self.out_downsample_rate)
            * self.head_dim
        )
        return elements_per_row * self.key_cache.element_size()


def load_dots_core_weights(
    core_weights_path: Path,
    *,
    llm_model: DotsQwen2Model,
    projections: DotsCoreProjections,
    patch_encoder: PatchEncoderModel,
    dit_model: DiTModel,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Load dots core safetensors (released or merged talker weights) strictly into native modules."""
    raw_state = load_file(str(core_weights_path), device="cpu")
    llm_state: dict[str, torch.Tensor] = {}
    proj_state: dict[str, torch.Tensor] = {}
    patch_state: dict[str, torch.Tensor] = {}
    dit_state: dict[str, torch.Tensor] = {}
    projection_prefixes = (
        "hidden_proj.",
        "latent_proj.",
        "coordinate_proj.",
        "xvec_proj.",
        "eos_proj.",
    )
    for key, tensor in raw_state.items():
        if key.startswith("llm.model."):
            llm_state[key[len("llm.model.") :]] = tensor
        elif key == "llm.lm_head.weight":
            continue
        elif key.startswith(projection_prefixes):
            proj_state[key] = tensor
        elif key.startswith("patch_encoder."):
            patch_state[key[len("patch_encoder.") :]] = tensor
        elif key.startswith("velocity_field_predictor."):
            dit_state[key[len("velocity_field_predictor.") :]] = tensor
        else:
            raise ValueError(f"Unexpected dots core weight key: {key}")

    target_vocab_size = llm_model.embed_tokens.num_embeddings
    embed_weight = llm_state["embed_tokens.weight"]
    if embed_weight.shape[0] < target_vocab_size:
        extra_rows = target_vocab_size - embed_weight.shape[0]
        padding = torch.zeros(
            extra_rows, embed_weight.shape[1], dtype=embed_weight.dtype
        )
        llm_state["embed_tokens.weight"] = torch.cat([embed_weight, padding], dim=0)
    elif embed_weight.shape[0] > target_vocab_size:
        raise ValueError(
            f"Checkpoint vocab {embed_weight.shape[0]} exceeds model vocab {target_vocab_size}"
        )
    else:
        pass

    llm_model.load_state_dict(llm_state, strict=True, assign=True)
    projections.load_state_dict(proj_state, strict=True, assign=True)
    patch_encoder.load_state_dict(patch_state, strict=True, assign=True)
    dit_model.load_state_dict(dit_state, strict=True, assign=True)

    llm_model.to(device=device, dtype=dtype).eval()
    projections.to(device=device, dtype=dtype).eval()
    patch_encoder.to(device=device, dtype=dtype).eval()
    dit_model.to(device=device, dtype=dtype).eval()
