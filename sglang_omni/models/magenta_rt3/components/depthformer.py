# SPDX-License-Identifier: Apache-2.0
# Adapted from magenta/magenta-realtime, Copyright 2026 Google LLC (Apache-2.0).
"""The Magenta RealTime 3 streaming encoder-decoder language model, one frame per step.

Per 40 ms frame the encoder reads the input track's audio codes with the stream's
style, role and guidance tokens; the temporal decoder reads the previous output frame
and attends to the encoder; the depth decoder spells out the frame's output codes one
codebook at a time. All per-stream state lives in preallocated tensors updated in
place, so a frame step can be recorded as one device graph.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional

from sglang_omni.models.magenta_rt3.architecture import (
    DEFAULT_SAMPLING_SEED,
    MASKED_TOKEN,
    MagentaRT3Config,
)
from sglang_omni.models.magenta_rt3.components.transformer import (
    AttentionCache,
    RotaryAngles,
    TransformerLayer,
    apply_rotary,
    layer_norm,
    rotary_angles,
    rotary_timescale,
)
from sglang_omni.models.magenta_rt3.components.weights import (
    arrange_checkpoint_tensor,
    checkpoint_weight_targets,
)

HASH_MASK = 0xFFFFFFFF
UNIFORM_STEP = 2.0**-24


@dataclass(kw_only=True)
class DepthCache:
    """Per-step scratch cache for the depth decoder, [layers, batch, heads, codebooks, head_dimension], rewritten every frame."""

    keys: torch.Tensor
    values: torch.Tensor


@dataclass(kw_only=True)
class MagentaRT3StreamState:
    """Preallocated state of independent streams, one batch row each.

    Window caches are [layers, rows, heads, attention_past_frames + 1, head_dimension] rings indexed by frame_index modulo the slot count. forced_codes (-1 leaves a codebook to the sampler) and output_codes hold per-frame forcing and sampled codes; sampling_seed keys the stream's sampling noise together with frame_index.
    """

    encoder_keys: torch.Tensor
    encoder_values: torch.Tensor
    temporal_keys: torch.Tensor
    temporal_values: torch.Tensor
    cross_keys: torch.Tensor
    cross_values: torch.Tensor
    frame_index: torch.Tensor
    previous_tokens: torch.Tensor
    style_embedding: torch.Tensor
    conditioning_embedding_sum: torch.Tensor
    temperature: torch.Tensor
    top_k: torch.Tensor
    distance_alpha: torch.Tensor
    sampling_seed: torch.Tensor
    forced_codes: torch.Tensor
    output_codes: torch.Tensor

    def select_rows(self, row_indices: torch.Tensor) -> MagentaRT3StreamState:
        """A copy of the streams at row_indices, in that order."""
        selected: dict[str, torch.Tensor] = {}
        for field in fields(self):
            tensor = getattr(self, field.name)
            row_dimension = 1 if field.name.endswith(("_keys", "_values")) else 0
            selected[field.name] = tensor.index_select(row_dimension, row_indices)
        return MagentaRT3StreamState(**selected)


def multiply_low_32(values: torch.Tensor, constant: int) -> torch.Tensor:
    """(values * constant) mod 2**32 for int64 values below 2**32, without overflowing int64."""
    low_half = constant & 0xFFFF
    high_half = constant >> 16
    return (values * low_half + (((values * high_half) & 0xFFFF) << 16)) & HASH_MASK


def mix_32(values: torch.Tensor) -> torch.Tensor:
    """The lowbias32 integer finalizer on int64 values below 2**32."""
    values = values ^ (values >> 16)
    values = multiply_low_32(values, 0x7FEB352D)
    values = values ^ (values >> 15)
    values = multiply_low_32(values, 0x846CA68B)
    return values ^ (values >> 16)


def frame_noise_keys(
    sampling_seed: torch.Tensor, frame_index: torch.Tensor
) -> torch.Tensor:
    """One 32-bit key per stream for this frame's draws, from its seed and frame index alone."""
    keys = mix_32((sampling_seed >> 32) & HASH_MASK)
    keys = mix_32(keys ^ (sampling_seed & HASH_MASK))
    keys = mix_32(keys ^ ((frame_index >> 32) & HASH_MASK))
    return mix_32(keys ^ (frame_index & HASH_MASK))


def sample_codes(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    noise_keys: torch.Tensor,
    vocabulary_hashes: torch.Tensor,
) -> torch.Tensor:
    """Gumbel-max draw from the top_k logits of each row; ties at the k-th logit stay in.

    A row's Gumbel noise hashes its frame key with each vocabulary entry, so a
    draw reads no generator state and does not depend on the other rows.
    """
    sorted_logits = logits.sort(dim=-1, descending=True).values
    kth_index = top_k.clamp(1, logits.shape[-1]) - 1
    kth_logits = sorted_logits.gather(-1, kth_index[:, None])
    filtered = logits.masked_fill(logits < kth_logits, float("-inf"))
    hashes = mix_32(noise_keys[:, None] ^ vocabulary_hashes)
    # Note (Junnan Li): The top 24 bits fill a float32 mantissa exactly; the half step keeps the uniform off 0 and 1.
    uniform = ((hashes >> 8).float() + 0.5) * UNIFORM_STEP
    gumbel_noise = -torch.log(-torch.log(uniform))
    return (filtered + gumbel_noise * temperature[:, None]).argmax(dim=-1)


class MagentaRT3LanguageModel(nn.Module):
    def __init__(
        self, config: MagentaRT3Config, *, dtype: torch.dtype, device: torch.device
    ) -> None:
        super().__init__()
        self.config = config
        self.dtype = dtype
        model_dimension = config.model_dimension

        def weight(*shape: int) -> nn.Parameter:
            return nn.Parameter(
                torch.empty(*shape, dtype=dtype, device=device), requires_grad=False
            )

        def layers(count: int, depth: bool, cross: bool) -> nn.ModuleList:
            return nn.ModuleList(
                TransformerLayer(
                    model_dimension=(
                        config.depth_model_dimension if depth else model_dimension
                    ),
                    num_heads=config.depth_num_heads if depth else config.num_heads,
                    head_dimension=(
                        config.depth_head_dimension if depth else config.head_dimension
                    ),
                    ffn_dimension=(
                        config.depth_ffn_dimension if depth else config.ffn_dimension
                    ),
                    epsilon=config.norm_epsilon,
                    has_sink_scalars=not depth,
                    has_cross_attention=cross,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(count)
            )

        self.style_embedding = weight(
            config.style_tokens * config.style_codebook_rows,
            config.style_embedding_dimension,
        )
        self.style_projection_weight = weight(
            model_dimension, config.style_embedding_dimension
        )
        self.regular_embedding = weight(config.regular_embedding_rows, model_dimension)
        self.encoder_layers = layers(config.encoder_layers, depth=False, cross=False)
        self.encoder_norm_scale = weight(model_dimension)
        self.encoder_norm_bias = weight(model_dimension)
        self.output_embedding = weight(config.vocabulary_size, model_dimension)
        self.temporal_layers = layers(config.temporal_layers, depth=False, cross=True)
        # Note (Junnan Li): Every temporal layer's cross keys and values come from the same encoder frame: one projection.
        self.temporal_cross_key_value_weight = weight(
            config.temporal_layers * 2 * config.num_heads * config.head_dimension,
            model_dimension,
        )
        self.depth_input_weight = weight(config.depth_model_dimension, model_dimension)
        self.depth_layers = layers(config.depth_layers, depth=True, cross=False)
        self.depth_norm_scale = weight(config.depth_model_dimension)
        self.depth_norm_bias = weight(config.depth_model_dimension)
        self.logits_weight = weight(
            config.vocabulary_size, config.depth_model_dimension
        )
        self.logits_bias = weight(config.vocabulary_size)

        def buffer(name: str, tensor: torch.Tensor) -> None:
            self.register_buffer(name, tensor.to(device), persistent=False)

        channel_rows = torch.tensor(config.regular_channel_rows, dtype=torch.long)
        buffer("regular_channel_offsets", torch.cumsum(channel_rows, 0) - channel_rows)
        buffer(
            "style_level_offsets",
            torch.arange(config.style_tokens) * config.style_codebook_rows,
        )
        buffer("window_slots", torch.arange(config.attention_past_frames + 1))
        buffer(
            "vocabulary_hashes",
            mix_32(
                torch.arange(config.output_codebooks * config.codebook_size).view(
                    config.output_codebooks, config.codebook_size
                )
            ),
        )
        buffer(
            "rotary_timescale",
            rotary_timescale(config.head_dimension, config.rope_max_wavelength),
        )
        depth_angles = rotary_angles(
            torch.arange(config.output_codebooks),
            rotary_timescale(config.depth_head_dimension, config.rope_max_wavelength),
        )
        buffer("depth_rotary_cos", depth_angles.cos[:, None])
        buffer("depth_rotary_sin", depth_angles.sin[:, None])
        buffer(
            "depth_slot_valid",
            torch.ones(
                config.output_codebooks, config.output_codebooks, dtype=torch.bool
            )
            .tril()
            .view(config.output_codebooks, 1, 1, 1, config.output_codebooks),
        )
        buffer(
            "depth_write_slots",
            torch.arange(config.output_codebooks, dtype=torch.long).unsqueeze(1),
        )
        # Note (Junnan Li): The reference rounds the embedding scale to the compute dtype before multiplying.
        buffer(
            "output_embedding_scale",
            torch.tensor(math.sqrt(model_dimension), dtype=dtype),
        )
        guidance_ranges = config.guidance_ranges
        buffer(
            "guidance_minimum_scales",
            torch.tensor([guidance.minimum_scale for guidance in guidance_ranges]),
        )
        buffer(
            "guidance_scale_steps",
            torch.tensor([guidance.scale_step for guidance in guidance_ranges]),
        )
        buffer(
            "guidance_largest_tokens",
            torch.tensor(
                [float(guidance.largest_token) for guidance in guidance_ranges]
            ),
        )
        # Note (Junnan Li): A draw is about forty tiny integer and float kernels per codebook; fused it is a handful.
        self.sample_codes = (
            torch.compile(sample_codes) if device.type == "cuda" else sample_codes
        )

    @torch.no_grad()
    def load_checkpoint(self, checkpoint_path: Path) -> None:
        """Copy the language-model tensors of the original checkpoint into this model's dtype."""
        parameters = dict(self.named_parameters())
        covered_rows = dict.fromkeys(parameters, 0)
        with safe_open(
            str(checkpoint_path), framework="pt", device="cpu"
        ) as checkpoint:
            for name, target in checkpoint_weight_targets(self.config).items():
                parameter = parameters[target.parameter_name]
                first_row, last_row = target.rows or (0, parameter.shape[0])
                tensor = arrange_checkpoint_tensor(
                    checkpoint.get_tensor(name), target.layout
                )
                parameter[first_row:last_row].copy_(tensor)
                covered_rows[target.parameter_name] += last_row - first_row
        uncovered = [
            name
            for name, parameter in parameters.items()
            if covered_rows[name] != parameter.shape[0]
        ]
        assert not uncovered, uncovered

    def allocate_depth_cache(self, batch_size: int) -> DepthCache:
        """Scratch cache for one batch_size frame step of the depth decoder."""
        config = self.config
        device = self.logits_weight.device
        shape = (
            config.depth_layers,
            batch_size,
            config.depth_num_heads,
            config.output_codebooks,
            config.depth_head_dimension,
        )
        return DepthCache(
            keys=torch.zeros(shape, dtype=self.dtype, device=device),
            values=torch.zeros(shape, dtype=self.dtype, device=device),
        )

    def allocate_state(self, batch_size: int) -> MagentaRT3StreamState:
        """State for batch_size streams, each reset with masked style and role."""
        config = self.config
        device = self.logits_weight.device
        window_slots = config.attention_past_frames + 1

        def window_cache(layer_count: int) -> torch.Tensor:
            shape = (
                layer_count,
                batch_size,
                config.num_heads,
                window_slots,
                config.head_dimension,
            )
            return torch.zeros(shape, dtype=self.dtype, device=device)

        def per_stream(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(batch_size, *shape, dtype=dtype, device=device)

        state = MagentaRT3StreamState(
            encoder_keys=window_cache(config.encoder_layers),
            encoder_values=window_cache(config.encoder_layers),
            temporal_keys=window_cache(config.temporal_layers),
            temporal_values=window_cache(config.temporal_layers),
            cross_keys=window_cache(config.temporal_layers),
            cross_values=window_cache(config.temporal_layers),
            frame_index=per_stream(dtype=torch.long),
            previous_tokens=per_stream(config.output_codebooks, dtype=torch.long),
            style_embedding=per_stream(config.model_dimension, dtype=self.dtype),
            conditioning_embedding_sum=per_stream(
                config.model_dimension, dtype=torch.float32
            ),
            temperature=per_stream(dtype=torch.float32),
            top_k=per_stream(dtype=torch.long),
            distance_alpha=per_stream(dtype=torch.float32),
            sampling_seed=per_stream(dtype=torch.long),
            forced_codes=per_stream(config.output_codebooks, dtype=torch.long),
            output_codes=per_stream(config.output_codebooks, dtype=torch.long),
        )
        rows = torch.arange(batch_size, device=device)
        self.reset_streams(state, rows)
        self.configure_streams(
            state,
            rows,
            style_tokens=torch.full(
                (batch_size, config.style_tokens), MASKED_TOKEN, device=device
            ),
            role=torch.full((batch_size,), MASKED_TOKEN, device=device),
            guidance_scales=torch.tensor(
                [
                    config.style_guidance_scale,
                    config.audio_guidance_scale,
                    config.role_guidance_scale,
                ],
                device=device,
            ).expand(batch_size, -1),
            temperature=torch.full((batch_size,), config.temperature, device=device),
            top_k=torch.full((batch_size,), config.top_k, device=device),
            distance_alpha=torch.full(
                (batch_size,), config.distance_weighting_alpha, device=device
            ),
            sampling_seed=torch.full(
                (batch_size,), DEFAULT_SAMPLING_SEED, device=device
            ),
        )
        return state

    @torch.inference_mode()
    def reset_streams(self, state: MagentaRT3StreamState, rows: torch.Tensor) -> None:
        """Start rows over at frame 0; cache slots are masked by frame_index, not cleared."""
        state.frame_index[rows] = 0
        state.previous_tokens[rows] = self.config.start_token
        state.forced_codes[rows] = MASKED_TOKEN

    @torch.inference_mode()
    def configure_streams(
        self,
        state: MagentaRT3StreamState,
        rows: torch.Tensor,
        *,
        style_tokens: torch.Tensor,
        role: torch.Tensor,
        guidance_scales: torch.Tensor,
        temperature: torch.Tensor,
        top_k: torch.Tensor,
        distance_alpha: torch.Tensor,
        sampling_seed: torch.Tensor,
    ) -> None:
        """Set the per-stream controls that stay fixed across frames.

        style_tokens are [rows, style_tokens] MusicCoCa codes, role an index into
        ROLE_NAMES, both -1 when masked; guidance_scales are [rows, 3] style, audio
        and role scales, binned to tokens here. The style branch and the role and
        guidance part of the encoder embedding are computed once here.
        """
        config = self.config
        style_rows = (
            self.style_level_offsets + style_tokens + config.dropout_token_offset
        )
        style_sum = self.style_embedding[style_rows].float().sum(dim=1).to(self.dtype)
        state.style_embedding[rows] = functional.linear(
            style_sum, self.style_projection_weight
        )

        clamped_scales = torch.minimum(
            torch.maximum(guidance_scales.float(), self.guidance_minimum_scales),
            self.guidance_minimum_scales
            + self.guidance_scale_steps * self.guidance_largest_tokens,
        )
        guidance_tokens = torch.round(
            (clamped_scales - self.guidance_minimum_scales) / self.guidance_scale_steps
        )
        guidance_tokens = torch.minimum(
            guidance_tokens.clamp(min=0), self.guidance_largest_tokens
        ).long()
        conditioning_rows = self.regular_channel_offsets[
            config.input_audio_codebooks :
        ] + torch.cat(
            (
                role[:, None] + config.dropout_token_offset,
                guidance_tokens + config.guidance_token_offset,
            ),
            dim=1,
        )
        state.conditioning_embedding_sum[rows] = (
            self.regular_embedding[conditioning_rows].float().sum(dim=1)
        )
        state.temperature[rows] = temperature.float()
        state.top_k[rows] = top_k.long()
        state.distance_alpha[rows] = distance_alpha.float()
        state.sampling_seed[rows] = sampling_seed.long()

    @torch.inference_mode()
    def step(
        self,
        state: MagentaRT3StreamState,
        row_indices: torch.Tensor,
        audio_codes: torch.Tensor,
        depth_cache: DepthCache,
    ) -> torch.Tensor:
        """Generate one output frame for row_indices from audio_codes, updating only their live KV slots and per-stream state; no host sync."""
        config = self.config
        batch_size = row_indices.shape[0]
        slot_count = self.window_slots.shape[0]
        frame_index = state.frame_index.index_select(0, row_indices)
        previous_tokens = state.previous_tokens.index_select(0, row_indices)
        style_embedding = state.style_embedding.index_select(0, row_indices)
        conditioning_embedding_sum = state.conditioning_embedding_sum.index_select(
            0, row_indices
        )
        temperature = state.temperature.index_select(0, row_indices)
        top_k = state.top_k.index_select(0, row_indices)
        distance_alpha = state.distance_alpha.index_select(0, row_indices)
        sampling_seed = state.sampling_seed.index_select(0, row_indices)
        forced_codes = state.forced_codes.index_select(0, row_indices)

        write_slots = torch.remainder(frame_index, slot_count)
        slot_distances = torch.remainder(
            frame_index[:, None] - self.window_slots, slot_count
        )
        key_valid = (slot_distances <= frame_index[:, None])[:, None, None, :]
        angles = rotary_angles(frame_index, self.rotary_timescale)
        distance_weights = 1.0 - torch.clamp(
            config.distance_weighting_rate
            - torch.pow(distance_alpha[:, None], slot_distances.float()),
            min=0.0,
        )
        distance_weights = distance_weights[:, None, None, :]

        audio_rows = (
            self.regular_channel_offsets[: config.input_audio_codebooks]
            + audio_codes
            + config.dropout_token_offset
        )
        audio_sum = self.regular_embedding[audio_rows].float().sum(dim=1)
        regular_branch = (audio_sum + conditioning_embedding_sum) / (
            config.regular_channels
        )
        hidden_states = (
            (style_embedding.float() + regular_branch.to(self.dtype).float()) / 2
        ).to(self.dtype)
        for layer_index, layer in enumerate(self.encoder_layers):
            hidden_states = layer(
                hidden_states,
                angles=angles,
                self_attention_cache=AttentionCache(
                    keys=state.encoder_keys[layer_index],
                    values=state.encoder_values[layer_index],
                    write_slots=write_slots,
                    key_valid=key_valid,
                    row_indices=row_indices,
                ),
            )
        encoded = layer_norm(
            hidden_states,
            self.encoder_norm_scale,
            self.encoder_norm_bias,
            config.norm_epsilon,
        )

        cross_keys, cross_values = (
            functional.linear(encoded, self.temporal_cross_key_value_weight)
            .view(
                batch_size,
                config.temporal_layers,
                2,
                config.num_heads,
                1,
                config.head_dimension,
            )
            .unbind(2)
        )
        cross_keys = apply_rotary(
            cross_keys, RotaryAngles(cos=angles.cos[:, None], sin=angles.sin[:, None])
        )
        state.cross_keys[:, row_indices, :, write_slots] = cross_keys.squeeze(3)
        state.cross_values[:, row_indices, :, write_slots] = cross_values.squeeze(3)

        embedded_frame = (
            self.output_embedding[previous_tokens] * self.output_embedding_scale
        )
        hidden_states = embedded_frame.float().mean(dim=1).to(self.dtype)
        for layer_index, layer in enumerate(self.temporal_layers):
            hidden_states = layer(
                hidden_states,
                angles=angles,
                self_attention_cache=AttentionCache(
                    keys=state.temporal_keys[layer_index],
                    values=state.temporal_values[layer_index],
                    write_slots=write_slots,
                    key_valid=key_valid,
                    row_indices=row_indices,
                ),
                distance_weights=distance_weights,
                cross_attention_cache=AttentionCache(
                    keys=state.cross_keys[layer_index],
                    values=state.cross_values[layer_index],
                    write_slots=write_slots,
                    key_valid=key_valid,
                    row_indices=row_indices,
                ),
            )

        depth_inputs = functional.linear(hidden_states, self.depth_input_weight)
        noise_keys = frame_noise_keys(sampling_seed, frame_index)
        output_codes = torch.empty(
            (batch_size, config.output_codebooks),
            dtype=torch.long,
            device=row_indices.device,
        )
        for level in range(config.output_codebooks):
            depth_angles = RotaryAngles(
                cos=self.depth_rotary_cos[level], sin=self.depth_rotary_sin[level]
            )
            depth_write_slots = self.depth_write_slots[level].expand(batch_size)
            hidden_states = depth_inputs
            for layer_index, layer in enumerate(self.depth_layers):
                hidden_states = layer(
                    hidden_states,
                    angles=depth_angles,
                    self_attention_cache=AttentionCache(
                        keys=depth_cache.keys[layer_index],
                        values=depth_cache.values[layer_index],
                        write_slots=depth_write_slots,
                        key_valid=self.depth_slot_valid[level],
                    ),
                )
            hidden_states = layer_norm(
                hidden_states,
                self.depth_norm_scale,
                self.depth_norm_bias,
                config.norm_epsilon,
            )
            # Note (Junnan Li): Each codebook samples only its own window of the vocabulary.
            first_row = config.reserved_tokens + level * config.codebook_size
            last_row = first_row + config.codebook_size
            logits = functional.linear(
                hidden_states,
                self.logits_weight[first_row:last_row],
                self.logits_bias[first_row:last_row],
            )
            logits = (
                torch.tanh(logits / config.logit_soft_cap) * config.logit_soft_cap
            ).float()
            sampled_codes = self.sample_codes(
                logits,
                temperature,
                top_k,
                noise_keys,
                self.vocabulary_hashes[level],
            )
            level_forced_codes = forced_codes[:, level]
            codes = torch.where(
                level_forced_codes >= 0, level_forced_codes, sampled_codes
            )
            output_codes[:, level] = codes
            tokens = codes + first_row
            previous_tokens[:, level] = tokens
            if level + 1 < config.output_codebooks:
                depth_inputs = functional.linear(
                    self.output_embedding[tokens] * self.output_embedding_scale,
                    self.depth_input_weight,
                )
            else:
                pass
        state.output_codes.index_copy_(0, row_indices, output_codes)
        state.previous_tokens.index_copy_(0, row_indices, previous_tokens)
        state.frame_index.index_copy_(0, row_indices, frame_index + 1)
        return output_codes


__all__ = [
    "DepthCache",
    "MagentaRT3LanguageModel",
    "MagentaRT3StreamState",
    "frame_noise_keys",
    "mix_32",
    "sample_codes",
]
