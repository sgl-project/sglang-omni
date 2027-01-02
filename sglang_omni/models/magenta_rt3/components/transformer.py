# SPDX-License-Identifier: Apache-2.0
# Adapted from magenta/magenta-realtime, Copyright 2026 Google LLC (Apache-2.0).
"""One-frame transformer layer shared by the encoder, temporal decoder and depth decoder.

Every attention reads a preallocated key/value cache that the layer writes in place,
so a frame step has static shapes. Norm statistics, softmax and rotary angles run in
float32; activations and caches stay in the parameter dtype.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional


@dataclass(kw_only=True)
class AttentionCache:
    """One layer's cache, [rows, heads, slots, head_dimension]; when row_indices is set, the step reads and writes only those rows."""

    keys: torch.Tensor
    values: torch.Tensor
    write_slots: torch.Tensor
    key_valid: torch.Tensor
    row_indices: torch.Tensor | None = None


@dataclass(kw_only=True)
class RotaryAngles:
    """cos and sin of the frame position, [batch or 1, 1, 1, head_dimension / 2] float32."""

    cos: torch.Tensor
    sin: torch.Tensor


def rotary_timescale(head_dimension: int, max_wavelength: float) -> torch.Tensor:
    exponents = 2.0 * torch.arange(head_dimension // 2, dtype=torch.float32)
    return torch.pow(max_wavelength, exponents / head_dimension)


def rotary_angles(positions: torch.Tensor, timescale: torch.Tensor) -> RotaryAngles:
    radians = positions.float()[:, None, None, None] / timescale
    return RotaryAngles(cos=torch.cos(radians), sin=torch.sin(radians))


def apply_rotary(states: torch.Tensor, angles: RotaryAngles) -> torch.Tensor:
    first_half, second_half = states.float().chunk(2, dim=-1)
    rotated = torch.cat(
        (
            first_half * angles.cos - second_half * angles.sin,
            second_half * angles.cos + first_half * angles.sin,
        ),
        dim=-1,
    )
    return rotated.to(states.dtype)


def rms_norm(
    hidden_states: torch.Tensor, scale: torch.Tensor, epsilon: float
) -> torch.Tensor:
    # Note (Junnan Li): the fused norm accumulates in float32 and rounds its output to the input dtype before the scale, as the reference does.
    return (
        functional.rms_norm(hidden_states, (hidden_states.shape[-1],), eps=epsilon)
        * scale
    )


def layer_norm(
    hidden_states: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    normalized = functional.layer_norm(
        hidden_states, (hidden_states.shape[-1],), eps=epsilon
    )
    return normalized * scale + bias


def attend(
    queries: torch.Tensor,
    cache_keys: torch.Tensor,
    cache_values: torch.Tensor,
    key_valid: torch.Tensor,
    sink_scalars: torch.Tensor | None,
    distance_weights: torch.Tensor | None,
) -> torch.Tensor:
    """Scaled queries [B, H, 1, D] over cache slots; returns the context [B, H, 1, D].

    A sink scalar is one extra softmax logit per head whose value vector is zero, so it
    only absorbs probability. distance_weights multiplies the probabilities after the
    softmax without renormalizing, with the context accumulated in float32.
    """
    logits = torch.where(
        key_valid, torch.matmul(queries, cache_keys.transpose(-1, -2)), float("-inf")
    )
    if sink_scalars is not None:
        sink_logits = sink_scalars.view(1, -1, 1, 1).expand(
            logits.shape[0], -1, logits.shape[2], 1
        )
        # Note (Junnan Li): concatenating the float32 sinks promotes the logits to float32 exactly.
        probabilities = torch.softmax(torch.cat((sink_logits, logits), dim=-1), -1)
        probabilities = probabilities[..., 1:]
    else:
        probabilities = torch.softmax(logits, dim=-1, dtype=torch.float32)
    probabilities = probabilities.to(cache_values.dtype)
    if distance_weights is not None:
        context = torch.matmul(probabilities * distance_weights, cache_values.float())
        return context.to(cache_values.dtype)
    else:
        return torch.matmul(probabilities, cache_values)


class TransformerLayer(nn.Module):
    """Pre- and post-RMSNorm residual blocks: self-attention, optional cross-attention, GELU FFN."""

    def __init__(
        self,
        *,
        model_dimension: int,
        num_heads: int,
        head_dimension: int,
        ffn_dimension: int,
        epsilon: float,
        has_sink_scalars: bool,
        has_cross_attention: bool,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dimension = head_dimension
        self.epsilon = epsilon
        attention_width = num_heads * head_dimension

        def weight(*shape: int) -> nn.Parameter:
            return nn.Parameter(
                torch.empty(*shape, dtype=dtype, device=device), requires_grad=False
            )

        def sinks() -> nn.Parameter | None:
            # Note (Junnan Li): The sink logits join the float32 softmax unrounded.
            return (
                nn.Parameter(
                    torch.empty(num_heads, dtype=torch.float32, device=device),
                    requires_grad=False,
                )
                if has_sink_scalars
                else None
            )

        self.self_attention_pre_norm = weight(model_dimension)
        self.query_key_value_weight = weight(3 * attention_width, model_dimension)
        self.self_attention_sink_scalars = sinks()
        self.self_attention_output_weight = weight(model_dimension, attention_width)
        self.self_attention_post_norm = weight(model_dimension)
        if has_cross_attention:
            self.cross_attention_pre_norm = weight(model_dimension)
            self.cross_attention_query_weight = weight(attention_width, model_dimension)
            self.cross_attention_sink_scalars = sinks()
            self.cross_attention_output_weight = weight(
                model_dimension, attention_width
            )
            self.cross_attention_post_norm = weight(model_dimension)
        else:
            pass
        self.ffn_pre_norm = weight(model_dimension)
        self.ffn_input_weight = weight(ffn_dimension, model_dimension)
        self.ffn_input_bias = weight(ffn_dimension)
        self.ffn_output_weight = weight(model_dimension, ffn_dimension)
        self.ffn_output_bias = weight(model_dimension)
        self.ffn_post_norm = weight(model_dimension)
        self.register_buffer(
            "query_scale",
            torch.tensor(head_dimension**-0.5, dtype=dtype, device=device),
            persistent=False,
        )
        if device.type == "cuda":
            # Note (Junnan Li): a one-row layer is dozens of tiny kernels; fused, it costs a third as much inside the frame graph.
            self.compile()
        else:
            pass

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        angles: RotaryAngles,
        self_attention_cache: AttentionCache,
        distance_weights: torch.Tensor | None = None,
        cross_attention_cache: AttentionCache | None = None,
    ) -> torch.Tensor:
        """One frame [B, D] -> [B, D]; the cross-attention cache already holds this frame's keys."""
        batch_size = hidden_states.shape[0]
        heads_shape = (batch_size, self.num_heads, 1, self.head_dimension)

        normed = rms_norm(hidden_states, self.self_attention_pre_norm, self.epsilon)
        query_key_value = functional.linear(normed, self.query_key_value_weight).view(
            batch_size, 3, self.num_heads, 1, self.head_dimension
        )
        queries, keys = apply_rotary(
            query_key_value[:, :2],
            RotaryAngles(cos=angles.cos.unsqueeze(1), sin=angles.sin.unsqueeze(1)),
        ).unbind(1)
        queries = queries * self.query_scale
        values = query_key_value[:, 2]
        if self_attention_cache.row_indices is None:
            slot_index = self_attention_cache.write_slots.view(
                batch_size, 1, 1, 1
            ).expand(heads_shape)
            self_attention_cache.keys.scatter_(2, slot_index, keys)
            self_attention_cache.values.scatter_(2, slot_index, values)
            cache_keys = self_attention_cache.keys
            cache_values = self_attention_cache.values
        else:
            row_indices = self_attention_cache.row_indices
            self_attention_cache.keys[
                row_indices, :, self_attention_cache.write_slots
            ] = keys.squeeze(2)
            self_attention_cache.values[
                row_indices, :, self_attention_cache.write_slots
            ] = values.squeeze(2)
            cache_keys = self_attention_cache.keys.index_select(0, row_indices)
            cache_values = self_attention_cache.values.index_select(0, row_indices)
        context = attend(
            queries,
            cache_keys,
            cache_values,
            self_attention_cache.key_valid,
            self.self_attention_sink_scalars,
            distance_weights,
        )
        attention_output = functional.linear(
            context.reshape(batch_size, -1), self.self_attention_output_weight
        )
        hidden_states = hidden_states + rms_norm(
            attention_output, self.self_attention_post_norm, self.epsilon
        )

        if cross_attention_cache is not None:
            normed = rms_norm(
                hidden_states, self.cross_attention_pre_norm, self.epsilon
            )
            queries = functional.linear(normed, self.cross_attention_query_weight)
            queries = apply_rotary(queries.view(heads_shape), angles) * self.query_scale
            if cross_attention_cache.row_indices is None:
                cross_keys = cross_attention_cache.keys
                cross_values = cross_attention_cache.values
            else:
                cross_keys = cross_attention_cache.keys.index_select(
                    0, cross_attention_cache.row_indices
                )
                cross_values = cross_attention_cache.values.index_select(
                    0, cross_attention_cache.row_indices
                )
            context = attend(
                queries,
                cross_keys,
                cross_values,
                cross_attention_cache.key_valid,
                self.cross_attention_sink_scalars,
                None,
            )
            attention_output = functional.linear(
                context.reshape(batch_size, -1), self.cross_attention_output_weight
            )
            hidden_states = hidden_states + rms_norm(
                attention_output, self.cross_attention_post_norm, self.epsilon
            )
        else:
            pass

        normed = rms_norm(hidden_states, self.ffn_pre_norm, self.epsilon)
        ffn_hidden = functional.gelu(
            functional.linear(normed, self.ffn_input_weight, self.ffn_input_bias),
            approximate="tanh",
        )
        ffn_output = functional.linear(
            ffn_hidden, self.ffn_output_weight, self.ffn_output_bias
        )
        return hidden_states + rms_norm(ffn_output, self.ffn_post_norm, self.epsilon)


__all__ = [
    "AttentionCache",
    "RotaryAngles",
    "TransformerLayer",
    "apply_rotary",
    "attend",
    "layer_norm",
    "rms_norm",
    "rotary_angles",
    "rotary_timescale",
]
