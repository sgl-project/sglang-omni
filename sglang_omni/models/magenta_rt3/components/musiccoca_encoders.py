# SPDX-License-Identifier: Apache-2.0
# Adapted from magenta/magenta-realtime, Copyright 2026 Google LLC (Apache-2.0).
"""MusicCoCa text and audio towers: pre-norm transformers with capped attention logits and attention pooling."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch
from torch import nn
from torch.nn import functional

from sglang_omni.models.magenta_rt3.components.musiccoca_loader import ConstantSequence
from sglang_omni.models.magenta_rt3.components.transformer import layer_norm

EMBEDDING_DIM = 768
MAX_TEXT_TOKENS = 128
VOCABULARY_SIZE = 16_000
ENCODER_LAYERS = 12
ENCODER_HEADS = 12
ENCODER_HEAD_DIMENSION = 64
FEED_FORWARD_DIM = 3072
POOL_HEAD_DIMENSION = 256
NORM_EPSILON = 1e-6
ENCODER_LOGIT_CAP = 50.0
PRE_EMPHASIS = 0.97
STFT_WINDOW_SAMPLES = 400
STFT_HOP_SAMPLES = 160
FFT_SAMPLES = 2048
MEL_BINS = 128
SPECTROGRAM_FRAMES = 992
PATCH_FRAMES = 16
PATCH_MEL_BINS = 16
PATCH_COUNT = (SPECTROGRAM_FRAMES // PATCH_FRAMES) * (MEL_BINS // PATCH_MEL_BINS)
AUDIO_QUERY_SCALE = 0.125


def capped_logits(logits: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(logits * (1.0 / cap)) * cap


@dataclass(kw_only=True)
class EncoderLayerWeights:
    """One pre-norm encoder layer; projection weights are [output, input]."""

    attention_norm_scale: torch.Tensor
    attention_norm_bias: torch.Tensor
    query_weight: torch.Tensor
    query_bias: torch.Tensor
    key_weight: torch.Tensor
    key_bias: torch.Tensor
    value_weight: torch.Tensor
    value_bias: torch.Tensor
    output_weight: torch.Tensor
    output_bias: torch.Tensor
    ffn_norm_scale: torch.Tensor
    ffn_norm_bias: torch.Tensor
    ffn_input_weight: torch.Tensor
    ffn_input_bias: torch.Tensor
    ffn_output_weight: torch.Tensor
    ffn_output_bias: torch.Tensor


class EncoderLayer(nn.Module):
    """Pre-norm self-attention with capped logits, then an exact-GELU feed-forward block."""

    def __init__(self, weights: EncoderLayerWeights, query_scale: float) -> None:
        super().__init__()
        for field in fields(weights):
            self.register_buffer(field.name, getattr(weights, field.name).contiguous())
        self.query_scale = query_scale

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_valid: torch.Tensor | None,
        token_keep: torch.Tensor | None,
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = hidden_states.shape
        head_shape = (
            batch_size,
            sequence_length,
            ENCODER_HEADS,
            ENCODER_HEAD_DIMENSION,
        )
        normalized = layer_norm(
            hidden_states,
            self.attention_norm_scale,
            self.attention_norm_bias,
            NORM_EPSILON,
        )
        queries = functional.linear(normalized, self.query_weight, self.query_bias)
        queries = (queries * self.query_scale).view(head_shape).transpose(1, 2)
        keys = functional.linear(normalized, self.key_weight, self.key_bias)
        keys = keys.view(head_shape).transpose(1, 2)
        values = functional.linear(normalized, self.value_weight, self.value_bias)
        values = values.view(head_shape).transpose(1, 2)
        logits = capped_logits(
            torch.matmul(queries, keys.transpose(-1, -2)), ENCODER_LOGIT_CAP
        )
        if key_valid is not None:
            logits = logits.masked_fill(~key_valid, torch.finfo(logits.dtype).min)
        else:
            pass
        context = torch.matmul(torch.softmax(logits, dim=-1), values)
        context = context.transpose(1, 2).reshape(batch_size, sequence_length, -1)
        hidden_states = hidden_states + functional.linear(
            context, self.output_weight, self.output_bias
        )
        normalized = layer_norm(
            hidden_states, self.ffn_norm_scale, self.ffn_norm_bias, NORM_EPSILON
        )
        projected = functional.linear(
            normalized, self.ffn_input_weight, self.ffn_input_bias
        )
        if projected.device.type == "npu":
            # The default NPU GELU approximation can change the nearest style code.
            activations = 0.5 * projected * (1.0 + torch.erf(projected / math.sqrt(2)))
        else:
            activations = functional.gelu(projected)
        if token_keep is not None:
            activations = activations * token_keep
        else:
            pass
        update = functional.linear(
            activations, self.ffn_output_weight, self.ffn_output_bias
        )
        if token_keep is not None:
            update = update * token_keep
        else:
            pass
        return hidden_states + update


class AttentionPool(nn.Module):
    """Final layer norm, then a learned per-head query attends over the sequence; output layer-normed."""

    def __init__(self, constants: ConstantSequence) -> None:
        super().__init__()
        pool_width = ENCODER_HEADS * POOL_HEAD_DIMENSION
        norm_shape = (1, 1, EMBEDDING_DIM)
        self.register_buffer("final_norm_scale", constants.take(*norm_shape)[0, 0])
        self.register_buffer("final_norm_bias", constants.take(*norm_shape)[0, 0])
        self.register_buffer("key_weight", constants.take(pool_width, EMBEDDING_DIM))
        self.register_buffer("key_bias", constants.take(pool_width))
        self.register_buffer("value_weight", constants.take(pool_width, EMBEDDING_DIM))
        self.register_buffer("value_bias", constants.take(pool_width))
        self.register_buffer(
            "query", constants.take(1, ENCODER_HEADS, 1, POOL_HEAD_DIMENSION)[0]
        )
        self.register_buffer("output_weight", constants.take(EMBEDDING_DIM, pool_width))
        self.register_buffer("output_bias", constants.take(EMBEDDING_DIM))
        self.register_buffer("output_norm_scale", constants.take(*norm_shape)[0, 0])
        self.register_buffer("output_norm_bias", constants.take(*norm_shape)[0, 0])
        constants.finish()

    def forward(
        self, hidden_states: torch.Tensor, key_valid: torch.Tensor | None
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = hidden_states.shape
        head_shape = (batch_size, sequence_length, ENCODER_HEADS, POOL_HEAD_DIMENSION)
        hidden_states = layer_norm(
            hidden_states, self.final_norm_scale, self.final_norm_bias, NORM_EPSILON
        )
        keys = functional.linear(hidden_states, self.key_weight, self.key_bias)
        keys = keys.view(head_shape).transpose(1, 2)
        values = functional.linear(hidden_states, self.value_weight, self.value_bias)
        values = values.view(head_shape).transpose(1, 2)
        logits = torch.matmul(self.query, keys.transpose(-1, -2))
        if key_valid is not None:
            logits = logits.masked_fill(~key_valid, torch.finfo(logits.dtype).min)
        else:
            pass
        pooled = torch.matmul(torch.softmax(logits, dim=-1), values)
        embeddings = functional.linear(
            pooled.reshape(batch_size, -1), self.output_weight, self.output_bias
        )
        return layer_norm(
            embeddings, self.output_norm_scale, self.output_norm_bias, NORM_EPSILON
        )


class MusicCoCaTextEncoder(nn.Module):
    """Token ids [batch, length] and paddings (1 past the prompt) → raw 768-d text embeddings."""

    def __init__(self, constants: ConstantSequence) -> None:
        super().__init__()
        self.register_buffer(
            "token_embedding", constants.take(VOCABULARY_SIZE, EMBEDDING_DIM)
        )
        self.register_buffer(
            "position_embedding",
            constants.take(1, MAX_TEXT_TOKENS, EMBEDDING_DIM).reshape(
                MAX_TEXT_TOKENS, EMBEDDING_DIM
            ),
        )
        layers: list[EncoderLayer] = []
        for _ in range(ENCODER_LAYERS):
            attention_norm_scale = constants.take(1, 1, EMBEDDING_DIM).reshape(-1)
            attention_norm_bias = constants.take(1, 1, EMBEDDING_DIM).reshape(-1)
            projections = [
                (
                    constants.take(EMBEDDING_DIM, EMBEDDING_DIM),
                    constants.take(EMBEDDING_DIM),
                )
                for _ in range(4)
            ]
            key, value, query, output = projections
            weights = EncoderLayerWeights(
                attention_norm_scale=attention_norm_scale,
                attention_norm_bias=attention_norm_bias,
                key_weight=key[0],
                key_bias=key[1],
                value_weight=value[0],
                value_bias=value[1],
                query_weight=query[0],
                query_bias=query[1],
                output_weight=output[0],
                output_bias=output[1],
                ffn_norm_scale=constants.take(1, 1, EMBEDDING_DIM).reshape(-1),
                ffn_norm_bias=constants.take(1, 1, EMBEDDING_DIM).reshape(-1),
                ffn_input_weight=constants.take(FEED_FORWARD_DIM, EMBEDDING_DIM),
                ffn_input_bias=constants.take(FEED_FORWARD_DIM),
                ffn_output_weight=constants.take(EMBEDDING_DIM, FEED_FORWARD_DIM),
                ffn_output_bias=constants.take(EMBEDDING_DIM),
            )
            layers.append(EncoderLayer(weights, query_scale=1.0))
        self.layers = nn.ModuleList(layers)
        self.pool = AttentionPool(constants)

    def forward(self, token_ids: torch.Tensor, paddings: torch.Tensor) -> torch.Tensor:
        sequence_length = token_ids.shape[1]
        hidden_states = (
            self.token_embedding[token_ids] + self.position_embedding[:sequence_length]
        )
        key_valid = (paddings < 0.5)[:, None, None, :]
        token_keep = (1.0 - paddings)[:, :, None]
        for layer in self.layers:
            hidden_states = layer(hidden_states, key_valid, token_keep)
        return self.pool(hidden_states, key_valid)


class MusicCoCaAudioEncoder(nn.Module):
    """10 s clips of 16 kHz mono [clips, 160000] → raw 768-d audio embeddings."""

    def __init__(
        self,
        frontend_constants: ConstantSequence,
        constants: ConstantSequence,
        layer_constants: ConstantSequence,
    ) -> None:
        super().__init__()
        mel_matrix = frontend_constants.take(FFT_SAMPLES // 2, MEL_BINS)
        silent_frames = frontend_constants.take(
            1, SPECTROGRAM_FRAMES + 6, STFT_WINDOW_SAMPLES
        )
        # Note (Junnan Li): the spectrogram zeroes frames whose peak in this constant exceeds 0, so an all-zero constant gates nothing.
        assert not silent_frames.any()
        window = frontend_constants.take(STFT_WINDOW_SAMPLES)
        frontend_constants.take(
            SPECTROGRAM_FRAMES + 6, FFT_SAMPLES - STFT_WINDOW_SAMPLES
        )
        mel_offset = frontend_constants.take(MEL_BINS)
        frontend_constants.finish()
        # Note (Junnan Li): the DC bin gets no mel weight.
        mel_matrix = torch.cat((torch.zeros(1, MEL_BINS), mel_matrix))
        self.register_buffer("window", window)
        self.register_buffer("mel_matrix", mel_matrix)
        self.register_buffer("mel_offset", mel_offset)

        patch_width = PATCH_FRAMES * PATCH_MEL_BINS
        self.register_buffer("patch_weight", constants.take(EMBEDDING_DIM, patch_width))
        self.register_buffer(
            "position_embedding",
            constants.take(1, PATCH_COUNT, EMBEDDING_DIM).reshape(
                PATCH_COUNT, EMBEDDING_DIM
            ),
        )
        self.pool = AttentionPool(constants)
        layer_shape = (ENCODER_LAYERS, EMBEDDING_DIM)
        projection_shape = (
            ENCODER_LAYERS,
            EMBEDDING_DIM,
            ENCODER_HEADS,
            ENCODER_HEAD_DIMENSION,
        )
        head_bias_shape = (ENCODER_LAYERS, ENCODER_HEADS, ENCODER_HEAD_DIMENSION)
        ffn_input_bias = layer_constants.take(ENCODER_LAYERS, FEED_FORWARD_DIM)
        ffn_input_weight = layer_constants.take(
            ENCODER_LAYERS, EMBEDDING_DIM, FEED_FORWARD_DIM
        )
        ffn_output_bias = layer_constants.take(*layer_shape)
        ffn_output_weight = layer_constants.take(
            ENCODER_LAYERS, FEED_FORWARD_DIM, EMBEDDING_DIM
        )
        ffn_norm_bias = layer_constants.take(*layer_shape)
        ffn_norm_scale = layer_constants.take(*layer_shape)
        attention_norm_bias = layer_constants.take(*layer_shape)
        attention_norm_scale = layer_constants.take(*layer_shape)
        key_bias = layer_constants.take(*head_bias_shape)
        key_weight = layer_constants.take(*projection_shape)
        output_bias = layer_constants.take(*layer_shape)
        output_weight = layer_constants.take(*projection_shape)
        query_bias = layer_constants.take(*head_bias_shape)
        query_weight = layer_constants.take(*projection_shape)
        value_bias = layer_constants.take(*head_bias_shape)
        value_weight = layer_constants.take(*projection_shape)
        layer_constants.finish()
        self.layers = nn.ModuleList(
            EncoderLayer(
                EncoderLayerWeights(
                    attention_norm_scale=attention_norm_scale[index] + 1.0,
                    attention_norm_bias=attention_norm_bias[index],
                    query_weight=query_weight[index].reshape(EMBEDDING_DIM, -1).T,
                    query_bias=query_bias[index].reshape(-1),
                    key_weight=key_weight[index].reshape(EMBEDDING_DIM, -1).T,
                    key_bias=key_bias[index].reshape(-1),
                    value_weight=value_weight[index].reshape(EMBEDDING_DIM, -1).T,
                    value_bias=value_bias[index].reshape(-1),
                    output_weight=output_weight[index].reshape(EMBEDDING_DIM, -1),
                    output_bias=output_bias[index],
                    ffn_norm_scale=ffn_norm_scale[index] + 1.0,
                    ffn_norm_bias=ffn_norm_bias[index],
                    ffn_input_weight=ffn_input_weight[index].T,
                    ffn_input_bias=ffn_input_bias[index],
                    ffn_output_weight=ffn_output_weight[index].T,
                    ffn_output_bias=ffn_output_bias[index],
                ),
                query_scale=AUDIO_QUERY_SCALE,
            )
            for index in range(ENCODER_LAYERS)
        )

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        clip_count = clips.shape[0]
        previous_samples = functional.pad(clips, (1, 0))[:, :-1]
        emphasized = clips - PRE_EMPHASIS * previous_samples
        frames = emphasized.unfold(-1, STFT_WINDOW_SAMPLES, STFT_HOP_SAMPLES)
        magnitudes = torch.fft.rfft(frames * self.window, n=FFT_SAMPLES).abs()
        log_mel = torch.log(
            torch.matmul(magnitudes.square(), self.mel_matrix) + self.mel_offset
        )[:, :SPECTROGRAM_FRAMES]
        patches = log_mel.reshape(
            clip_count,
            SPECTROGRAM_FRAMES // PATCH_FRAMES,
            PATCH_FRAMES,
            MEL_BINS // PATCH_MEL_BINS,
            PATCH_MEL_BINS,
        )
        patches = patches.permute(0, 1, 3, 2, 4).reshape(clip_count, PATCH_COUNT, -1)
        hidden_states = (
            functional.linear(patches, self.patch_weight) + self.position_embedding
        )
        for layer in self.layers:
            hidden_states = layer(hidden_states, None, None)
        return self.pool(hidden_states, None)


__all__ = [
    "MusicCoCaAudioEncoder",
    "MusicCoCaTextEncoder",
    "capped_logits",
]
