# SPDX-License-Identifier: Apache-2.0
# Adapted from magenta/magenta-realtime, Copyright 2026 Google LLC (Apache-2.0).
"""MusicCoCa, the style embedder that turns a text prompt or an audio clip into 12 style tokens.

Text: lowercase SentencePiece ids → 12-layer transformer → attention pooling → 768-d,
optionally carried into the audio embedding space by an 8-layer conditioned mapper
that reads seeded noise. Audio: 10 s of 16 kHz mono → log-mel spectrogram → 16 x 16
patches → 12-layer transformer → attention pooling → 768-d. Both are L2-normalized
and quantized by a 12-level residual vector quantizer. Weights are read straight from
the released model files at load time.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy
import sentencepiece
import torch
from torch import nn
from torch.nn import functional

from sglang_omni.models.magenta_rt3.components.musiccoca_encoders import (
    EMBEDDING_DIM,
    MAX_TEXT_TOKENS,
    NORM_EPSILON,
    MusicCoCaAudioEncoder,
    MusicCoCaTextEncoder,
    capped_logits,
)
from sglang_omni.models.magenta_rt3.components.musiccoca_loader import (
    ConstantSequence,
    read_float_constants,
)
from sglang_omni.models.magenta_rt3.components.transformer import (
    RotaryAngles,
    apply_rotary,
    rms_norm,
)

SAMPLE_RATE_HZ = 16_000
CLIP_SAMPLES = 160_000
STYLE_TOKEN_COUNT = 12
CODEBOOK_SIZE = 1024
BEGIN_OF_SEQUENCE_ID = 1
MAPPER_LAYERS = 8
MAPPER_TOKENS = 12
MAPPER_WIDTH = 256
MAPPER_HEADS = 8
MAPPER_HEAD_DIMENSION = 64
MAPPER_FEED_FORWARD_DIM = 1024
MAPPER_TIME_EMBEDDING_DIM = 128
MAPPER_CONDITIONING_DIM = 2 * MAPPER_TIME_EMBEDDING_DIM + EMBEDDING_DIM
MAPPER_LOGIT_CAP = 30.0
MAPPER_QUERY_SCALE = 0.125


def l2_normalize(embeddings: torch.Tensor) -> torch.Tensor:
    norms = torch.linalg.vector_norm(embeddings, dim=-1, keepdim=True)
    return torch.where(norms > 0, embeddings / norms, embeddings)


@dataclass(kw_only=True)
class MapperLayerWeights:
    """One conditioned mapper layer; projection weights are [output, input]."""

    attention_modulation_weight: torch.Tensor
    attention_modulation_bias: torch.Tensor
    attention_norm_scale: torch.Tensor
    query_key_value_weight: torch.Tensor
    sink_key: torch.Tensor
    sink_value: torch.Tensor
    output_weight: torch.Tensor
    ffn_modulation_weight: torch.Tensor
    ffn_modulation_bias: torch.Tensor
    ffn_input_weight: torch.Tensor
    ffn_input_bias: torch.Tensor
    ffn_output_weight: torch.Tensor
    ffn_output_bias: torch.Tensor
    ffn_norm_scale: torch.Tensor


class MapperLayer(nn.Module):
    """RMS norm modulated by the conditioning, rotary self-attention with one sink slot, tanh-GELU feed-forward."""

    def __init__(self, weights: MapperLayerWeights) -> None:
        super().__init__()
        for field in fields(weights):
            self.register_buffer(field.name, getattr(weights, field.name).contiguous())

    def forward(
        self,
        hidden_states: torch.Tensor,
        conditioning: torch.Tensor,
        angles: RotaryAngles,
    ) -> torch.Tensor:
        batch_size = hidden_states.shape[0]
        modulation = functional.linear(
            conditioning,
            self.attention_modulation_weight,
            self.attention_modulation_bias,
        ).view(batch_size, 1, 2, MAPPER_WIDTH)
        normalized = rms_norm(hidden_states, self.attention_norm_scale, NORM_EPSILON)
        normalized = normalized * (modulation[:, :, 0] + 1.0) + modulation[:, :, 1]
        query_key_value = functional.linear(
            normalized, self.query_key_value_weight
        ).view(batch_size, MAPPER_TOKENS, 3, MAPPER_HEADS, MAPPER_HEAD_DIMENSION)
        queries = apply_rotary(query_key_value[:, :, 0], angles).transpose(1, 2)
        keys = apply_rotary(query_key_value[:, :, 1], angles).transpose(1, 2)
        values = query_key_value[:, :, 2].transpose(1, 2)
        # Note (Junnan Li): the sink logit reads the query before the attention scale.
        sink_logits = torch.matmul(queries, self.sink_key[:, :, None])
        logits = torch.matmul(queries * MAPPER_QUERY_SCALE, keys.transpose(-1, -2))
        probabilities = torch.softmax(
            capped_logits(torch.cat((sink_logits, logits), dim=-1), MAPPER_LOGIT_CAP),
            dim=-1,
        )
        sink_values = self.sink_value[None, :, None, :].expand(batch_size, -1, -1, -1)
        context = torch.matmul(probabilities, torch.cat((sink_values, values), dim=2))
        context = context.transpose(1, 2).reshape(batch_size, MAPPER_TOKENS, -1)
        hidden_states = hidden_states + functional.linear(context, self.output_weight)

        modulation = functional.linear(
            conditioning, self.ffn_modulation_weight, self.ffn_modulation_bias
        ).view(batch_size, 1, 2, MAPPER_WIDTH)
        normalized = rms_norm(hidden_states, self.ffn_norm_scale, NORM_EPSILON)
        normalized = normalized * (modulation[:, :, 0] + 1.0) + modulation[:, :, 1]
        activations = functional.gelu(
            functional.linear(normalized, self.ffn_input_weight, self.ffn_input_bias),
            approximate="tanh",
        )
        return hidden_states + functional.linear(
            activations, self.ffn_output_weight, self.ffn_output_bias
        )


class MusicCoCaMapper(nn.Module):
    """Raw text embedding and noise [batch, 768] → embedding in the audio space, one denoising step."""

    def __init__(
        self, constants: ConstantSequence, layer_constants: ConstantSequence
    ) -> None:
        super().__init__()
        token_width = MAPPER_TOKENS * MAPPER_WIDTH
        time_embedding = constants.take(1, 1, MAPPER_TIME_EMBEDDING_DIM)[0, 0]
        self.register_buffer("time_embedding", time_embedding.repeat(2))
        self.register_buffer("input_weight", constants.take(token_width, EMBEDDING_DIM))
        self.register_buffer("input_bias", constants.take(token_width))
        self.register_buffer(
            "output_weight", constants.take(EMBEDDING_DIM, token_width)
        )
        self.register_buffer("output_bias", constants.take(EMBEDDING_DIM))
        constants.finish()

        layers = MAPPER_LAYERS
        width = MAPPER_WIDTH
        attention_width = MAPPER_HEADS * MAPPER_HEAD_DIMENSION
        head_shape = (layers, 1, MAPPER_HEADS, MAPPER_HEAD_DIMENSION)
        modulation_bias_shape = (layers, 2, width)
        modulation_weight_shape = (layers, MAPPER_CONDITIONING_DIM, 2, width)
        attention_modulation_bias = layer_constants.take(*modulation_bias_shape)
        attention_modulation_weight = layer_constants.take(*modulation_weight_shape)
        attention_norm_scale = layer_constants.take(layers, width)
        query_key_value_weight = layer_constants.take(
            layers, width, 3, MAPPER_HEADS, MAPPER_HEAD_DIMENSION
        )
        sink_key = layer_constants.take(*head_shape)
        sink_value = layer_constants.take(*head_shape)
        output_weight = layer_constants.take(
            layers, width, MAPPER_HEADS, MAPPER_HEAD_DIMENSION
        )
        ffn_modulation_bias = layer_constants.take(*modulation_bias_shape)
        ffn_modulation_weight = layer_constants.take(*modulation_weight_shape)
        ffn_input_bias = layer_constants.take(layers, MAPPER_FEED_FORWARD_DIM)
        ffn_input_weight = layer_constants.take(layers, width, MAPPER_FEED_FORWARD_DIM)
        ffn_output_bias = layer_constants.take(layers, width)
        ffn_output_weight = layer_constants.take(layers, MAPPER_FEED_FORWARD_DIM, width)
        ffn_norm_scale = layer_constants.take(layers, width)
        inverse_frequencies = layer_constants.take(1, 1, 1, MAPPER_HEAD_DIMENSION // 2)
        layer_constants.finish()
        self.layers = nn.ModuleList(
            MapperLayer(
                MapperLayerWeights(
                    attention_modulation_weight=attention_modulation_weight[index]
                    .reshape(MAPPER_CONDITIONING_DIM, -1)
                    .T,
                    attention_modulation_bias=attention_modulation_bias[index].reshape(
                        -1
                    ),
                    attention_norm_scale=attention_norm_scale[index],
                    query_key_value_weight=query_key_value_weight[index]
                    .reshape(width, -1)
                    .T,
                    sink_key=sink_key[index, 0],
                    sink_value=sink_value[index, 0],
                    output_weight=output_weight[index].reshape(width, attention_width),
                    ffn_modulation_weight=ffn_modulation_weight[index]
                    .reshape(MAPPER_CONDITIONING_DIM, -1)
                    .T,
                    ffn_modulation_bias=ffn_modulation_bias[index].reshape(-1),
                    ffn_input_weight=ffn_input_weight[index].T,
                    ffn_input_bias=ffn_input_bias[index],
                    ffn_output_weight=ffn_output_weight[index].T,
                    ffn_output_bias=ffn_output_bias[index],
                    ffn_norm_scale=ffn_norm_scale[index],
                )
            )
            for index in range(MAPPER_LAYERS)
        )
        positions = torch.arange(MAPPER_TOKENS, dtype=torch.float32)
        radians = positions[None, :, None, None] * inverse_frequencies
        self.register_buffer("rotary_cos", torch.cos(radians))
        self.register_buffer("rotary_sin", torch.sin(radians))

    def forward(
        self, text_embeddings: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        batch_size = text_embeddings.shape[0]
        conditioning = torch.cat(
            (self.time_embedding.expand(batch_size, -1), text_embeddings), dim=-1
        )
        hidden_states = functional.linear(noise, self.input_weight, self.input_bias)
        hidden_states = hidden_states.view(batch_size, MAPPER_TOKENS, MAPPER_WIDTH)
        angles = RotaryAngles(cos=self.rotary_cos, sin=self.rotary_sin)
        for layer in self.layers:
            hidden_states = layer(hidden_states, conditioning, angles)
        prediction = functional.linear(
            hidden_states.reshape(batch_size, -1), self.output_weight, self.output_bias
        )
        # Note (Junnan Li): the step lands at noise - (noise - prediction); kept literal so rounding matches.
        return noise - (noise - prediction)


class MusicCoCaQuantizer(nn.Module):
    """L2-normalized embeddings [batch, 768] → 12 residual codebook indices each."""

    def __init__(self, constants: ConstantSequence) -> None:
        super().__init__()
        distance_weights: list[torch.Tensor] = []
        distance_biases: list[torch.Tensor] = []
        codebooks: list[torch.Tensor] = []
        for level in range(STYLE_TOKEN_COUNT):
            distance_weights.append(constants.take(CODEBOOK_SIZE, EMBEDDING_DIM))
            distance_biases.append(constants.take(CODEBOOK_SIZE))
            if level < STYLE_TOKEN_COUNT - 1:
                codebooks.append(constants.take(CODEBOOK_SIZE, EMBEDDING_DIM))
            else:
                pass
        constants.finish()
        self.register_buffer("distance_weights", torch.stack(distance_weights))
        self.register_buffer("distance_biases", torch.stack(distance_biases))
        self.register_buffer("codebooks", torch.stack(codebooks))

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        residuals = embeddings
        tokens: list[torch.Tensor] = []
        for level in range(STYLE_TOKEN_COUNT):
            # Note (Junnan Li): squared distance up to the per-level constant the stored weights fold in.
            distances = functional.linear(
                residuals, self.distance_weights[level], self.distance_biases[level]
            ) + residuals.square().sum(dim=-1, keepdim=True)
            indices = torch.argmin(distances, dim=-1)
            tokens.append(indices)
            if level < STYLE_TOKEN_COUNT - 1:
                residuals = residuals - self.codebooks[level][indices]
            else:
                pass
        return torch.stack(tokens, dim=-1)


class MusicCoCa(nn.Module):
    """Text prompts and 16 kHz mono audio → L2-normalized 768-d style embeddings → 12 style tokens."""

    def __init__(self, resource_dir: Path) -> None:
        super().__init__()
        tokenizer_path = resource_dir / "spm.model"
        if not tokenizer_path.exists():
            raise FileNotFoundError(
                f"SentencePiece model not found at {tokenizer_path}"
            )
        else:
            pass
        self.tokenizer = sentencepiece.SentencePieceProcessor(
            model_file=str(tokenizer_path)
        )

        def graph(file_name: str, subgraph_index: int = 0) -> ConstantSequence:
            return ConstantSequence(
                read_float_constants(resource_dir / file_name, subgraph_index)
            )

        self.text_encoder = MusicCoCaTextEncoder(graph("text_encoder.tflite"))
        self.audio_encoder = MusicCoCaAudioEncoder(
            graph("audio_preprocessor.tflite"),
            graph("music_encoder.tflite"),
            graph("music_encoder.tflite", subgraph_index=2),
        )
        self.mapper = MusicCoCaMapper(
            graph("mapper.tflite"), graph("mapper.tflite", subgraph_index=2)
        )
        self.quantizer = MusicCoCaQuantizer(graph("pretrained_vector_quantizer.tflite"))

    @torch.inference_mode()
    def embed_text(
        self, texts: list[str], *, use_mapper: bool, seed: int = 0
    ) -> torch.Tensor:
        """[len(texts), 768]; the mapper reads the same seeded noise for every prompt."""
        device = self.text_encoder.token_embedding.device
        token_lists = [
            [BEGIN_OF_SEQUENCE_ID]
            + self.tokenizer.EncodeAsIds(text.lower())[: MAX_TEXT_TOKENS - 1]
            for text in texts
        ]
        # Note (Junnan Li): padded positions are masked out of every attention, so the batch stops at its longest prompt.
        sequence_length = max(len(tokens) for tokens in token_lists)
        token_ids = torch.zeros(len(texts), sequence_length, dtype=torch.long)
        paddings = torch.ones(len(texts), sequence_length)
        for row, tokens in enumerate(token_lists):
            token_ids[row, : len(tokens)] = torch.tensor(tokens)
            paddings[row, : len(tokens)] = 0.0
        embeddings = self.text_encoder(token_ids.to(device), paddings.to(device))
        if use_mapper:
            noise = numpy.random.RandomState(seed).randn(EMBEDDING_DIM)
            noise = torch.from_numpy(noise.astype(numpy.float32)).to(device)
            embeddings = self.mapper(embeddings, noise.expand(len(texts), -1))
        else:
            pass
        return l2_normalize(embeddings)

    @torch.inference_mode()
    def embed_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        """[768] for a 16 kHz mono waveform: raw embeddings of its 10 s clips averaged, then normalized."""
        if waveform.ndim != 1 or waveform.numel() == 0:
            raise ValueError(
                f"Expected a non-empty 1-D 16 kHz waveform, got {tuple(waveform.shape)}"
            )
        else:
            pass
        device = self.text_encoder.token_embedding.device
        clip_count = -(-waveform.numel() // CLIP_SAMPLES)
        clips = functional.pad(
            waveform.float(), (0, clip_count * CLIP_SAMPLES - waveform.numel())
        )
        embeddings = self.audio_encoder(clips.view(clip_count, CLIP_SAMPLES).to(device))
        return l2_normalize(embeddings.mean(dim=0))

    @torch.inference_mode()
    def tokenize(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Style tokens [..., 12] in 0..1023 for embeddings [..., 768]."""
        flat_embeddings = l2_normalize(embeddings.reshape(-1, EMBEDDING_DIM))
        tokens = self.quantizer(flat_embeddings)
        return tokens.reshape(*embeddings.shape[:-1], STYLE_TOKEN_COUNT)


def load_musiccoca(resource_dir: Path, device: torch.device) -> MusicCoCa:
    return MusicCoCa(resource_dir).to(device).eval()


__all__ = ["MusicCoCa", "load_musiccoca"]
