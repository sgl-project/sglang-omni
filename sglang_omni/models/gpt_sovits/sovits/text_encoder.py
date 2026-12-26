# SPDX-License-Identifier: Apache-2.0
"""Prior encoder: quantized HuBERT content and phones to the flow prior, fused by cross-attention."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from sglang_omni.models.gpt_sovits.sovits.decoder import (
    frame_mask,
    mask_padding,
    padded_lengths,
)

HUBERT_CHANNELS = 768
LAYER_NORM_EPSILON = 1e-5
RELATIVE_WINDOW_SIZE = 4
MULTI_REFERENCE_TIMBRE_HIDDEN_CHANNELS = 512
MULTI_REFERENCE_TIMBRE_HEADS = 4


@dataclass(kw_only=True)
class ContentBatch:
    """Padded ids and unpadded lengths in 50 Hz frames and phones."""

    semantic_ids: torch.Tensor
    phone_ids: torch.Tensor
    content_lengths: list[int]
    phone_lengths: list[int]


def speed_adjusted_lengths(content_lengths: list[int], speed: float) -> list[int]:
    """Number of 50 Hz frames per sentence after speed adjustment."""
    if speed == 1:
        return content_lengths
    else:
        return [int(frames / speed) + 1 for frames in content_lengths]


class ChannelLayerNorm(nn.Module):
    """Layer norm over the channel axis of [batch, channels, frames] tensors."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normalized = F.layer_norm(
            hidden_states.transpose(1, -1),
            self.gamma.shape,
            self.gamma,
            self.beta,
            LAYER_NORM_EPSILON,
        )
        return normalized.transpose(1, -1)


class MultiHeadAttention(nn.Module):
    """Attention over [batch, channels, frames]; a window adds relative-position key and value terms."""

    def __init__(self, channels: int, head_count: int, window_size: int | None) -> None:
        super().__init__()
        assert channels % head_count == 0
        self.head_count = head_count
        self.head_channels = channels // head_count
        self.window_size = window_size
        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, channels, 1)
        if window_size is not None:
            relative_shape = (1, 2 * window_size + 1, self.head_channels)
            self.emb_rel_k = nn.Parameter(torch.zeros(relative_shape))
            self.emb_rel_v = nn.Parameter(torch.zeros(relative_shape))
        else:
            pass

    def split_heads(self, projected: torch.Tensor) -> torch.Tensor:
        batch, _, frames = projected.shape
        return projected.view(
            batch, self.head_count, self.head_channels, frames
        ).transpose(2, 3)

    def forward(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Queries [batch, channels, length] attend to memory [batch, channels, memory frames]."""
        batch, channels, length = queries.shape
        query = self.split_heads(self.conv_q(queries))
        key = self.split_heads(self.conv_k(memory))
        value = self.split_heads(self.conv_v(memory))
        scaled_query = query / math.sqrt(self.head_channels)
        scores = torch.matmul(scaled_query, key.transpose(-2, -1))
        if self.window_size is not None:
            assert memory.shape[2] == length, "relative attention is self-attention"
            # note (XXXXRT666): only the learned offsets contribute. Pad or crop the logits after projection.
            relative_logits = torch.matmul(
                scaled_query, self.emb_rel_k.unsqueeze(0).transpose(-2, -1)
            )
            padding = length - 1 - self.window_size
            relative_logits = F.pad(relative_logits, (padding, padding))
            # note (XXXXRT666): key j at query i uses relative column length - 1 + j - i. Start each row one column earlier.
            scores = scores + relative_logits.as_strided(
                scores.shape,
                (*relative_logits.stride()[:2], 2 * length - 2, 1),
                length - 1,
            )
        else:
            pass
        if memory_mask is not None:
            scores.masked_fill_(~memory_mask[:, None], -torch.inf)
        else:
            pass
        weights = F.softmax(scores, dim=-1)
        output = torch.matmul(weights, value)
        if self.window_size is not None:
            # note (XXXXRT666): query i reads only the diagonal band from i - window to i + window.
            window = self.window_size
            padded = F.pad(weights, (window, window))
            relative_weights = padded.as_strided(
                (batch, self.head_count, length, 2 * window + 1),
                (*padded.stride()[:2], padded.stride(2) + 1, 1),
            )
            output = output + torch.matmul(
                relative_weights, self.emb_rel_v.unsqueeze(0)
            )
        else:
            pass
        output = output.transpose(2, 3).reshape(batch, channels, length)
        return self.conv_o(output)


class FeedForward(nn.Module):
    """Two same-padded convolutions with a ReLU between them."""

    def __init__(self, channels: int, filter_channels: int, kernel_size: int) -> None:
        super().__init__()
        assert kernel_size % 2 == 1
        self.conv_1 = nn.Conv1d(
            channels, filter_channels, kernel_size, padding=kernel_size // 2
        )
        self.conv_2 = nn.Conv1d(
            filter_channels, channels, kernel_size, padding=kernel_size // 2
        )

    def forward(
        self, hidden_states: torch.Tensor, valid_mask: torch.Tensor | None
    ) -> torch.Tensor:
        hidden_states = torch.relu(self.conv_1(mask_padding(hidden_states, valid_mask)))
        return self.conv_2(mask_padding(hidden_states, valid_mask))


class RelativePositionTransformer(nn.Module):
    """Post-norm transformer encoder with windowed relative-position self-attention."""

    def __init__(
        self,
        *,
        hidden_channels: int,
        filter_channels: int,
        head_count: int,
        layer_count: int,
        kernel_size: int,
    ) -> None:
        super().__init__()
        self.attn_layers = nn.ModuleList(
            MultiHeadAttention(hidden_channels, head_count, RELATIVE_WINDOW_SIZE)
            for _ in range(layer_count)
        )
        self.norm_layers_1 = nn.ModuleList(
            ChannelLayerNorm(hidden_channels) for _ in range(layer_count)
        )
        self.ffn_layers = nn.ModuleList(
            FeedForward(hidden_channels, filter_channels, kernel_size)
            for _ in range(layer_count)
        )
        self.norm_layers_2 = nn.ModuleList(
            ChannelLayerNorm(hidden_channels) for _ in range(layer_count)
        )

    def forward(
        self, hidden_states: torch.Tensor, valid_mask: torch.Tensor | None
    ) -> torch.Tensor:
        for attention, attention_norm, feed_forward, feed_forward_norm in zip(
            self.attn_layers, self.norm_layers_1, self.ffn_layers, self.norm_layers_2
        ):
            hidden_states = attention_norm(
                hidden_states + attention(hidden_states, hidden_states, valid_mask)
            )
            hidden_states = feed_forward_norm(
                hidden_states + feed_forward(hidden_states, valid_mask)
            )
        return hidden_states


class MultiReferenceTimbreEncoder(nn.Module):
    """Content frames attend to phone encodings; the reference timbre vector is added before projecting back."""

    def __init__(self, content_channels: int) -> None:
        super().__init__()
        self.cross_attention = MultiHeadAttention(
            MULTI_REFERENCE_TIMBRE_HIDDEN_CHANNELS,
            MULTI_REFERENCE_TIMBRE_HEADS,
            window_size=None,
        )
        self.c_pre = nn.Conv1d(
            content_channels, MULTI_REFERENCE_TIMBRE_HIDDEN_CHANNELS, 1
        )
        self.text_pre = nn.Conv1d(
            content_channels, MULTI_REFERENCE_TIMBRE_HIDDEN_CHANNELS, 1
        )
        self.c_post = nn.Conv1d(
            MULTI_REFERENCE_TIMBRE_HIDDEN_CHANNELS, content_channels, 1
        )

    def forward(
        self,
        content: torch.Tensor,
        phone_encodings: torch.Tensor,
        timbre_embedding: torch.Tensor,
        phone_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        content = self.c_pre(content)
        fused = (
            self.cross_attention(content, self.text_pre(phone_encodings), phone_mask)
            + content
            + timbre_embedding
        )
        return self.c_post(fused)


class TextEncoder(nn.Module):
    """Quantized content [batch, 768, frames] and phone ids to the prior mean and log-scale."""

    def __init__(
        self,
        *,
        out_channels: int | None,
        hidden_channels: int,
        filter_channels: int,
        head_count: int,
        layer_count: int,
        kernel_size: int,
        vocabulary_size: int,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.ssl_proj = nn.Conv1d(HUBERT_CHANNELS, hidden_channels, 1)
        self.encoder_ssl = RelativePositionTransformer(
            hidden_channels=hidden_channels,
            filter_channels=filter_channels,
            head_count=head_count,
            layer_count=layer_count // 2,
            kernel_size=kernel_size,
        )
        self.encoder_text = RelativePositionTransformer(
            hidden_channels=hidden_channels,
            filter_channels=filter_channels,
            head_count=head_count,
            layer_count=layer_count,
            kernel_size=kernel_size,
        )
        self.text_embedding = nn.Embedding(vocabulary_size, hidden_channels)
        self.mrte = MultiReferenceTimbreEncoder(hidden_channels)
        self.encoder2 = RelativePositionTransformer(
            hidden_channels=hidden_channels,
            filter_channels=filter_channels,
            head_count=head_count,
            layer_count=layer_count // 2,
            kernel_size=kernel_size,
        )
        # note (XXXXRT666): V5 reads the encoder output itself and has no prior projection (out_channels None)
        self.proj: nn.Conv1d | None = (
            None
            if out_channels is None
            else nn.Conv1d(hidden_channels, out_channels * 2, 1)
        )

    def encode_masked(
        self,
        content: torch.Tensor,
        phone_ids: torch.Tensor,
        timbre_embedding: torch.Tensor,
        content_mask: torch.Tensor | None,
        phone_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden_states = self.encoder_ssl(self.ssl_proj(content), content_mask)
        phone_encodings = self.encoder_text(
            self.text_embedding(phone_ids).transpose(1, 2), phone_mask
        )
        return self.encoder2(
            self.mrte(hidden_states, phone_encodings, timbre_embedding, phone_mask),
            content_mask,
        )

    def encode(
        self,
        content: torch.Tensor,
        phone_ids: torch.Tensor,
        timbre_embedding: torch.Tensor,
        speed: float,
        *,
        content_lengths: list[int],
        phone_lengths: list[int],
    ) -> torch.Tensor:
        """Hidden states [batch, hidden_channels, frames / speed] before the prior projection."""
        content_mask = frame_mask(
            padded_lengths(content_lengths, content.device), content.shape[-1]
        )
        phone_mask = frame_mask(
            padded_lengths(phone_lengths, phone_ids.device), phone_ids.shape[-1]
        )
        hidden_states = self.encode_masked(
            content, phone_ids, timbre_embedding, content_mask, phone_mask
        )
        output_lengths = speed_adjusted_lengths(content_lengths, speed)
        if speed == 1:
            return hidden_states
        elif content_mask is None:
            return F.interpolate(hidden_states, size=output_lengths[0], mode="linear")
        else:
            # note (XXXXRT666): rounding each sentence's duration changes its interpolation grid, including positions before the padding.
            max_frames = max(output_lengths)
            return torch.cat(
                [
                    F.pad(
                        F.interpolate(
                            row[..., :frames], size=output_frames, mode="linear"
                        ),
                        (0, max_frames - output_frames),
                    )
                    for row, frames, output_frames in zip(
                        hidden_states.split(1),
                        content_lengths,
                        output_lengths,
                        strict=True,
                    )
                ],
                dim=0,
            )

    def forward(
        self,
        content: torch.Tensor,
        phone_ids: torch.Tensor,
        timbre_embedding: torch.Tensor,
        speed: float,
        *,
        content_lengths: list[int],
        phone_lengths: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the prior mean and log-scale, each [batch, out_channels, frames / speed]."""
        assert (
            self.proj is not None
        ), "this encoder was built without a prior projection"
        hidden_states = self.encode(
            content,
            phone_ids,
            timbre_embedding,
            speed,
            content_lengths=content_lengths,
            phone_lengths=phone_lengths,
        )
        mean, log_scale = torch.split(
            self.proj(hidden_states),
            self.out_channels,
            dim=1,
        )
        return mean, log_scale
