# SPDX-License-Identifier: Apache-2.0
"""Word timestamp and boundary heads for Cohere ASR v2 checkpoints."""

from __future__ import annotations

import torch
from torch import nn

from sglang_omni.models.cohere_asr_v2.configuration_cohere_asr_v2 import (
    CohereAsrV2Config,
)


class CohereAsrV2EncoderCTCHead(nn.Conv1d):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return super().forward(hidden_states.transpose(1, 2)).transpose(1, 2)


class CohereAsrV2MaskedGroupNorm(nn.GroupNorm):
    def forward(
        self, hidden_states: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if padding_mask is None:
            return super().forward(hidden_states)
        else:
            pass
        batch_size, hidden_size, sequence_length = hidden_states.shape
        group_size = hidden_size // self.num_groups
        grouped_shape = (batch_size, -1, group_size, sequence_length)
        grouped_states = hidden_states.view(grouped_shape)
        grouped_mask = padding_mask.reshape(grouped_shape).bool()
        mean = torch.masked.mean(
            grouped_states, mask=grouped_mask, dim=(2, 3), keepdim=True
        )
        variance = torch.masked.var(
            grouped_states, mask=grouped_mask, dim=(2, 3), keepdim=True, unbiased=False
        )
        normalized = (grouped_states - mean) / torch.sqrt(variance + self.eps)
        normalized = normalized.view(hidden_states.shape)
        if self.affine:
            normalized = normalized * self.weight.view(1, -1, 1) + self.bias.view(
                1, -1, 1
            )
        else:
            pass
        return normalized * padding_mask


class CohereAsrV2WordBoundaryHeadBlock(nn.Module):
    def __init__(self, config: dict, layer_index: int) -> None:
        super().__init__()
        hidden_size = config["hidden_size"]
        kernel_size = config["kernel_size"]
        dilation = config["word_boundary_dilations"][layer_index]
        self.norm = CohereAsrV2MaskedGroupNorm(num_groups=1, num_channels=hidden_size)
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=dilation * (kernel_size // 2),
        )
        self.activation = nn.GELU()
        self.pointwise_conv = nn.Conv1d(hidden_size, hidden_size, kernel_size=1)

    def forward(
        self, hidden_states: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm(hidden_states, padding_mask=padding_mask)
        hidden_states = self.activation(self.conv(hidden_states))
        hidden_states = self.pointwise_conv(hidden_states)
        return residual + hidden_states


class CohereAsrV2AlignmentHeadProjector(nn.Module):
    def __init__(self, config: CohereAsrV2Config) -> None:
        super().__init__()
        alignment_config = config.alignment_head_config
        self.encoder_projection = nn.Linear(
            config.encoder_config.hidden_size, alignment_config["hidden_size"]
        )
        self.subframe_embeddings = nn.Parameter(
            torch.zeros(
                config.encoder_config.subsampling_factor,
                alignment_config["hidden_size"],
            )
        )
        self.mel_projection = nn.Conv1d(
            config.encoder_config.num_mel_bins,
            alignment_config["hidden_size"],
            kernel_size=5,
            padding=2,
        )

    def forward(
        self, hidden_states: torch.Tensor, input_features: torch.Tensor
    ) -> torch.Tensor:
        frame_count = input_features.shape[1]
        hidden_states = (
            self.encoder_projection(hidden_states)[:, :, None]
            + self.subframe_embeddings
        )
        hidden_states = hidden_states.flatten(start_dim=1, end_dim=2)
        if hidden_states.shape[1] < frame_count:
            hidden_states = nn.functional.pad(
                hidden_states, (0, 0, 0, frame_count - hidden_states.shape[1])
            )
        else:
            pass
        hidden_states = hidden_states[:, :frame_count].transpose(1, 2)
        return hidden_states + self.mel_projection(input_features.transpose(1, 2))


class CohereAsrV2WordBoundaryHead(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            CohereAsrV2WordBoundaryHeadBlock(config, layer_index)
            for layer_index in range(len(config["word_boundary_dilations"]))
        )
        self.classifier = nn.Conv1d(
            config["hidden_size"], out_channels=2, kernel_size=1
        )

    def forward(
        self, hidden_states: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if padding_mask is not None:
            padding_mask = padding_mask[:, None, :].expand_as(hidden_states)
        else:
            pass
        for block in self.blocks:
            hidden_states = block(hidden_states, padding_mask=padding_mask)
        return self.classifier(hidden_states).transpose(1, 2)


class CohereAsrV2AlignmentHead(nn.Module):
    def __init__(self, config: CohereAsrV2Config) -> None:
        super().__init__()
        self.config = config.alignment_head_config
        self.word_timestamp_head = nn.ModuleDict(
            {
                str(self.config["word_timestamp_layer"]): CohereAsrV2EncoderCTCHead(
                    config.encoder_config.hidden_size,
                    self.config["vocab_size"],
                    kernel_size=1,
                )
            }
        )
        self.projector = CohereAsrV2AlignmentHeadProjector(config)
        self.word_boundary_head = CohereAsrV2WordBoundaryHead(self.config)

    def get_word_timestamp_logits(
        self, encoder_hidden_states: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        timestamp_head = self.word_timestamp_head[
            str(self.config["word_timestamp_layer"])
        ]
        hidden_states = encoder_hidden_states[self.config["word_timestamp_layer"] + 1]
        return timestamp_head(hidden_states.to(timestamp_head.weight.dtype))

    def forward(
        self,
        encoder_hidden_states: tuple[torch.Tensor, ...],
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        word_timestamp_logits = self.get_word_timestamp_logits(encoder_hidden_states)
        hidden_states = encoder_hidden_states[self.config["word_boundary_layer"] + 1]
        dtype = self.word_boundary_head.classifier.weight.dtype
        projected = self.projector(hidden_states.to(dtype), input_features.to(dtype))
        word_boundary_logits = self.word_boundary_head(
            projected, padding_mask=attention_mask
        )
        if attention_mask is not None:
            word_boundary_logits = word_boundary_logits * attention_mask[..., None]
        else:
            pass
        return word_timestamp_logits, word_boundary_logits
