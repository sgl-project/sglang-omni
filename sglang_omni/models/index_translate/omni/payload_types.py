# SPDX-License-Identifier: Apache-2.0
"""Typed pipeline state shared by the Index-Translate-Omni stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypedDict

import torch

IMAGE_STAGE = "image_encoder"
AUDIO_STAGE = "audio_encoder"
THINKER_STAGE = "thinker"
MM_AGGREGATE_STAGE = "mm_aggregate"
STAGE_NAMES = (
    "preprocessing",
    IMAGE_STAGE,
    AUDIO_STAGE,
    MM_AGGREGATE_STAGE,
    THINKER_STAGE,
)


class PromptInputs(TypedDict, total=False):
    """Tokenized prompt and precomputed M-RoPE positions."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompt_text: str
    mrope_positions: torch.Tensor
    mrope_position_delta: torch.Tensor


class MediaItemState(TypedDict, total=False):
    """Identity and placement metadata for one multimodal item."""

    identity: str
    offsets: list[tuple[int, int]]
    num_tokens: int
    token_id: int
    cache_key: str
    modality: str


class MediaInputs(TypedDict, total=False):
    image: MediaItemState
    audio: MediaItemState


class EncoderInputs(TypedDict, total=False):
    """Inputs for one media-encoder stage."""

    pixel_values: torch.Tensor
    image_grid_thw: torch.Tensor
    input_features: torch.Tensor
    feature_attention_mask: torch.Tensor
    audio_feature_lengths: torch.Tensor
    cache_key: str


class EncoderOutputs(TypedDict, total=False):
    """Outputs of one media-encoder stage."""

    image_embeds: torch.Tensor
    image_grid_thw: torch.Tensor
    audio_embeds: torch.Tensor
    audio_feature_lengths: torch.Tensor


class ThinkerModelInputs(TypedDict, total=False):
    """Precomputed embeddings consumed by the language-only thinker stage."""

    image_embeds: torch.Tensor
    audio_embeds: torch.Tensor


class ThinkerInputs(TypedDict, total=False):
    model_inputs: ThinkerModelInputs
    media: MediaInputs


class ThinkerOutput(TypedDict, total=False):
    output_ids: list[int]
    step: int
    is_final: bool
    finish_reason: str
    extra_model_outputs: dict[str, torch.Tensor | list[torch.Tensor] | list[int]]


class GenerationSettings(TypedDict, total=False):
    max_new_tokens: int
    temperature: float


class ResponseState(TypedDict, total=False):
    target_language: str
    duration_s: float
    kind: str
    engine_time_s: float


def mapping_value(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        return value
    else:
        return {}


@dataclass
class IndexOmniPipelineState:
    """Typed view of the per-request pipeline state.

    The state stays msgpack-safe by converting back to plain dictionaries
    before crossing process boundaries.
    """

    prompt: PromptInputs | None = None
    media: MediaInputs = field(default_factory=dict)
    encoder_inputs: dict[str, EncoderInputs] = field(default_factory=dict)
    encoder_outs: dict[str, EncoderOutputs] = field(default_factory=dict)
    thinker_inputs: ThinkerInputs = field(default_factory=dict)
    thinker_out: ThinkerOutput | None = None
    generation: GenerationSettings = field(default_factory=dict)
    response: ResponseState = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: object) -> "IndexOmniPipelineState":
        if not isinstance(data, dict):
            data = {}
        else:
            pass
        prompt = data.get("prompt")
        thinker_out = data.get("thinker_out")
        return cls(
            prompt=prompt if isinstance(prompt, dict) else None,
            media=mapping_value(data.get("media")),
            encoder_inputs=mapping_value(data.get("encoder_inputs")),
            encoder_outs=mapping_value(data.get("encoder_outs")),
            thinker_inputs=mapping_value(data.get("thinker_inputs")),
            thinker_out=thinker_out if isinstance(thinker_out, dict) else None,
            generation=mapping_value(data.get("generation")),
            response=mapping_value(data.get("response")),
        )

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {}
        if self.prompt is not None:
            data["prompt"] = self.prompt
        else:
            pass
        if self.media:
            data["media"] = self.media
        else:
            pass
        if self.encoder_inputs:
            data["encoder_inputs"] = self.encoder_inputs
        else:
            pass
        if self.encoder_outs:
            data["encoder_outs"] = self.encoder_outs
        else:
            pass
        if self.thinker_inputs:
            data["thinker_inputs"] = self.thinker_inputs
        else:
            pass
        if self.thinker_out is not None:
            data["thinker_out"] = self.thinker_out
        else:
            pass
        if self.generation:
            data["generation"] = self.generation
        else:
            pass
        if self.response:
            data["response"] = self.response
        else:
            pass
        return data


__all__ = [
    "AUDIO_STAGE",
    "EncoderInputs",
    "EncoderOutputs",
    "GenerationSettings",
    "IMAGE_STAGE",
    "IndexOmniPipelineState",
    "MM_AGGREGATE_STAGE",
    "MediaInputs",
    "MediaItemState",
    "PromptInputs",
    "ResponseState",
    "STAGE_NAMES",
    "THINKER_STAGE",
    "ThinkerInputs",
    "ThinkerModelInputs",
    "ThinkerOutput",
]
