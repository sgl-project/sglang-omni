# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o state schemas compatible with the shared streaming detokenizer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import NotRequired, TypedDict

import torch

from sglang_omni.scheduling.types import SpecTokensDetailsDict


class PromptInputs(TypedDict):
    """Tokenized prompt inputs for the thinker."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompt_text: str
    known_tts_output_ids: NotRequired[list[int] | None]


class ThinkerOutput(TypedDict, total=False):
    """Normalized thinker output used for decoding and streaming."""

    output_ids: list[int]
    step: int
    is_final: bool
    extra_model_outputs: dict[str, torch.Tensor | list[torch.Tensor] | list[int] | int]
    finish_reason: str
    weight_version: str
    spec_tokens_details: SpecTokensDetailsDict
    output_token_logprobs: list[list[float | int]]


class ModalityInputs(TypedDict):
    bounds: object
    cache_key: str | None


class ImageEncoderInputs(TypedDict):
    pixel_values: NotRequired[list[torch.Tensor]]
    tgt_sizes: NotRequired[torch.Tensor]
    cache_key: str | None
    _active: NotRequired[bool]
    cached_result: NotRequired[dict[str, torch.Tensor]]


class AudioEncoderInputs(TypedDict):
    audio_features: object
    audio_feature_lens: object
    cache_key: str | None


class StreamState(TypedDict):
    token_ids: list[int]
    text: str


class BufferedCodecs(TypedDict):
    codec_tokens: torch.Tensor


class SpeechCommit(TypedDict):
    codec_count: int
    speech_input_tokens: int
    finish_reason: str | None
    spec_tokens_details: SpecTokensDetailsDict | None


class EngineOutputs(TypedDict, total=False):
    thinker: ThinkerOutput
    talker: BufferedCodecs | SpeechCommit


@dataclass(kw_only=True)
class MiniCPMOPipelineState:
    """Per-request state serialized as plain dictionaries across processes."""

    prompt: PromptInputs | None = None
    mm_inputs: Mapping[str, object] = field(default_factory=dict)
    encoder_inputs: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    encoder_outs: dict[str, object] = field(default_factory=dict)
    thinker_inputs: dict[str, object] = field(default_factory=dict)
    thinker_out: ThinkerOutput | None = None
    engine_outputs: EngineOutputs = field(default_factory=dict)
    stream_state: Mapping[str, object] = field(default_factory=dict)
    reference_features: dict[str, torch.Tensor] | None = None

    @property
    def buffered_codec_tokens(self) -> torch.Tensor:
        talker_output = self.engine_outputs["talker"]
        assert "codec_tokens" in talker_output
        return talker_output["codec_tokens"]

    @classmethod
    def from_dict(cls, data: object) -> "MiniCPMOPipelineState":
        if not isinstance(data, dict):
            data = {}
        else:
            pass

        def _dict(key: str) -> dict[str, object]:
            value = data.get(key)
            return value if isinstance(value, dict) else {}

        thinker_out = data.get("thinker_out")
        return cls(
            prompt=data.get("prompt"),
            mm_inputs=_dict("mm_inputs"),
            encoder_inputs=_dict("encoder_inputs"),
            encoder_outs=_dict("encoder_outs"),
            thinker_inputs=_dict("thinker_inputs"),
            thinker_out=thinker_out if isinstance(thinker_out, dict) else None,
            engine_outputs=_dict("engine_outputs"),
            stream_state=_dict("stream_state"),
            reference_features=data.get("reference_features"),
        )

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {}
        if self.prompt is not None:
            data["prompt"] = self.prompt
        else:
            pass
        if self.mm_inputs:
            data["mm_inputs"] = self.mm_inputs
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
        if self.engine_outputs:
            data["engine_outputs"] = self.engine_outputs
        else:
            pass
        if self.stream_state:
            data["stream_state"] = self.stream_state
        else:
            pass
        if self.reference_features is not None:
            data["reference_features"] = self.reference_features
        else:
            pass
        return data
