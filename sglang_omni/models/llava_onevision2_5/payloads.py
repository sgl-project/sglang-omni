# SPDX-License-Identifier: Apache-2.0
"""What the LLaVA-OneVision-2.5 stages hand to each other, and which stage comes next."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Self

import msgspec
import torch
from sglang.srt.sampling.sampling_params import SamplingParams
from typing_extensions import TypedDict

from sglang_omni.models.llava_onevision2_5.constants import (
    THINKER_STAGE,
    VISION_ENCODER_STAGE,
)
from sglang_omni.models.llava_onevision2_5.rope_positions import RopePositions
from sglang_omni.models.llava_onevision2_5.visual_inputs import FrameGrid, VisualInput
from sglang_omni.proto.request import StagePayload
from sglang_omni.proto.session import TimedChunk
from sglang_omni.utils.json import JsonValue

# note (Yanchuan): a stage input for the stage transport, which carries plain containers and tensors.
StageInputFields = dict[
    str,
    int
    | str
    | None
    | dict[str, int | torch.Tensor]
    | list[JsonValue]
    | list[torch.Tensor]
    | list[dict[str, str | torch.Tensor | list[float] | list[dict[str, int]]]],
]


@dataclass(kw_only=True)
class VisualStageInput:
    """Visuals on their way to the language model; the vision stage puts one CPU tensor per frame in embeddings."""

    visuals: list[VisualInput]
    embeddings: list[torch.Tensor]

    @property
    def frame_grids(self) -> list[FrameGrid]:
        return [grid for visual in self.visuals for grid in visual.frame_grids]

    def replace_patches(self, embeddings: list[torch.Tensor]) -> None:
        """Take the embeddings of the frames and drop their patches, which nothing reads again."""
        self.embeddings = embeddings
        self.visuals = [
            replace(visual, pixel_values=torch.empty(0), patch_positions=torch.empty(0))
            for visual in self.visuals
        ]

    def to_dict(self) -> StageInputFields:
        """The tensors are shared, not copied."""
        return msgspec.to_builtins(self, builtin_types=(torch.Tensor,))

    @classmethod
    def from_dict(cls, fields: StageInputFields) -> Self:
        return msgspec.convert(fields, type=cls)


@dataclass(kw_only=True)
class PreparedRequest(VisualStageInput):
    """A chat request ready for the language model, but for the embeddings of its frames, which go to the span_starts of input_ids."""

    input_ids: list[int]
    positions: RopePositions
    span_starts: list[int]
    sampling_params: SamplingParams


@dataclass(kw_only=True)
class LiveStep(VisualStageInput):
    """One append of a session: its frames, its question if it has one, and the time of both."""

    milliseconds: int
    question: str | None


def is_end_of_input(chunk: TimedChunk) -> bool:
    """Whether an append is the empty one that ends the input, which runs no step."""
    return chunk.eos and chunk.duration_ms == 0 and chunk.payload == b""


class GeneratedAnswer(TypedDict):
    output_ids: list[int]
    stop: list[str]
    prompt_token_count: int
    finish_reason: str | None


def stage_after_preprocessing(request_id: str, output: StagePayload) -> str:
    """Send a request with visuals to the encoder; request_id is required by the routing interface."""
    if PreparedRequest.from_dict(output.data).visuals:
        return VISION_ENCODER_STAGE
    else:
        return THINKER_STAGE
