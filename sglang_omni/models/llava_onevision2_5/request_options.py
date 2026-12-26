# SPDX-License-Identifier: Apache-2.0
"""The sampling and video options of a LLaVA-OneVision-2.5 chat request, checked before any work on it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sglang_omni.models.llava_onevision2_5.constants import THINKER_STAGE
from sglang_omni.models.llava_onevision2_5.visual_inputs import (
    DEFAULT_VIDEO_MAX_PIXELS,
    INVALID_REQUEST_PREFIX,
    VideoSampling,
)
from sglang_omni.preprocessing.video import check_caller_video_budget
from sglang_omni.utils.json import JsonValue

# note (Yanchuan): the engine batches these as 32-bit numbers outside the code that catches the error of one request. A larger temperature can become infinite there and a smaller penalty zero, and then no token has a probability.
MAX_TEMPERATURE = 100.0
MIN_REPETITION_PENALTY = 0.01
# note (Yanchuan): of all stop strings together. The engine decodes that much of the answer again after every token to look for them.
MAX_STOP_BYTES = 1024


class VideoOptions(BaseModel):
    """The video fields of a chat request that this model supports."""

    video_fps: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    video_max_frames: int = Field(default=VideoSampling.max_frames, ge=1)
    video_min_pixels: int | None = Field(default=None, ge=1)
    video_max_pixels: int | None = Field(default=None, ge=1)


class SamplingOptions(BaseModel):
    """The sampling fields of a chat request; one that sets none is answered greedily."""

    model_config = ConfigDict(allow_inf_nan=False)

    max_new_tokens: int = Field(default=2048, ge=1)
    temperature: float = Field(default=0.0, ge=0, le=MAX_TEMPERATURE)
    top_p: float = Field(default=1.0, gt=0, le=1)
    top_k: int = -1
    min_p: float = Field(default=0.0, ge=0, le=1)
    repetition_penalty: float = Field(default=1.0, ge=MIN_REPETITION_PENALTY, le=2)
    presence_penalty: float = Field(default=0.0, ge=-2, le=2)
    stop: list[Annotated[str, Field(min_length=1)]] = Field(default_factory=list)
    seed: int | None = Field(default=None, ge=-(2**63), lt=2**63)


def option_error(error: ValidationError) -> ValueError:
    """The first wrong option of a request, as a request error."""
    issue = error.errors(include_input=False)[0]
    return ValueError(f"{INVALID_REQUEST_PREFIX} {issue['loc'][0]}: {issue['msg']}")


def read_sampling_options(
    parameters: Mapping[str, JsonValue], *, vocab_size: int
) -> SamplingOptions:
    """The sampling values of a request, with those it sets for the thinker alone on top."""
    options: dict[str, JsonValue] = {}
    stop: list[JsonValue] = []
    for layer in (
        parameters,
        *(
            (parameters.get(field) or {}).get(THINKER_STAGE) or {}
            for field in ("stage_sampling", "stage_params")
        ),
    ):
        options.update(layer)
        layer_stop = layer.get("stop") or []
        stop.extend(layer_stop if isinstance(layer_stop, list) else [layer_stop])
    # note (Yanchuan): the stop strings of every layer count, because the client cuts the text at those of the request whatever the thinker is given.
    options["stop"] = stop
    try:
        sampling = SamplingOptions.model_validate(options)
    except ValidationError as error:
        raise option_error(error) from error
    stop_byte_count = sum(len(stop_string.encode()) for stop_string in sampling.stop)
    if sampling.top_k != -1 and not 1 <= sampling.top_k <= vocab_size:
        raise ValueError(
            f"{INVALID_REQUEST_PREFIX} top_k must be -1 or from 1 to {vocab_size}, not {sampling.top_k}"
        )
    elif stop_byte_count > MAX_STOP_BYTES:
        raise ValueError(
            f"{INVALID_REQUEST_PREFIX} the stop strings may have at most {MAX_STOP_BYTES} bytes together, not {stop_byte_count}"
        )
    else:
        return sampling


def read_video_sampling(metadata: Mapping[str, object]) -> VideoSampling:
    """The video sampling a request asks for; what it leaves out keeps its default."""
    if metadata.get("video_total_pixels") is not None:
        raise ValueError(
            f"{INVALID_REQUEST_PREFIX} video_total_pixels is not supported; use video_max_pixels and video_max_frames"
        )
    elif metadata.get("use_audio_in_video"):
        raise ValueError(
            f"{INVALID_REQUEST_PREFIX} use_audio_in_video is not supported; the model takes no audio"
        )
    else:
        pass
    try:
        options = VideoOptions.model_validate(metadata)
    except ValidationError as error:
        raise option_error(error) from error
    # note (Yanchuan): every requested frame is held at its resized size, and a large minimum enlarges each of them.
    check_caller_video_budget(
        max_frames=options.video_max_frames,
        min_pixels=options.video_min_pixels,
        max_pixels=options.video_max_pixels,
        total_pixels=None,
        server_max_pixels=DEFAULT_VIDEO_MAX_PIXELS,
    )
    if options.video_min_pixels is None and options.video_max_pixels is None:
        return VideoSampling(
            frames_per_second=options.video_fps, max_frames=options.video_max_frames
        )
    elif (
        options.video_min_pixels is not None
        and options.video_max_pixels is not None
        and options.video_min_pixels > options.video_max_pixels
    ):
        raise ValueError(
            f"{INVALID_REQUEST_PREFIX} video_min_pixels is above video_max_pixels"
        )
    else:
        return VideoSampling(
            frames_per_second=options.video_fps,
            max_frames=options.video_max_frames,
            min_pixels=options.video_min_pixels,
            max_pixels=options.video_max_pixels,
        )
