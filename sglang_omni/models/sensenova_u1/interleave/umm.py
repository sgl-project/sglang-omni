# SPDX-License-Identifier: Apache-2.0
"""SenseNova-U1 interleaved generation on the shared UMM controller.

U1 decides by itself when an image starts, so one answer is one phase that runs the model's own interleaving loop on a single KV state, and the controller returns its text and image segments in order.
"""

from __future__ import annotations

import math
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from sglang_omni.models.sensenova_u1.native.image_edit import DEFAULT_INPUT_MAX_PIXELS
from sglang_omni.models.sensenova_u1.native.options import RESOLUTION_ALIGNMENT
from sglang_omni.pipeline.umm import (
    CloseReason,
    JSONValue,
    UMMContext,
    UMMOutput,
    UMMRequestError,
    UMMStep,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.native_chat_scheduler import build_chat_fields

PHASE = "interleave"
IMAGE_PLACEHOLDER = "<image>"
# Defaults of the SenseNova-U1 interleave example and of interleave_gen.
DEFAULT_SEED = 42
MIN_SEED = -(1 << 63)
MAX_SEED = (1 << 63) - 1
DEFAULT_MAX_NEW_TOKENS = 8192
INTERLEAVE_SYSTEM_MESSAGE = (
    "You are a multimodal assistant capable of reasoning with both text and images. You support two modes:\n\n"
    "Think Mode: When reasoning is needed, you MUST start with a <think></think> block and place all reasoning inside it. "
    "You MUST interleave text with generated images using tags like <image1>, <image2>. Images can ONLY be generated between "
    "<think> and </think>, and may be referenced in the final answer.\n\n"
    "Non-Think Mode: When no reasoning is needed, directly provide the answer without reasoning. Do not use tags like "
    "<image1>, <image2>; present any images naturally alongside the text.\n\n"
    "After the think block, always provide a concise, user-facing final answer. The answer may include text, images, or both. "
    "Match the user's language in both reasoning and the final answer."
)
# Sampling fields that no request may set to a value other than their default, since the loop has no implementation for them.
UNSUPPORTED_SAMPLING_FIELDS = ("min_p", "epsilon_cutoff")


class InterleaveStageParams(BaseModel):
    """stage_params.interleave of a request; the defaults are those of the SenseNova-U1 interleave example."""

    model_config = ConfigDict(extra="forbid")

    # (width, height); None follows the first input image, else the example's 16:9 bucket.
    image_size: tuple[int, int] | None = None
    num_steps: int = Field(default=50, ge=1, le=200)
    cfg_scale: float = Field(default=4.0, ge=0)
    img_cfg_scale: float = Field(default=1.0, ge=0)
    cfg_norm: Literal["none", "global", "channel"] = "none"
    timestep_shift: float = Field(default=3.0, gt=0)
    enable_timestep_shift: bool = True
    cfg_interval: tuple[float, float] = (0.0, 1.0)
    t_eps: float = Field(default=0.02, ge=0)
    max_images: int = Field(default=10, ge=1, le=32)
    think_mode: bool = True

    @field_validator("image_size")
    @classmethod
    def check_image_size(cls, value: tuple[int, int] | None) -> tuple[int, int] | None:
        if value is None:
            return value
        elif any(side < 64 or side % RESOLUTION_ALIGNMENT for side in value):
            raise ValueError("image_size sides must be multiples of 32 and at least 64")
        elif value[0] * value[1] > DEFAULT_INPUT_MAX_PIXELS:
            raise ValueError(
                f"image_size must fit within {DEFAULT_INPUT_MAX_PIXELS} pixels"
            )
        else:
            return value


class SamplingFields(TypedDict):
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float


class ImageFields(TypedDict):
    image_size: list[int] | None
    num_steps: int
    cfg_scale: float
    img_cfg_scale: float
    cfg_norm: Literal["none", "global", "channel"]
    timestep_shift: float
    enable_timestep_shift: bool
    cfg_interval: list[float]
    t_eps: float
    max_images: int


class InterleavePhaseInput(TypedDict):
    """What the interleave stage receives for one request; images are data URLs in prompt order."""

    prompt: str
    images: list[str]
    system_message: str
    think_mode: bool
    max_new_tokens: int
    seed: int
    sampling: SamplingFields
    # None answers in text without starting images.
    image: ImageFields | None


class InterleaveSegment(TypedDict):
    kind: Literal["text", "image"]
    data: JSONValue


class InterleavePhaseResult(TypedDict):
    segments: list[InterleaveSegment]
    finish_reason: Literal["stop", "length", "image_limit"]
    prompt_tokens: int
    generated_tokens: int


def number_field(params: dict[str, object], name: str, default: float) -> float:
    value = params.get(name)
    if value is None:
        return default
    elif (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise UMMRequestError(f"{name} must be a finite number")
    else:
        return float(value)


def sampling_fields(params: dict[str, object]) -> SamplingFields:
    """Top-level sampling fields; unset ones decode greedily as interleave_gen does."""
    for name in UNSUPPORTED_SAMPLING_FIELDS:
        if params.get(name) is not None:
            raise UMMRequestError(f"SenseNova-U1 interleaving does not support {name}")
        else:
            pass
    if params.get("stop") or params.get("stop_token_ids"):
        raise UMMRequestError(
            "SenseNova-U1 interleaving does not support stop sequences"
        )
    else:
        pass
    temperature = number_field(params, "temperature", 0.0)
    top_p = number_field(params, "top_p", 1.0)
    top_k = int(number_field(params, "top_k", 0))
    repetition_penalty = number_field(params, "repetition_penalty", 1.0)
    if temperature < 0 or not 0 < top_p <= 1 or repetition_penalty <= 0:
        raise UMMRequestError(
            "temperature must be >= 0, top_p in (0, 1] and repetition_penalty > 0"
        )
    else:
        return SamplingFields(
            temperature=temperature,
            top_p=top_p,
            # A negative top_k disables it, as in the OpenAI-compatible servers.
            top_k=max(top_k, 0),
            repetition_penalty=repetition_penalty,
        )


def stage_params(params: dict[str, object]) -> InterleaveStageParams:
    raw = params.get("stage_params") or {}
    if not isinstance(raw, dict):
        raise UMMRequestError("stage_params must be a mapping")
    else:
        pass
    try:
        return InterleaveStageParams.model_validate(raw.get(PHASE, {}))
    except ValidationError as exc:
        raise UMMRequestError(f"stage_params.{PHASE}: {exc}") from exc


def text_content(content: object) -> str:
    if isinstance(content, str):
        return content
    elif isinstance(content, list) and all(
        isinstance(part, dict) and part.get("type") == "text" for part in content
    ):
        return "".join(str(part.get("text", "")) for part in content)
    else:
        raise UMMRequestError("system content must be text")


def image_url(part: dict[str, object]) -> str:
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    else:
        pass
    if isinstance(url, str) and url.startswith("data:image/"):
        return url
    else:
        raise UMMRequestError("input images must be base64 data URLs")


def user_prompt(content: object) -> tuple[str, list[str]]:
    """Renders user content the way the checkpoint's chat template does.

    Text parts join without a separator and each image part becomes an image placeholder followed by a newline. When the text already carries placeholders, the images fill them in order instead.
    """
    if isinstance(content, str):
        parts: list[object] = [{"type": "text", "text": content}]
    elif isinstance(content, list):
        parts = content
    else:
        raise UMMRequestError("user content must be text or a list of parts")
    texts: list[str] = []
    images: list[str] = []
    rendered: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            raise UMMRequestError("user content parts must be mappings")
        elif part.get("type") == "text":
            texts.append(str(part.get("text", "")))
            rendered.append(texts[-1])
        elif part.get("type") == "image_url":
            images.append(image_url(part))
            rendered.append(IMAGE_PLACEHOLDER + "\n")
        else:
            raise UMMRequestError(f"unsupported user content part {part.get('type')!r}")
    joined_text = "".join(texts)
    placeholders = joined_text.count(IMAGE_PLACEHOLDER)
    if placeholders == 0:
        prompt = "".join(rendered)
    elif placeholders == len(images):
        prompt = joined_text
    else:
        raise UMMRequestError(
            f"the text has {placeholders} image placeholders for {len(images)} images"
        )
    if not prompt.strip():
        raise UMMRequestError("the request has no user content")
    else:
        return prompt, images


def phase_input(
    request: OmniRequest, messages: list[dict[str, object]]
) -> InterleavePhaseInput:
    system_message: str | None = None
    user_messages = []
    for message in messages:
        role = message.get("role")
        if role == "system" and system_message is None and not user_messages:
            system_message = text_content(message.get("content"))
        elif role == "user":
            user_messages.append(message)
        else:
            raise UMMRequestError(
                "SenseNova-U1 interleaving takes one user turn and an optional system message"
            )
    if len(user_messages) != 1:
        raise UMMRequestError("SenseNova-U1 interleaving takes exactly one user turn")
    else:
        pass
    prompt, images = user_prompt(user_messages[0].get("content"))
    params = request.params
    options = stage_params(params)
    modalities = request.metadata.get("output_modalities") or ["text"]
    if not isinstance(modalities, list) or not set(modalities) <= {"text", "image"}:
        raise UMMRequestError("SenseNova-U1 returns text, or text and images")
    else:
        pass
    seed = params.get("seed")
    if seed is None:
        seed = DEFAULT_SEED
    elif not isinstance(seed, int) or not MIN_SEED <= seed <= MAX_SEED:
        raise UMMRequestError("seed must fit in a signed 64-bit integer")
    else:
        pass
    max_new_tokens = params.get("max_new_tokens")
    if "image" in modalities:
        default_system_message = INTERLEAVE_SYSTEM_MESSAGE
        image: ImageFields | None = ImageFields(
            image_size=None if options.image_size is None else list(options.image_size),
            num_steps=options.num_steps,
            cfg_scale=options.cfg_scale,
            img_cfg_scale=options.img_cfg_scale,
            cfg_norm=options.cfg_norm,
            timestep_shift=options.timestep_shift,
            enable_timestep_shift=options.enable_timestep_shift,
            cfg_interval=list(options.cfg_interval),
            t_eps=options.t_eps,
            max_images=options.max_images,
        )
    else:
        default_system_message = ""
        image = None
    return InterleavePhaseInput(
        prompt=prompt,
        images=images,
        system_message=(
            default_system_message if system_message is None else system_message
        ),
        think_mode=options.think_mode,
        max_new_tokens=(
            int(max_new_tokens)
            if isinstance(max_new_tokens, int)
            else DEFAULT_MAX_NEW_TOKENS
        ),
        seed=seed,
        sampling=sampling_fields(params),
        image=image,
    )


class SenseNovaU1UMMAdapter:
    """Stateless: every request is one interleave phase."""

    def __init__(self, model_path: str) -> None:
        """The controller builds every adapter with the model path; this one keeps no checkpoint state."""

    def start(self, context: UMMContext) -> UMMStep:
        request = context.request
        try:
            native_request = OmniRequest(request.inputs, {}, request.metadata)
            messages = build_chat_fields(
                StagePayload(context.execution_id, native_request, None),
                "",
                set(),
                PHASE,
            )["messages"]
        except ValueError as exc:
            raise UMMRequestError(str(exc)) from exc
        return UMMStep(
            PHASE,
            OmniRequest(
                phase_input(request, messages), request.params, request.metadata
            ),
        )

    def advance(self, context: UMMContext, phase: str, result: object) -> UMMStep:
        if (
            phase != PHASE
            or not isinstance(result, dict)
            or not isinstance(result.get("segments"), list)
        ):
            raise ValueError(
                f"SenseNova-U1 adapter received an unexpected {phase!r} result"
            )
        else:
            return UMMStep(
                outputs=tuple(
                    UMMOutput(segment["kind"], segment["data"])
                    for segment in result["segments"]
                )
            )

    def usage(self, context: UMMContext) -> int:
        return 0

    def close(self, context: UMMContext, reason: CloseReason) -> None:
        pass
