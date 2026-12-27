# SPDX-License-Identifier: Apache-2.0
"""ACE Music request validation and text prompt construction."""

from __future__ import annotations

import math
from typing import Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field

from sglang_omni.models.ace_music_flash.condition import Condition
from sglang_omni.models.ace_music_flash.constants import (
    MAX_DURATION_SECONDS,
    MAX_MODEL_OUTPUT_TOKENS,
    MAX_PROMPT_CHARS,
    MUSIC_TOKEN_RATE_HZ,
    MUSIC_TOKEN_VOCAB_SIZE,
    SAMPLING_DEFAULTS,
)
from sglang_omni.proto.request import StagePayload

SYSTEM_PROMPT = (
    "# Instruction\nGenerate audio semantic tokens based on the given conditions:"
)


class AceMusicFlashRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    caption: str = Field(min_length=1)
    lyrics: str
    use_abc: bool = False
    seed: int | None = Field(default=None, ge=0, lt=2**63)
    duration_seconds: float | None = Field(default=None, gt=0, le=MAX_DURATION_SECONDS)
    temperature: float = Field(default=1.0, ge=0.05, le=2.0)
    top_p: float = Field(default=0.95, gt=0, le=1)
    top_k: int = Field(default=100, ge=1, le=1000)
    max_new_tokens: int = Field(
        default=MAX_MODEL_OUTPUT_TOKENS, ge=1, le=MAX_MODEL_OUTPUT_TOKENS
    )


class AceMusicFlashTokenizer(Protocol):
    eos_token_id: int | None

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str: ...

    def convert_tokens_to_ids(self, token: str) -> int | None: ...


def build_request(payload: StagePayload) -> AceMusicFlashRequest:
    request = payload.request
    tts_params = request.metadata.get("tts_params")
    if not isinstance(tts_params, dict):
        raise ValueError("ACE Music requires a /v1/audio/speech request")
    else:
        pass
    if not isinstance(request.inputs, str):
        raise ValueError("ACE Music lyrics must be a string")
    else:
        pass
    parameters = request.params
    stage_parameters = parameters.get("stage_params")
    if stage_parameters is None:
        ace_parameters: dict[str, object] = {}
    elif not isinstance(stage_parameters, dict):
        raise ValueError("ACE Music stage_params must be a mapping")
    else:
        raw_ace_parameters = stage_parameters.get("ace_music_ar", {})
        if not isinstance(raw_ace_parameters, dict):
            raise ValueError("ACE Music stage_params.ace_music_ar must be a mapping")
        else:
            ace_parameters = raw_ace_parameters
    if parameters.get("stream", False):
        raise ValueError("ACE Music currently requires stream=false")
    else:
        pass
    if tts_params.get("speed", 1.0) != 1.0:
        raise ValueError("ACE Music only supports speed=1.0")
    elif tts_params.get("voice", "default") not in (None, "", "default"):
        raise ValueError("ACE Music does not support voice selection")
    else:
        pass
    caption = ace_parameters.get("caption", tts_params.get("instructions"))
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError(
            "ACE Music requires caption text in instructions or stage_params"
        )
    else:
        pass
    values = {
        "caption": caption,
        "lyrics": request.inputs,
        "use_abc": ace_parameters.get(
            "use_abc", tts_params.get("abc", parameters.get("abc", False))
        ),
        "seed": ace_parameters.get(
            "seed", tts_params.get("seed", parameters.get("seed"))
        ),
        "duration_seconds": ace_parameters.get(
            "duration_seconds",
            tts_params.get("duration", parameters.get("duration")),
        ),
        **{
            name: request_parameter(
                ace_parameters, parameters, name, SAMPLING_DEFAULTS["music"][name]
            )
            for name in ("temperature", "top_p", "top_k")
        },
        "max_new_tokens": request_parameter(
            ace_parameters, parameters, "max_new_tokens", MAX_MODEL_OUTPUT_TOKENS
        ),
    }
    try:
        return AceMusicFlashRequest.model_validate(values)
    except ValueError as error:
        raise ValueError(f"ACE Music request: {error}") from error


def request_parameter(
    stage_parameters: dict[str, object],
    sampling_parameters: dict[str, object],
    name: str,
    default: object,
) -> object:
    value = stage_parameters.get(name)
    if value is None:
        value = sampling_parameters.get(name)
    else:
        pass
    return default if value is None else value


def build_prompt(request: AceMusicFlashRequest) -> str:
    lyrics = request.lyrics.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lyrics = "\n".join(line.strip() for line in lyrics.splitlines())
    if not lyrics.strip():
        lyrics = "[Instrumental]"
    else:
        pass
    user_prompt = f"# Caption\n{request.caption.strip()}\n\n# Lyric\n{lyrics}\n"[
        :MAX_PROMPT_CHARS
    ]
    reference = f"\n\n# Reference\nnone\nuse_abc: {str(request.use_abc).lower()}"
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}{reference}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def generated_condition_and_tokens(
    output_ids: list[int],
    tokenizer: AceMusicFlashTokenizer,
    request: AceMusicFlashRequest,
) -> tuple[Condition, list[int]]:
    first_music_token = tokenizer.convert_tokens_to_ids("<|00000|>")
    last_music_token = tokenizer.convert_tokens_to_ids("<|32767|>")
    if first_music_token is None or last_music_token is None:
        raise ValueError("ACE Music tokenizer is missing the music-token range")
    elif last_music_token - first_music_token + 1 != MUSIC_TOKEN_VOCAB_SIZE:
        raise ValueError(
            "ACE Music music-token IDs must be one contiguous 32768-token range"
        )
    else:
        pass
    music_tokens = [
        token_id - first_music_token
        for token_id in output_ids
        if first_music_token <= token_id <= last_music_token
    ]
    if not music_tokens:
        raise ValueError("ACE Music language model emitted no music tokens")
    else:
        pass
    generated_text = tokenizer.decode(output_ids, skip_special_tokens=False)
    if "<think>" in generated_text:
        plan_text = generated_text.split("<think>", 1)[1].split("</think>", 1)[0]
    else:
        plan_text = ""
    try:
        plan = yaml.safe_load(plan_text) if plan_text.strip() else {}
    except yaml.YAMLError:
        plan = {}
    if not isinstance(plan, dict):
        plan = {}
    else:
        pass
    caption_value = plan.get("caption")
    caption = (
        caption_value.strip()
        if isinstance(caption_value, str) and caption_value.strip()
        else request.caption
    )
    duration_value = plan.get("duration")
    if request.duration_seconds is not None:
        duration_seconds = request.duration_seconds
    elif (
        isinstance(duration_value, (int, float))
        and not isinstance(duration_value, bool)
        and math.isfinite(duration_value)
        and 0 < duration_value <= MAX_DURATION_SECONDS
    ):
        duration_seconds = float(duration_value)
    else:
        duration_seconds = max(2.0, len(music_tokens) / MUSIC_TOKEN_RATE_HZ)
    return (
        Condition(
            caption=caption,
            lyrics=request.lyrics or "[Instrumental]",
            duration_seconds=duration_seconds,
            bpm=metadata_value(plan.get("bpm")),
            timesignature=metadata_value(plan.get("timesignature")),
            keyscale=metadata_string(plan.get("keyscale")),
            vocal_language=metadata_string(plan.get("language")),
        ),
        music_tokens,
    )


def metadata_value(value: object) -> str | int | float | None:
    if isinstance(value, bool):
        return None
    elif isinstance(value, (str, int, float)):
        return value
    else:
        return None


def metadata_string(value: object) -> str | None:
    return value if isinstance(value, str) else None


__all__ = [
    "AceMusicFlashRequest",
    "AceMusicFlashTokenizer",
    "build_prompt",
    "build_request",
    "generated_condition_and_tokens",
]
