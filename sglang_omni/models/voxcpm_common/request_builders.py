# SPDX-License-Identifier: Apache-2.0
"""OpenAI speech payload lowering shared by VoxCPM and VoxCPM2."""

from __future__ import annotations

import re
from pathlib import Path

import torch

from sglang_omni.models.voxcpm_common.payload_types import (
    DEFAULT_V1_PREFIX_PATCHES,
    DEFAULT_V2_PREFIX_PATCHES,
    ReferenceAudio,
    VoxCPMState,
)
from sglang_omni.proto import StagePayload
from sglang_omni.utils.json import JsonValue


def build_voxcpm_state(payload: StagePayload, *, variant: str) -> VoxCPMState:
    inputs = payload.request.inputs or {}
    params = payload.request.params or {}
    metadata = payload.request.metadata or {}
    tts_params = metadata.get("tts_params")
    if not isinstance(tts_params, dict):
        tts_params = {}
    else:
        pass

    text, references = normalize_inputs(inputs)
    if not text.strip():
        raise ValueError(f"{variant} requires non-empty input text")
    else:
        pass
    if len(references) > 1:
        raise ValueError(f"{variant} accepts at most one reference audio")
    else:
        pass

    reference = references[0] if references else None
    if reference is None and tts_params.get("ref_audio") is not None:
        reference = reference_from_value(tts_params["ref_audio"])
    else:
        pass
    reference_text = reference.get("text") if reference is not None else None
    if reference_text is None:
        reference_text = tts_params.get("ref_text")
    else:
        pass

    dual_reference = tts_params.get("reference_mode") == "ref_continuation"
    if reference_text is not None and not isinstance(reference_text, str):
        raise ValueError(f"{variant} ref_text must be a string")
    elif dual_reference and (
        variant != "voxcpm2" or reference is None or reference_text is None
    ):
        raise ValueError(
            "ref_continuation requires VoxCPM2, reference audio and ref_text"
        )
    elif reference is None and reference_text is not None:
        raise ValueError(f"{variant} ref_text requires reference audio")
    elif reference is None:
        reference_mode = "none"
        reference_audio = None
    else:
        reference_audio = normalize_reference_audio(reference)
        if dual_reference:
            reference_mode = "ref_continuation"
        elif variant == "voxcpm" or reference_text is not None:
            reference_mode = "continuation"
        else:
            reference_mode = "isolated"

    return VoxCPMState(
        variant=variant,
        target_text=re.sub(r"\s+", " ", text),
        reference_text=reference_text,
        reference_audio=reference_audio,
        reference_mode=reference_mode,
        generation_kwargs=build_generation_kwargs(
            params, tts_params=tts_params, variant=variant
        ),
        # The terminal adapter resolves this from the loaded AudioVAE config.
        sample_rate=0,
    )


def build_generation_kwargs(
    params: dict[str, JsonValue | bytes],
    *,
    tts_params: dict[str, JsonValue | bytes],
    variant: str,
) -> dict[str, int | float]:
    defaults = {
        "max_new_tokens": 4096,
        "min_len": 2,
        "inference_timesteps": 10,
        "cfg_value": 2.0,
        "temperature": 1.0,
        "streaming_prefix_len": (
            DEFAULT_V1_PREFIX_PATCHES
            if variant == "voxcpm"
            else DEFAULT_V2_PREFIX_PATCHES
        ),
    }
    values: dict[str, JsonValue | bytes] = dict(defaults)
    aliases = {
        "max_len": "max_new_tokens",
        "max_tokens": "max_new_tokens",
    }
    for source in (tts_params, params):
        for field in defaults:
            if source.get(field) is not None:
                values[field] = source[field]
            else:
                pass
        for alias, field in aliases.items():
            if source.get(alias) is not None:
                values[field] = source[alias]
            else:
                pass
        if source.get("seed") is not None:
            values["seed"] = source["seed"]
        else:
            pass

    numeric_values: dict[str, int | float] = {}
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError(f"VoxCPM {name} must be numeric")
        elif name in ("cfg_value", "temperature"):
            numeric_values[name] = float(value)
        elif isinstance(value, float) and not value.is_integer():
            raise ValueError(f"VoxCPM {name} must be an integer")
        else:
            numeric_values[name] = int(value)
    if "seed" in numeric_values and not -(2**63) <= numeric_values["seed"] < 2**64:
        raise ValueError("VoxCPM seed must be in the PyTorch range [-2**63, 2**64 - 1]")
    else:
        pass
    if params.get("min_len") is None and tts_params.get("min_len") is None:
        numeric_values["min_len"] = min(
            numeric_values["min_len"], numeric_values["max_new_tokens"] - 1
        )
    else:
        pass
    validate_generation_kwargs(numeric_values)
    return numeric_values


def normalize_inputs(inputs: object) -> tuple[str, list[dict[str, JsonValue | bytes]]]:
    if isinstance(inputs, str):
        return inputs, []
    elif not isinstance(inputs, dict):
        raise ValueError("VoxCPM input text must be a string")
    else:
        text = inputs.get("text", inputs.get("input", ""))
    if not isinstance(text, str):
        raise ValueError("VoxCPM input text must be a string")
    else:
        pass
    references = inputs.get("references")
    if references is None:
        return text, []
    elif not isinstance(references, list):
        raise ValueError("VoxCPM references must be a list")
    else:
        pass
    if any(not isinstance(reference, dict) for reference in references):
        raise ValueError("VoxCPM references must be objects")
    else:
        pass
    return text, [dict(reference) for reference in references]


def reference_from_value(value: object) -> dict[str, JsonValue | bytes]:
    if isinstance(value, dict):
        return dict(value)
    elif isinstance(value, (bytes, bytearray)):
        return {"bytes": bytes(value)}
    elif isinstance(value, str) and value.startswith("data:"):
        header, separator, data = value.partition(",")
        if not separator or ";base64" not in header:
            raise ValueError("VoxCPM ref_audio data URI must be base64 encoded")
        else:
            pass
        media_type = header.removeprefix("data:").split(";", 1)[0] or "audio/wav"
        return {"data": data, "media_type": media_type}
    elif isinstance(value, (str, Path)):
        return {"audio_path": str(value)}
    else:
        raise ValueError("VoxCPM reference must be a path, audio bytes or a descriptor")


def normalize_reference_audio(
    reference: dict[str, JsonValue | bytes],
) -> ReferenceAudio:
    path = reference.get("audio_path")
    if isinstance(path, (str, Path)):
        return {"audio_path": str(path)}
    elif path is not None:
        raise ValueError("VoxCPM reference audio_path must be a path")
    else:
        pass
    for key in ("ref_audio", "audio"):
        if reference.get(key) is not None:
            return normalize_reference_audio(reference_from_value(reference[key]))
        else:
            pass
    content = reference.get("bytes")
    if isinstance(content, (bytes, bytearray)):
        return {"bytes": bytes(content)}
    elif isinstance(content, list) and all(
        type(value) is int and 0 <= value <= 255 for value in content
    ):
        return {"bytes": bytes(content)}
    elif content is not None:
        raise ValueError(
            "VoxCPM reference bytes must be a byte buffer or list of octets"
        )
    else:
        pass
    data = reference.get("base64") or reference.get("data")
    if isinstance(data, (bytes, bytearray)):
        data = data.decode("ascii")
    else:
        pass
    if isinstance(data, str):
        return {
            "data": data,
            "media_type": str(reference.get("media_type") or "audio/wav"),
        }
    else:
        pass
    raise ValueError("VoxCPM reference has no audio payload")


def validate_generation_kwargs(values: dict[str, int | float]) -> None:
    if values["max_new_tokens"] < 1:
        raise ValueError("VoxCPM max_new_tokens must be positive")
    else:
        pass
    if values["min_len"] < 0 or values["min_len"] >= values["max_new_tokens"]:
        raise ValueError("VoxCPM min_len must be >= 0 and below max_new_tokens")
    else:
        pass
    if values["inference_timesteps"] < 1:
        raise ValueError("VoxCPM inference_timesteps must be positive")
    elif values["inference_timesteps"] >= torch.iinfo(torch.int64).max:
        raise ValueError("VoxCPM inference_timesteps plus one must fit in int64")
    else:
        pass
    for field in ("cfg_value", "temperature"):
        if not 0 <= values[field] <= torch.finfo(torch.float32).max:
            raise ValueError(f"VoxCPM {field} must be non-negative and finite in FP32")
        else:
            pass
    if values["streaming_prefix_len"] < 1:
        raise ValueError("VoxCPM streaming_prefix_len must be positive")
    else:
        pass


__all__ = ["build_generation_kwargs", "build_voxcpm_state"]
