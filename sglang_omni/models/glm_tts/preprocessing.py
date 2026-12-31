# SPDX-License-Identifier: Apache-2.0
"""Prepare a voice reference and the Llama prefix for one utterance."""

from __future__ import annotations

from dataclasses import dataclass, field

import tiktoken
import torch

from sglang_omni.models.glm_tts.constants import CONTEXT_LENGTH
from sglang_omni.models.glm_tts.reference import GlmTtsReference
from sglang_omni.models.glm_tts.tokenizer import SEGMENT_TOKENS, encode_prompt
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.pipeline_state import (
    DeclarativeStateBase,
    store_state,
    wire,
)
from sglang_omni.utils.audio import decode_audio
from sglang_omni.utils.audio_payload import audio_data_uri_from_reference


@dataclass
class GlmTtsState(DeclarativeStateBase):
    input_ids: list[int] = field(default_factory=list)
    min_speech_tokens: int = 0
    max_speech_tokens: int = 0
    prompt_codes: torch.Tensor | None = wire(None, codec="typed_tensor")
    prompt_mel: torch.Tensor | None = wire(None, codec="typed_tensor")
    speaker_embedding: torch.Tensor | None = wire(None, codec="typed_tensor")
    pending: list[tuple[list[int], int]] = field(default_factory=list)
    previous_codes: list[list[int]] = field(default_factory=list)
    speech_codes: list[int] = field(default_factory=list)


def speech_inputs(request: OmniRequest) -> tuple[str, str, str]:
    inputs = request.inputs
    if isinstance(inputs, dict):
        text = inputs.get("text")
        references = inputs.get("references")
    else:
        raise ValueError(
            "GLM-TTS request: expected text and a transcribed voice reference"
        )

    if not isinstance(text, str) or not text.strip():
        raise ValueError("GLM-TTS request: expected nonempty text")
    elif not isinstance(references, list) or len(references) != 1:
        raise ValueError("GLM-TTS request: expected exactly one voice reference")
    elif not isinstance(references[0], dict):
        raise ValueError("GLM-TTS request: invalid voice reference")
    else:
        reference = references[0]
    transcript = reference.get("text")
    audio = audio_data_uri_from_reference(reference) or reference.get("audio_path")
    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError("GLM-TTS request: expected a reference transcript")
    elif not isinstance(audio, str) or not audio:
        raise ValueError("GLM-TTS request: expected reference audio")
    else:
        return text, transcript, audio


def speech_token_limits(
    target_length: int, prompt_length: int, requested: int | None
) -> tuple[int, int]:
    if target_length > SEGMENT_TOKENS:
        raise ValueError(
            f"GLM-TTS request: split input into segments of at most {SEGMENT_TOKENS} text tokens"
        )
    else:
        pass
    # note (Haoyang Ping): Only target text determines duration. Keep one free scheduler slot.
    lower = target_length * 2
    upper = target_length * 20
    if requested is not None:
        lower, upper = min(lower, requested), min(upper, requested)
    else:
        pass
    available = CONTEXT_LENGTH - prompt_length - 1
    if lower <= 0 or lower > available:
        raise ValueError(
            "GLM-TTS request: utterance exceeds the model context. Split the input text."
        )
    else:
        return lower, min(available, upper)


@torch.inference_mode()
def preprocess(
    payload: StagePayload,
    tokenizer: tiktoken.Encoding,
    encoder: GlmTtsReference,
) -> StagePayload:
    request = payload.request
    text, transcript, audio = speech_inputs(request)
    requested = request.params.get("max_new_tokens")
    if requested is not None and (not isinstance(requested, int) or requested <= 0):
        raise ValueError("GLM-TTS request: max_new_tokens must be positive")
    elif request.params.get("temperature") is not None:
        raise ValueError("GLM-TTS request: custom temperature is not supported")
    else:
        waveform, sample_rate = decode_audio(audio, source_name="ref_audio", mono=False)
    codes, mel, speaker = encoder.encode(waveform, sample_rate)
    prompts = encode_prompt(tokenizer, transcript, text, codes.tolist())
    (input_ids, target_length), *pending = prompts
    minimum, maximum = speech_token_limits(target_length, len(input_ids), requested)
    return store_state(
        payload,
        GlmTtsState(
            input_ids=input_ids,
            pending=pending,
            min_speech_tokens=minimum,
            max_speech_tokens=maximum,
            prompt_codes=codes,
            prompt_mel=mel,
            speaker_embedding=speaker,
            prompt_tokens=len(input_ids),
            speech_input_tokens=codes.numel(),
        ),
    )
