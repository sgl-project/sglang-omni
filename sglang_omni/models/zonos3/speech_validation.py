# SPDX-License-Identifier: Apache-2.0
"""Numbered voice references for Zonos3 chat-layout checkpoints."""

from pydantic import Field

from sglang_omni.models.zonos3.chat_format import MAX_SPEAKER_NUMBER
from sglang_omni.serve.protocol import (
    CreateSpeechBatchRequest,
    CreateSpeechRequest,
    SpeechReference,
    SpeechStreamSessionConfig,
)
from sglang_omni.serve.speech_service import SpeechRequestValidator


class Zonos3SpeechReference(SpeechReference):
    speaker: int | None = Field(default=None, strict=True, ge=1, le=MAX_SPEAKER_NUMBER)


class Zonos3SpeechRequest(CreateSpeechRequest):
    references: list[Zonos3SpeechReference] | None = None


class Zonos3SpeechBatchRequest(CreateSpeechBatchRequest):
    references: list[Zonos3SpeechReference] | None = None


class Zonos3SpeechSessionConfig(SpeechStreamSessionConfig):
    references: list[Zonos3SpeechReference] | None = None


class Zonos3ChatSpeechRequestValidator(SpeechRequestValidator):
    reference_model = Zonos3SpeechReference
    request_model = Zonos3SpeechRequest
    batch_request_model = Zonos3SpeechBatchRequest
    session_config_model = Zonos3SpeechSessionConfig
