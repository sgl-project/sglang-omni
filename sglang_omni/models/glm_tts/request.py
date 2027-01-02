# SPDX-License-Identifier: Apache-2.0
"""GLM-TTS speech API constraints."""

from sglang_omni.serve.protocol import CreateSpeechRequest, SpeechReference
from sglang_omni.serve.speech_errors import bad_request
from sglang_omni.serve.speech_service import (
    SpeechRequestUpdates,
    SpeechRequestValidator,
)


class GlmTtsSpeechRequestValidator(SpeechRequestValidator):
    def normalize_speech_reference(self, reference: SpeechReference) -> SpeechReference:
        if reference.vq_codes is not None or reference.speaker_embedding is not None:
            raise bad_request(
                "GLM-TTS expects audio rather than precomputed features",
                param="references",
            )
        else:
            normalized = super().normalize_speech_reference(reference)
        if not normalized.data and not normalized.audio_path:
            raise bad_request("Reference audio is required", param="references")
        else:
            return normalized

    def prepare_generation_updates(
        self, request: CreateSpeechRequest
    ) -> SpeechRequestUpdates:
        if request.stream:
            raise bad_request(
                "GLM-TTS returns one complete waveform per request", param="stream"
            )
        else:
            return super().prepare_generation_updates(request)
