# SPDX-License-Identifier: Apache-2.0
"""Validate audio references before scheduling synthesis."""

from sglang_omni.serve.protocol import CreateSpeechRequest, SpeechReference
from sglang_omni.serve.speech_errors import bad_request
from sglang_omni.serve.speech_service import (
    SpeechRequestUpdates,
    SpeechRequestValidator,
)


class IndexTTS2SpeechRequestValidator(SpeechRequestValidator):
    def normalize_speech_reference(self, reference: SpeechReference) -> SpeechReference:
        if reference.vq_codes is not None or reference.speaker_embedding is not None:
            raise bad_request("IndexTTS-2 expects audio", param="references")
        elif reference.text:
            raise bad_request(
                "IndexTTS-2 does not use a transcript", param="references"
            )
        else:
            return super().normalize_speech_reference(reference)

    def prepare_generation_updates(
        self, request: CreateSpeechRequest
    ) -> SpeechRequestUpdates:
        if request.stream:
            raise bad_request("IndexTTS-2 returns a complete waveform", param="stream")
        else:
            return super().prepare_generation_updates(request)
