# SPDX-License-Identifier: Apache-2.0
"""GLM-ASR transcribes speech without predicting a language label."""

from sglang_omni.serve.transcription_adapters.base import (
    DefaultTranscriptionAdapter,
    register_transcription_adapter,
)


@register_transcription_adapter("GlmAsrForConditionalGeneration")
class GlmAsrTranscriptionAdapter(DefaultTranscriptionAdapter):
    def reported_language(self, language: str | None) -> None:
        # The upload's language hint is neither enforced nor verified by GLM-ASR.
        return None
