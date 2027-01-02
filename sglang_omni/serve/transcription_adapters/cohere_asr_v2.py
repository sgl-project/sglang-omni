# SPDX-License-Identifier: Apache-2.0
"""Cohere ASR v2 transcription response capabilities."""

from sglang_omni.serve.transcription_adapters.base import (
    DefaultTranscriptionAdapter,
    register_transcription_adapter,
)


@register_transcription_adapter("CohereAsrV2")
class CohereAsrV2TranscriptionAdapter(DefaultTranscriptionAdapter):
    @property
    def supports_word_timestamps(self) -> bool:
        return True
