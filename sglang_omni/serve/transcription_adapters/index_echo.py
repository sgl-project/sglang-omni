# SPDX-License-Identifier: Apache-2.0
"""Expose Echo's bilingual timestamp lines through the subtitle endpoints."""

from sglang_omni.models.index_translate.cues import parse_cues
from sglang_omni.serve.protocol import (
    TranscriptionSegment,
    TranscriptionVerboseResponse,
)
from sglang_omni.serve.transcription_adapters.base import (
    TranscriptionAdapter,
    register_transcription_adapter,
)


@register_transcription_adapter("IndexEchoS2TT")
class EchoSubtitleAdapter(TranscriptionAdapter):
    @property
    def supports_segment_timestamps(self) -> bool:
        return True

    def build_verbose_response(
        self, text: str, language: str | None, audio_duration_s: float
    ) -> TranscriptionVerboseResponse:
        segments = [
            TranscriptionSegment(id=index, start=start, end=end, text=lines)
            for index, (start, end, lines) in enumerate(parse_cues(text))
        ]
        return TranscriptionVerboseResponse(
            language=language, duration=audio_duration_s, text=text, segments=segments
        )

    def build_timestamped_response(
        self, text: str, language: str | None, audio_duration_s: float
    ) -> TranscriptionVerboseResponse:
        response = self.build_verbose_response(text, language, audio_duration_s)
        if text and not response.segments:
            raise ValueError("Index-Echo did not generate subtitle timestamps")
        else:
            return response
