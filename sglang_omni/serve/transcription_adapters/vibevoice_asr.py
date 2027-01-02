# SPDX-License-Identifier: Apache-2.0
"""Turn VibeVoice speaker turns into transcripts and timed subtitles."""

from __future__ import annotations

from pydantic import BaseModel, Field, ValidationError
from pydantic_core import from_json

from sglang_omni.serve.protocol import (
    TranscriptionSegment,
    TranscriptionVerboseResponse,
)
from sglang_omni.serve.transcription_adapters.base import (
    TranscriptionAdapter,
    register_transcription_adapter,
)


class SpeakerTurn(BaseModel):
    start_seconds: float = Field(alias="Start", ge=0, allow_inf_nan=False)
    end_seconds: float = Field(alias="End", ge=0, allow_inf_nan=False)
    speaker: int = Field(alias="Speaker", ge=0)
    content: str = Field(alias="Content")


def parse_turns(text: str, duration: float = 0.0) -> list[SpeakerTurn]:
    remaining = text.strip().removeprefix("assistant").lstrip()
    if remaining.startswith("["):
        try:
            values = from_json(remaining, allow_partial=True)
        except ValueError:
            return []
    else:
        return []
    turns = []
    for value in values:
        try:
            turn = SpeakerTurn.model_validate(value)
        except ValidationError:
            continue
        else:
            if (
                turn.end_seconds > turn.start_seconds
                and (duration <= 0 or turn.start_seconds < duration)
                and turn.content.strip()
            ):
                turns.append(turn)
            else:
                continue
    return turns


@register_transcription_adapter("VibeVoiceAsr")
class VibeVoiceAsrAdapter(TranscriptionAdapter):
    raw_verbose_input = True

    @property
    def supports_segment_timestamps(self) -> bool:
        return True

    @property
    def supports_keyterms(self) -> bool:
        return True

    def postprocess_text(self, text: str) -> str:
        return " ".join(turn.content.strip() for turn in parse_turns(text))

    def build_verbose_response(
        self, text: str, language: str | None, audio_duration_s: float
    ) -> TranscriptionVerboseResponse:
        turns = parse_turns(text, audio_duration_s)
        segments = [
            TranscriptionSegment(
                id=index,
                start=turn.start_seconds,
                end=(
                    min(turn.end_seconds, audio_duration_s)
                    if audio_duration_s > 0
                    else turn.end_seconds
                ),
                text=f"[S{turn.speaker:02d}] {turn.content.strip()}",
            )
            for index, turn in enumerate(turns)
        ]
        return TranscriptionVerboseResponse(
            language=language,
            duration=audio_duration_s,
            text=" ".join(turn.content.strip() for turn in turns),
            segments=segments,
        )

    def build_timestamped_response(
        self, text: str, language: str | None, audio_duration_s: float
    ) -> TranscriptionVerboseResponse:
        response = self.build_verbose_response(text, language, audio_duration_s)
        if not response.segments:
            raise ValueError("model did not produce segment timestamps")
        else:
            return response
