# SPDX-License-Identifier: Apache-2.0
"""verbose_json adapter for MOSS-Transcribe-Diarize.

The model emits [start][S01] text [end] segments (speaker labels +
timestamps). This adapter parses that markup into OpenAI verbose_json
segments. The segment regex is ported from the upstream SGLang adapter.
"""

from __future__ import annotations

import logging
import re

from sglang_omni.serve.protocol import (
    TranscriptionSegment,
    TranscriptionVerboseResponse,
)
from sglang_omni.serve.transcription_adapters.base import (
    TranscriptionAdapter,
    register_transcription_adapter,
)

logger = logging.getLogger(__name__)

# note (db-ol): the model emits a time marker every 5 seconds, so a valid
# segment end can overshoot the audio tail by up to one marker interval.
# Anything past that is a corrupted timestamp token and gets clamped.
_TIMESTAMP_TOLERANCE_S = 5.0

_SPECIAL_TOKEN_RE = re.compile(r"<\|(?:im_start|im_end|endoftext)\|>")
SEGMENT_HEADER_PATTERN = re.compile(
    r"\[(?P<start>\d+(?:\.\d+)?)\]\s*\[(?P<speaker>S\d{2,})\]"
)
TRAILING_END_TIMESTAMP_PATTERN = re.compile(r"\[(?P<end>\d+(?:\.\d+)?)\]\Z")


@register_transcription_adapter("MossTranscribeDiarize")
class MossTranscribeDiarizeAdapter(TranscriptionAdapter):
    @property
    def supports_segment_timestamps(self) -> bool:
        return True

    @property
    def supports_keyterms(self) -> bool:
        return True

    def postprocess_text(self, text: str) -> str:
        return _SPECIAL_TOKEN_RE.sub("", text).strip()

    def build_verbose_response(
        self,
        text: str,
        language: str | None,
        audio_duration_s: float,
    ) -> TranscriptionVerboseResponse:
        segments = self.parse_segments(text)
        if not segments:
            segments = self.build_fallback_segments(text, audio_duration_s)
        else:
            pass
        return self.build_response(text, language, audio_duration_s, segments)

    def build_timestamped_response(
        self,
        text: str,
        language: str | None,
        audio_duration_s: float,
    ) -> TranscriptionVerboseResponse:
        segments = self.parse_segments(text)
        if not segments:
            raise ValueError("model did not produce segment timestamps")
        else:
            pass
        return self.build_response(text, language, audio_duration_s, segments)

    def build_response(
        self,
        text: str,
        language: str | None,
        audio_duration_s: float,
        segments: list[TranscriptionSegment],
    ) -> TranscriptionVerboseResponse:
        segments = self.sanitize_segments(segments, audio_duration_s)
        duration = (
            round(float(audio_duration_s), 2)
            if audio_duration_s > 0
            else max((seg.end for seg in segments), default=0.0)
        )
        return TranscriptionVerboseResponse(
            language=language,
            duration=round(duration, 2),
            text=text,
            segments=segments,
        )

    @staticmethod
    def parse_segments(text: str) -> list[TranscriptionSegment]:
        headers = list(SEGMENT_HEADER_PATTERN.finditer(text))
        if not headers:
            return []
        else:
            pass
        closing_markers: list[tuple[int, int, str]] = []
        header_count = len(headers)
        for header_index in range(header_count):
            gap_start = headers[header_index].end()
            gap_end = (
                headers[header_index + 1].start()
                if header_index + 1 < header_count
                else len(text)
            )
            trimmed_end = gap_end
            while trimmed_end > gap_start and text[trimmed_end - 1].isspace():
                trimmed_end -= 1
            if trimmed_end > gap_start and text[trimmed_end - 1] == "]":
                open_bracket = text.rfind("[", gap_start, trimmed_end)
                if open_bracket != -1:
                    end_match = TRAILING_END_TIMESTAMP_PATTERN.match(
                        text, open_bracket, trimmed_end
                    )
                    if end_match is not None:
                        closing_markers.append(
                            (open_bracket, header_index + 1, end_match.group("end"))
                        )
                    else:
                        pass
                else:
                    pass
            else:
                pass
        segments: list[TranscriptionSegment] = []
        header_index = 0
        closing_index = 0
        closing_count = len(closing_markers)
        while header_index < header_count and closing_index < closing_count:
            header = headers[header_index]
            while (
                closing_index < closing_count
                and closing_markers[closing_index][0] < header.end()
            ):
                closing_index += 1
            if closing_index >= closing_count:
                break
            else:
                pass
            end_start, next_header_index, end_value = closing_markers[closing_index]
            speaker = header.group("speaker")
            body = text[header.end() : end_start].strip()
            segment_text = f"[{speaker}]{body}" if body else f"[{speaker}]"
            segments.append(
                TranscriptionSegment(
                    id=len(segments),
                    start=round(float(header.group("start")), 2),
                    end=round(float(end_value), 2),
                    text=segment_text,
                )
            )
            header_index = next_header_index
            closing_index += 1
        return segments

    @staticmethod
    def sanitize_segments(
        segments: list[TranscriptionSegment], audio_duration_s: float
    ) -> list[TranscriptionSegment]:
        if audio_duration_s <= 0:
            return segments
        else:
            pass
        limit = round(float(audio_duration_s) + _TIMESTAMP_TOLERANCE_S, 2)
        repaired = 0
        for seg in segments:
            start = min(seg.start, limit)
            end = min(max(seg.end, start), limit)
            if start != seg.start or end != seg.end:
                repaired += 1
                seg.start = start
                seg.end = end
            else:
                pass
        if repaired:
            logger.warning(
                "Clamped %d transcription segments with timestamps outside "
                "the audio duration",
                repaired,
            )
        else:
            pass
        return segments

    @staticmethod
    def build_fallback_segments(
        text: str, audio_duration_s: float
    ) -> list[TranscriptionSegment]:
        text = text.strip()
        if not text:
            return []
        else:
            pass
        if not re.match(r"^\[S\d{2,}\]", text):
            text = f"[S01]{text}"
        else:
            pass
        return [
            TranscriptionSegment(
                id=0,
                start=0.0,
                end=round(max(float(audio_duration_s), 0.0), 2),
                text=text,
            )
        ]
