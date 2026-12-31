# SPDX-License-Identifier: Apache-2.0
"""Voice activity detection and ASR/TTS boundaries for the realtime adapter."""

from __future__ import annotations

import math
import struct
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol


class VadEventKind(str, Enum):
    SPEECH_STARTED = "speech_started"
    SPEECH_STOPPED = "speech_stopped"


@dataclass(frozen=True, kw_only=True)
class VadSegment:
    item_id: str
    start_ms: int
    end_ms: int
    pcm_bytes: bytes


@dataclass(frozen=True, kw_only=True)
class VadEvent:
    kind: VadEventKind
    item_id: str
    position_ms: int
    segment: VadSegment | None = None


class EnergyVoiceActivityDetector:
    """Fixed-frame PCM16 RMS VAD producing exact input-stream millisecond positions."""

    def __init__(
        self,
        sample_rate_hz: int = 24000,
        frame_ms: int = 20,
        silence_duration_ms: int = 500,
        min_speech_ms: int = 200,
        rms_threshold: float = 500.0,
    ) -> None:
        self.sample_rate_hz = sample_rate_hz
        self.frame_ms = frame_ms
        self.silence_duration_ms = silence_duration_ms
        self.min_speech_ms = min_speech_ms
        self.rms_threshold = rms_threshold
        self.frame_samples = sample_rate_hz * frame_ms // 1000
        self.frame_bytes = self.frame_samples * 2
        self.pending_bytes = bytearray()
        self.total_samples = 0
        self.in_speech = False
        self.active_item_id = ""
        self.speech_start_ms = 0
        self.last_voice_sample = 0
        self.silence_frames = 0
        self.segment_buffer = bytearray()
        self.next_item_number = 1

    def feed(self, pcm_bytes: bytes) -> list[VadEvent]:
        self.pending_bytes.extend(pcm_bytes)
        events: list[VadEvent] = []
        while len(self.pending_bytes) >= self.frame_bytes:
            frame = bytes(self.pending_bytes[: self.frame_bytes])
            self.pending_bytes = self.pending_bytes[self.frame_bytes :]
            samples = struct.unpack(f"<{self.frame_samples}h", frame)
            mean_square = (
                sum(sample * sample for sample in samples) / self.frame_samples
            )
            rms = math.sqrt(mean_square)
            frame_start_sample = self.total_samples
            self.total_samples += self.frame_samples

            if not self.in_speech:
                if rms >= self.rms_threshold:
                    self.in_speech = True
                    self.active_item_id = f"item_user_{self.next_item_number}"
                    self.next_item_number += 1
                    self.speech_start_ms = round(
                        frame_start_sample * 1000 / self.sample_rate_hz
                    )
                    self.last_voice_sample = self.total_samples
                    self.silence_frames = 0
                    self.segment_buffer = bytearray(frame)
                    events.append(
                        VadEvent(
                            kind=VadEventKind.SPEECH_STARTED,
                            item_id=self.active_item_id,
                            position_ms=self.speech_start_ms,
                        )
                    )
                else:
                    pass
            else:
                self.segment_buffer.extend(frame)
                if rms >= self.rms_threshold:
                    self.last_voice_sample = self.total_samples
                    self.silence_frames = 0
                else:
                    self.silence_frames += 1
                if self.silence_frames * self.frame_ms >= self.silence_duration_ms:
                    # audio_end_ms is the segment end position in the input stream
                    # (including the trailing silence window), matching OpenAI GA
                    # semantics and Bench receipt coverage checks. Voiced length
                    # is still used for min_speech_ms noise filtering.
                    end_ms = round(self.total_samples * 1000 / self.sample_rate_hz)
                    voiced_ms = (
                        round(self.last_voice_sample * 1000 / self.sample_rate_hz)
                        - self.speech_start_ms
                    )
                    segment = (
                        VadSegment(
                            item_id=self.active_item_id,
                            start_ms=self.speech_start_ms,
                            end_ms=end_ms,
                            pcm_bytes=bytes(self.segment_buffer),
                        )
                        if voiced_ms >= self.min_speech_ms
                        else None
                    )
                    events.append(
                        VadEvent(
                            kind=VadEventKind.SPEECH_STOPPED,
                            item_id=self.active_item_id,
                            position_ms=end_ms,
                            segment=segment,
                        )
                    )
                    self.in_speech = False
                    self.active_item_id = ""
                    self.segment_buffer = bytearray()
                    self.silence_frames = 0
                else:
                    pass
        return events


class Transcriber(Protocol):
    async def transcribe(self, pcm_bytes: bytes, sample_rate_hz: int) -> str: ...


class SpeechSynthesizer(Protocol):
    async def synthesize(self, text: str, voice: str | None) -> bytes: ...


class ScriptedTranscriber(Transcriber):
    """Pops queued transcripts per utterance segment and falls back to default_text."""

    def __init__(self, transcripts: Sequence[str] = (), default_text: str = "") -> None:
        self.transcripts: deque[str] = deque(transcripts)
        self.default_text = default_text
        self.received_segments: list[tuple[int, int]] = []

    async def transcribe(self, pcm_bytes: bytes, sample_rate_hz: int) -> str:
        self.received_segments.append((len(pcm_bytes), sample_rate_hz))
        if self.transcripts:
            return self.transcripts.popleft()
        else:
            return self.default_text


class SilenceSpeechSynthesizer(SpeechSynthesizer):
    """Produces valid 24 kHz PCM16 silence with deterministic duration for protocol tests."""

    def __init__(
        self,
        sample_rate_hz: int = 24000,
        ms_per_char: int = 30,
        min_ms: int = 120,
        max_ms: int = 3000,
    ) -> None:
        self.sample_rate_hz = sample_rate_hz
        self.ms_per_char = ms_per_char
        self.min_ms = min_ms
        self.max_ms = max_ms
        self.synthesized_texts: list[str] = []

    async def synthesize(self, text: str, voice: str | None) -> bytes:
        self.synthesized_texts.append(text)
        duration_ms = min(self.max_ms, max(self.min_ms, len(text) * self.ms_per_char))
        sample_count = self.sample_rate_hz * duration_ms // 1000
        return b"\x00\x00" * sample_count
