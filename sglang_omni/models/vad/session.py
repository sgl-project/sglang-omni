# SPDX-License-Identifier: Apache-2.0
"""VAD session state and its standalone Session stage."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Protocol

from pydantic import TypeAdapter

from sglang_omni.audio.segmentation import MinimumSpeechDurationMs
from sglang_omni.audio.vad import StreamingVAD, VADConfig, VADEvent
from sglang_omni.models.vad.node import TURN_DETECTION_FIELDS
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    TENTATIVE_BARGE_IN_METADATA_KEY,
    SessionIdentity,
    TimedChunk,
)
from sglang_omni.proto.streams import (
    AUDIO,
    COMMIT,
    CONFIGURE,
    CONTROL,
    PAUSE_COMPLETE,
    PCM16,
    SEMANTIC_VAD,
    SESSION_CONTROL,
    SESSION_CONTROL_INTERNAL,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    SPEECH_ID,
    SPEECH_PAUSED,
    SPEECH_RESUMED,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    control_type,
)
from sglang_omni.scheduling.session import (
    DEFAULT_MAX_CONCURRENCY,
    NODE_STAGE_MAX_OPEN_SESSIONS,
    SessionContext,
    SessionHooks,
    SessionScheduler,
)

SPEECH_EVENTS = {
    VADEvent.SPEECH_STARTED: SPEECH_STARTED,
    VADEvent.SPEECH_STOPPED: SPEECH_STOPPED,
    VADEvent.SPEECH_PAUSED: SPEECH_PAUSED,
    VADEvent.SPEECH_RESUMED: SPEECH_RESUMED,
}

MINIMUM_SPEECH_DURATION_MS = TypeAdapter(MinimumSpeechDurationMs)


class SpeechDetector(Protocol):
    """Frame-level detection over 16 kHz PCM; sample offsets reset with the detector."""

    config: VADConfig
    is_speech: bool
    last_speech_offset: int
    samples_consumed: int

    def boundaries(
        self, pcm: bytes, *, is_turn_open: bool | None
    ) -> list[tuple[str, int]]: ...

    def finish_utterance(self) -> None: ...

    def mark_pause_complete(
        self, last_speech_offset: int, silence_duration_ms: int
    ) -> None: ...

    def reset(self, *, preserve_utterance: bool = False) -> None: ...


class SileroSpeechDetector(StreamingVAD):
    def boundaries(
        self, pcm: bytes, *, is_turn_open: bool | None
    ) -> list[tuple[str, int]]:
        return [
            (SPEECH_EVENTS[emit.event_type], emit.sample_offset)
            for emit in self.process(pcm, is_turn_open=is_turn_open)
        ]


DetectorFactory = Callable[[VADConfig], SpeechDetector]


def turn_detection_config(
    config: VADConfig, settings: Mapping[str, object]
) -> VADConfig:
    """Apply VAD options from a realtime turn_detection setting."""
    turn_detection = settings.get("turn_detection")
    if turn_detection is None:
        return config
    elif not isinstance(turn_detection, Mapping):
        raise ValueError("turn_detection must be an object")
    else:
        return replace(
            config,
            **{
                field: (
                    MINIMUM_SPEECH_DURATION_MS.validate_python(turn_detection[field])
                    if field == "min_speech_duration_ms"
                    else turn_detection[field]
                )
                for field in TURN_DETECTION_FIELDS
                if turn_detection.get(field) is not None
                and not (
                    field == "silence_duration_ms"
                    and turn_detection.get("type") == SEMANTIC_VAD
                )
            },
        )


def boundary_chunk(
    event: str, t_ms: float, silence_duration_ms: int | None = None
) -> TimedChunk:
    """A speech boundary at t_ms; a speech.paused also carries the silence_duration_ms after which its detector stops the utterance there."""
    return TimedChunk(
        CONTROL,
        t_ms,
        0,
        0,
        {"type": event, "t_ms": t_ms}
        | (
            {}
            if silence_duration_ms is None
            else {"silence_duration_ms": silence_duration_ms}
        ),
        format=(
            SESSION_CONTROL_INTERNAL
            if event in (SPEECH_PAUSED, SPEECH_RESUMED)
            else SESSION_CONTROL
        ),
    )


@dataclass(kw_only=True)
class DetectorSession:
    detector: SpeechDetector
    tentative_barge_in: bool = False
    is_enabled: bool = True
    origin_ms: float | None = None
    speech_id: int = 0

    def speech_started_chunk(self, t_ms: float) -> TimedChunk:
        chunk = boundary_chunk(SPEECH_STARTED, t_ms)
        if self.tentative_barge_in:
            self.speech_id += 1
            return replace(chunk, payload={**chunk.payload, SPEECH_ID: self.speech_id})
        else:
            return chunk

    @property
    def completed_frame_end_ms(self) -> float | None:
        if self.origin_ms is None:
            return None
        else:
            return self.boundary_ms(self.detector.samples_consumed)

    def boundary_ms(self, sample_offset: int) -> float:
        assert self.origin_ms is not None
        return self.origin_ms + sample_offset * 1000 / SESSION_INPUT_SAMPLE_RATE_HZ

    def process_audio(
        self,
        chunk: TimedChunk,
        *,
        expected_start_sample: int | None = None,
        require_duration_match: bool = False,
    ) -> list[tuple[str, float]]:
        self.validate_audio_chunk(
            chunk,
            expected_start_sample=expected_start_sample,
            require_duration_match=require_duration_match,
        )
        if not chunk.payload or not self.is_enabled:
            return []
        else:
            assert isinstance(chunk.payload, bytes)
            return self.process_pcm(chunk.payload, is_turn_open=None)

    def validate_audio_chunk(
        self,
        chunk: TimedChunk,
        *,
        expected_start_sample: int | None = None,
        require_duration_match: bool = False,
    ) -> int:
        if chunk.format != PCM16 or not isinstance(chunk.payload, bytes):
            raise ValueError("audio must be 16 kHz mono pcm16 bytes")
        elif len(chunk.payload) % 2:
            raise ValueError("pcm16 audio must contain whole samples")
        else:
            sample_count = len(chunk.payload) // 2
        if (
            require_duration_match
            and chunk.duration_ms != sample_count * 1000 / SESSION_INPUT_SAMPLE_RATE_HZ
        ):
            raise ValueError("audio duration must match its pcm16 sample count")
        else:
            pass
        if (
            self.is_enabled
            and sample_count
            and self.origin_ms is not None
            and expected_start_sample is not None
        ):
            actual_start_sample = round(
                (chunk.t_start_ms - self.origin_ms)
                * SESSION_INPUT_SAMPLE_RATE_HZ
                / 1000
            )
            if actual_start_sample != expected_start_sample:
                expected_start_ms = self.origin_ms + (
                    expected_start_sample * 1000 / SESSION_INPUT_SAMPLE_RATE_HZ
                )
                raise ValueError(
                    "fused turn_detection requires contiguous PCM within an enabled "
                    "detector epoch; expected the next sample at "
                    f"{expected_start_ms:g} ms, got {chunk.t_start_ms:g} ms"
                )
            else:
                pass
        else:
            pass
        if not chunk.payload or not self.is_enabled:
            return sample_count
        elif self.origin_ms is None:
            self.origin_ms = chunk.t_start_ms
        else:
            pass
        return sample_count

    def process_pcm(
        self, pcm: bytes, *, is_turn_open: bool | None
    ) -> list[tuple[str, float]]:
        if not pcm or not self.is_enabled:
            return []
        else:
            return [
                (event, self.boundary_ms(sample_offset))
                for event, sample_offset in self.detector.boundaries(
                    pcm, is_turn_open=is_turn_open
                )
            ]

    def mark_pause_complete(self, pause_ms: float, silence_duration_ms: int) -> None:
        """Pass on the mark for the speech.paused reported at pause_ms; one from before a commit names no pause of this detector."""
        if self.origin_ms is None:
            pass
        else:
            self.detector.mark_pause_complete(
                round(
                    (pause_ms - self.origin_ms) * SESSION_INPUT_SAMPLE_RATE_HZ / 1000
                ),
                silence_duration_ms,
            )

    def reset(self, *, preserve_utterance: bool = False) -> None:
        self.detector.reset(preserve_utterance=preserve_utterance)
        self.origin_ms = None


class VADHooks(SessionHooks):
    def __init__(self, config: VADConfig, new_detector: DetectorFactory) -> None:
        self.config = config
        self.new_detector = new_detector
        self.sessions: dict[SessionIdentity, DetectorSession] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        config = turn_detection_config(self.config, request.params)
        self.sessions[session_identity] = DetectorSession(
            detector=self.new_detector(config),
            tentative_barge_in=(
                request.metadata.get(TENTATIVE_BARGE_IN_METADATA_KEY) is not None
            ),
            is_enabled=not (
                "turn_detection" in request.params
                and request.params["turn_detection"] is None
            ),
        )

    def close(self, session_identity: SessionIdentity) -> None:
        del self.sessions[session_identity]

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        """Take a pause mark from the graph; one for a pause that is gone changes nothing, since a control that raises fails the whole graph."""
        if control_type(event) == PAUSE_COMPLETE:
            self.sessions[session_identity].mark_pause_complete(
                float(event.payload["t_ms"]), int(event.payload["silence_duration_ms"])
            )
        else:
            pass

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        session = self.sessions[context.session_identity]
        chunk_control_type = control_type(chunk)
        if chunk.modality == AUDIO:
            for event, boundary_time_ms in session.process_audio(chunk):
                if event == SPEECH_STARTED:
                    context.emit(session.speech_started_chunk(boundary_time_ms))
                else:
                    context.emit(
                        boundary_chunk(
                            event,
                            boundary_time_ms,
                            (
                                session.detector.config.silence_duration_ms
                                if event == SPEECH_PAUSED
                                else None
                            ),
                        )
                    )
        elif chunk_control_type == COMMIT:
            session.reset()
        elif chunk_control_type == CONFIGURE:
            if "turn_detection" not in chunk.payload:
                pass
            elif chunk.payload["turn_detection"] is None:
                session.reset()
                session.is_enabled = False
            else:
                session.detector.config = turn_detection_config(
                    replace(
                        session.detector.config,
                        silence_duration_ms=self.config.silence_duration_ms,
                    ),
                    chunk.payload,
                )
                session.is_enabled = True
        elif chunk.format == SESSION_CONTROL:
            pass
        else:
            raise ValueError("expected pcm16 audio or a session control")
        if chunk.eos and session.detector.is_speech:
            context.emit(
                boundary_chunk(
                    SPEECH_STOPPED,
                    session.boundary_ms(session.detector.last_speech_offset),
                )
            )
        else:
            pass
        payload.data = {"accepted": True}
        return payload


def create_scheduler(
    *,
    threshold: float = VADConfig.threshold,
    prefix_padding_ms: int = VADConfig.prefix_padding_ms,
    silence_duration_ms: int = VADConfig.silence_duration_ms,
    background_margin_db: float | None = VADConfig.background_margin_db,
    pause_duration_ms: int | None = VADConfig.pause_duration_ms,
    min_speech_duration_ms: int = VADConfig.min_speech_duration_ms,
    max_open_sessions: int = NODE_STAGE_MAX_OPEN_SESSIONS,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
) -> SessionScheduler:
    config = VADConfig(
        threshold=threshold,
        prefix_padding_ms=prefix_padding_ms,
        silence_duration_ms=silence_duration_ms,
        background_margin_db=background_margin_db,
        pause_duration_ms=pause_duration_ms,
        min_speech_duration_ms=min_speech_duration_ms,
    )
    return SessionScheduler(
        VADHooks(config, SileroSpeechDetector),
        max_open_sessions=max_open_sessions,
        max_concurrency=max_concurrency,
    )
