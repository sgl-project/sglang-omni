from __future__ import annotations

import asyncio
import copy
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
import torch

from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import PCM16

logger = logging.getLogger(__name__)

# silero-vad operates on 512-sample windows @ 16 kHz (32 ms each).
VAD_FRAME_SAMPLES = 512
VAD_SAMPLE_RATE = 16000


@dataclass
class VADConfig:
    """Mirrors OpenAI Realtime turn_detection (server_vad mode)."""

    # Probs greater than threshold are considered speech
    threshold: float = 0.5
    # Prefix padding in milliseconds
    prefix_padding_ms: int = 300
    # Silence duration in milliseconds
    silence_duration_ms: int = 500
    # Voices this many dB below the last utterance start no speech; None turns this off
    background_margin_db: float | None = None


class VADEvent:
    SPEECH_STARTED = "speech_started"
    SPEECH_STOPPED = "speech_stopped"


@dataclass
class Emit:
    event_type: str
    sample_offset: int


# note (Qing Guo): load_silero_vad builds a new ONNX Runtime session on every call; keyed by the loader so a substituted silero_vad module never receives another module's model.
SILERO_ONNX_BY_LOADER: dict[Callable[..., object], object] = {}


def load_silero_stream() -> object:
    """Silero VAD with its own RNN state on one ONNX session shared by the process."""
    # note (ratish): importing silero_vad sets torch to one intra-op thread for
    # the whole process, so only the process that loads the model imports it.
    import silero_vad

    shared_model = SILERO_ONNX_BY_LOADER.get(silero_vad.load_silero_vad)
    if shared_model is None:
        shared_model = silero_vad.load_silero_vad(onnx=True)
        SILERO_ONNX_BY_LOADER[silero_vad.load_silero_vad] = shared_model
    else:
        pass
    stream_model = copy.copy(shared_model)
    if hasattr(stream_model, "reset_states"):
        stream_model.reset_states()  # type: ignore[union-attr]
    else:
        pass
    return stream_model


@dataclass(frozen=True)
class VADProcessResult:
    events: tuple[Emit, ...]
    completed_frame_end_sample: int


@dataclass(frozen=True)
class TimedSpeechBoundary:
    started: bool
    t_ms: float


@dataclass(frozen=True)
class VADSessionAppend:
    boundaries: tuple[TimedSpeechBoundary, ...]
    completed_frame_end_ms: float | None


class SpeechDetector(Protocol):
    config: VADConfig
    is_speech: bool
    last_speech_offset: int

    def process_with_progress(self, pcm_bytes: bytes) -> VADProcessResult: ...

    def reset(self) -> None: ...


class SpeechDetectorFactory(Protocol):
    def __call__(self, config: VADConfig) -> SpeechDetector: ...


class SpeechProbabilityModel(Protocol):
    def predict(self, frame: np.ndarray, sample_rate: int) -> float: ...

    def reset(self) -> None: ...


class SileroSpeechModel:
    """Per-frame speech probability. Holds no turn state, only the RNN's."""

    def __init__(self) -> None:
        self.model = load_silero_stream()

    def predict(self, frame: np.ndarray, sample_rate: int) -> float:
        with torch.inference_mode():
            tensor = torch.from_numpy(frame).unsqueeze(0)
            return float(self.model(tensor, sample_rate).item())

    def reset(self) -> None:
        if hasattr(self.model, "reset_states"):
            self.model.reset_states()  # type: ignore[union-attr]
        else:
            pass


@dataclass(frozen=True)
class ScoredFrame:
    start_sample: int
    probability: float


@dataclass(frozen=True)
class Boundary:
    started: bool
    # Onset: the speech frame minus prefix padding, which may reach before the
    # audio the caller still holds. Offset: the end of the last speech frame.
    sample: int


class StatelessVAD:
    """This is VAD that hands over "is a turn open?" to the caller, "Stateless" is about turn state only.

    Note(Jeffro): Only realtime transcription uses this for now. That session already keeps
    its own record of whether a turn is open (active_segment) and also relies
    on the VAD to cut turns, so with a self-contained VAD there are two
    records to keep in sync. They drift as soon as the session fails to act on
    an event the VAD has already counted as delivered.
    """

    def __init__(
        self,
        config: VADConfig | None = None,
        model: SpeechProbabilityModel | None = None,
    ) -> None:
        self.config = config or VADConfig()
        self.model = model or SileroSpeechModel()
        self.prefix_padding_samples = (
            self.config.prefix_padding_ms * VAD_SAMPLE_RATE // 1000
        )
        self.silence_samples = self.config.silence_duration_ms * VAD_SAMPLE_RATE // 1000
        self.leftover_pcm = bytearray()
        self.silence_run_samples = 0
        self.last_speech_sample = 0

    async def process(
        self,
        pcm_bytes: bytes,
        start_sample: int,
        *,
        in_speech: Callable[[], bool],
        on_started: Callable[[int], Awaitable[None]],
        on_stopped: Callable[[int], Awaitable[None]],
    ) -> None:
        frames = await asyncio.to_thread(self.score, pcm_bytes, start_sample)
        for frame in frames:
            boundary = self.step(frame, in_speech=in_speech())
            if boundary is None:
                continue
            else:
                pass
            if boundary.started:
                await on_started(boundary.sample)
            else:
                await on_stopped(boundary.sample)

    def score(self, pcm_bytes: bytes, start_sample: int) -> list[ScoredFrame]:
        frame_start = start_sample - len(self.leftover_pcm) // 2
        self.leftover_pcm.extend(pcm_bytes)
        frames: list[ScoredFrame] = []
        while len(self.leftover_pcm) >= VAD_FRAME_SAMPLES * 2:
            frame_bytes = bytes(self.leftover_pcm[: VAD_FRAME_SAMPLES * 2])
            del self.leftover_pcm[: VAD_FRAME_SAMPLES * 2]
            frame = np.frombuffer(frame_bytes, dtype="<i2").astype(np.float32) / 32768.0
            frames.append(
                ScoredFrame(frame_start, self.model.predict(frame, VAD_SAMPLE_RATE))
            )
            frame_start += VAD_FRAME_SAMPLES
        return frames

    def step(self, frame: ScoredFrame, *, in_speech: bool) -> Boundary | None:
        speech = frame.probability >= self.config.threshold
        if speech:
            self.silence_run_samples = 0
            self.last_speech_sample = frame.start_sample + VAD_FRAME_SAMPLES
        else:
            self.silence_run_samples += VAD_FRAME_SAMPLES

        if speech and not in_speech:
            return Boundary(
                started=True, sample=frame.start_sample - self.prefix_padding_samples
            )
        else:
            pass
        if (
            not speech
            and in_speech
            and self.silence_run_samples >= self.silence_samples
        ):
            return Boundary(started=False, sample=self.last_speech_sample)
        else:
            pass
        return None

    def reset(self) -> None:
        self.leftover_pcm.clear()
        self.silence_run_samples = 0
        self.last_speech_sample = 0
        self.model.reset()


class StreamingVAD:
    """Per-session frame-by-frame VAD state machine.

    Callers feed raw PCM16 LE mono @ 16 kHz via :meth:`process`. The
    wrapper buffers up to one frame's worth of leftover bytes between
    calls so the caller doesn't have to align to 32 ms.
    """

    def __init__(self, config: VADConfig | None = None) -> None:
        self.config = config or VADConfig()
        self.vad_model = load_silero_stream()
        self.leftover_pcm = bytearray()
        self.samples_consumed = 0
        self.is_speech = False
        self.silence_run_samples = 0
        self.last_speech_offset = 0
        self.run_start_offset: int | None = None
        self.utterance_power = 0.0
        self.utterance_frames = 0
        self.reference_db: float | None = None

    def is_background(self, power: float) -> bool:
        margin = self.config.background_margin_db
        if margin is None or self.reference_db is None:
            return False
        else:
            return power_db(power) < self.reference_db - margin

    def process(self, pcm_bytes: bytes) -> list[Emit]:
        """Feed PCM16 LE mono @ 16 kHz; return any state transitions."""
        if not pcm_bytes:
            return []
        else:
            pass
        self.leftover_pcm.extend(pcm_bytes)
        emits: list[Emit] = []

        while len(self.leftover_pcm) >= VAD_FRAME_SAMPLES * 2:
            frame_bytes = bytes(self.leftover_pcm[: VAD_FRAME_SAMPLES * 2])
            del self.leftover_pcm[: VAD_FRAME_SAMPLES * 2]
            frame = np.frombuffer(frame_bytes, dtype="<i2").astype(np.float32) / 32768.0

            prob = self.infer(frame)
            power = float(np.mean(np.square(frame)))
            self.samples_consumed += VAD_FRAME_SAMPLES
            speech = prob >= self.config.threshold

            if speech:
                self.silence_run_samples = 0
                self.last_speech_offset = self.samples_consumed
                if self.run_start_offset is None:
                    self.run_start_offset = self.samples_consumed - VAD_FRAME_SAMPLES
                else:
                    pass
                if self.is_speech:
                    pass
                elif self.is_background(power):
                    pass
                else:
                    self.is_speech = True
                    self.utterance_power = 0.0
                    self.utterance_frames = 0
                    # OpenAI's contract: speech_started reports the start
                    # offset *minus* prefix_padding so the caller includes
                    # a leading prefix in the committed audio.
                    pad = self.config.prefix_padding_ms * VAD_SAMPLE_RATE // 1000
                    # note (wenyao): An interruption can begin below the margin, so speech starts at the run's first frame, not at the frame that crossed it.
                    started_at = max(0, self.run_start_offset - pad)
                    emits.append(
                        Emit(
                            event_type=VADEvent.SPEECH_STARTED, sample_offset=started_at
                        )
                    )
                if self.is_speech:
                    self.utterance_power += power
                    self.utterance_frames += 1
                else:
                    pass
            else:
                self.run_start_offset = None
                self.silence_run_samples += VAD_FRAME_SAMPLES
                if self.is_speech:
                    silence_threshold = (
                        self.config.silence_duration_ms * VAD_SAMPLE_RATE // 1000
                    )
                    if self.silence_run_samples >= silence_threshold:
                        self.is_speech = False
                        self.reference_db = power_db(
                            self.utterance_power / self.utterance_frames
                        )
                        emits.append(
                            Emit(
                                event_type=VADEvent.SPEECH_STOPPED,
                                sample_offset=self.last_speech_offset,
                            )
                        )
                    else:
                        pass
                else:
                    pass

        return emits

    def process_with_progress(self, pcm_bytes: bytes) -> VADProcessResult:
        events = self.process(pcm_bytes)
        return VADProcessResult(
            events=tuple(events),
            completed_frame_end_sample=self.samples_consumed,
        )

    def infer(self, frame: np.ndarray) -> float:
        with torch.inference_mode():
            tensor = torch.from_numpy(frame).unsqueeze(0)
            prob = self.vad_model(tensor, VAD_SAMPLE_RATE).item()
        return float(prob)

    def reset(self) -> None:
        """Keeps the last utterance's level, which describes the speaker rather than the stream."""
        self.leftover_pcm.clear()
        self.samples_consumed = 0
        self.is_speech = False
        self.silence_run_samples = 0
        self.last_speech_offset = 0
        self.run_start_offset = None
        if hasattr(self.vad_model, "reset_states"):
            self.vad_model.reset_states()  # type: ignore[union-attr]
        else:
            pass


class SileroSpeechDetector(StreamingVAD):
    """A named Silero detector for stage factories and scripted substitutes."""


@dataclass
class VADSessionState:
    detector: SpeechDetector
    is_enabled: bool = True
    origin_ms: float | None = None
    completed_frame_end_sample: int = 0

    @property
    def completed_frame_end_ms(self) -> float | None:
        if self.origin_ms is None:
            return None
        else:
            return (
                self.origin_ms
                + self.completed_frame_end_sample * 1000 / VAD_SAMPLE_RATE
            )

    def boundary_ms(self, sample_offset: int) -> float:
        assert self.origin_ms is not None
        return self.origin_ms + sample_offset * 1000 / VAD_SAMPLE_RATE

    def append_audio(self, chunk: TimedChunk) -> VADSessionAppend:
        if chunk.format != PCM16 or not isinstance(chunk.payload, bytes):
            raise ValueError("audio must be 16 kHz mono pcm16 bytes")
        elif len(chunk.payload) % 2:
            raise ValueError("pcm16 audio must contain whole samples")
        elif not chunk.payload or not self.is_enabled:
            return VADSessionAppend(
                boundaries=(),
                completed_frame_end_ms=self.completed_frame_end_ms,
            )
        else:
            pass
        if self.origin_ms is None:
            self.origin_ms = chunk.t_start_ms
        else:
            pass
        result = self.detector.process_with_progress(chunk.payload)
        self.completed_frame_end_sample = result.completed_frame_end_sample
        return VADSessionAppend(
            boundaries=tuple(
                TimedSpeechBoundary(
                    started=event.event_type == VADEvent.SPEECH_STARTED,
                    t_ms=self.boundary_ms(event.sample_offset),
                )
                for event in result.events
            ),
            completed_frame_end_ms=self.completed_frame_end_ms,
        )

    def reset(self) -> None:
        self.detector.reset()
        self.origin_ms = None
        self.completed_frame_end_sample = 0


TURN_DETECTION_FIELDS = ("threshold", "prefix_padding_ms", "silence_duration_ms")


def turn_detection_vad_config(
    config: VADConfig, settings: Mapping[str, object]
) -> VADConfig:
    """Apply VAD fields from a realtime turn_detection setting."""
    turn_detection = settings.get("turn_detection")
    if turn_detection is None:
        return config
    elif not isinstance(turn_detection, Mapping):
        raise ValueError("turn_detection must be an object")
    else:
        return replace(
            config,
            **{
                field: turn_detection[field]
                for field in TURN_DETECTION_FIELDS
                if turn_detection.get(field) is not None
                and not (
                    field == "silence_duration_ms"
                    and turn_detection.get("type") == "semantic_vad"
                )
            },
        )


def power_db(power: float) -> float:
    return 10 * float(np.log10(power + 1e-12))


def offsets_to_ms(samples: int) -> int:
    return samples * 1000 // VAD_SAMPLE_RATE
