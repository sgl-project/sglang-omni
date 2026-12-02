from __future__ import annotations

import asyncio
import copy
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

logger = logging.getLogger(__name__)

# silero-vad operates on 512-sample windows @ 16 kHz (32 ms each).
VAD_FRAME_SAMPLES = 512
VAD_SAMPLE_RATE = 16000
SILERO_CONTEXT_SAMPLES_16K = 64
SILERO_CONTEXT_SAMPLES_8K = 32
SILERO_STATE_SHAPE = (2, 1, 128)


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


class SpeechProbabilityModel(Protocol):
    def predict(self, frame: np.ndarray, sample_rate: int) -> float: ...

    def reset(self) -> None: ...


def silero_context_samples(sample_rate: int) -> int:
    if sample_rate == 16000:
        return SILERO_CONTEXT_SAMPLES_16K
    elif sample_rate == 8000:
        return SILERO_CONTEXT_SAMPLES_8K
    else:
        raise ValueError(
            f"Supported sampling rates: [8000, 16000], got {sample_rate}"
        )


def is_onnx_vad_wrapper(model: object) -> bool:
    session = getattr(model, "session", None)
    state = getattr(
        model, "_state", None
    )  # noqa: leading-underscore  # upstream silero_vad OnnxWrapper attribute
    context = getattr(
        model, "_context", None
    )  # noqa: leading-underscore  # upstream silero_vad OnnxWrapper attribute
    return (
        session is not None
        and callable(getattr(session, "run", None))
        and isinstance(state, (np.ndarray, torch.Tensor))
        and isinstance(context, (np.ndarray, torch.Tensor))
    )


class SileroSpeechModel:
    """Per-frame speech probability. Holds no turn state, only the RNN's."""

    def __init__(self, model: object | None = None) -> None:
        self.model = load_silero_stream() if model is None else model
        if is_onnx_vad_wrapper(self.model):
            self.onnx_session: object | None = getattr(self.model, "session")
        else:
            self.onnx_session = None
        self.onnx_state = np.zeros(SILERO_STATE_SHAPE, dtype=np.float32)
        self.onnx_context = np.zeros((1, SILERO_CONTEXT_SAMPLES_16K), dtype=np.float32)
        self.onnx_last_sr = VAD_SAMPLE_RATE
        self.onnx_sr_16k = np.array(16000, dtype=np.int64)
        self.onnx_sr_8k = np.array(8000, dtype=np.int64)

    def reset_onnx_state(self, sample_rate: int = VAD_SAMPLE_RATE) -> None:
        context_samples = silero_context_samples(sample_rate)
        self.onnx_state = np.zeros(SILERO_STATE_SHAPE, dtype=np.float32)
        self.onnx_context = np.zeros((1, context_samples), dtype=np.float32)
        self.onnx_last_sr = sample_rate

    def predict(self, frame: np.ndarray, sample_rate: int) -> float:
        if self.onnx_session is not None:
            context_samples = silero_context_samples(sample_rate)
            if self.onnx_last_sr != sample_rate:
                self.reset_onnx_state(sample_rate)
            else:
                pass
            frame_2d = np.ascontiguousarray(frame, dtype=np.float32).reshape(1, -1)
            onnx_input = np.concatenate((self.onnx_context, frame_2d), axis=1)
            sr_array = self.onnx_sr_16k if sample_rate == 16000 else self.onnx_sr_8k
            out, next_state = self.onnx_session.run(  # type: ignore[attr-defined]
                None,
                {
                    "input": onnx_input,
                    "state": self.onnx_state,
                    "sr": sr_array,
                },
            )
            self.onnx_state = next_state
            self.onnx_context = onnx_input[:, -context_samples:]
            return float(np.asarray(out).item())
        else:
            with torch.inference_mode():
                tensor = torch.from_numpy(frame).unsqueeze(0)
                return float(self.model(tensor, sample_rate).item())

    def reset(self) -> None:
        if self.onnx_session is not None:
            self.reset_onnx_state(VAD_SAMPLE_RATE)
        elif hasattr(self.model, "reset_states"):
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
        frame_bytes_len = VAD_FRAME_SAMPLES * 2
        if not self.leftover_pcm:
            frame_start = start_sample
            frame_count = len(pcm_bytes) // frame_bytes_len
            consumed_bytes = frame_count * frame_bytes_len
            if consumed_bytes < len(pcm_bytes):
                self.leftover_pcm.extend(memoryview(pcm_bytes)[consumed_bytes:])
            else:
                pass
            if frame_count == 0:
                return []
            else:
                samples = (
                    np.frombuffer(
                        pcm_bytes,
                        dtype="<i2",
                        count=frame_count * VAD_FRAME_SAMPLES,
                    ).astype(np.float32)
                    / 32768.0
                ).reshape(frame_count, VAD_FRAME_SAMPLES)
        else:
            frame_start = start_sample - len(self.leftover_pcm) // 2
            self.leftover_pcm.extend(pcm_bytes)
            frame_count = len(self.leftover_pcm) // frame_bytes_len
            if frame_count == 0:
                return []
            else:
                consumed_bytes = frame_count * frame_bytes_len
                samples = (
                    np.frombuffer(
                        self.leftover_pcm,
                        dtype="<i2",
                        count=frame_count * VAD_FRAME_SAMPLES,
                    ).astype(np.float32)
                    / 32768.0
                ).reshape(frame_count, VAD_FRAME_SAMPLES)
                del self.leftover_pcm[:consumed_bytes]
        return [
            ScoredFrame(
                frame_start + index * VAD_FRAME_SAMPLES,
                self.model.predict(samples[index], VAD_SAMPLE_RATE),
            )
            for index in range(frame_count)
        ]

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


def power_db(power: float) -> float:
    return 10 * float(np.log10(power + 1e-12))


def offsets_to_ms(samples: int) -> int:
    return samples * 1000 // VAD_SAMPLE_RATE
