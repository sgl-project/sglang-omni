# SPDX-License-Identifier: Apache-2.0
"""Drive a single preloaded Fish ATD reference engine on the microphone clock."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from sglang_omni.audio.vad import VAD_FRAME_SAMPLES, StreamingVAD, VADConfig, VADEvent
from sglang_omni.models.fish_realtime.atd_node import (
    FISH_ATD_DECISION,
    FISH_ATD_USER_TURN_END,
    FISH_ATD_USER_TURN_TAKEN,
    FISH_PLAYBACK,
)
from sglang_omni.models.fish_realtime.checkpoint import atd_module, atd_package
from sglang_omni.models.vad.node import TURN_DETECTION_FIELDS
from sglang_omni.models.vad.session import turn_detection_config
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    AUDIO,
    COMMIT,
    CONFIGURE,
    CONTROL,
    INTERRUPT,
    PCM16,
    PCM16_BYTES_PER_SAMPLE,
    SEGMENTATION_MODE,
    SEMANTIC_VAD,
    SERVER_VAD,
    SESSION_CONTROL,
    SESSION_CONTROL_INTERNAL,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    control_type,
)
from sglang_omni.scheduling.session import (
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device

ATD_FRAME_BYTES = 5120 * PCM16_BYTES_PER_SAMPLE
ATD_LOOKAHEAD_BYTES = 240 * PCM16_BYTES_PER_SAMPLE
SERVER_VAD_FRAME_BYTES = VAD_FRAME_SAMPLES * PCM16_BYTES_PER_SAMPLE
BYTES_PER_MS = PCM16_BYTES_PER_SAMPLE * SESSION_INPUT_SAMPLE_RATE_HZ // 1000
SERVER_VAD_SILENCE_DURATION_MS = 800
PCM16_FULL_SCALE = 32768
CONTIGUITY_TOLERANCE_MS = 0.001

TurnMode = Literal["semantic_vad", "server_vad"]


class ChunkResult(Protocol):
    decoded_token: str


class StreamingEngine(Protocol):
    def reset(self) -> None: ...

    def step(self, samples: np.ndarray, playing: bool = False) -> ChunkResult: ...


class FishAtdHooks(SessionHooks):
    def __init__(self, engine: StreamingEngine) -> None:
        self.engine = engine
        self.session_identity: SessionIdentity | None = None
        self.mode: TurnMode | None = None
        self.server_vad: StreamingVAD | None = None
        self.is_playing = False
        self.playback_turn = -1
        self.is_mode_announced = False
        self.pending_pcm = bytearray()
        self.is_first_frame = True
        self.pending_start_ms: float | None = None

    @staticmethod
    def turn_settings(
        settings: Mapping[str, object],
    ) -> tuple[TurnMode | None, VADConfig]:
        """The turn mode a Session selects, with the Silero settings server_vad uses."""
        # note (Wenyao Gao): session.update deep-merges turn_detection, so a
        # semantic_vad update can carry server_vad fields from earlier; a missing
        # type means server_vad, as in serve/realtime/negotiation.py.
        turn_detection = settings.get("turn_detection", {"type": SEMANTIC_VAD})
        vad_config = VADConfig(silence_duration_ms=SERVER_VAD_SILENCE_DURATION_MS)
        if turn_detection is None:
            return None, vad_config
        elif not isinstance(turn_detection, Mapping) or not (
            turn_detection.keys() <= {"type", *TURN_DETECTION_FIELDS}
        ):
            raise ValueError(
                "Fish turn_detection takes a type and the server_vad fields "
                f"{', '.join(TURN_DETECTION_FIELDS)}; semantic_vad has no tuning fields"
            )
        elif turn_detection.get("type", SERVER_VAD) == SEMANTIC_VAD:
            return SEMANTIC_VAD, vad_config
        elif turn_detection.get("type", SERVER_VAD) == SERVER_VAD:
            return SERVER_VAD, turn_detection_config(vad_config, settings)
        else:
            raise ValueError(
                f"Fish has no turn_detection type {turn_detection['type']!r}"
            )

    def set_mode(self, mode: TurnMode | None, vad_config: VADConfig) -> None:
        self.server_vad = StreamingVAD(vad_config) if mode == SERVER_VAD else None
        self.mode = mode

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        if self.session_identity is not None:
            raise ValueError("Fish ATD is already in use")
        else:
            pass
        mode, vad_config = self.turn_settings(request.params)
        self.set_mode(mode, vad_config)
        self.is_playing = False
        self.playback_turn = -1
        self.is_mode_announced = False
        self.clear_pending_audio()
        self.session_identity = session_identity

    def clear_pending_audio(self) -> None:
        self.pending_pcm = bytearray()
        self.is_first_frame = True
        self.pending_start_ms = None

    def close(self, session_identity: SessionIdentity) -> None:
        if self.session_identity == session_identity:
            self.engine.reset()
            self.server_vad = None
            self.clear_pending_audio()
            self.session_identity = None
        else:
            pass

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        if self.session_identity != session_identity:
            return
        else:
            pass
        event_type = control_type(event)
        if event_type == INTERRUPT and event.turn is not None:
            is_playing = False
        elif event_type == FISH_PLAYBACK:
            assert isinstance(event.payload, dict)
            is_playing = event.payload.get("playing")
        else:
            return
        turn = event.turn
        if type(is_playing) is not bool or type(turn) is not int or turn < 0:
            raise ValueError(
                "fish.playback requires a nonnegative turn and boolean playing"
            )
        else:
            pass
        if turn > self.playback_turn or (turn == self.playback_turn and not is_playing):
            self.playback_turn, self.is_playing = turn, is_playing
        else:
            pass

    def emit_mode(self, chunk: TimedChunk, context: SessionContext) -> None:
        context.emit(
            TimedChunk(
                CONTROL,
                chunk.t_start_ms,
                0,
                chunk.seq,
                {"type": SEGMENTATION_MODE, "enabled": self.mode is not None},
                format=SESSION_CONTROL_INTERNAL,
            )
        )
        self.is_mode_announced = True

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        if self.session_identity != context.session_identity:
            raise ValueError("unknown Fish ATD session")
        else:
            pass
        if chunk.modality == AUDIO and chunk.format == PCM16:
            if not self.is_mode_announced:
                self.emit_mode(chunk, context)
            else:
                pass
            self.process_audio(chunk, context)
            if chunk.eos:
                self.flush_pending_audio(chunk, context)
                context.emit(
                    replace(
                        chunk,
                        t_start_ms=chunk.t_start_ms + chunk.duration_ms,
                        duration_ms=0,
                        payload=b"",
                    )
                )
            else:
                pass
        elif chunk.modality == CONTROL and chunk.format == SESSION_CONTROL:
            event_type = control_type(chunk)
            if event_type == CONFIGURE:
                assert isinstance(chunk.payload, dict)
                if "turn_detection" in chunk.payload:
                    mode, vad_config = self.turn_settings(chunk.payload)
                    if mode != self.mode:
                        self.flush_pending_audio(chunk, context)
                        if mode is not None and self.mode is not None:
                            context.emit(
                                replace(
                                    chunk,
                                    payload={"type": COMMIT},
                                    format=SESSION_CONTROL_INTERNAL,
                                )
                            )
                        else:
                            pass
                        self.engine.reset()
                        self.clear_pending_audio()
                        self.set_mode(mode, vad_config)
                    elif self.server_vad is not None:
                        self.server_vad.config = vad_config
                    else:
                        pass
                else:
                    pass
                self.emit_mode(chunk, context)
                context.emit(replace(chunk, format=SESSION_CONTROL_INTERNAL))
            elif event_type == COMMIT:
                if not self.is_mode_announced:
                    self.emit_mode(chunk, context)
                else:
                    pass
                self.flush_pending_audio(chunk, context)
                self.engine.reset()
                if self.server_vad is not None:
                    self.server_vad.reset()
                else:
                    pass
                self.clear_pending_audio()
                context.emit(replace(chunk, format=SESSION_CONTROL_INTERNAL))
            elif event_type != INTERRUPT:
                raise ValueError("expected a commit or configure control")
            else:
                pass
        else:
            raise ValueError("expected 16 kHz PCM16 or a session control")
        payload.data = {"accepted": True}
        return payload

    def process_audio(self, chunk: TimedChunk, context: SessionContext) -> None:
        chunk_pcm = chunk.payload
        if (
            not isinstance(chunk_pcm, bytes)
            or len(chunk_pcm) % PCM16_BYTES_PER_SAMPLE
            or len(chunk_pcm) / BYTES_PER_MS != chunk.duration_ms
        ):
            raise ValueError("invalid 16 kHz PCM16 duration")
        elif self.mode is None:
            if chunk_pcm:
                context.emit(replace(chunk, eos=False))
            else:
                pass
            return
        elif not chunk_pcm:
            return
        elif self.pending_start_ms is None:
            self.pending_start_ms = chunk.t_start_ms
        else:
            expected_start_ms = (
                self.pending_start_ms + len(self.pending_pcm) / BYTES_PER_MS
            )
            if abs(chunk.t_start_ms - expected_start_ms) > CONTIGUITY_TOLERANCE_MS:
                raise ValueError("Fish ATD requires contiguous input")
            else:
                pass

        # note (wenyao): ATD sees 15 ms of STFT lookahead that belongs to the dialog's next frame.
        if self.server_vad is not None:
            frame_bytes, lookahead_bytes = SERVER_VAD_FRAME_BYTES, 0
        else:
            frame_bytes, lookahead_bytes = ATD_FRAME_BYTES, ATD_LOOKAHEAD_BYTES
        frame_duration_ms = frame_bytes / BYTES_PER_MS
        offset_bytes = 0
        while offset_bytes < len(chunk_pcm):
            take_bytes = min(
                frame_bytes + lookahead_bytes - len(self.pending_pcm),
                len(chunk_pcm) - offset_bytes,
            )
            self.pending_pcm.extend(chunk_pcm[offset_bytes : offset_bytes + take_bytes])
            offset_bytes += take_bytes
            if len(self.pending_pcm) < frame_bytes + lookahead_bytes:
                break
            else:
                pass
            frame_pcm = bytes(self.pending_pcm[:frame_bytes])
            is_playing = self.is_playing
            if self.server_vad is not None:
                vad_events = self.server_vad.process(frame_pcm)
                if not vad_events:
                    token = None
                elif vad_events[0].event_type == VADEvent.SPEECH_STARTED:
                    token = FISH_ATD_USER_TURN_TAKEN
                else:
                    token = FISH_ATD_USER_TURN_END
            else:
                new_audio_offset_bytes = (
                    0 if self.is_first_frame else ATD_LOOKAHEAD_BYTES
                )
                samples = np.frombuffer(
                    self.pending_pcm, dtype="<i2", offset=new_audio_offset_bytes
                ).astype(np.float32)
                samples *= 1.0 / PCM16_FULL_SCALE
                token = self.engine.step(samples, playing=is_playing).decoded_token
            context.emit(
                replace(
                    chunk,
                    t_start_ms=self.pending_start_ms,
                    duration_ms=frame_duration_ms,
                    payload=frame_pcm,
                    eos=False,
                )
            )
            self.pending_start_ms += frame_duration_ms
            del self.pending_pcm[:frame_bytes]
            self.is_first_frame = False
            if token is None:
                continue
            else:
                pass
            context.emit(
                TimedChunk(
                    CONTROL,
                    self.pending_start_ms,
                    0,
                    chunk.seq,
                    {
                        "type": FISH_ATD_DECISION,
                        "token": token,
                        "t_ms": self.pending_start_ms,
                        "playing": is_playing,
                    },
                    format=SESSION_CONTROL_INTERNAL,
                )
            )

    def flush_pending_audio(self, chunk: TimedChunk, context: SessionContext) -> None:
        if self.pending_pcm:
            assert self.pending_start_ms is not None
            context.emit(
                TimedChunk(
                    AUDIO,
                    self.pending_start_ms,
                    len(self.pending_pcm) / BYTES_PER_MS,
                    chunk.seq,
                    bytes(self.pending_pcm),
                    format=PCM16,
                )
            )
            self.pending_pcm.clear()
        else:
            pass


def create_scheduler(
    *,
    checkpoint_dir: str | None = None,
    trust_checkpoint_code: bool,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    concrete_device = resolve_concrete_device(device, gpu_id)
    if trust_checkpoint_code is not True:
        raise ValueError(
            "set factory.trust_checkpoint_code=true only for a trusted Fish checkpoint"
        )
    elif not checkpoint_dir:
        raise ValueError(
            "factory.checkpoint_dir is required: a local Fish ATD directory or a Hugging Face repo id"
        )
    else:
        pass
    checkpoint_directory = str(
        Path(resolve_checkpoint(checkpoint_dir)).resolve(strict=True)
    )
    package_name = atd_package(checkpoint_directory, trust_checkpoint_code)
    engine_class = atd_module(package_name, "streaming_engine").AtdStreamingEngine
    engine = engine_class(checkpoint_directory, device=str(concrete_device))
    return SessionScheduler(
        FishAtdHooks(engine), max_open_sessions=1, max_concurrency=1
    )
