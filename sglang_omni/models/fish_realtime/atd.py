# SPDX-License-Identifier: Apache-2.0
"""Drive a single preloaded Fish ATD reference engine on the microphone clock."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Protocol

import numpy as np

from sglang_omni.models.fish_realtime.checkpoint import atd_module, atd_package
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    AUDIO,
    COMMIT,
    CONFIGURE,
    CONTROL,
    INTERRUPT,
    PCM16,
    SEGMENTATION_MODE,
    SEMANTIC_VAD,
    SESSION_CONTROL,
    SESSION_CONTROL_INTERNAL,
    control_type,
)
from sglang_omni.scheduling.session import (
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
from sglang_omni.utils.device import resolve_concrete_device

FRAME_BYTES = 5120 * 2
LOOKAHEAD_BYTES = 240 * 2
BYTES_PER_MS = 32
FRAME_MS = FRAME_BYTES / BYTES_PER_MS


class ChunkResult(Protocol):
    decoded_token: str


class StreamingEngine(Protocol):
    def reset(self) -> None: ...

    def step(self, pcm_new: np.ndarray, playing: bool = False) -> ChunkResult: ...


class FishAtdHooks(SessionHooks):
    def __init__(self, engine: StreamingEngine) -> None:
        self.engine = engine
        self.identity: SessionIdentity | None = None

    @staticmethod
    def automatic(settings: dict) -> bool:
        mode = settings.get("turn_detection", {"type": SEMANTIC_VAD})
        if mode is None:
            return False
        else:
            pass
        if mode != {"type": SEMANTIC_VAD}:
            raise ValueError("Fish ATD accepts semantic_vad without overrides, or null")
        else:
            pass
        return True

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        if self.identity is not None:
            raise ValueError("Fish ATD is already in use")
        else:
            pass
        self.enabled = self.automatic(request.params)
        self.playing = False
        self.turn = -1
        self.announced = False
        self.clear_audio()
        self.identity = session_identity

    def clear_audio(self) -> None:
        self.pending = bytearray()
        self.first_frame = True
        self.start_ms: float | None = None

    def close(self, session_identity: SessionIdentity) -> None:
        if self.identity == session_identity:
            self.engine.reset()
            self.clear_audio()
            self.identity = None
        else:
            pass

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        if self.identity != session_identity:
            return
        else:
            pass
        kind = control_type(event)
        if kind == INTERRUPT and event.turn is not None:
            playing = False
        elif kind == "fish.playback":
            assert isinstance(event.payload, dict)
            playing = event.payload.get("playing")
        else:
            return
        turn = event.turn
        if type(playing) is not bool or type(turn) is not int or turn < 0:
            raise ValueError(
                "fish.playback requires a nonnegative turn and boolean playing"
            )
        else:
            pass
        # A stop retires its turn; a delayed start cannot reopen it.
        if turn > self.turn or (turn == self.turn and not playing):
            self.turn, self.playing = turn, playing
        else:
            pass

    def emit_mode(self, chunk: TimedChunk, context: SessionContext) -> None:
        context.emit(
            TimedChunk(
                CONTROL,
                chunk.t_start_ms,
                0,
                chunk.seq,
                {"type": SEGMENTATION_MODE, "enabled": self.enabled},
                format=SESSION_CONTROL_INTERNAL,
            )
        )
        self.announced = True

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        if self.identity != context.session_identity:
            raise ValueError("unknown Fish ATD session")
        else:
            pass
        if chunk.modality == AUDIO and chunk.format == PCM16:
            if not self.announced:
                self.emit_mode(chunk, context)
            else:
                pass
            self.audio(chunk, context)
            if chunk.eos:
                self.flush(chunk, context)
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
            event = control_type(chunk)
            if event == CONFIGURE:
                assert isinstance(chunk.payload, dict)
                if "turn_detection" in chunk.payload:
                    enabled = self.automatic(chunk.payload)
                    if enabled != self.enabled:
                        self.flush(chunk, context)
                        self.engine.reset()
                        self.clear_audio()
                        self.enabled = enabled
                    else:
                        pass
                else:
                    pass
                self.emit_mode(chunk, context)
                context.emit(replace(chunk, format=SESSION_CONTROL_INTERNAL))
            elif event == COMMIT:
                if not self.announced:
                    self.emit_mode(chunk, context)
                else:
                    pass
                self.flush(chunk, context)
                self.engine.reset()
                self.clear_audio()
                context.emit(replace(chunk, format=SESSION_CONTROL_INTERNAL))
            elif event != INTERRUPT:
                raise ValueError("expected a commit or configure control")
            else:
                pass
        else:
            raise ValueError("expected 16 kHz PCM16 or a session control")
        payload.data = {"accepted": True}
        return payload

    def audio(self, chunk: TimedChunk, context: SessionContext) -> None:
        pcm = chunk.payload
        if (
            not isinstance(pcm, bytes)
            or len(pcm) % 2
            or len(pcm) / BYTES_PER_MS != chunk.duration_ms
        ):
            raise ValueError("invalid 16 kHz PCM16 duration")
        else:
            pass
        if not self.enabled:
            if pcm:
                context.emit(replace(chunk, eos=False))
            else:
                pass
            return
        else:
            pass
        if not pcm:
            return
        else:
            pass
        if self.start_ms is None:
            self.start_ms = chunk.t_start_ms
        elif pcm:
            expected_ms = self.start_ms + len(self.pending) / BYTES_PER_MS
            if abs(chunk.t_start_ms - expected_ms) > 0.001:
                raise ValueError("Fish ATD requires contiguous input")
            else:
                pass
        else:
            pass

        # Keep exactly the outstanding media interval and its 15 ms STFT lookahead.
        # The engine consumes the lookahead now; the dialog hears it *after* this token.
        offset = 0
        while offset < len(pcm):
            take = min(
                FRAME_BYTES + LOOKAHEAD_BYTES - len(self.pending), len(pcm) - offset
            )
            self.pending.extend(pcm[offset : offset + take])
            offset += take
            if len(self.pending) < FRAME_BYTES + LOOKAHEAD_BYTES:
                break
            else:
                pass
            new_offset = 0 if self.first_frame else LOOKAHEAD_BYTES
            samples = np.frombuffer(
                self.pending, dtype="<i2", offset=new_offset
            ).astype(np.float32)
            samples *= 1.0 / 32768
            playing = self.playing
            decision = self.engine.step(samples, playing=playing)
            context.emit(
                replace(
                    chunk,
                    t_start_ms=self.start_ms,
                    duration_ms=FRAME_MS,
                    payload=bytes(self.pending[:FRAME_BYTES]),
                    eos=False,
                )
            )
            self.start_ms += FRAME_MS
            context.emit(
                TimedChunk(
                    CONTROL,
                    self.start_ms,
                    0,
                    chunk.seq,
                    {
                        "type": "fish.atd",
                        "token": decision.decoded_token,
                        "t_ms": self.start_ms,
                        # The playback state the engine sampled for this token, so the dialog
                        # judges a backchannel against what ATD saw rather than its own race.
                        "playing": playing,
                    },
                    format=SESSION_CONTROL_INTERNAL,
                )
            )
            del self.pending[:FRAME_BYTES]
            self.first_frame = False

    def flush(self, chunk: TimedChunk, context: SessionContext) -> None:
        if self.pending:
            assert self.start_ms is not None
            context.emit(
                TimedChunk(
                    AUDIO,
                    self.start_ms,
                    len(self.pending) / BYTES_PER_MS,
                    chunk.seq,
                    bytes(self.pending),
                    format=PCM16,
                )
            )
            self.pending.clear()
        else:
            pass


def create_scheduler(
    *,
    checkpoint_dir: str | None = None,
    trust_checkpoint_code: bool = False,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    concrete_device = resolve_concrete_device(device, gpu_id)
    if trust_checkpoint_code is not True:
        raise ValueError(
            "set factory.trust_checkpoint_code=true only for a trusted local Fish checkpoint"
        )
    else:
        pass
    if not checkpoint_dir or not Path(checkpoint_dir).is_absolute():
        raise ValueError(
            "factory.checkpoint_dir must be an absolute local Fish checkpoint directory"
        )
    else:
        pass
    directory = str(Path(checkpoint_dir).resolve(strict=True))
    package = atd_package(directory, trust_checkpoint_code)
    from huggingface_hub import is_offline_mode

    if not is_offline_mode():
        raise RuntimeError("Fish ATD requires HF_HUB_OFFLINE=1 before worker startup")
    else:
        pass
    engine_cls = atd_module(package, "streaming_engine").AtdStreamingEngine
    engine = engine_cls(directory, device=str(concrete_device))
    return SessionScheduler(
        FishAtdHooks(engine), max_open_sessions=1, max_concurrency=1
    )
