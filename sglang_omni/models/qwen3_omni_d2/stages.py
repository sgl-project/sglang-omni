# SPDX-License-Identifier: Apache-2.0
"""Advance the Qwen3-Omni D2 session by one 80 ms frame per append."""

from dataclasses import replace
from threading import Lock

from sglang_omni.admission import QueueFullError
from sglang_omni.models.qwen3_omni_d2.components.model import RELEASE_FILES
from sglang_omni.models.qwen3_omni_d2.config import (
    INPUT_BYTES_PER_FRAME,
    MAX_SESSIONS,
    NATIVE_FRAME_MS,
    Qwen3OmniD2Language,
)
from sglang_omni.models.qwen3_omni_d2.runtime import Qwen3OmniD2Runtime
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import AUDIO, PCM16
from sglang_omni.scheduling.session import (
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device
from sglang_omni.utils.hf import is_qwen_d2_release


class Qwen3OmniD2SessionHooks(SessionHooks):
    def __init__(
        self, runtime: Qwen3OmniD2Runtime, max_sessions: int = MAX_SESSIONS
    ) -> None:
        self.runtime = runtime
        self.session_slots: dict[SessionIdentity, int] = {}
        self.available_slots: list[int] = list(reversed(range(max_sessions)))
        self.slot_lock = Lock()

    def warm_up_serving_thread(self) -> None:
        """Replay a silent conversation on the serving thread before admitting a caller."""
        self.runtime.warm_up()

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        with self.slot_lock:
            if not self.available_slots:
                raise QueueFullError()
            else:
                slot = self.available_slots.pop()
        try:
            self.runtime.open_session(slot)
        except BaseException:
            with self.slot_lock:
                self.available_slots.append(slot)
            raise
        with self.slot_lock:
            self.session_slots[session_identity] = slot

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        if (
            chunk.modality != AUDIO
            or chunk.format != PCM16
            or not isinstance(chunk.payload, bytes)
        ):
            raise ValueError("Qwen3-Omni D2 expects mono PCM16 audio")
        elif not chunk.payload and chunk.eos:
            context.emit(replace(chunk, payload=None, duration_ms=0))
        elif len(chunk.payload) != INPUT_BYTES_PER_FRAME:
            raise ValueError(
                f"Qwen3-Omni D2 expects {INPUT_BYTES_PER_FRAME} input bytes per {NATIVE_FRAME_MS} ms frame"
            )
        else:
            with self.slot_lock:
                slot = self.session_slots[context.session_identity]
            frame = self.runtime.step(chunk.payload, slot=slot)
            context.emit(
                TimedChunk(
                    modality=AUDIO,
                    t_start_ms=chunk.t_start_ms,
                    duration_ms=NATIVE_FRAME_MS,
                    seq=frame.sequence,
                    payload=frame.model_dump(),
                    format="d2_frame",
                    eos=chunk.eos,
                    turn=chunk.turn,
                )
            )
        return payload

    def close(self, session_identity: SessionIdentity) -> None:
        """Release only this generation's slot; the next open resets its private state."""
        with self.slot_lock:
            slot = self.session_slots.pop(session_identity, None)
            if slot is not None:
                self.available_slots.append(slot)
            else:
                pass


def create_scheduler(
    model_path: str,
    *,
    kv_budget: int,
    seed: int,
    language: Qwen3OmniD2Language,
    max_sessions: int = MAX_SESSIONS,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    release_directory = resolve_checkpoint(model_path, allow_patterns=RELEASE_FILES)
    if not is_qwen_d2_release(release_directory):
        raise ValueError("Expected a Qwen3-Omni D2 release with a d2.json manifest")
    else:
        runtime = Qwen3OmniD2Runtime(
            model_path=release_directory,
            device=str(resolve_concrete_device(device, gpu_id)),
            kv_budget=kv_budget,
            seed=seed,
            language=language,
            max_sessions=max_sessions,
        )
        return SessionScheduler(
            Qwen3OmniD2SessionHooks(runtime, max_sessions),
            max_open_sessions=max_sessions,
            max_concurrency=max_sessions,
        )
