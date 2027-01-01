# SPDX-License-Identifier: Apache-2.0
"""Route ready microphone units to a shared Awaken worker by session slot."""

import os
import socket
import subprocess
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Lock
from typing import Literal

from sglang_omni.models.awaken_chat.config import SAMPLE_RATE_HZ
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import PCM16_BYTES_PER_SAMPLE
from sglang_omni.scheduling.session import (
    BatchedSessionHooks,
    SessionAppend,
    SessionScheduler,
)
from sglang_omni.serve.realtime.types import samples_to_ms

AudioUnit = tuple[int, bytes, bool]
WorkerOperation = (
    tuple[Literal["append"], list[AudioUnit]]
    | tuple[Literal["open"], tuple[int, str, int | None]]
    | tuple[Literal["close"], int]
)
WorkerResult = tuple[str | None, list[tuple[str, bytes, bool]]]


@dataclass(kw_only=True)
class SessionSlot:
    index: int
    output_samples: int = 0


class AwakenWorker:
    def __init__(self, model_path: str, gpu_id: int, max_sessions: int) -> None:
        python = os.environ.get("AWAKEN_PYTHON")
        if not python:
            raise ValueError(
                "Set AWAKEN_PYTHON to the Python executable with awaken-chat installed"
            )
        else:
            pass
        self.worker_lock = Lock()
        local_socket, worker_socket = socket.socketpair()
        with local_socket, worker_socket:
            self.process = subprocess.Popen(
                [
                    python,
                    "-I",
                    str(Path(__file__).with_name("model_worker")),
                    str(worker_socket.fileno()),
                    model_path,
                    str(gpu_id),
                    str(max_sessions),
                ],
                pass_fds=(worker_socket.fileno(),),
            )
            self.connection = Connection(local_socket.detach())
        try:
            self.receive()
        except BaseException:
            self.shutdown()
            raise

    def receive(self) -> list[WorkerResult]:
        try:
            error, results = self.connection.recv()
        except (EOFError, ConnectionError) as exc:
            raise RuntimeError("Awaken model worker exited; see the stage log") from exc
        if error:
            raise RuntimeError(error)
        else:
            return results

    def exchange(self, operation: WorkerOperation) -> list[WorkerResult]:
        with self.worker_lock:
            self.connection.send(operation)
            return self.receive()

    def shutdown(self) -> None:
        self.connection.close()
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


class AwakenSessionHooks(BatchedSessionHooks):
    def __init__(self, worker: AwakenWorker, max_sessions: int) -> None:
        self.worker = worker
        self.free_slots = list(reversed(range(max_sessions)))
        self.sessions: dict[SessionIdentity, SessionSlot] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        instructions = request.params.get("instructions", "")
        seed = request.params.get("seed")
        if not isinstance(instructions, str):
            raise ValueError("Awaken session instructions must be text")
        elif seed is not None and not isinstance(seed, int):
            raise ValueError("Awaken session seed must be an integer")
        else:
            index = self.free_slots.pop()
        try:
            self.worker.exchange(("open", (index, instructions, seed)))
        except BaseException:
            self.free_slots.append(index)
            raise
        self.sessions[session_identity] = SessionSlot(index=index)

    def append_batch(
        self, appends: list[SessionAppend]
    ) -> list[StagePayload | Exception]:
        results: list[StagePayload | Exception] = [a.payload for a in appends]
        valid_rows = []
        units: list[AudioUnit] = []
        for row, append in enumerate(appends):
            chunk = append.chunk
            if (
                chunk.format != "pcm16"
                or not isinstance(chunk.payload, bytes)
                or len(chunk.payload) % PCM16_BYTES_PER_SAMPLE
            ):
                results[row] = ValueError("Awaken expects mono 24 kHz PCM16")
            else:
                slot = self.sessions[append.context.session_identity]
                units.append((slot.index, chunk.payload, chunk.eos))
                valid_rows.append(row)
        if not units:
            return results
        else:
            replies = self.worker.exchange(("append", units))
        for row, (error, frames) in zip(valid_rows, replies, strict=True):
            append = appends[row]
            if error:
                results[row] = RuntimeError(error)
                continue
            else:
                chunk = append.chunk
            slot = self.sessions[append.context.session_identity]
            for index, (text, pcm, released) in enumerate(frames):
                samples = len(pcm) // PCM16_BYTES_PER_SAMPLE
                start_samples = max(
                    slot.output_samples, round(chunk.t_start_ms * SAMPLE_RATE_HZ / 1000)
                )
                append.context.emit(
                    TimedChunk(
                        "audio",
                        samples_to_ms(start_samples, SAMPLE_RATE_HZ),
                        samples_to_ms(samples, SAMPLE_RATE_HZ),
                        chunk.seq,
                        {"text": text, "pcm": pcm, "released": released},
                        eos=chunk.eos and index == len(frames) - 1,
                    )
                )
                slot.output_samples = start_samples + samples
            append.payload.data = {}
        return results

    def close(self, session_identity: SessionIdentity) -> None:
        slot = self.sessions.pop(session_identity)
        self.worker.exchange(("close", slot.index))
        self.free_slots.append(slot.index)


class AwakenSessionScheduler(SessionScheduler):
    def __init__(self, hooks: AwakenSessionHooks, max_sessions: int) -> None:
        super().__init__(hooks, max_open_sessions=max_sessions)
        self.model_worker = hooks.worker

    def stop(self) -> None:
        try:
            super().stop()
        finally:
            self.model_worker.shutdown()


def create_scheduler(
    model_path: str, max_sessions: int, gpu_id: int = 0
) -> SessionScheduler:
    worker = AwakenWorker(model_path, gpu_id, max_sessions)
    return AwakenSessionScheduler(
        AwakenSessionHooks(worker, max_sessions), max_sessions
    )
