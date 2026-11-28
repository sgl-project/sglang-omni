# SPDX-License-Identifier: Apache-2.0
"""Run the checkpoint in its own Transformers environment on the stage GPU."""

import os
import socket
import subprocess
from multiprocessing.connection import Connection
from pathlib import Path

from sglang_omni.models.awaken_chat.config import SAMPLE_RATE_HZ
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import PCM16_BYTES_PER_SAMPLE
from sglang_omni.scheduling.session import (
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
from sglang_omni.serve.realtime.types import samples_to_ms


class AwakenSessionHooks(SessionHooks):
    def __init__(self, model_path: str, gpu_id: int) -> None:
        python = os.environ.get("AWAKEN_PYTHON")
        if not python:
            raise ValueError(
                "Set AWAKEN_PYTHON to the Python executable with awaken-chat installed"
            )
        else:
            pass
        local_socket, worker_socket = socket.socketpair()
        with local_socket, worker_socket:
            self.output_samples = 0
            self.process = subprocess.Popen(
                [
                    python,
                    "-I",
                    str(Path(__file__).with_name("model_worker.py")),
                    str(worker_socket.fileno()),
                    model_path,
                    str(gpu_id),
                ],
                pass_fds=(worker_socket.fileno(),),
            )
            self.connection = Connection(local_socket.detach())
        try:
            self.receive()
        except BaseException:
            self.shutdown()
            raise

    def receive(self) -> list[tuple[str, bytes, bool]]:
        try:
            error, frames = self.connection.recv()
        except (EOFError, ConnectionError) as exc:
            raise RuntimeError("Awaken model worker exited; see the stage log") from exc
        if error:
            raise RuntimeError(error)
        else:
            return frames

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.output_samples = 0
        instructions = request.params.get("instructions", "")
        if not isinstance(instructions, str):
            raise ValueError("Awaken session instructions must be text")
        else:
            self.connection.send(("open", instructions))
        self.receive()

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        if chunk.format != "pcm16" or not isinstance(chunk.payload, bytes):
            raise ValueError("Awaken expects mono 24 kHz PCM16")
        else:
            self.connection.send(("append", (chunk.payload, chunk.eos)))
        frames = self.receive()
        for index, (text, pcm, released) in enumerate(frames):
            samples = len(pcm) // PCM16_BYTES_PER_SAMPLE
            start_samples = max(
                self.output_samples, round(chunk.t_start_ms * SAMPLE_RATE_HZ / 1000)
            )
            context.emit(
                TimedChunk(
                    "audio",
                    samples_to_ms(start_samples, SAMPLE_RATE_HZ),
                    samples_to_ms(samples, SAMPLE_RATE_HZ),
                    chunk.seq,
                    {"text": text, "pcm": pcm, "released": released},
                    eos=chunk.eos and index == len(frames) - 1,
                )
            )
            self.output_samples = start_samples + samples
        payload.data = {}
        return payload

    def close(self, session_identity: SessionIdentity) -> None:
        self.connection.send(("close", None))
        self.receive()

    def shutdown(self) -> None:
        self.connection.close()
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


class AwakenSessionScheduler(SessionScheduler):
    def __init__(self, hooks: AwakenSessionHooks) -> None:
        super().__init__(hooks, max_open_sessions=1, max_concurrency=1)
        self.model_worker = hooks

    def stop(self) -> None:
        try:
            super().stop()
        finally:
            self.model_worker.shutdown()


def create_scheduler(model_path: str, gpu_id: int = 0) -> SessionScheduler:
    return AwakenSessionScheduler(AwakenSessionHooks(model_path, gpu_id))
