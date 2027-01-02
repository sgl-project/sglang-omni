# SPDX-License-Identifier: Apache-2.0
"""Keep a single autoregressive decoder warm with its own Transformers runtime."""

import json
import os
import socket
import subprocess
import threading
from multiprocessing.connection import Connection
from pathlib import Path

import torch
from safetensors.torch import load, save

from sglang_omni.models.indextts2.reference import IndexSpeech
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.pipeline_state import load_state, store_state
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device

STARTUP_TIMEOUT_SECONDS = 600
SYNTHESIS_TIMEOUT_SECONDS = 300
SHUTDOWN_TIMEOUT_SECONDS = 5


class IndexDecoder:
    def __init__(self, model_path: str, device: torch.device) -> None:
        interpreter = os.environ.get("INDEXTTS_PYTHON")
        if not interpreter:
            raise RuntimeError(
                "Set INDEXTTS_PYTHON to the IndexTTS-2 Python executable"
            )
        elif device.type != "cuda" or device.index is None:
            raise ValueError("IndexTTS-2 requires one CUDA device")
        else:
            self.interpreter = interpreter
            self.checkpoint = resolve_checkpoint(model_path)
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible_devices:
            self.visible_device = visible_devices.split(",")[device.index].strip()
        else:
            self.visible_device = str(device.index)
        self.request_lock = threading.Lock()
        self.lifecycle_lock = threading.Lock()
        self.stopped = False
        self.start()

    def start(self) -> None:
        parent, child = socket.socketpair()
        with child, parent, self.lifecycle_lock:
            if self.stopped:
                raise RuntimeError("IndexTTS-2 decoder is stopped")
            else:
                pass
            self.process = subprocess.Popen(
                [
                    self.interpreter,
                    "-I",
                    str(Path(__file__).with_name("worker.py")),
                    self.checkpoint,
                    str(child.fileno()),
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": self.visible_device},
                pass_fds=(child.fileno(),),
            )
            self.channel = Connection(parent.detach())
        try:
            if not self.channel.poll(STARTUP_TIMEOUT_SECONDS):
                raise TimeoutError("IndexTTS-2 failed to start in time")
            elif self.channel.recv_bytes() != b"ready":
                raise RuntimeError("IndexTTS-2 failed to initialize")
            else:
                return
        except BaseException:
            self.stop_worker()
            raise

    def close(self) -> None:
        with self.lifecycle_lock:
            self.stopped = True
            if self.request_lock.locked():
                self.process.kill()
            else:
                pass
        with self.request_lock:
            self.stop_worker()

    def stop_worker(self) -> None:
        self.channel.close()
        try:
            self.process.wait(timeout=SHUTDOWN_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def __call__(self, payload: StagePayload) -> StagePayload:
        with self.request_lock:
            if self.stopped:
                raise RuntimeError("IndexTTS-2 decoder is stopped")
            elif self.channel.closed or self.process.poll() is not None:
                self.stop_worker()
                self.start()
            else:
                pass
            return self.decode(load_state(payload, IndexSpeech), payload)

    def decode(self, state: IndexSpeech, payload: StagePayload) -> StagePayload:
        assert state.semantic is not None and state.emotion is not None
        try:
            self.channel.send_bytes(json.dumps([state.text, state.seed]).encode())
            self.channel.send_bytes(
                save(
                    {
                        "semantic": state.semantic.contiguous(),
                        "emotion": state.emotion.contiguous(),
                    }
                )
            )
            if not self.channel.poll(SYNTHESIS_TIMEOUT_SECONDS):
                raise TimeoutError("IndexTTS-2 synthesis timed out")
            else:
                response = self.channel.recv_bytes()
        except (EOFError, OSError):
            self.stop_worker()
            raise
        if not response:
            raise RuntimeError("IndexTTS-2 speech token generation failed")
        else:
            generated = load(response)
        state.emotion = None
        state.rng = generated["rng"]
        state.codes = generated["codes"]
        state.hidden_states = generated["hidden"]
        state.segment_lengths = generated["lengths"].tolist()
        state.prompt_tokens = generated["prompt_tokens"].item()
        state.completion_tokens = state.codes.numel()
        state.speech_output_tokens = state.completion_tokens
        return store_state(payload, state)


def create_executor(
    model_path: str, *, device: str | None = None, gpu_id: int | None = None
) -> SimpleScheduler[StagePayload, StagePayload]:
    decoder = IndexDecoder(model_path, resolve_concrete_device(device, gpu_id))
    return SimpleScheduler(decoder, shutdown_callback=decoder.close)
