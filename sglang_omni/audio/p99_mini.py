# SPDX-License-Identifier: Apache-2.0
"""CPU streaming inference for p99lab turn-1-mini."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from huggingface_hub import hf_hub_download

if TYPE_CHECKING:
    import onnxruntime as ort
else:
    pass

P99_MINI_MODEL_REPO = "p99lab/turn-1-mini"
P99_MINI_MODEL_REVISION = "d548240397d5449901559eb09f87cdfcad70420e"
P99_MINI_MODEL_FILENAME = "onnx/turn-1-mini.step.onnx"
P99_MINI_MODEL_SHA256 = (
    "e747b182d685c7db489a3ea2e12bdcd65bac506fcddec00ed3cd0bf9f209fd11"
)
P99_MINI_STEP_SAMPLES = 2560
P99_MINI_END_OF_TURN_THRESHOLD = 0.36
P99_MINI_STATE_SHAPES = {
    "state_audio": (1, 304),
    "state_conv1": (1, 80, 2),
    "state_conv2": (1, 256, 2),
    "state_k": (6, 4, 60, 64),
    "state_v": (6, 4, 60, 64),
    "state_k_valid": (60,),
    "state_h6": (60, 256),
}
P99_MINI_OUTPUT_NAMES = [
    "probs",
    *(f"new_{name}" for name in P99_MINI_STATE_SHAPES),
]
P99_MINI_STEP_BYTES = P99_MINI_STEP_SAMPLES * 2


class P99MiniModel:
    """One immutable CPU session that creates isolated recurrent streams."""

    def __init__(self, session: ort.InferenceSession) -> None:
        self.session: ort.InferenceSession = session

    @classmethod
    def load(cls, model_path: str | None = None) -> P99MiniModel:
        resolved_path = resolve_model_path(model_path)
        verify_checksum(resolved_path)

        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(
            str(resolved_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        if {argument.name for argument in session.get_inputs()} != {
            "audio",
            *P99_MINI_STATE_SHAPES,
        } or {argument.name for argument in session.get_outputs()} != set(
            P99_MINI_OUTPUT_NAMES
        ):
            raise RuntimeError("Unexpected p99 Mini ONNX input or output names")
        else:
            pass
        return cls(session)


class P99MiniStream:
    """One turn's PCM buffer, recurrent state, and latest causal score."""

    def __init__(self, model: P99MiniModel, start_sample_index: int) -> None:
        self.model: P99MiniModel = model
        self.cursor_sample_index = start_sample_index
        self.pending_pcm = bytearray()
        self.state_inputs: dict[str, np.ndarray] = {
            state_name: np.zeros(shape, dtype=np.float32)
            for state_name, shape in P99_MINI_STATE_SHAPES.items()
        }
        self.score: float | None = None
        self.score_sample_index: int | None = None

    def push(self, start_sample_index: int, pcm16: bytes) -> None:
        if start_sample_index != self.cursor_sample_index:
            raise ValueError("p99 Mini PCM must be contiguous within a turn")
        else:
            pass
        if len(pcm16) % 2:
            raise ValueError("p99 Mini PCM must contain whole 16-bit samples")
        else:
            pass

        self.pending_pcm.extend(pcm16)
        self.cursor_sample_index += len(pcm16) // 2
        consumed_byte_count = 0
        while len(self.pending_pcm) - consumed_byte_count >= P99_MINI_STEP_BYTES:
            audio_step = (
                np.frombuffer(
                    self.pending_pcm,
                    dtype="<i2",
                    count=P99_MINI_STEP_SAMPLES,
                    offset=consumed_byte_count,
                ).astype(np.float32)
                / 32768.0
            )
            outputs = self.model.session.run(
                P99_MINI_OUTPUT_NAMES,
                {
                    "audio": audio_step.reshape(1, P99_MINI_STEP_SAMPLES),
                    **self.state_inputs,
                },
            )
            score = float(outputs[0].reshape(-1)[-1])
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise RuntimeError(f"p99 Mini returned invalid probability: {score}")
            else:
                pass
            self.state_inputs = dict(
                zip(P99_MINI_STATE_SHAPES, outputs[1:], strict=True)
            )
            consumed_byte_count += P99_MINI_STEP_BYTES
            self.score = score
            self.score_sample_index = (
                self.cursor_sample_index
                - (len(self.pending_pcm) - consumed_byte_count) // 2
            )
        if consumed_byte_count:
            del self.pending_pcm[:consumed_byte_count]
        else:
            pass


def resolve_model_path(model_path: str | None) -> Path:
    """Resolve the pinned model, a local file or directory, or a Hub repository."""
    if model_path is None:
        repository_id = P99_MINI_MODEL_REPO
        revision = P99_MINI_MODEL_REVISION
    else:
        local_path = Path(model_path).expanduser()
        if local_path.is_file():
            return local_path
        else:
            pass
        if local_path.is_dir():
            local_model_path = local_path / P99_MINI_MODEL_FILENAME
            if local_model_path.is_file():
                return local_model_path
            else:
                raise FileNotFoundError(
                    f"p99 Mini model not found at {local_model_path}"
                )
        else:
            pass
        if model_path.count("/") != 1:
            raise FileNotFoundError(f"p99 Mini model not found at {local_path}")
        else:
            pass
        repository_id = model_path
        revision = (
            P99_MINI_MODEL_REVISION if repository_id == P99_MINI_MODEL_REPO else None
        )

    return Path(
        hf_hub_download(
            repo_id=repository_id,
            filename=P99_MINI_MODEL_FILENAME,
            revision=revision,
        )
    )


def verify_checksum(model_path: Path) -> None:
    with model_path.open("rb") as model_file:
        actual_sha256 = hashlib.file_digest(model_file, "sha256").hexdigest()
    if actual_sha256 != P99_MINI_MODEL_SHA256:
        raise ValueError(
            f"p99 Mini checksum mismatch for {model_path}: expected "
            f"{P99_MINI_MODEL_SHA256}, got {actual_sha256}"
        )
    else:
        pass
