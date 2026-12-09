# SPDX-License-Identifier: Apache-2.0
"""CPU streaming inference for p99lab turn-1-mini."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

P99_MINI_MODEL_REPO: str = "p99lab/turn-1-mini"
P99_MINI_MODEL_REVISION: str = "d548240397d5449901559eb09f87cdfcad70420e"
P99_MINI_MODEL_FILENAME: str = "onnx/turn-1-mini.step.onnx"
P99_MINI_MODEL_SHA256: str = (
    "e747b182d685c7db489a3ea2e12bdcd65" "bac506fcddec00ed3cd0bf9f209fd11"
)
P99_MINI_STEP_SAMPLES: int = 2560
P99_MINI_END_OF_TURN_THRESHOLD: float = 0.36
P99_MINI_OUTPUT_FRAME_COUNT: int = 8
P99_MINI_STATE_SHAPES: dict[str, tuple[int, ...]] = {
    "state_audio": (1, 304),
    "state_conv1": (1, 80, 2),
    "state_conv2": (1, 256, 2),
    "state_k": (6, 4, 60, 64),
    "state_v": (6, 4, 60, 64),
    "state_k_valid": (60,),
    "state_h6": (60, 256),
}
P99_MINI_OUTPUT_SHAPES: dict[str, tuple[int, ...]] = {
    "probs": (P99_MINI_OUTPUT_FRAME_COUNT,),
    **{
        f"new_{state_input_name}": state_shape
        for state_input_name, state_shape in P99_MINI_STATE_SHAPES.items()
    },
}
P99_MINI_OUTPUT_NAMES: list[str] = list(P99_MINI_OUTPUT_SHAPES)
P99_MINI_STEP_BYTES: int = P99_MINI_STEP_SAMPLES * 2


class P99MiniModel:
    """One immutable CPU session that creates isolated recurrent streams."""

    def __init__(self, inference_session: ort.InferenceSession) -> None:
        self.inference_session: ort.InferenceSession = inference_session

    @classmethod
    def load(cls, model_path: str | None = None) -> P99MiniModel:
        resolved_model_path = resolve_model_path(model_path)
        verify_checksum(resolved_model_path)

        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = 1
        session_options.inter_op_num_threads = 1
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        inference_session = ort.InferenceSession(
            str(resolved_model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        expected_input_shapes = {
            "audio": (1, P99_MINI_STEP_SAMPLES),
            **P99_MINI_STATE_SHAPES,
        }
        input_arguments = {
            argument.name: argument for argument in inference_session.get_inputs()
        }
        output_arguments = {
            argument.name: argument for argument in inference_session.get_outputs()
        }
        input_contract_matches = set(input_arguments) == set(
            expected_input_shapes
        ) and all(
            tuple(input_arguments[input_name].shape) == expected_shape
            and input_arguments[input_name].type == "tensor(float)"
            for input_name, expected_shape in expected_input_shapes.items()
        )
        output_contract_matches = set(output_arguments) == set(
            P99_MINI_OUTPUT_SHAPES
        ) and all(
            tuple(output_arguments[output_name].shape) == expected_shape
            and output_arguments[output_name].type == "tensor(float)"
            for output_name, expected_shape in P99_MINI_OUTPUT_SHAPES.items()
        )
        if not input_contract_matches or not output_contract_matches:
            raise RuntimeError("Unexpected p99 Mini ONNX input or output contract")
        else:
            pass
        if inference_session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("p99 Mini must use CPUExecutionProvider")
        else:
            pass
        return cls(inference_session)


class P99MiniStream:
    """One turn's PCM buffer, recurrent state, and latest causal score."""

    def __init__(self, p99_mini_model: P99MiniModel, start_sample_index: int) -> None:
        self.p99_mini_model: P99MiniModel = p99_mini_model
        self.cursor_sample_index: int = start_sample_index
        self.pending_pcm16_bytes: bytearray = bytearray()
        self.state_input_arrays: dict[str, np.ndarray] = {
            state_input_name: np.zeros(state_shape, dtype=np.float32)
            for state_input_name, state_shape in P99_MINI_STATE_SHAPES.items()
        }
        self.latest_end_of_turn_probability: float | None = None
        self.latest_probability_sample_index: int | None = None

    def push(self, start_sample_index: int, pcm16_audio: bytes) -> None:
        if start_sample_index != self.cursor_sample_index:
            raise ValueError("p99 Mini PCM must be contiguous within a turn")
        else:
            pass
        if len(pcm16_audio) % 2:
            raise ValueError("p99 Mini PCM must contain whole 16-bit samples")
        else:
            pass

        self.pending_pcm16_bytes.extend(pcm16_audio)
        self.cursor_sample_index += len(pcm16_audio) // 2
        consumed_byte_count = 0
        while (
            len(self.pending_pcm16_bytes) - consumed_byte_count >= P99_MINI_STEP_BYTES
        ):
            audio_step = (
                np.frombuffer(
                    self.pending_pcm16_bytes,
                    dtype="<i2",
                    count=P99_MINI_STEP_SAMPLES,
                    offset=consumed_byte_count,
                ).astype(np.float32)
                / 32768.0
            )
            inference_outputs = self.p99_mini_model.inference_session.run(
                P99_MINI_OUTPUT_NAMES,
                {
                    "audio": audio_step.reshape(1, P99_MINI_STEP_SAMPLES),
                    **self.state_input_arrays,
                },
            )
            end_of_turn_probability = float(inference_outputs[0].reshape(-1)[-1])
            if (
                not math.isfinite(end_of_turn_probability)
                or not 0.0 <= end_of_turn_probability <= 1.0
            ):
                raise RuntimeError(
                    "p99 Mini returned invalid probability: "
                    f"{end_of_turn_probability}"
                )
            else:
                pass
            self.state_input_arrays = dict(
                zip(P99_MINI_STATE_SHAPES, inference_outputs[1:], strict=True)
            )
            consumed_byte_count += P99_MINI_STEP_BYTES
            self.latest_end_of_turn_probability = end_of_turn_probability
            self.latest_probability_sample_index = (
                self.cursor_sample_index
                - (len(self.pending_pcm16_bytes) - consumed_byte_count) // 2
            )
        if consumed_byte_count:
            del self.pending_pcm16_bytes[:consumed_byte_count]
        else:
            pass


def resolve_model_path(model_path: str | None) -> Path:
    """Resolve the pinned Hub model or a local file or directory."""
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
        if model_path != P99_MINI_MODEL_REPO:
            raise FileNotFoundError(f"p99 Mini model not found at {local_path}")
        else:
            pass
        repository_id = P99_MINI_MODEL_REPO
        revision = P99_MINI_MODEL_REVISION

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
