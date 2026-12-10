# SPDX-License-Identifier: Apache-2.0
"""CPU streaming inference for p99lab turn-1-mini."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import onnxruntime as ort

from sglang_omni.utils.checkpoint import resolve_checkpoint

P99_MINI_MODEL_FILENAME: str = "onnx/turn-1-mini.step.onnx"
P99_MINI_STEP_SAMPLES: int = 2560
P99_MINI_OUTPUT_FRAME_COUNT: int = 8
P99_MINI_STEP_BYTES: int = P99_MINI_STEP_SAMPLES * 2


class P99MiniModel:
    """One shared CPU session that creates isolated recurrent streams."""

    def __init__(self, inference_session: ort.InferenceSession) -> None:
        self.inference_session: ort.InferenceSession = inference_session
        input_arguments = {
            argument.name: argument for argument in inference_session.get_inputs()
        }
        output_arguments = {
            argument.name: argument for argument in inference_session.get_outputs()
        }
        audio_argument = input_arguments.get("audio")
        state_arguments = {
            name: argument
            for name, argument in input_arguments.items()
            if name != "audio"
        }
        state_shapes_are_fixed = bool(state_arguments) and all(
            name.startswith("state_")
            and argument.type == "tensor(float)"
            and bool(argument.shape)
            and all(
                isinstance(dimension, int) and dimension > 0
                for dimension in argument.shape
            )
            for name, argument in state_arguments.items()
        )
        input_contract_matches = (
            audio_argument is not None
            and tuple(audio_argument.shape) == (1, P99_MINI_STEP_SAMPLES)
            and audio_argument.type == "tensor(float)"
            and state_shapes_are_fixed
        )
        if not input_contract_matches:
            raise RuntimeError("Unexpected p99 Mini ONNX input contract")
        else:
            pass
        state_shapes = {
            name: tuple(int(dimension) for dimension in argument.shape)
            for name, argument in state_arguments.items()
        }
        expected_output_names = {
            "probs",
            *(f"new_{state_name}" for state_name in state_shapes),
        }
        probability_argument = output_arguments.get("probs")
        output_contract_matches = (
            set(output_arguments) == expected_output_names
            and probability_argument is not None
            and tuple(probability_argument.shape) == (P99_MINI_OUTPUT_FRAME_COUNT,)
            and probability_argument.type == "tensor(float)"
            and all(
                tuple(output_arguments[f"new_{state_name}"].shape) == state_shape
                and output_arguments[f"new_{state_name}"].type == "tensor(float)"
                for state_name, state_shape in state_shapes.items()
            )
        )
        if not output_contract_matches:
            raise RuntimeError("Unexpected p99 Mini ONNX output contract")
        else:
            pass
        if inference_session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("p99 Mini must use CPUExecutionProvider")
        else:
            pass

        self.state_shapes: dict[str, tuple[int, ...]] = state_shapes
        self.output_names: list[str] = [
            "probs",
            *(f"new_{state_name}" for state_name in self.state_shapes),
        ]

    @classmethod
    def load(cls, model_path: str) -> P99MiniModel:
        path = Path(model_path).expanduser()
        if path.is_file():
            onnx_path = path
        else:
            onnx_path = Path(resolve_checkpoint(str(path))) / P99_MINI_MODEL_FILENAME

        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = 1
        session_options.inter_op_num_threads = 1
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        inference_session = ort.InferenceSession(
            str(onnx_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        return cls(inference_session)


class P99MiniStream:
    """One turn's PCM buffer, recurrent state, and latest causal score."""

    def __init__(self, p99_mini_model: P99MiniModel, start_sample_index: int) -> None:
        self.p99_mini_model: P99MiniModel = p99_mini_model
        self.cursor_sample_index: int = start_sample_index
        self.pending_pcm16_bytes: bytearray = bytearray()
        self.state_input_arrays: dict[str, np.ndarray] = {
            state_name: np.zeros(state_shape, dtype=np.float32)
            for state_name, state_shape in self.p99_mini_model.state_shapes.items()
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
                self.p99_mini_model.output_names,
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
                zip(
                    self.p99_mini_model.state_shapes,
                    inference_outputs[1:],
                    strict=True,
                )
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
