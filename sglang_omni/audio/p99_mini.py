# SPDX-License-Identifier: Apache-2.0
"""CPU streaming inference for p99lab turn-1-mini."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from sglang_omni.utils.checkpoint import resolve_checkpoint

if TYPE_CHECKING:
    import onnxruntime as ort
else:
    pass

P99_MINI_MODEL_FILENAME: str = "onnx/turn-1-mini.step.onnx"
P99_MINI_STEP_SAMPLES: int = 2560
P99_MINI_OUTPUT_FRAME_COUNT: int = 8
P99_MINI_STEP_BYTES: int = P99_MINI_STEP_SAMPLES * 2


class P99MiniModel:
    """One shared CPU session that creates isolated recurrent streams."""

    def __init__(self, inference_session: ort.InferenceSession) -> None:
        self.inference_session = inference_session
        inputs = {
            argument.name: (tuple(argument.shape or ()), argument.type)
            for argument in inference_session.get_inputs()
        }
        audio = inputs.pop("audio", None)
        if (
            audio != ((1, P99_MINI_STEP_SAMPLES), "tensor(float)")
            or not inputs
            or any(
                not name.startswith("state_")
                or dtype != "tensor(float)"
                or not shape
                or any(
                    not isinstance(dimension, int) or dimension <= 0
                    for dimension in shape
                )
                for name, (shape, dtype) in inputs.items()
            )
        ):
            raise RuntimeError("Unexpected p99 Mini ONNX input contract")
        else:
            pass
        self.state_shapes = {name: shape for name, (shape, _) in inputs.items()}
        expected_outputs = {
            "probs": (
                (P99_MINI_OUTPUT_FRAME_COUNT,),
                "tensor(float)",
            ),
            **{
                f"new_{name}": (shape, "tensor(float)")
                for name, shape in self.state_shapes.items()
            },
        }
        outputs = {
            argument.name: (tuple(argument.shape or ()), argument.type)
            for argument in inference_session.get_outputs()
        }
        if outputs != expected_outputs:
            raise RuntimeError("Unexpected p99 Mini ONNX output contract")
        else:
            pass
        self.output_names = list(expected_outputs)

    @classmethod
    def load(cls, model_path: str) -> P99MiniModel:
        import onnxruntime as ort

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

    def __init__(self, model: P99MiniModel, start_sample_index: int) -> None:
        self.model = model
        self.cursor_sample_index = start_sample_index
        self.pending_pcm = bytearray()
        self.state = {
            name: np.zeros(shape, dtype=np.float32)
            for name, shape in self.model.state_shapes.items()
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
            outputs = self.model.inference_session.run(
                self.model.output_names,
                {
                    "audio": audio_step.reshape(1, P99_MINI_STEP_SAMPLES),
                    **self.state,
                },
            )
            score = float(outputs[0].reshape(-1)[-1])
            if not 0.0 <= score <= 1.0:
                raise RuntimeError(f"p99 Mini returned invalid probability: {score}")
            else:
                pass
            self.state = dict(zip(self.model.state_shapes, outputs[1:], strict=True))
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
