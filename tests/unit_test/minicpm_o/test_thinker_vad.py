# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Silero ONNX VAD fast path and vectorized PCM scoring."""

from __future__ import annotations

import numpy as np
import torch

from sglang_omni.audio.vad import (
    SILERO_CONTEXT_SAMPLES_16K,
    SILERO_STATE_SHAPE,
    VAD_FRAME_SAMPLES,
    VAD_SAMPLE_RATE,
    SileroSpeechModel,
    StatelessVAD,
)


class RecordingOnnxSession:
    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def run(
        self,
        output_names: object,
        ort_inputs: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        assert output_names is None
        x = ort_inputs["input"].copy()
        state = ort_inputs["state"].copy()
        sr = ort_inputs["sr"].copy()
        self.calls.append((x, state, sr))
        mean_val = float(x.mean()) + float(state.mean()) * 0.1
        prob = 1.0 / (1.0 + np.exp(-mean_val))
        next_state = state * np.float32(0.5) + np.float32(x[:, :128].mean())
        return (
            np.array([[prob]], dtype=np.float32),
            next_state.astype(np.float32),
        )


class ReferenceSileroOnnxWrapper:
    """Reference mirror of silero_vad's OnnxWrapper for 16 kHz single-stream."""

    def __init__(self, session: RecordingOnnxSession) -> None:
        self.session = session
        self.direct_calls = 0
        self.reset_states()

    def reset_states(self, batch_size: int = 1) -> None:
        self._state = np.zeros(
            (2, batch_size, 128), dtype=np.float32
        )  # noqa: leading-underscore  # upstream silero_vad OnnxWrapper attribute
        self._context = np.zeros(
            0, dtype=np.float32
        )  # noqa: leading-underscore  # upstream silero_vad OnnxWrapper attribute

    def __call__(self, x: torch.Tensor, sr: int) -> torch.Tensor:
        self.direct_calls += 1
        assert sr == VAD_SAMPLE_RATE
        batch_size = x.shape[0]
        if (
            len(
                self._context  # noqa: leading-underscore  # upstream silero_vad OnnxWrapper attribute
            )
            == 0
        ):
            self._context = np.zeros(  # noqa: leading-underscore  # upstream silero_vad OnnxWrapper attribute
                (batch_size, SILERO_CONTEXT_SAMPLES_16K), dtype=np.float32
            )
        else:
            pass
        x_np = np.concatenate(
            [
                self._context,  # noqa: leading-underscore  # upstream silero_vad OnnxWrapper attribute
                x.numpy(),
            ],
            axis=1,
        )
        out, self._state = (  # noqa: leading-underscore  # upstream silero_vad OnnxWrapper attribute
            self.session.run(
                None,
                {
                    "input": x_np,
                    "state": self._state,  # noqa: leading-underscore  # upstream silero_vad OnnxWrapper attribute
                    "sr": np.array(sr, dtype="int64"),
                },
            )
        )
        self._context = x_np[  # noqa: leading-underscore  # upstream silero_vad OnnxWrapper attribute
            :, -SILERO_CONTEXT_SAMPLES_16K:
        ]
        return torch.from_numpy(out)


class FallbackCallableModel:
    def __init__(self) -> None:
        self.calls = 0
        self.resets = 0

    def __call__(self, x: torch.Tensor, sr: int) -> torch.Tensor:
        assert sr == VAD_SAMPLE_RATE
        self.calls += 1
        return torch.tensor([[float(x.abs().mean().item())]], dtype=torch.float32)

    def reset_states(self) -> None:
        self.resets += 1


def test_silero_onnx_fast_path_matches_wrapper_bitwise_and_resets() -> None:
    rng = np.random.default_rng(42)
    # Mix irregular chunk sizes (with leftover bytes across boundaries) and full 1 s chunks.
    pcm_chunks = [
        rng.integers(-20000, 20000, size=1300, dtype="<i2").tobytes(),
        rng.integers(-20000, 20000, size=2900, dtype="<i2").tobytes(),
        rng.integers(-20000, 20000, size=16000, dtype="<i2").tobytes(),
    ]

    fast_session = RecordingOnnxSession()
    fast_wrapper = ReferenceSileroOnnxWrapper(fast_session)
    fast_vad = StatelessVAD(model=SileroSpeechModel(fast_wrapper))

    ref_session = RecordingOnnxSession()
    ref_wrapper = ReferenceSileroOnnxWrapper(ref_session)

    class WrapperOnlyModel:
        def predict(self, frame: np.ndarray, sample_rate: int) -> float:
            tensor = torch.from_numpy(frame).unsqueeze(0)
            return float(ref_wrapper(tensor, sample_rate).item())

        def reset(self) -> None:
            ref_wrapper.reset_states()

    ref_vad = StatelessVAD(model=WrapperOnlyModel())

    sample_cursor = 0
    for chunk_bytes in pcm_chunks:
        fast_frames = fast_vad.score(chunk_bytes, sample_cursor)
        ref_frames = ref_vad.score(chunk_bytes, sample_cursor)
        assert fast_frames == ref_frames
        sample_cursor += len(chunk_bytes) // 2

    # Fast path never invoked wrapper.__call__, and fed identical ort_inputs every frame.
    assert fast_wrapper.direct_calls == 0
    assert len(fast_session.calls) == len(ref_session.calls) > 0
    for (fast_in, fast_st, fast_sr), (ref_in, ref_st, ref_sr) in zip(
        fast_session.calls, ref_session.calls, strict=True
    ):
        assert np.array_equal(fast_in, ref_in)
        assert np.array_equal(fast_st, ref_st)
        assert np.array_equal(fast_sr, ref_sr)

    # Reset restores zero context and zero state identically to wrapper.reset_states().
    fast_vad.reset()
    ref_vad.reset()
    post_reset_pcm = rng.integers(-15000, 15000, size=2048, dtype="<i2").tobytes()
    assert fast_vad.score(post_reset_pcm, 0) == ref_vad.score(post_reset_pcm, 0)
    fast_post_in, fast_post_st, _ = fast_session.calls[-4]
    assert np.array_equal(
        fast_post_in[:, :SILERO_CONTEXT_SAMPLES_16K],
        np.zeros((1, 64), dtype=np.float32),
    )
    assert np.array_equal(fast_post_st, np.zeros(SILERO_STATE_SHAPE, dtype=np.float32))

    # Non-ONNX model falls back cleanly to __call__ and reset_states().
    fallback_raw = FallbackCallableModel()
    fallback_model = SileroSpeechModel(fallback_raw)
    prob = fallback_model.predict(
        np.ones(VAD_FRAME_SAMPLES, dtype=np.float32) * 0.25, VAD_SAMPLE_RATE
    )
    assert abs(prob - 0.25) < 1e-6
    assert fallback_raw.calls == 1
    fallback_model.reset()
    assert fallback_raw.resets == 1
