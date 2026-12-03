# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Silero ONNX VAD fast path and vectorized PCM scoring."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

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
from sglang_omni.models.minicpm_o.native_config import (
    MAX_DRAIN_UNITS,
    MiniCPMODuplexSampling,
    MiniCPMODuplexWindow,
)
from sglang_omni.models.minicpm_o.session_adapters import ThinkerAdapter
from sglang_omni.models.minicpm_o.special_tokens import REQUIRED_SPECIAL_TOKENS
from sglang_omni.models.minicpm_o.thinker_state import MiniCPMOThinkerSessionState
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import CONTROL, INTERRUPT, SESSION_CONTROL
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter

HEAD_DIM = 128
ROPE_THETA = 1_000_000.0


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


class ScriptedSleepingSpeechModel:
    """Thread-recording fake speech model with deterministic per-call frame probabilities."""

    def __init__(self, frame_delay_s: float = 0.005) -> None:
        self.frame_delay_s = frame_delay_s
        self.call_count = 0
        self.reset_count = 0
        self.active_threads = 0
        self.max_concurrent_on_this_instance = 0
        self.observed_threads: set[int] = set()
        self.guard = threading.Lock()
        self.recurrent_bias = 0.0

    def predict(self, frame: np.ndarray, sample_rate: int) -> float:
        assert sample_rate == VAD_SAMPLE_RATE
        tid = threading.get_ident()
        with self.guard:
            self.active_threads += 1
            self.max_concurrent_on_this_instance = max(
                self.max_concurrent_on_this_instance, self.active_threads
            )
            self.observed_threads.add(tid)
            self.call_count += 1
        if self.frame_delay_s > 0:
            time.sleep(self.frame_delay_s)
        else:
            pass
        level = float(np.abs(frame).mean())
        prob = min(1.0, level + self.recurrent_bias)
        self.recurrent_bias = min(0.05, self.recurrent_bias + 0.001)
        with self.guard:
            self.active_threads -= 1
        return prob

    def reset(self) -> None:
        self.reset_count += 1
        self.recurrent_bias = 0.0


def make_thinker_adapter() -> ThinkerAdapter:
    tokenizer = Mock(unk_token_id=0, bad_token_ids=[])
    mapping = dict(
        zip(REQUIRED_SPECIAL_TOKENS, range(1, len(REQUIRED_SPECIAL_TOKENS) + 1))
    )
    tokenizer.convert_tokens_to_ids.side_effect = mapping.__getitem__
    tokenizer.decode.return_value = "hi"
    angles = torch.outer(
        torch.arange(256, dtype=torch.float32),
        1.0
        / ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM),
    )
    return ThinkerAdapter(
        tokenizer,
        128,
        window=MiniCPMODuplexWindow(),
        rotary_embedding=SimpleNamespace(
            head_size=HEAD_DIM,
            rotary_dim=HEAD_DIM,
            is_neox_style=True,
            cos_sin_cache=torch.cat((angles.cos(), angles.sin()), dim=-1),
        ),
    )


def register_test_session(
    adapter: ThinkerAdapter,
    identity: SessionIdentity,
    model: ScriptedSleepingSpeechModel,
) -> None:
    adapter.states[identity] = MiniCPMOThinkerSessionState(
        sampling=MiniCPMODuplexSampling(),
        speech_detector=StatelessVAD(model=model),
    )


def make_unit_inputs(
    adapter: ThinkerAdapter,
    identity: SessionIdentity,
    seq: int,
    amplitude: int,
) -> tuple[TimedChunk, StagePayload]:
    pcm = (np.full(2048, amplitude, dtype="<i2")).tobytes()
    chunk = TimedChunk(
        modality="audio",
        t_start_ms=seq * 1000,
        duration_ms=1000,
        seq=seq,
        payload=pcm,
    )
    payload = StagePayload(
        request_id=f"{identity.id}-{seq}",
        request=OmniRequest(inputs=None),
        data={
            "token_ids": [adapter.special.unit, 40],
            "input_embeds": torch.zeros((0, 8), dtype=torch.float32),
            "embedding_spans": [],
        },
    )
    return chunk, payload


def test_parallel_prepare_builds_matches_sequential_trajectory_and_invariants() -> None:
    sessions = [SessionIdentity(f"sess-{idx}") for idx in range(4)]

    prescored_adapter = make_thinker_adapter()
    sequential_adapter = make_thinker_adapter()
    prescored_models = {s: ScriptedSleepingSpeechModel() for s in sessions}
    sequential_models = {
        s: ScriptedSleepingSpeechModel(frame_delay_s=0.0) for s in sessions
    }

    for s in sessions:
        register_test_session(prescored_adapter, s, prescored_models[s])
        register_test_session(sequential_adapter, s, sequential_models[s])

    interrupt_event = TimedChunk(
        CONTROL, 0, 0, 0, {"type": INTERRUPT}, format=SESSION_CONTROL
    )
    for adapter in (prescored_adapter, sequential_adapter):
        adapter.control(sessions[0], interrupt_event)
        adapter.control(sessions[1], interrupt_event)
        adapter.states[sessions[2]].drain_units_left = 2

    batch_prescored: list[tuple[SessionIdentity, TimedChunk, StagePayload]] = []
    batch_sequential: list[tuple[SessionIdentity, TimedChunk, StagePayload]] = []
    script = [
        (sessions[0], 0, 25000),
        (sessions[0], 1, 25000),
        (sessions[1], 0, 0),
        (sessions[2], 0, 0),
        (sessions[3], 0, 25000),
    ]
    for s, seq, amp in script:
        c1, p1 = make_unit_inputs(prescored_adapter, s, seq, amp)
        c2, p2 = make_unit_inputs(sequential_adapter, s, seq, amp)
        batch_prescored.append((s, c1, p1))
        batch_sequential.append((s, c2, p2))

    prescored_adapter.prepare_builds(batch_prescored)

    assert prescored_models[sessions[0]].call_count == 4
    assert prescored_models[sessions[3]].call_count == 0
    all_worker_threads: set[int] = set()
    for s in (sessions[0], sessions[1], sessions[2]):
        assert prescored_models[s].max_concurrent_on_this_instance == 1
        all_worker_threads.update(prescored_models[s].observed_threads)
    assert len(all_worker_threads) >= 2

    for (s, c1, p1), (_, c2, p2) in zip(batch_prescored, batch_sequential, strict=True):
        built_pre = prescored_adapter.build(s, c1, p1)
        built_seq = sequential_adapter.build(s, c2, p2)
        assert built_pre.hears_user is built_seq.hears_user
        assert built_pre.is_listen_forced is built_seq.is_listen_forced
        assert torch.equal(built_pre.input_ids, built_seq.input_ids)
        st_pre = prescored_adapter.states[s]
        st_seq = sequential_adapter.states[s]
        assert st_pre.is_listen_held is st_seq.is_listen_held
        assert st_pre.drain_units_left == st_seq.drain_units_left

    assert (
        prescored_models[sessions[0]].call_count
        == sequential_models[sessions[0]].call_count
        == 4
    )

    caller_tid = threading.get_ident()
    single_model = ScriptedSleepingSpeechModel(frame_delay_s=0.0)
    single_sess = SessionIdentity("sess-single")
    register_test_session(prescored_adapter, single_sess, single_model)
    prescored_adapter.states[single_sess].drain_units_left = 1
    single_chunk, single_payload = make_unit_inputs(
        prescored_adapter, single_sess, 0, 0
    )
    prescored_adapter.prepare_builds([(single_sess, single_chunk, single_payload)])
    assert single_model.observed_threads == {caller_tid}
    assert prescored_adapter.states[single_sess].prescored_vad is not None

    prescored_adapter.prepare_builds([(single_sess, single_chunk, single_payload)])
    assert single_model.call_count == 4

    prescored_adapter.control(single_sess, interrupt_event)
    assert prescored_adapter.states[single_sess].prescored_vad is None
    finishing_req_data = prescored_adapter.build(
        single_sess, single_chunk, single_payload
    )
    assert single_model.call_count == 8

    c_next, p_next = make_unit_inputs(prescored_adapter, single_sess, 1, 0)
    prescored_adapter.prepare_builds([(single_sess, c_next, p_next)])
    assert prescored_adapter.states[single_sess].prescored_vad is not None
    # note (0xtoward): The unit was built right after an interrupt; a reply that ends its own turn is not an interrupted one.
    finishing_req_data.is_interrupted = False
    finishing_req_data.output_ids = [prescored_adapter.special.turn_eos]
    prescored_adapter.result(single_sess, finishing_req_data)
    assert prescored_adapter.states[single_sess].prescored_vad is None
    assert prescored_adapter.states[single_sess].drain_units_left == MAX_DRAIN_UNITS

    class DummyAdapter(ARSessionAdapter):
        pass

    DummyAdapter().prepare_builds([(single_sess, single_chunk, single_payload)])
