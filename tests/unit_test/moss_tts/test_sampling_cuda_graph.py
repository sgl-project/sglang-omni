# SPDX-License-Identifier: Apache-2.0
"""Correctness and routing tests for MOSS-TTS Delay sampling graphs."""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.moss_tts.engine_builder import MossTtsEngineBuilder
from sglang_omni.models.moss_tts.model_runner import (
    MossDelayLaunchBuffer,
    MossTTSModelRunner,
)
from sglang_omni.models.moss_tts.sampler import (
    DelayGraphBatch,
    MossTTSDelayAudioGraphSampler,
    MossTTSDelayMixedGraphSampler,
)
from sglang_omni.models.moss_tts.sampling_cuda_graph import (
    MossTTSDelayMixedSamplingCudaGraphRunner,
    MossTTSDelaySamplingCudaGraphRunner,
)
from sglang_omni.models.moss_tts.sglang_model import MossTTSDelaySGLangModel
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import OmniRequest, StagePayload

INT64_MAX = torch.iinfo(torch.int64).max
MOSS_DELAY_N_VQ = 32
MOSS_DELAY_AUDIO_VOCAB = 1025


@pytest.fixture(
    params=[
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA is required"
            ),
        ),
        pytest.param(
            "npu",
            marks=pytest.mark.skipif(
                not current_platform.is_npu(), reason="Ascend NPU is required"
            ),
        ),
    ]
)
def graph_device(request: pytest.FixtureRequest) -> torch.device:
    return torch.device(request.param)


def make_config(*, n_vq: int = 2, audio_vocab: int = 5) -> SimpleNamespace:
    return SimpleNamespace(
        n_vq=n_vq,
        channels=n_vq + 1,
        pad_token_id=0,
        audio_start_token_id=10,
        audio_end_token_id=11,
        audio_assistant_gen_slot_token_id=12,
        audio_assistant_delay_slot_token_id=13,
        audio_pad_code=audio_vocab - 1,
        im_end_token_id=14,
        vocab_size_list=[20] + [audio_vocab] * n_vq,
    )


def sampling_data(
    *,
    profile: str,
    repetition_penalty: float = 1.0,
) -> SimpleNamespace:
    if profile == "default":
        values = (1.5, 1.0, 50, 1.7, 0.8, 25)
    elif profile == "greedy":
        values = (0.0, 0.7, 7, 0.0, 0.6, 5)
    elif profile == "custom":
        values = (1.0, 1.0, 50, 1.6, 0.8, 25)
    else:
        raise ValueError(profile)
    return SimpleNamespace(
        text_temperature=values[0],
        text_top_p=values[1],
        text_top_k=values[2],
        audio_temperature=values[3],
        audio_top_p=values[4],
        audio_top_k=values[5],
        audio_repetition_penalty=repetition_penalty,
    )


def test_sampling_graph_accepts_only_checkpoint_default_profile() -> None:
    assert MossTTSDelaySGLangModel.is_sampling_cuda_graph_compatible(
        sampling_data(profile="default")
    )
    assert not MossTTSDelaySGLangModel.is_sampling_cuda_graph_compatible(
        sampling_data(profile="greedy")
    )
    assert not MossTTSDelaySGLangModel.is_sampling_cuda_graph_compatible(
        sampling_data(profile="custom")
    )
    assert not MossTTSDelaySGLangModel.is_sampling_cuda_graph_compatible(
        sampling_data(profile="default", repetition_penalty=1.1)
    )


def test_model_runner_rejects_greedy_sampling_graph_batch() -> None:
    runner = MossTTSModelRunner.__new__(MossTTSModelRunner)
    runner.model = SimpleNamespace(
        is_sampling_cuda_graph_compatible=(
            MossTTSDelaySGLangModel.is_sampling_cuda_graph_compatible
        ),
        sampling_graph_available=lambda batch_size: batch_size == 1,
    )

    assert runner.can_use_sampling_cuda_graph(
        [sampling_data(profile="default")], is_audio=True
    )
    assert not runner.can_use_sampling_cuda_graph(
        [sampling_data(profile="greedy")], is_audio=True
    )
    assert not runner.can_use_sampling_cuda_graph(
        [sampling_data(profile="default"), sampling_data(profile="greedy")],
        is_audio=True,
    )


@pytest.mark.parametrize("async_decode_mode", ["all", "nonstream"])
def test_engine_builder_uses_backbone_capture_buckets(
    async_decode_mode: Literal["all", "nonstream"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Factory scope must reach the runtime runner that admits streaming lookahead."""
    calls = []
    model = SimpleNamespace(
        config=make_config(),
        sampling_graph_available=lambda batch_size: True,
        is_sampling_cuda_graph_compatible=MossTTSDelaySGLangModel.is_sampling_cuda_graph_compatible,
        init_sampling_graphs=lambda batch_sizes, disable_padding: calls.append(
            (batch_sizes, disable_padding)
        ),
    )
    model_worker = SimpleNamespace(
        gpu_id=0,
        model_runner=SimpleNamespace(
            model=model,
            decode_cuda_graph_runner=SimpleNamespace(
                capture_bs=(1, 2, 4), disable_padding=True
            ),
        ),
    )
    builder = MossTtsEngineBuilder(async_decode_mode=async_decode_mode)
    builder.setup_model(
        model_worker=model_worker,
        checkpoint_dir="checkpoint",
        device="cuda:0",
        gpu_id=0,
        server_args=SimpleNamespace(),
    )
    builder.post_cuda_graph_setup(model, SimpleNamespace())

    assert calls == [([1, 2, 4], True)]
    monkeypatch.setattr(
        "sglang_omni.model_runner.base.current_platform.get_device",
        lambda gpu_id: torch.device("cpu"),
    )
    runtime_runner = builder.make_model_runner(model_worker, SimpleNamespace())
    assert runtime_runner.async_decode_mode == async_decode_mode
    requests = []
    for index in range(2):
        request_data = sampling_data(profile="default")
        request_data.is_audio = True
        request_data.output_rows = []
        request_data.audio_end_step = None
        request_data.audio_end_scanned_rows = 0
        request_data.generation_steps = 0
        request_data.sampling_steps = 0
        request_data.stage_payload = StagePayload(
            request_id=f"streaming-{index}",
            request=OmniRequest(inputs={}, params={"stream": True}),
            data=None,
        )
        requests.append(SimpleNamespace(omni_data=request_data))
    assert runtime_runner.lookahead_eligible(SimpleNamespace(reqs=requests)) is (
        async_decode_mode == "all"
    )


def test_model_runner_routes_supported_audio_batch_to_sampling_graph() -> None:
    calls = []

    class FakeModel:
        device = torch.device("cpu")
        hidden_size = 3
        text_control_token_ids = torch.tensor([12, 13], dtype=torch.long)

        @staticmethod
        def is_sampling_cuda_graph_compatible(data):
            return MossTTSDelaySGLangModel.is_sampling_cuda_graph_compatible(data)

        @staticmethod
        def sampling_graph_available(batch_size):
            return batch_size == 1

        @staticmethod
        def compute_channel_logits(hidden_states, forward_batch, *, is_audio=False):
            del hidden_states, forward_batch
            assert is_audio is True
            return [
                torch.tensor([[3.0, 1.0]]),
                torch.zeros(1, 5),
                torch.zeros(1, 5),
            ]

        @staticmethod
        def sample_delay_graphed(
            control_logits,
            audio_logits,
            batch,
        ):
            calls.append((control_logits.clone(), audio_logits.clone(), batch))
            return SimpleNamespace(
                rows=torch.tensor([[12, 2, 4]], dtype=torch.long),
                next_delay_state=torch.tensor([[2, INT64_MAX, 1]], dtype=torch.long),
            )

        @staticmethod
        def prepare_multi_modal_inputs(rows):
            return rows.to(torch.float32)

    runner = MossTTSModelRunner.__new__(MossTTSModelRunner)
    runner.model = FakeModel()
    runner.pending_rows = None
    runner.pending_embeds = None
    profile = sampling_data(profile="default")
    data = SimpleNamespace(
        is_audio=True,
        delay_state=torch.tensor([1, INT64_MAX, 1]),
        sampling_seed=123,
        generation_steps=1,
        text_temperature=profile.text_temperature,
        text_top_p=profile.text_top_p,
        text_top_k=profile.text_top_k,
        audio_temperature=profile.audio_temperature,
        audio_top_p=profile.audio_top_p,
        audio_top_k=profile.audio_top_k,
        audio_repetition_penalty=1.0,
    )
    request = SimpleNamespace(data=data)
    result = SimpleNamespace(
        logits_output=SimpleNamespace(
            customized_info=None,
            hidden_states=torch.zeros(1, 3),
        )
    )
    schedule_batch = SimpleNamespace()

    runner.collect_moss_step(
        result,
        SimpleNamespace(),
        schedule_batch,
        [request],
    )

    assert len(calls) == 1
    assert result.next_token_ids.tolist() == [12]
    assert runner.pending_rows.tolist() == [[12, 2, 4]]
    assert data.delay_state.tolist() == [2, INT64_MAX, 1]


def test_sampling_cuda_graph_setup_failure_uses_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = SimpleNamespace(device=torch.device("cpu"))

    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)

    allocations: list[int] = []

    def fail_static_input_allocation(self, max_bs):
        allocations.append(max_bs)
        del self, max_bs
        raise torch.OutOfMemoryError("synthetic static-input OOM")

    monkeypatch.setattr(
        MossTTSDelaySamplingCudaGraphRunner,
        "make_static_inputs",
        fail_static_input_allocation,
    )

    runner = MossTTSDelaySamplingCudaGraphRunner.capture(
        model=model,
        capture_bs=(1,),
    )

    assert allocations == [1]
    assert runner.graphs == {}
    assert runner.inputs is None
    assert not runner.can_replay(1)


@pytest.mark.parametrize("missing_graph", ["audio", "mixed"])
@pytest.mark.parametrize("platform_name", ["npu", "cuda"])
def test_sampling_graph_setup_handles_missing_buckets(
    missing_graph: Literal["audio", "mixed"],
    platform_name: Literal["npu", "cuda"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Incomplete capture raises actionable NPU errors but preserves CUDA fallback."""
    monkeypatch.setattr(current_platform, "is_npu", lambda: platform_name == "npu")
    graph_buckets = {1: object(), 2: object()}
    monkeypatch.setattr(
        MossTTSDelaySamplingCudaGraphRunner,
        "capture",
        lambda **kwargs: SimpleNamespace(
            graphs={1: object()} if missing_graph == "audio" else graph_buckets
        ),
    )
    monkeypatch.setattr(
        MossTTSDelayMixedSamplingCudaGraphRunner,
        "capture",
        lambda **kwargs: SimpleNamespace(graphs={1: object()}),
    )
    model = SimpleNamespace(
        device=torch.device("cpu"), sampling_graph_support_reason=lambda: None
    )
    if platform_name == "npu":
        with pytest.raises(
            RuntimeError,
            match=f"NPU {missing_graph} sampling graph capture is incomplete",
        ) as failure:
            MossTTSDelaySGLangModel.init_sampling_graphs(model, [1, 2])
        message = str(failure.value)
        assert f"on {model.device}" in message
        assert "expected batch sizes=[1, 2], captured=[1], missing=[2]" in message
        assert "preceding capture traceback" in message
        assert "stages.tts_engine.engine.max_running_requests" in message
        assert "regenerates the buckets" in message
        assert "installation_npu.md" in message
    else:
        MossTTSDelaySGLangModel.init_sampling_graphs(model, [1, 2])
        assert set(model.sampling_graph_runner.graphs) == (
            {1} if missing_graph == "audio" else {1, 2}
        )
        assert set(model.mixed_sampling_graph_runner.graphs) == {1}


class CudaGraphModel:
    def __init__(self, device: torch.device) -> None:
        self.config = make_config(
            n_vq=MOSS_DELAY_N_VQ,
            audio_vocab=MOSS_DELAY_AUDIO_VOCAB,
        )
        self.device = device
        self.delay_graph_sampler = MossTTSDelayAudioGraphSampler(self.config).to(device)

    def sample_delay_fixed_shape(
        self,
        control_logits: torch.Tensor,
        audio_logits: torch.Tensor,
        batch: DelayGraphBatch,
        *,
        audio_sample_output=None,
    ):
        return self.delay_graph_sampler(
            control_logits,
            audio_logits,
            batch,
            audio_sample_output=audio_sample_output,
        )


def request_data(
    delay_state: torch.Tensor,
    *,
    seed: int,
    generation_steps: int,
) -> SimpleNamespace:
    profile = sampling_data(profile="default")
    return SimpleNamespace(
        delay_state=delay_state,
        audio_length=int(delay_state[0]),
        delayed_length=int(delay_state[1]),
        is_audio=bool(int(delay_state[2])),
        sampling_seed=seed,
        generation_steps=generation_steps,
        text_temperature=profile.text_temperature,
        text_top_p=profile.text_top_p,
        text_top_k=profile.text_top_k,
        audio_temperature=profile.audio_temperature,
        audio_top_p=profile.audio_top_p,
        audio_top_k=profile.audio_top_k,
        audio_repetition_penalty=1.0,
        prompt_rows=None,
        output_rows=[],
    )


@pytest.mark.accelerator
def test_fixed_shape_sampling_matches_current_compacted_eager(
    graph_device: torch.device,
) -> None:
    device = graph_device
    config = make_config(
        n_vq=MOSS_DELAY_N_VQ,
        audio_vocab=MOSS_DELAY_AUDIO_VOCAB,
    )
    sampler = MossTTSDelayAudioGraphSampler(config).to(device)
    runner = MossTTSModelRunner.__new__(MossTTSModelRunner)
    runner.model = SimpleNamespace(
        config=config,
        text_control_token_ids=torch.tensor([12, 13], device=device),
    )
    initial_states = torch.tensor(
        [
            [1, INT64_MAX, 1],
            [17, INT64_MAX, 1],
            [MOSS_DELAY_N_VQ + 1, INT64_MAX, 1],
            [MOSS_DELAY_N_VQ + 1, 0, 1],
            [MOSS_DELAY_N_VQ + 1, MOSS_DELAY_N_VQ - 1, 1],
            [MOSS_DELAY_N_VQ + 1, MOSS_DELAY_N_VQ, 1],
        ],
        dtype=torch.long,
        device=device,
    )
    seeds = torch.tensor(
        [101, 202, 303, 404, 505, 606], dtype=torch.long, device=device
    )
    steps = torch.tensor([1, 7, 8, 9, 10, 11], dtype=torch.long, device=device)
    datas = [
        request_data(
            initial_states[index].clone(),
            seed=int(seeds[index]),
            generation_steps=int(steps[index]),
        )
        for index in range(int(initial_states.shape[0]))
    ]
    generator = torch.Generator(device=device).manual_seed(20260722)
    batch_size = int(initial_states.shape[0])
    channel_logits = [
        torch.randn(batch_size, 2, device=device, generator=generator),
        *[
            torch.randn(
                batch_size,
                MOSS_DELAY_AUDIO_VOCAB,
                device=device,
                generator=generator,
            )
            for _ in range(MOSS_DELAY_N_VQ)
        ],
    ]

    eager_rows = runner.sample_rows(
        [logits.clone() for logits in channel_logits],
        datas,
        n_vq=MOSS_DELAY_N_VQ,
        is_audio=True,
    )
    eager_state = torch.stack([data.delay_state for data in datas])
    graph_batch = DelayGraphBatch(
        delay_state=initial_states,
        seeds=seeds,
        generation_steps=steps,
    )
    fixed = sampler(
        channel_logits[0],
        torch.stack(channel_logits[1:], dim=1),
        graph_batch,
    )
    torch.get_device_module(device).synchronize()

    assert torch.equal(eager_rows, fixed.rows)
    assert torch.equal(eager_state, fixed.next_delay_state)


@pytest.mark.accelerator
def test_sampling_cuda_graph_replay_matches_fixed_shape_eager(
    graph_device: torch.device,
) -> None:
    device = graph_device
    model = CudaGraphModel(device)
    runner = MossTTSDelaySamplingCudaGraphRunner.capture(
        model=model,
        capture_bs=(2,),
    )
    assert set(runner.graphs) == {2}
    assert runner.can_replay(1)
    assert runner.can_replay(2)

    generator = torch.Generator(device=device).manual_seed(20260722)
    delay_states = [
        [1, INT64_MAX, 1],
        [17, INT64_MAX, 1],
        [MOSS_DELAY_N_VQ + 1, INT64_MAX, 1],
        [MOSS_DELAY_N_VQ + 1, 0, 1],
        [MOSS_DELAY_N_VQ + 1, MOSS_DELAY_N_VQ - 1, 1],
        [MOSS_DELAY_N_VQ + 1, MOSS_DELAY_N_VQ, 1],
        [0, INT64_MAX, 0],
    ]
    for replay_index, batch_size in enumerate((2, 1, 2, 2, 2)):
        control_logits = torch.randn(
            batch_size,
            2,
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        audio_logits = torch.randn(
            batch_size,
            MOSS_DELAY_N_VQ,
            MOSS_DELAY_AUDIO_VOCAB,
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        batch = DelayGraphBatch(
            delay_state=torch.tensor(
                [
                    delay_states[(replay_index * 2 + index) % len(delay_states)]
                    for index in range(batch_size)
                ],
                device=device,
            ),
            seeds=torch.arange(batch_size, device=device, dtype=torch.long)
            + 1_234_567
            + replay_index * 100,
            generation_steps=torch.arange(batch_size, device=device, dtype=torch.long)
            + 7
            + replay_index,
        )

        expected = model.sample_delay_fixed_shape(
            control_logits,
            audio_logits,
            batch,
        )
        actual = runner.replay(
            control_logits,
            audio_logits,
            batch,
        )
        actual_rows = actual.rows.clone()
        actual_state = actual.next_delay_state.clone()
        torch.get_device_module(device).synchronize()

        assert torch.equal(expected.rows, actual_rows)
        assert torch.equal(expected.next_delay_state, actual_state)
        if batch_size == 1:
            static_inputs = runner.require_inputs()
            assert not torch.count_nonzero(static_inputs.control_logits[1:2])
            assert not torch.count_nonzero(static_inputs.audio_logits[1:2])
            assert not torch.count_nonzero(static_inputs.delay_state[1:2])
            assert not torch.count_nonzero(static_inputs.seeds[1:2])
            assert not torch.count_nonzero(static_inputs.generation_steps[1:2])
    runner.clear()


@pytest.mark.parametrize("use_mixed_graph", [False, True])
def test_lookahead_routes_delay_boundary_and_rejects_custom_sampling(
    use_mixed_graph: bool,
) -> None:
    config = make_config()
    runner = MossTTSModelRunner.__new__(MossTTSModelRunner)
    runner.async_decode_mode = "all"
    runner.model = SimpleNamespace(
        config=config,
        sampling_graph_available=lambda batch_size: True,
        mixed_sampling_graph_available=lambda batch_size: use_mixed_graph,
        is_sampling_cuda_graph_compatible=MossTTSDelaySGLangModel.is_sampling_cuda_graph_compatible,
    )
    state = sampling_data(profile="default")
    state.is_audio = True
    state.output_rows = [torch.tensor([config.audio_assistant_delay_slot_token_id])]
    state.audio_end_step = None
    state.audio_end_scanned_rows = 0
    state.generation_steps = 1
    state.sampling_steps = 2
    batch = SimpleNamespace(reqs=[SimpleNamespace(omni_data=state)])
    assert runner.lookahead_eligible(batch)
    state.sampling_steps = 3
    assert runner.lookahead_eligible(batch) == use_mixed_graph
    state.audio_temperature = 0.0
    assert not runner.lookahead_eligible(batch)
    assert not runner.lookahead_eligible(SimpleNamespace(reqs=[]))


@pytest.mark.parametrize("async_decode_mode", ["all", "nonstream"])
@pytest.mark.parametrize(
    "streaming_requests", [(False, False), (True, False), (False, True), (True, True)]
)
def test_lookahead_keeps_streaming_and_mixed_batches_synchronous_when_requested(
    async_decode_mode: Literal["all", "nonstream"],
    streaming_requests: tuple[bool, bool],
) -> None:
    """Streaming batches must not inherit non-streaming lookahead eligibility."""
    runner = MossTTSModelRunner.__new__(MossTTSModelRunner)
    runner.async_decode_mode = async_decode_mode
    runner.model = SimpleNamespace(
        config=make_config(),
        sampling_graph_available=lambda batch_size: True,
        is_sampling_cuda_graph_compatible=MossTTSDelaySGLangModel.is_sampling_cuda_graph_compatible,
    )
    requests = []
    for streaming in streaming_requests:
        request_data = sampling_data(profile="default")
        request_data.is_audio = True
        request_data.output_rows = []
        request_data.audio_end_step = None
        request_data.audio_end_scanned_rows = 0
        request_data.generation_steps = 0
        request_data.sampling_steps = 0
        request_data.stage_payload = SimpleNamespace(
            request=SimpleNamespace(params={"stream": streaming})
        )
        requests.append(SimpleNamespace(omni_data=request_data))
    assert runner.lookahead_eligible(SimpleNamespace(reqs=requests)) is (
        async_decode_mode == "all" or not any(streaming_requests)
    )


def test_lookahead_resolve_preserves_owned_rows_and_skips_dropped_requests() -> None:
    runner = MossTTSModelRunner.__new__(MossTTSModelRunner)
    runner.model = SimpleNamespace(config=make_config())
    requests = []
    for index in range(3):
        state = SimpleNamespace(
            req=SimpleNamespace(
                is_retracted=index == 1, finished=lambda i=index: i == 2
            ),
            delay_state=torch.tensor([99, 99, 1]),
            sampling_steps=12,
            pending_feedback_queue=deque(),
            output_rows=[],
            is_audio=True,
        )
        requests.append(SimpleNamespace(request_id=str(index), data=state))
    host_rows = torch.tensor([[12, 1, 2], [12, 2, 3], [12, 3, 1]])
    before = [torch.tensor([7, INT64_MAX, 1]) for _ in requests]
    launch = MossDelayLaunchBuffer(
        host_rows=host_rows,
        delay_states_before=before,
        sampling_steps_before=[8, 9, 10],
        feedback_embeds=torch.zeros(3, 4),
    )
    result = SimpleNamespace()
    runner.post_decode_resolve(launch, result, None, None, requests)
    host_rows.zero_()
    assert result.next_token_ids.tolist() == [12, 12, 12]
    assert requests[1].data.sampling_steps == 9
    assert torch.equal(requests[1].data.delay_state, before[1])
    outputs = {str(index): SimpleNamespace(data=12) for index in range(3)}
    runner.post_process_outputs(result, SimpleNamespace(requests=requests), outputs)
    assert requests[0].data.output_rows[0].tolist() == [12, 1, 2]
    assert not requests[1].data.output_rows
    assert not requests[2].data.output_rows
    assert not requests[0].data.pending_feedback_queue


@pytest.mark.accelerator
@pytest.mark.parametrize("ties", [False, True])
def test_mixed_sampling_graph_matches_eager_at_text_audio_boundaries(
    ties: bool,
    graph_device: torch.device,
) -> None:
    device = graph_device
    config = make_config(n_vq=32, audio_vocab=1025)
    config.vocab_size_list[0] = 128
    sampler = MossTTSDelayMixedGraphSampler(config).to(device)
    model = SimpleNamespace(
        config=config,
        device=device,
        sample_mixed_fixed_shape=sampler,
    )
    graph = MossTTSDelayMixedSamplingCudaGraphRunner.capture(
        model=model, capture_bs=(8,), disable_padding=False
    )
    assert graph.can_replay(7)
    runner = MossTTSModelRunner.__new__(MossTTSModelRunner)
    runner.model = model
    states = torch.tensor(
        [
            [0, INT64_MAX, 0],
            [1, INT64_MAX, 1],
            [40, INT64_MAX, 1],
            [40, 0, 1],
            [40, 31, 1],
            [40, 32, 1],
            [0, INT64_MAX, 0],
        ],
        dtype=torch.long,
        device=device,
    )
    seeds = torch.arange(7, device=device, dtype=torch.long) + 123
    steps = torch.tensor([0, 1, 40, 41, 72, 73, 74], device=device)
    generator = torch.Generator(device=device).manual_seed(42)
    for _ in range(3):
        text_logits = torch.randn(7, 128, device=device, generator=generator)
        audio_logits = torch.randn(7, 32, 1025, device=device, generator=generator)
        if ties:
            text_logits.round_()
            audio_logits.round_()
        requests = [
            request_data(
                states[index].clone(),
                seed=int(seeds[index]),
                generation_steps=int(steps[index]),
            )
            for index in range(7)
        ]
        expected = runner.sample_rows(
            [
                text_logits.clone(),
                *[audio_logits[:, index].clone() for index in range(32)],
            ],
            requests,
            n_vq=32,
            is_audio=False,
        )
        actual = graph.replay(
            text_logits,
            audio_logits,
            DelayGraphBatch(
                delay_state=states,
                seeds=seeds,
                generation_steps=steps,
            ),
        )
        assert torch.equal(actual.rows, expected)
        assert torch.equal(
            actual.next_delay_state,
            torch.stack([request.delay_state for request in requests]),
        )


def audio_routing_state(
    *, is_audio: bool, audio_end_step: int | None
) -> SimpleNamespace:
    return SimpleNamespace(is_audio=is_audio, audio_end_step=audio_end_step)


def test_text_draw_rows_skips_only_the_forced_countdown() -> None:
    runner = MossTTSModelRunner.__new__(MossTTSModelRunner)
    delay_row = 10
    n_vq = 32
    end = delay_row + n_vq
    runner.model = SimpleNamespace(config=make_config(n_vq=n_vq))
    cases = [
        (False, None, 0, True),
        (False, end, 0, True),
        (True, None, 0, True),
        (True, end, delay_row - 1, True),
        (True, end, delay_row, True),
        (True, end, delay_row + 1, False),
        (True, end, end, False),
        (True, end, end + 1, True),
    ]
    for is_audio, audio_end_step, position, expected in cases:
        data = audio_routing_state(is_audio=is_audio, audio_end_step=audio_end_step)
        assert runner.needs_full_text_vocabulary(data, position) is expected, (
            is_audio,
            audio_end_step,
            position,
        )

    device = torch.device("cpu")
    mixed = [
        audio_routing_state(is_audio=True, audio_end_step=end),
        audio_routing_state(is_audio=False, audio_end_step=None),
    ]
    rows = runner.text_draw_rows(mixed, [delay_row + 2, 0], device)
    assert rows is not None
    assert rows.tolist() == [1]


def test_mixed_audio_channel_limit_covers_unresolved_and_boundary_rows() -> None:
    runner = MossTTSModelRunner.__new__(MossTTSModelRunner)
    runner.model = SimpleNamespace(config=make_config(n_vq=32))
    countdown = audio_routing_state(is_audio=True, audio_end_step=42)
    unresolved = audio_routing_state(is_audio=True, audio_end_step=None)
    text = audio_routing_state(is_audio=False, audio_end_step=42)
    assert runner.audio_channel_limit([text] + [countdown] * 7, [41] * 8) == 39
    assert runner.audio_channel_limit([countdown] * 2, [11, 42]) == 31
    assert (
        runner.audio_channel_limit([unresolved, countdown, countdown], [41, 10, 43])
        == 96
    )


def test_mixed_audio_compaction_preserves_channel_draws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each retained draw must use the original request seed, position and logits."""
    draw_sizes = []

    def draw(
        scores: torch.Tensor, seeds: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        draw_sizes.append(scores.shape[0])
        return (scores.argmax(dim=-1) + seeds + positions) % (scores.shape[1] - 1)

    monkeypatch.setattr(
        "sglang_omni.models.moss_tts.sampler.multinomial_with_seed", draw
    )
    sampler = MossTTSDelayMixedGraphSampler(make_config(n_vq=32, audio_vocab=65))
    batch = DelayGraphBatch(
        delay_state=torch.tensor(
            [[40, 30, 1], [32, INT64_MAX, 1], [41, 31, 1], [0, 0, 0]]
        ),
        seeds=torch.tensor([11, 22, 33, 0]),
        generation_steps=torch.tensor([40, 37, 41, 0]),
    )
    generator = torch.Generator().manual_seed(3296)
    text = torch.randn(1, 20, generator=generator)
    audio = torch.randn(4, 32, 65, generator=generator)
    audio[:, :, -1] = 100
    rows = torch.tensor([1])
    full = sampler(text, audio, batch, text_rows=rows)
    compact_batch = DelayGraphBatch(
        batch.delay_state, batch.seeds, batch.generation_steps, audio_channel_limit=64
    )
    compact = sampler(text, audio, compact_batch, text_rows=rows)
    assert draw_sizes == [1, 128, 1, 64]
    assert torch.equal(compact.rows, full.rows)
    assert torch.equal(compact.next_delay_state, full.next_delay_state)


def test_mixed_text_mask_respects_audio_and_step_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only audio rows may delay, and the end token stays masked through step n_vq."""
    monkeypatch.setattr(
        "sglang_omni.models.moss_tts.sampler.multinomial_with_seed",
        lambda scores, seeds, positions: scores.argmax(dim=-1),
    )
    config = make_config()
    sampler = MossTTSDelayMixedGraphSampler(config)
    batch = DelayGraphBatch(
        delay_state=torch.tensor([[0, INT64_MAX, audio] for audio in (1, 1, 0, 0)]),
        seeds=torch.arange(4),
        generation_steps=torch.tensor([0, 1, config.n_vq, config.n_vq + 1]),
    )
    text_logits = torch.zeros(4, config.vocab_size_list[0])
    text_logits[:, 1] = 1
    text_logits[:, config.audio_assistant_gen_slot_token_id] = 2
    text_logits[:, config.audio_assistant_delay_slot_token_id] = 3
    text_logits[:, config.im_end_token_id] = 4
    text_logits[:, config.pad_token_id] = 5
    audio_logits = torch.zeros(4, config.n_vq, config.vocab_size_list[1])

    result = sampler(text_logits, audio_logits, batch)
    assert result.rows[:, 0].tolist() == [
        config.audio_assistant_gen_slot_token_id,
        config.audio_assistant_delay_slot_token_id,
        1,
        config.im_end_token_id,
    ]


@pytest.mark.accelerator
def test_compacted_text_draw_matches_full_draw(
    graph_device: torch.device,
) -> None:
    device = graph_device
    n_vq = 4
    config = make_config(n_vq=n_vq, audio_vocab=8)
    config.vocab_size_list[0] = 32
    sampler = MossTTSDelayMixedGraphSampler(config).to(device)
    states = torch.tensor(
        [
            [0, INT64_MAX, 0],
            [1, INT64_MAX, 1],
            [6, 0, 1],
            [6, 1, 1],
            [6, n_vq, 1],
            [6, n_vq + 1, 1],
            [0, INT64_MAX, 1],
        ],
        dtype=torch.long,
        device=device,
    )
    text_mask = states[:, 1] > n_vq
    rows = text_mask.nonzero(as_tuple=False).reshape(-1)
    assert 0 < int(rows.numel()) < states.shape[0]
    seeds = torch.arange(states.shape[0], device=device, dtype=torch.long) + 7
    steps = torch.tensor([0, 2, 30, 31, 34, 35, 2], device=device)
    generator = torch.Generator(device=device).manual_seed(7)
    text_logits = torch.randn(states.shape[0], 32, generator=generator, device=device)
    audio_logits = torch.randn(
        states.shape[0], n_vq, 8, generator=generator, device=device
    )
    batch = DelayGraphBatch(delay_state=states, seeds=seeds, generation_steps=steps)
    full = sampler(text_logits, audio_logits, batch)
    compacted = sampler(text_logits[rows], audio_logits, batch, text_rows=rows)
    assert torch.equal(compacted.rows, full.rows)
    assert torch.equal(compacted.next_delay_state, full.next_delay_state)


@pytest.mark.accelerator
@pytest.mark.parametrize("text_count", [1, 2, 3, 4, 5])
def test_mixed_sampling_graph_compacted_text_draw_matches_full(
    text_count: int,
    graph_device: torch.device,
) -> None:
    device = graph_device
    n_vq = 32
    config = make_config(n_vq=n_vq, audio_vocab=1025)
    config.vocab_size_list[0] = 128
    sampler = MossTTSDelayMixedGraphSampler(config).to(device)
    model = SimpleNamespace(
        config=config,
        device=device,
        sample_mixed_fixed_shape=sampler,
    )
    graph = MossTTSDelayMixedSamplingCudaGraphRunner.capture(
        model=model, capture_bs=(8,), disable_padding=False
    )
    assert graph.compacted_text_buckets(8) == (1, 2, 4)
    expected_width = {1: 1, 2: 2, 3: 4, 4: 4, 5: None}[text_count]
    assert graph.compacted_text_width(8, text_count) == expected_width

    batch_size = 8
    states = []
    for index in range(batch_size):
        if index < text_count:
            states.append([0, INT64_MAX, 0])
        else:
            states.append([n_vq, index - text_count + 1, 1])
    state = torch.tensor(states, dtype=torch.long, device=device)
    seeds = torch.arange(batch_size, device=device, dtype=torch.long) + 321
    steps = torch.arange(batch_size, device=device, dtype=torch.long) + 40
    generator = torch.Generator(device=device).manual_seed(11)
    text_logits = torch.randn(batch_size, 128, device=device, generator=generator)
    audio_logits = torch.randn(
        batch_size, n_vq, 1025, device=device, generator=generator
    )
    batch = DelayGraphBatch(delay_state=state, seeds=seeds, generation_steps=steps)
    rows = torch.arange(text_count, device=device, dtype=torch.long)
    expected = graph.replay(text_logits, audio_logits, batch)
    expected_rows = expected.rows.clone()
    expected_state = expected.next_delay_state.clone()
    compacted = graph.replay(text_logits, audio_logits, batch, text_rows=rows)
    assert torch.equal(compacted.rows, expected_rows)
    assert torch.equal(compacted.next_delay_state, expected_state)


@pytest.mark.parametrize("stop_reason", ["low_headroom", "oom"])
def test_optional_capture_keeps_completed_widths_and_stops(
    stop_reason: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = MossTTSDelayMixedSamplingCudaGraphRunner(
        model=SimpleNamespace(device=torch.device("cpu")), capture_bs=(8, 16)
    )

    def capture_full(graph_runner):
        graph_runner.graphs.update(
            {bucket: SimpleNamespace() for bucket in graph_runner.capture_buckets}
        )

    monkeypatch.setattr(
        MossTTSDelaySamplingCudaGraphRunner, "capture_all", capture_full
    )
    free_memory = Mock(return_value=600 * 1024**2)
    capture = Mock(return_value=SimpleNamespace())
    if stop_reason == "low_headroom":
        free_memory.side_effect = [600 * 1024**2, 500 * 1024**2]
        expected_attempts = 1
    else:
        capture.side_effect = [
            capture.return_value,
            torch.OutOfMemoryError("optional width"),
        ]
        expected_attempts = 2
    monkeypatch.setattr(runner, "free_memory_bytes", free_memory)
    monkeypatch.setattr(runner, "capture_callable", capture)

    runner.capture_all()

    assert capture.call_count == expected_attempts
    assert runner.can_replay(8) and runner.can_replay(16)
    assert runner.compacted_text_width(8, 1) == 1
    assert runner.compacted_text_width(8, 2) is None
    assert runner.compacted_text_width(16, 1) is None


def test_lookahead_routes_using_launched_position_after_audio_end() -> None:
    config = make_config(n_vq=32)
    runner = MossTTSModelRunner.__new__(MossTTSModelRunner)
    runner.model = SimpleNamespace(
        config=config, prepare_multi_modal_inputs=lambda rows: rows.float()
    )
    delay_token = torch.tensor([config.audio_assistant_delay_slot_token_id])
    requests = [
        SimpleNamespace(
            data=SimpleNamespace(
                is_audio=True,
                output_rows=[torch.tensor([config.audio_start_token_id])]
                + [delay_token.clone() for _ in range(32)],
                audio_end_step=None,
                audio_end_scanned_rows=0,
                generation_steps=33,
                sampling_steps=34,
                delay_state=torch.tensor([0, INT64_MAX, 0]),
                pending_feedback_queue=deque(),
            )
        ),
        SimpleNamespace(
            data=SimpleNamespace(
                is_audio=True,
                output_rows=[delay_token.clone()],
                audio_end_step=None,
                audio_end_scanned_rows=0,
                generation_steps=1,
                sampling_steps=1,
                delay_state=torch.tensor([32, 1, 1]),
                pending_feedback_queue=deque(),
            )
        ),
    ]
    runner.channel_logits_from_result = lambda *args, **kwargs: [torch.zeros(2, 20)]
    runner.next_host_staging = lambda shape, dtype: torch.empty(shape, dtype=dtype)

    def sample(_logits, _datas, positions, *, full_text_vocabulary, text_rows):
        assert full_text_vocabulary
        assert positions == [34, 1]
        assert text_rows is not None
        assert text_rows.tolist() == [0]
        return torch.tensor([[15, 0, 0], [13, 0, 0]])

    runner.sample_rows_graphed = sample
    result = SimpleNamespace()
    runner.post_decode_launch(result, None, requests)
    assert result.next_token_ids.tolist() == [15, 13]
    assert requests[0].data.audio_end_step == 33
    assert requests[0].data.generation_steps == 33
    assert requests[0].data.sampling_steps == 35


@pytest.mark.accelerator
@pytest.mark.parametrize(
    ("text_count", "expected_width", "delay"),
    [(1, 1, 1), (2, 2, 1), (3, 4, 1), (4, 4, 1), (5, None, 1), (1, 1, 31)],
)
def test_lookahead_compacted_graph_uses_committed_countdown_history(
    text_count: int,
    expected_width: int | None,
    delay: int,
    graph_device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = graph_device
    config = make_config(n_vq=32, audio_vocab=1025)
    config.vocab_size_list[0] = 128
    sampler = MossTTSDelayMixedGraphSampler(config).to(device)
    model = SimpleNamespace(
        config=config, device=device, sample_mixed_fixed_shape=sampler
    )
    graph = MossTTSDelayMixedSamplingCudaGraphRunner.capture(
        model=model,
        capture_bs=(8,),
        disable_padding=False,
    )
    runner = MossTTSModelRunner.__new__(MossTTSModelRunner)
    runner.model = model
    model.prepare_multi_modal_inputs = lambda rows: rows.float()
    runner.next_host_staging = lambda shape, dtype: torch.empty(
        shape, dtype=dtype, device="cpu"
    )
    chosen = [0, 2, 4, 6, 7][:text_count]
    requests = []
    states = []
    delay_token = torch.tensor([config.audio_assistant_delay_slot_token_id])
    text_token = torch.tensor([25])
    for index in range(8):
        live = index in chosen
        if index == 0:
            # The audio_end launch completed on device but is not committed on host.
            output_rows = [torch.tensor([config.audio_start_token_id])] + [
                delay_token.clone() for _ in range(32)
            ]
            generation_steps, sampling_steps = 33, 34
            is_audio = True
            state = torch.tensor([0, INT64_MAX, 0], device=device)
        elif live:
            output_rows = [text_token.clone() for _ in range(4)]
            generation_steps, sampling_steps = 4, 4
            is_audio = False
            state = torch.tensor([0, INT64_MAX, 0], device=device)
        else:
            output_rows = [delay_token.clone() for _ in range(delay)]
            generation_steps, sampling_steps = delay, delay
            is_audio = True
            state = torch.tensor([32, delay, 1], device=device)
        states.append(state)
        data = SimpleNamespace(
            is_audio=is_audio,
            output_rows=output_rows,
            audio_end_step=None,
            audio_end_scanned_rows=0,
            generation_steps=generation_steps,
            sampling_steps=sampling_steps,
            delay_state=state,
            sampling_seed=321 + index,
            pending_feedback_queue=deque(),
        )
        requests.append(SimpleNamespace(data=data))
    text_logits = torch.randn(8, 128, device=device)
    text_logits[0].fill_(-100)
    text_logits[0, 25] = 100
    audio_logits = torch.randn(8, 32, 1025, device=device)
    seeds = torch.arange(8, device=device, dtype=torch.long) + 321
    positions = torch.tensor(
        [max(req.data.generation_steps, req.data.sampling_steps) for req in requests],
        device=device,
    )
    batch = DelayGraphBatch(torch.stack(states), seeds, positions)
    expected = graph.replay(text_logits, audio_logits, batch)
    expected_rows = expected.rows.clone()
    expected_state = expected.next_delay_state.clone()
    assert expected_rows[0, 0].item() == 25
    runner.channel_logits_from_result = lambda *args, **kwargs: [
        text_logits,
        *[audio_logits[:, index] for index in range(32)],
    ]
    runner.sampling_metadata_host_bufs = []
    runner.sampling_metadata_slot = 0
    runner.sampling_metadata_events = [None, None]

    def sample(text, audio, selected_batch, *, text_rows):
        assert text_rows is not None
        output = graph.replay(text, audio, selected_batch, text_rows=text_rows)
        assert text_rows.tolist() == chosen
        assert torch.equal(output.rows, expected_rows)
        assert torch.equal(output.next_delay_state, expected_state)
        return output

    model.sample_mixed_graphed = sample

    def forbid_device_scalar(value):
        if value.device.type != "cpu":
            raise AssertionError("replay synchronized a device tensor")
        return value.item()

    monkeypatch.setattr(torch.Tensor, "__int__", forbid_device_scalar)
    full_graph = graph.graphs[8].graph
    if expected_width is None:
        expected_graph = full_graph
    elif device.type == "npu" and delay == 31:
        expected_graph = graph.compacted_audio_graphs[8, 1, 64].graph
    else:
        expected_graph = graph.compacted_graphs[8][expected_width].graph
    graph_type = type(full_graph)
    replay = Mock(side_effect=graph_type.replay)
    monkeypatch.setattr(graph_type, "replay", lambda device_graph: replay(device_graph))
    result = SimpleNamespace()
    runner.post_decode_launch(result, None, requests)
    replay.assert_called_once_with(expected_graph)
    assert torch.equal(result.next_token_ids, expected_rows[:, 0])
    assert requests[0].data.audio_end_step == 33
    assert requests[0].data.generation_steps == 33
    assert requests[0].data.sampling_steps == 35
    graph.clear()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_sampling_metadata_upload_owns_values_across_growth_and_reuse() -> None:
    runner = MossTTSModelRunner.__new__(MossTTSModelRunner)
    runner.sampling_metadata_host_bufs = []
    runner.sampling_metadata_slot = 0
    runner.sampling_metadata_events = [None, None]
    copies = []
    for index, rows in enumerate([1, 3, 2, 8, 1, 8, 2, 4]):
        seeds = [1000 * index + row for row in range(rows)]
        positions = [100 * index + row for row in range(rows)]
        actual = runner.sampling_metadata(seeds, positions, torch.device("cuda"))
        copies.append((actual, seeds, positions))
    torch.cuda.synchronize()
    for (actual_seeds, actual_positions), seeds, positions in copies:
        assert actual_seeds.tolist() == seeds
        assert actual_positions.tolist() == positions
