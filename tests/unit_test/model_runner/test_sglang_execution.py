# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import call, patch

import pytest
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
    get_attn_backend,
)
from sglang.srt.model_executor.model_runner import ModelRunner as NativeModelRunner
from sglang.srt.model_executor.model_runner import ModelRunnerOutput
from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
    AttentionBackends,
)
from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
    GraphCapture,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from sglang_omni.model_runner import sglang_model_runner as sglang_model_runner_module
from sglang_omni.model_runner.sglang_execution import SGLangExecutionBridge
from sglang_omni.model_runner.sglang_model_runner import SGLModelRunner


class FutureMap:
    def __init__(self) -> None:
        self.stashed = None
        self.published = None

    def stash(self, indices, payload) -> None:
        self.stashed = (indices, payload)

    def publish(self, indices, seq_lens) -> None:
        self.published = (indices, seq_lens)


def test_plain_decode_selects_its_backend_inside_an_existing_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller's verify context must not leak into ordinary decode."""
    monkeypatch.setattr(
        sglang_model_runner_module.current_platform, "is_musa", lambda: True
    )
    target_runner = object.__new__(SGLModelRunner)
    plain_runner = object.__new__(SGLModelRunner)
    plain_runner.attn_backend = SimpleNamespace()
    target_runner.plain_decode_runner = plain_runner
    plain_runner.plain_decode_runner = None
    outer_backend = SimpleNamespace()
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        attn_backend=outer_backend,
        moe_num_token_non_padded=None,
    )
    expected_output = ModelRunnerOutput(
        logits_output=LogitsProcessorOutput(next_token_logits=torch.zeros(1, 2)),
        can_run_graph=False,
    )

    def native_forward(
        runner: NativeModelRunner,
        forward_batch: SimpleNamespace,
        pp_proxy_tensors: None,
    ) -> ModelRunnerOutput:
        assert runner is plain_runner
        assert forward_batch is batch
        assert pp_proxy_tensors is None
        assert torch.is_inference_mode_enabled()
        assert get_attn_backend() is plain_runner.attn_backend
        assert batch.attn_backend is plain_runner.attn_backend
        return expected_output

    monkeypatch.setattr(NativeModelRunner, "_forward_raw", native_forward)
    with forward_context(ForwardContext(attn_backend=outer_backend)):
        assert (
            target_runner._forward_raw(batch, None) is expected_output
        )  # noqa: leading-underscore  # native forward interface
        assert get_attn_backend() is outer_backend


class GraphBackend:
    def __init__(self) -> None:
        self.graphs = {1: "graph"}

    def cleanup(self) -> None:
        self.graphs.clear()


class DecodeGraphRunner:
    def __init__(self) -> None:
        self.backend = GraphBackend()
        self.capture_bs = [1]


class RunnerIds:
    def bind_and_verify_backends(self, backends: list[SimpleNamespace]) -> None:
        pass


class EagerRunner:
    def __init__(self, model_runner: SGLModelRunner, *, run_warmup: bool) -> None:
        pass


def test_plain_decode_capture_keeps_the_target_verify_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capturing the plain decode graphs leaves the target's verify graphs captured."""
    target_runner = object.__new__(SGLModelRunner)
    verify_graph_runner = DecodeGraphRunner()
    target_runner.decode_cuda_graph_runner = verify_graph_runner
    target_runner.runner_ids = RunnerIds()
    target_runner.graph_memory_usage = {"target_verify": 1.0}
    target_runner.graph_time_usage = {"target_verify": 1.0}
    monkeypatch.setattr(
        "sglang_omni.model_runner.sglang_model_runner.build_attention_backends",
        lambda model_runner: AttentionBackends(
            attn_backend=SimpleNamespace(),
            prefill_attention_backend_str="flashinfer",
            decode_attention_backend_str="flashinfer",
        ),
    )
    monkeypatch.setattr(
        "sglang_omni.model_runner.sglang_model_runner.EagerRunner", EagerRunner
    )
    monkeypatch.setattr(
        "sglang.srt.model_executor.model_runner.capture_decode_graph",
        lambda model_runner: GraphCapture(
            runner=DecodeGraphRunner(),
            memory_phase="decode",
            memory_usage_gb=1.0,
            capture_time=1.0,
        ),
    )

    target_runner.init_plain_decode_graphs()

    assert target_runner.decode_cuda_graph_runner is verify_graph_runner
    assert verify_graph_runner.backend.graphs == {1: "graph"}


def make_bridge(
    device: str = "cpu", *, blocking: bool = False
) -> tuple[SGLangExecutionBridge, FutureMap]:
    future_map = FutureMap()
    worker = SimpleNamespace(model_runner=SimpleNamespace())
    bridge = SGLangExecutionBridge(
        device=torch.device(device),
        worker=worker,
        future_map=future_map,
        blocking_completion=blocking,
    )
    return bridge, future_map


def test_publish_next_tokens_uses_future_map_and_retires_input_ids() -> None:
    bridge, future_map = make_bridge()
    batch = SimpleNamespace(
        req_pool_indices=torch.tensor([4, 7]),
        seq_lens=torch.tensor([12, 19]),
        input_ids=torch.tensor([1, 2]),
        beam_tail=None,
    )
    next_token_ids = torch.tensor([31, 32])

    bridge.publish_next_tokens(batch, next_token_ids)

    stash_indices, payload = future_map.stashed
    assert torch.equal(stash_indices, batch.req_pool_indices)
    assert torch.equal(payload.bonus_tokens, next_token_ids)
    # new_seq_lens_buf has no non-spec reader; the bridge must not publish.
    assert future_map.published is None
    assert batch.input_ids is None


def test_forward_context_resolves_inputs_without_copying_sampling_info(
    monkeypatch,
) -> None:
    bridge, _ = make_bridge()
    original_sampling_info = SimpleNamespace(
        copy_for_forward=lambda: "forward-only-sampling-info"
    )
    batch = SimpleNamespace(
        sampling_info=original_sampling_info,
        mix_running_indices=None,
    )
    seen = []

    def resolve_forward_inputs(actual_batch, future_map) -> None:
        seen.append((actual_batch, future_map))

    monkeypatch.setattr(
        "sglang.srt.managers.overlap_utils.resolve_forward_inputs",
        resolve_forward_inputs,
    )

    with bridge.forward_context(batch):
        assert batch.sampling_info is original_sampling_info

    assert seen == [(batch, bridge.future_map)]
    assert batch.sampling_info is original_sampling_info


def test_forward_context_isolates_sampling_info_for_lookahead(monkeypatch) -> None:
    bridge, _ = make_bridge()
    original_sampling_info = SimpleNamespace(
        copy_for_forward=lambda: "forward-only-sampling-info"
    )
    batch = SimpleNamespace(
        sampling_info=original_sampling_info,
        mix_running_indices=None,
    )
    monkeypatch.setattr(
        "sglang.srt.managers.overlap_utils.resolve_forward_inputs",
        lambda *args: None,
    )

    with bridge.forward_context(batch, isolate_sampling=True):
        assert batch.sampling_info == "forward-only-sampling-info"

    assert batch.sampling_info is original_sampling_info


@pytest.mark.parametrize("blocking", [False, True])
def test_completion_event_wait_policy(blocking: bool) -> None:
    """Both event slots must use the requested wait mode even before the first launch."""
    with patch("torch.cuda.Event") as event:
        make_bridge("cuda", blocking=blocking)
        expected = call(blocking=True) if blocking else call()
        assert event.call_args_list == [expected, expected]
        event.reset_mock()
        make_bridge("cpu", blocking=blocking)
        event.assert_not_called()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("blocking", [False, True])
def test_record_completion_alternates_two_events(blocking: bool) -> None:
    bridge, _ = make_bridge("cuda", blocking=blocking)

    events = [bridge.record_completion() for _ in range(4)]

    assert events[0] is events[2] and events[1] is events[3]
    assert events[0] is not events[1]
    for event in events[-2:]:
        event.synchronize()
        assert event.query()
