# SPDX-License-Identifier: Apache-2.0

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    WrapperDispatch,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.cuda_graph_buffer_registry import build_decode_registry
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
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.eager_runner import (
    EagerRunner as NativeEagerRunner,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from torch import nn

from sglang_omni.model_runner.sglang_execution import SGLangExecutionBridge
from sglang_omni.model_runner.sglang_model_runner import SGLModelRunner
from sglang_omni.models.cohere_asr_v2.decode_attention_metadata import (
    VERIFIED_CROSS_PLAN_COUNT,
    CohereAsrV2DecodeAttentionMetadata,
    CohereAsrV2DecodeIndicesUpdater,
)
from sglang_omni.models.cohere_asr_v2.engine_builder import CohereAsrV2EngineBuilder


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


def make_bridge(device: str = "cpu") -> tuple[SGLangExecutionBridge, FutureMap]:
    future_map = FutureMap()
    worker = SimpleNamespace(model_runner=SimpleNamespace())
    bridge = SGLangExecutionBridge(
        device=torch.device(device),
        worker=worker,
        future_map=future_map,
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


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_record_completion_alternates_two_events() -> None:
    bridge, _ = make_bridge("cuda")

    events = [bridge.record_completion() for _ in range(4)]

    assert events[0] is events[2] and events[1] is events[3]
    assert events[0] is not events[1]


class CrossAttentionPlanRecorder:
    """Stands in for the FlashInfer plan call, which needs a GPU, and records each plan's host lengths."""

    def __init__(self) -> None:
        self.plans: list[tuple[str, list[int]]] = []

    def __call__(
        self,
        wrapper: SimpleNamespace,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        kv_indptr: torch.Tensor,
        kv_start_idx: torch.Tensor,
        spec_info: None,
        *,
        seq_lens_cpu: torch.Tensor,
        fixed_split_size: int | None,
        disable_split_kv: bool | None,
        plan: object,
        req_pool_indices: torch.Tensor,
    ) -> None:
        assert seq_lens_cpu.tolist() == paged_kernel_lens.tolist()
        self.plans.append((wrapper.name, seq_lens_cpu.tolist()))


def make_cohere_decode_updater() -> (
    tuple[CohereAsrV2DecodeIndicesUpdater, CrossAttentionPlanRecorder, torch.Tensor]
):
    # Rows past a replay's live batch keep the lengths an earlier, larger batch copied.
    graph_encoder_lengths = torch.full((8,), 7, dtype=torch.int32)
    graph_runner = SimpleNamespace(
        buffers=SimpleNamespace(encoder_lens=graph_encoder_lengths),
        can_run_graph=lambda forward_batch: True,
        is_encoder_decoder=True,
    )
    updater = object.__new__(CohereAsrV2DecodeIndicesUpdater)
    updater.metadata = CohereAsrV2DecodeAttentionMetadata(graph_runner)
    updater.kv_indptr = [torch.zeros(9, dtype=torch.int32) for _ in range(2)]
    recorder = CrossAttentionPlanRecorder()
    updater.call_begin_forward = recorder
    return updater, recorder, graph_encoder_lengths


def replay_cohere_decode(
    updater: CohereAsrV2DecodeIndicesUpdater,
    graph_encoder_lengths: torch.Tensor,
    request_ids: list[str],
    encoder_lengths: list[int],
    *,
    observed: bool = True,
) -> None:
    """One graph replay of a four-row bucket: the model hook, the buffer copy, then the plan."""
    iteration_ids = object()
    if observed:
        updater.metadata.observe_forward(
            SimpleNamespace(
                forward_mode=ForwardMode.DECODE,
                spec_info=None,
                iteration_ids=iteration_ids,
                rids=request_ids,
                encoder_lens_cpu=encoder_lengths,
            )
        )
    else:
        pass
    graph_encoder_lengths[: len(encoder_lengths)] = torch.tensor(encoder_lengths)
    decoder_lengths = torch.full((4,), 2, dtype=torch.int32)
    updater.update_cross_attention(
        decoder_lengths,
        decoder_lengths,
        8,
        [
            SimpleNamespace(name="self", is_cuda_graph_enabled=True),
            SimpleNamespace(name="cross", is_cuda_graph_enabled=True),
        ],
        graph_encoder_lengths[:4],
        None,
        plan=iteration_ids,
        req_pool_indices=torch.zeros(4, dtype=torch.int64),
    )


def test_cohere_decode_replays_keep_the_cross_attention_plan_until_the_batch_changes() -> (
    None
):
    """Only a changed batch or an intervening prefill re-plans cross-attention, from the replay buffer's lengths."""
    updater, recorder, graph_encoder_lengths = make_cohere_decode_updater()

    replay_cohere_decode(updater, graph_encoder_lengths, ["a", "b"], [3, 5])
    replay_cohere_decode(updater, graph_encoder_lengths, ["a", "b"], [3, 5])
    updater.metadata.observe_forward(
        SimpleNamespace(forward_mode=ForwardMode.EXTEND, spec_info=None)
    )
    replay_cohere_decode(updater, graph_encoder_lengths, ["a", "b"], [3, 5])
    replay_cohere_decode(updater, graph_encoder_lengths, ["a", "c"], [3, 5])
    replay_cohere_decode(updater, graph_encoder_lengths, ["a", "c", "d"], [3, 5, 9])
    replay_cohere_decode(updater, graph_encoder_lengths, ["a", "c"], [3, 5])

    decoder_plan = ("self", [2, 2, 2, 2])
    assert recorder.plans == [
        decoder_plan,
        ("cross", [3, 5, 7, 7]),
        decoder_plan,
        decoder_plan,
        ("cross", [3, 5, 7, 7]),
        decoder_plan,
        ("cross", [3, 5, 7, 7]),
        decoder_plan,
        ("cross", [3, 5, 9, 7]),
        decoder_plan,
        ("cross", [3, 5, 9, 7]),
    ]


def test_cohere_decode_replay_without_host_lengths_plans_from_the_device_lengths() -> (
    None
):
    """A replay the model hook did not see plans from the device buffer, and later plans still match it."""
    updater, recorder, graph_encoder_lengths = make_cohere_decode_updater()

    replay_cohere_decode(updater, graph_encoder_lengths, ["a", "b"], [3, 5])
    replay_cohere_decode(
        updater, graph_encoder_lengths, ["e", "f", "g"], [4, 4, 4], observed=False
    )
    replay_cohere_decode(updater, graph_encoder_lengths, ["a", "b"], [3, 5])

    assert [plan for plan in recorder.plans if plan[0] == "cross"] == [
        ("cross", [3, 5, 7, 7]),
        ("cross", [4, 4, 4, 7]),
        ("cross", [3, 5, 4, 7]),
    ]


class DeviceEncoderLengths:
    def __gt__(self, other: int) -> torch.Tensor:
        raise AssertionError("the decode graph check read the device encoder lengths")


def test_cohere_decode_graph_check_reads_only_host_encoder_lengths() -> None:
    graph_runner = object.__new__(DecodeCudaGraphRunner)
    graph_runner.model_runner = SimpleNamespace(
        model=nn.Module(), spec_algorithm=SpeculativeAlgorithm.NONE
    )
    graph_runner.ragged_verify_mode = False
    graph_runner.captured_req_width = 1
    graph_runner.require_mlp_tp_gather = False
    graph_runner.record_nolora_graph = False
    graph_runner.disable_padding = False
    graph_runner._verify_logits_processor = (  # noqa: leading-underscore  # upstream name
        None
    )
    graph_runner.max_bs = 4
    graph_runner.require_mlp_sync = False
    graph_runner.is_encoder_decoder = True
    graph_runner.enable_two_batch_overlap = False
    graph_runner.buffers = SimpleNamespace(
        encoder_lens=torch.zeros(4, dtype=torch.int32)
    )
    metadata = CohereAsrV2DecodeAttentionMetadata(graph_runner)

    def decode_batch(
        encoder_lengths: list[int], device_lengths: object
    ) -> SimpleNamespace:
        return SimpleNamespace(
            replace_embeds=None,
            ragged_verify_layout=None,
            spec_info=None,
            beam=None,
            lora_ids=None,
            batch_size=len(encoder_lengths),
            encoder_lens=device_lengths,
            encoder_lens_cpu=encoder_lengths,
        )

    assert metadata.can_run_graph(decode_batch([3, 5], DeviceEncoderLengths()))
    assert not metadata.can_run_graph(
        decode_batch([3, 5, 5, 5, 5], DeviceEncoderLengths())
    )
    assert graph_runner.is_encoder_decoder
    assert not metadata.can_run_graph(decode_batch([3, 0], torch.tensor([3, 0])))


EAGER_MAX_TOKENS = 40


@dataclasses.dataclass
class EagerBatchInputs:
    """The ForwardBatch fields the eager runner's input registry copies."""

    batch_size: int
    input_ids: torch.Tensor
    positions: torch.Tensor
    out_cache_loc: torch.Tensor
    req_pool_indices: torch.Tensor
    seq_lens: torch.Tensor
    seq_lens_cpu: torch.Tensor
    encoder_lens: torch.Tensor
    mrope_positions: torch.Tensor | None = None


def make_eager_batch(
    encoder_lengths: list[int], tokens_per_request: int
) -> EagerBatchInputs:
    """One request per encoder length: a prefill of tokens_per_request tokens each, or a decode at one."""
    request_count = len(encoder_lengths)
    token_count = request_count * tokens_per_request
    sequence_lengths = torch.full((request_count,), 9, dtype=torch.int64)
    return EagerBatchInputs(
        batch_size=request_count,
        input_ids=torch.arange(token_count),
        positions=torch.arange(token_count) % tokens_per_request,
        out_cache_loc=torch.arange(token_count),
        req_pool_indices=torch.arange(request_count) + 20,
        seq_lens=sequence_lengths,
        seq_lens_cpu=sequence_lengths.clone(),
        encoder_lens=torch.tensor(encoder_lengths, dtype=torch.int32),
    )


def make_cohere_plan_reuse_runner(
    *,
    is_flashinfer: bool = True,
    dispatch_reason: WrapperDispatch | None = WrapperDispatch.CROSS_ATTENTION,
    has_decode_graphs: bool = True,
    graph_shares_backend: bool = True,
    is_encoder_decoder: bool = True,
) -> SimpleNamespace:
    """A Cohere SGLang runner: FlashInfer decode graphs beside an eager runner whose pooled encoder_lens buffer is theirs."""
    graph_encoder_lengths = torch.full((8,), 7, dtype=torch.int32)
    attn_backend = (
        object.__new__(FlashInferAttnBackend) if is_flashinfer else SimpleNamespace()
    )
    attn_backend.dispatch_reason = dispatch_reason
    attn_backend.indices_updater_decode = SimpleNamespace(name="upstream")
    attn_backend.flashinfer_kv_cache_dtype = torch.bfloat16
    attn_backend.kv_indptr = [torch.zeros(9, dtype=torch.int32) for _ in range(2)]
    attn_backend.kv_last_page_len = torch.ones(8, dtype=torch.int32)
    attn_backend._swa_kv_pool = None  # noqa: leading-underscore  # FlashInfer's
    attn_backend._swa_space = None  # noqa: leading-underscore  # FlashInfer's
    eager_runner = object.__new__(NativeEagerRunner)
    eager_runner._eager_registry = (  # noqa: leading-underscore  # upstream attribute
        build_decode_registry(
            device=torch.device("cpu"),
            max_bs=8,
            max_num_token=EAGER_MAX_TOKENS,
            seq_len_fill_value=0,
            cache_loc_dtype=torch.int64,
            is_encoder_decoder=True,
            encoder_len_fill_value=7,
            register_global_num_tokens=False,
            share_pool=False,
            source=SimpleNamespace(
                input_ids=torch.zeros(EAGER_MAX_TOKENS, dtype=torch.int64),
                positions=torch.zeros(EAGER_MAX_TOKENS, dtype=torch.int64),
                out_cache_loc=torch.zeros(EAGER_MAX_TOKENS, dtype=torch.int64),
                mrope_positions=torch.zeros(3, EAGER_MAX_TOKENS, dtype=torch.int64),
                req_pool_indices=torch.zeros(8, dtype=torch.int64),
                seq_lens=torch.zeros(8, dtype=torch.int64),
                seq_lens_cpu=torch.zeros(8, dtype=torch.int64),
                encoder_lens=graph_encoder_lengths,
            ),
        )
    )
    if has_decode_graphs:
        graph_runner = object.__new__(DecodeCudaGraphRunner)
        graph_runner.attn_backend = (
            attn_backend
            if graph_shares_backend
            else object.__new__(FlashInferAttnBackend)
        )
        graph_runner.is_encoder_decoder = is_encoder_decoder
        graph_runner.buffers = SimpleNamespace(encoder_lens=graph_encoder_lengths)
    else:
        graph_runner = eager_runner
    return SimpleNamespace(
        attn_backend=attn_backend,
        decode_cuda_graph_runner=graph_runner,
        eager_runner=eager_runner,
        model=SimpleNamespace(decode_attention_metadata=None),
        model_config=SimpleNamespace(
            get_max_num_attention_heads=lambda: 8,
            get_num_kv_heads=lambda attn_tp_size, attn_dcp_size: 8,
            head_dim=128,
        ),
        dtype=torch.bfloat16,
        sliding_window_size=None,
    )


def set_up_cohere_scheduler(
    sglang_runner: SimpleNamespace, *, reuse_decode_cross_attention_plan: bool
) -> None:
    """The Cohere engine builder's post_scheduler_setup on this runner."""
    builder = CohereAsrV2EngineBuilder(
        max_running_requests=8,
        stream_emit_interval_s=0.05,
        enable_pre_lm_encoder=False,
        pre_lm_max_batch_size=1,
        pre_lm_max_batch_wait_ms=0.0,
        enable_encoder_cuda_graph=False,
        reuse_decode_cross_attention_plan=reuse_decode_cross_attention_plan,
    )
    # The decode indices updater reads the attention parallel widths when built.
    with get_parallel().override(attn_tp_size=1, attn_dcp_size=1):
        builder.post_scheduler_setup(
            SimpleNamespace(),
            SimpleNamespace(tp_worker=SimpleNamespace(model_runner=sglang_runner)),
        )


@pytest.mark.parametrize(
    ("reuse_decode_cross_attention_plan", "runner_options", "installs"),
    [
        pytest.param(True, {}, True, id="flashinfer-decode-graphs"),
        pytest.param(False, {}, False, id="flag-off"),
        pytest.param(True, {"is_flashinfer": False}, False, id="other-backend"),
        pytest.param(True, {"dispatch_reason": None}, False, id="one-wrapper"),
        pytest.param(True, {"has_decode_graphs": False}, False, id="eager-decode"),
        pytest.param(
            True, {"graph_shares_backend": False}, False, id="graph-backend-differs"
        ),
        pytest.param(True, {"is_encoder_decoder": False}, False, id="decoder-only"),
    ],
)
def test_cohere_engine_builder_reuses_cross_attention_plans_only_on_flashinfer_decode_graphs(
    reuse_decode_cross_attention_plan: bool,
    runner_options: dict[str, bool | WrapperDispatch | None],
    installs: bool,
) -> None:
    """The flag installs plan reuse on FlashInfer cross-attention decode graphs and leaves every other runner untouched."""
    sglang_runner = make_cohere_plan_reuse_runner(**runner_options)
    upstream_updater = sglang_runner.attn_backend.indices_updater_decode
    graph_runner = sglang_runner.decode_cuda_graph_runner

    set_up_cohere_scheduler(
        sglang_runner,
        reuse_decode_cross_attention_plan=reuse_decode_cross_attention_plan,
    )

    updater = sglang_runner.attn_backend.indices_updater_decode
    if installs:
        assert isinstance(updater, CohereAsrV2DecodeIndicesUpdater)
        assert updater.update == updater.update_cross_attention
        assert sglang_runner.model.decode_attention_metadata is updater.metadata
        assert graph_runner.can_run_graph == updater.metadata.can_run_graph
        assert "load_batch" in vars(sglang_runner.eager_runner)
    else:
        assert updater is upstream_updater
        assert sglang_runner.model.decode_attention_metadata is None
        assert "can_run_graph" not in vars(graph_runner)
        assert "load_batch" not in vars(sglang_runner.eager_runner)


@pytest.mark.parametrize("verified_cross_plans", [0, VERIFIED_CROSS_PLAN_COUNT])
def test_cohere_decode_replay_after_an_eager_forward_plans_the_rows_it_wrote(
    verified_cross_plans: int,
) -> None:
    """An eager forward writes the decode graph's pooled encoder lengths, and the next replay plans its padded rows from them.

    Four eagerly prefilled requests that all finish at their first token never join the running three, which replay bucket four again over a row the prefill wrote; an eager decode of five does the same. The replay raised while the first plans were still checked against the buffer and later planned that row from stale host lengths.
    """
    sglang_runner = make_cohere_plan_reuse_runner()
    set_up_cohere_scheduler(sglang_runner, reuse_decode_cross_attention_plan=True)
    updater = sglang_runner.attn_backend.indices_updater_decode
    updater.metadata.verified_cross_plans = verified_cross_plans
    recorder = CrossAttentionPlanRecorder()
    updater.call_begin_forward = recorder
    graph_encoder_lengths = sglang_runner.decode_cuda_graph_runner.buffers.encoder_lens
    request_ids = ["a", "b", "c"]

    replay_cohere_decode(updater, graph_encoder_lengths, request_ids, [3, 5, 9])
    sglang_runner.eager_runner.load_batch(
        make_eager_batch([11, 12, 13, 14], tokens_per_request=8)
    )
    updater.metadata.observe_forward(
        SimpleNamespace(forward_mode=ForwardMode.EXTEND, spec_info=None)
    )
    replay_cohere_decode(updater, graph_encoder_lengths, request_ids, [3, 5, 9])
    replay_cohere_decode(updater, graph_encoder_lengths, request_ids, [3, 5, 9])
    eager_iteration_ids = object()
    updater.metadata.observe_forward(
        SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
            iteration_ids=eager_iteration_ids,
            rids=[*request_ids, "d", "e"],
            encoder_lens_cpu=[3, 5, 9, 21, 22],
        )
    )
    eager_batch = sglang_runner.eager_runner.load_batch(
        make_eager_batch([3, 5, 9, 21, 22], tokens_per_request=1)
    )
    updater.update_cross_attention(
        eager_batch.seq_lens,
        eager_batch.seq_lens_cpu,
        int(eager_batch.seq_lens_cpu.sum()),
        [
            SimpleNamespace(name="eager self", is_cuda_graph_enabled=False),
            SimpleNamespace(name="eager cross", is_cuda_graph_enabled=False),
        ],
        eager_batch.encoder_lens,
        None,
        plan=eager_iteration_ids,
        req_pool_indices=eager_batch.req_pool_indices,
    )
    replay_cohere_decode(updater, graph_encoder_lengths, request_ids, [3, 5, 9])

    assert [plan for plan in recorder.plans if plan[0].endswith("cross")] == [
        ("cross", [3, 5, 9, 7]),
        ("cross", [3, 5, 9, 14]),
        ("eager cross", [3, 5, 9, 21, 22]),
        ("cross", [3, 5, 9, 21]),
    ]
