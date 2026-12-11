# SPDX-License-Identifier: Apache-2.0

import dataclasses
import functools
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.attention import flashinfer_backend
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    FlashInferIndicesUpdaterDecode,
    WrapperDispatch,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.mem_cache.kv.alloc import runner_ids as runner_ids_module
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    CudaGraphBufferRegistry,
    GraphSlot,
    build_decode_registry,
    build_prefill_registry,
)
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
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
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
    install_cohere_asr_v2_decode_cross_attention_plan_reuse,
)
from sglang_omni.models.cohere_asr_v2.decode_graph_indices import (
    CohereAsrV2DecodeGraphIndices,
    install_cohere_asr_v2_decode_graph_indices,
)
from sglang_omni.models.cohere_asr_v2.decode_greedy_graph import (
    CohereAsrV2GreedyGraphIds,
)
from sglang_omni.models.cohere_asr_v2.decode_replay_fill import (
    CohereAsrV2DecodeReplayFill,
    install_cohere_asr_v2_decode_replay_fill,
)
from sglang_omni.models.cohere_asr_v2.engine_builder import CohereAsrV2EngineBuilder
from sglang_omni.models.cohere_asr_v2.prefill_cuda_graph import (
    CohereAsrV2PrefillCudaGraphRunner,
)
from tests.unit_test.fixtures.accelerator import require_cuda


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
    updater.graph_indices = None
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
class DecodeInputs:
    """The ForwardBatch fields the decode graph and eager registries read."""

    batch_size: int
    input_ids: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    out_cache_loc: torch.Tensor | None = None
    req_pool_indices: torch.Tensor | None = None
    seq_lens: torch.Tensor | None = None
    seq_lens_cpu: torch.Tensor | None = None
    encoder_lens: torch.Tensor | None = None
    mrope_positions: torch.Tensor | None = None
    input_embeds: torch.Tensor | None = None


def make_eager_batch(
    encoder_lengths: list[int], tokens_per_request: int
) -> DecodeInputs:
    """One request per encoder length: a prefill of tokens_per_request tokens each, or a decode at one."""
    request_count = len(encoder_lengths)
    token_count = request_count * tokens_per_request
    sequence_lengths = torch.full((request_count,), 9, dtype=torch.int64)
    return DecodeInputs(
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
    sglang_runner: SimpleNamespace,
    *,
    reuse_decode_cross_attention_plan: bool,
    fast_decode_replay_fill: bool = False,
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
        fast_decode_replay_fill=fast_decode_replay_fill,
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


DECODE_GRAPH_BATCH_SIZES = (1, 2, 4, 8, 12, 16)


@dataclasses.dataclass
class PrefillGraphBuffers:
    input_ids: torch.Tensor


def make_cohere_decode_registry() -> CudaGraphBufferRegistry:
    """Decode graph inputs as capture leaves them: holding whatever its warm-up batches wrote."""
    registry = build_decode_registry(
        device=torch.device("cpu"),
        max_bs=16,
        max_num_token=16,
        seq_len_fill_value=1,
        cache_loc_dtype=torch.int64,
        is_encoder_decoder=True,
        encoder_len_fill_value=7,
        require_gathered_buffer=True,
        share_pool=False,
    )
    for name in registry.slot_names():
        buffer = registry.get_slot(name).buffer
        buffer.copy_(torch.arange(buffer.numel()).view(buffer.shape) * 3 + 5)
    return registry


def make_cohere_eager_runner(
    decode_registry: CudaGraphBufferRegistry,
) -> NativeEagerRunner:
    """An eager runner whose batch-axis buffers are the decode graph's, as the process-wide buffer pool coalesces them."""
    eager_runner = object.__new__(NativeEagerRunner)
    eager_runner._eager_registry = (
        build_decode_registry(  # noqa: leading-underscore  # upstream attribute
            device=torch.device("cpu"),
            max_bs=16,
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
                **{
                    name: decode_registry.get_slot(name).buffer
                    for name in (
                        "req_pool_indices",
                        "seq_lens",
                        "seq_lens_cpu",
                        "encoder_lens",
                    )
                },
            ),
        )
    )
    return eager_runner


def make_cohere_sglang_runner(
    decode_registry: CudaGraphBufferRegistry,
    eager_runner: NativeEagerRunner,
    prefill_runner: NativeEagerRunner | PrefillCudaGraphRunner,
) -> SimpleNamespace:
    graph_runner = object.__new__(DecodeCudaGraphRunner)
    graph_runner.model_runner = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.NONE
    )
    graph_runner.is_dllm = False
    graph_runner.buffer_registry = decode_registry
    return SimpleNamespace(
        decode_cuda_graph_runner=graph_runner,
        prefill_cuda_graph_runner=prefill_runner,
        eager_runner=eager_runner,
    )


def make_decode_inputs(
    request_slots: torch.Tensor, encoder_lengths: torch.Tensor, step: int
) -> DecodeInputs:
    """One decode step: fresh token, position, cache-slot and length tensors around the batch-held ones."""
    batch_size = request_slots.shape[0]
    sequence_lengths = request_slots * 2 + step
    return DecodeInputs(
        batch_size=batch_size,
        input_ids=torch.arange(batch_size) + 100 * step,
        positions=sequence_lengths - 1,
        out_cache_loc=torch.arange(batch_size) * 5 + step,
        req_pool_indices=request_slots,
        seq_lens=sequence_lengths,
        seq_lens_cpu=sequence_lengths.clone(),
        encoder_lens=encoder_lengths,
    )


def test_cohere_fast_decode_replay_fill_writes_the_shared_fill_bytes() -> None:
    """Every decode graph input buffer matches the shared fill after steady, filter, merge, prefill, recapture and fallback steps."""
    shared_registry = make_cohere_decode_registry()
    fast_registry = make_cohere_decode_registry()
    shared_eager_runner = make_cohere_eager_runner(shared_registry)
    fast_eager_runner = make_cohere_eager_runner(fast_registry)
    sglang_runner = make_cohere_sglang_runner(
        fast_registry, fast_eager_runner, fast_eager_runner
    )

    def recapture(registry: CudaGraphBufferRegistry) -> None:
        for name in registry.slot_names():
            registry.get_slot(name).buffer.fill_(3)

    sglang_runner.decode_cuda_graph_runner.capture = lambda: recapture(fast_registry)
    assert install_cohere_asr_v2_decode_replay_fill(sglang_runner) is not None

    def fill(inputs: DecodeInputs, skip_slots: frozenset[str] = frozenset()) -> None:
        padded_bs = min(
            size for size in DECODE_GRAPH_BATCH_SIZES if size >= inputs.batch_size
        )
        shape = dict(
            raw_bs=inputs.batch_size,
            padded_bs=padded_bs,
            raw_num_tokens=inputs.batch_size,
            padded_num_tokens=padded_bs,
            skip_slots=skip_slots,
        )
        CudaGraphBufferRegistry.fill_from(shared_registry, inputs, **shape)
        fast_registry.fill_from(inputs, **shape)
        for name in shared_registry.slot_names():
            assert torch.equal(
                fast_registry.get_slot(name).buffer,
                shared_registry.get_slot(name).buffer,
            ), name

    def eager_prefill(request_slots: torch.Tensor) -> None:
        prefill_inputs = make_decode_inputs(request_slots, request_slots + 50, step=9)
        NativeEagerRunner.load_batch(shared_eager_runner, prefill_inputs)
        fast_eager_runner.load_batch(prefill_inputs)

    request_slots = torch.arange(10)
    encoder_lengths = request_slots + 20
    fill(make_decode_inputs(request_slots, encoder_lengths, step=1))
    held_buffers = [
        fast_registry.get_slot(name).buffer
        for name in ("req_pool_indices", "encoder_lens", "mrope_positions")
    ]
    versions = [
        buffer._version
        for buffer in held_buffers  # noqa: leading-underscore  # torch's write counter
    ]
    fill(make_decode_inputs(request_slots, encoder_lengths, step=2))
    assert versions == [
        buffer._version
        for buffer in held_buffers  # noqa: leading-underscore  # torch's write counter
    ]
    eager_prefill(torch.arange(14) + 30)
    fill(make_decode_inputs(request_slots, encoder_lengths, step=3))
    request_slots, encoder_lengths = request_slots[1:], encoder_lengths[1:]
    fill(make_decode_inputs(request_slots, encoder_lengths, step=4))
    request_slots = torch.cat([request_slots, torch.tensor([40, 41])])
    encoder_lengths = torch.cat([encoder_lengths, torch.tensor([60, 61])])
    fill(make_decode_inputs(request_slots, encoder_lengths, step=5))
    request_slots, encoder_lengths = request_slots[1:], encoder_lengths[1:]
    fill(make_decode_inputs(request_slots, encoder_lengths, step=6))
    request_slots[0] = 45
    fill(make_decode_inputs(request_slots, encoder_lengths, step=7))
    sglang_runner.decode_cuda_graph_runner.capture()
    recapture(shared_registry)
    fill(make_decode_inputs(request_slots, encoder_lengths, step=8))
    rope_inputs = make_decode_inputs(request_slots[:3], encoder_lengths[:3], step=9)
    rope_inputs.mrope_positions = torch.ones(3, 3, dtype=torch.int64)
    fill(rope_inputs)
    fill(
        make_decode_inputs(
            torch.cat([request_slots, torch.tensor([46])]),
            torch.cat([encoder_lengths, torch.tensor([66])]),
            step=10,
        ),
        skip_slots=frozenset({"input_ids", "positions"}),
    )
    fill(make_decode_inputs(request_slots, encoder_lengths, step=11))


@pytest.mark.parametrize("writer", ["prefill_graph_buffers", "kv_canary_slot"])
def test_cohere_fast_decode_replay_fill_stays_off_beside_writers_it_cannot_see(
    writer: str,
) -> None:
    registry = make_cohere_decode_registry()
    eager_runner = make_cohere_eager_runner(registry)
    if writer == "prefill_graph_buffers":
        prefill_runner = object.__new__(PrefillCudaGraphRunner)
        prefill_runner.buffers = PrefillGraphBuffers(
            input_ids=registry.get_slot("positions").buffer[:4]
        )
        prefill_runner.buffer_registry = CudaGraphBufferRegistry(
            device=torch.device("cpu"), max_bs=1, max_num_tokens=4
        )
    else:
        prefill_runner = eager_runner
        registry.register_slot(
            GraphSlot("rids_int", lambda bs, tokens: (bs,), torch.int64, axis="bs")
        )

    sglang_runner = make_cohere_sglang_runner(registry, eager_runner, prefill_runner)

    assert install_cohere_asr_v2_decode_replay_fill(sglang_runner) is None
    assert "fill_from" not in vars(registry)
    assert "load_batch" not in vars(eager_runner)


def test_cohere_fast_decode_replay_fill_installs_beside_the_cohere_prefill_graphs() -> (
    None
):
    """Breakable prefill graphs keep their own input buffers, so the fill stays on beside them."""
    registry = make_cohere_decode_registry()
    eager_runner = make_cohere_eager_runner(registry)
    prefill_runner = object.__new__(CohereAsrV2PrefillCudaGraphRunner)
    prefill_runner.buffers = PrefillGraphBuffers(
        input_ids=torch.zeros(6 * 16, dtype=torch.int64)
    )
    prefill_runner.buffer_registry = build_prefill_registry(
        device=torch.device("cpu"),
        max_bs=16,
        max_num_token=6 * 16,
        cache_loc_dtype=torch.int64,
        share_pool=False,
    )
    sglang_runner = make_cohere_sglang_runner(registry, eager_runner, prefill_runner)

    replay_fill = install_cohere_asr_v2_decode_replay_fill(sglang_runner)

    assert replay_fill is not None
    assert vars(registry)["fill_from"] == replay_fill.fill_from
    assert "load_batch" in vars(eager_runner)


def reference_kv_indices_launch(
    grid: tuple[int, int],
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    page_kernel_lens: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_start_idx: torch.Tensor,
    kv_indices: torch.Tensor,
    req_to_token_stride: int,
    *,
    ENTRY_PAGE_SIZE: int,
    TOKEN_BLOCK_PARALLEL: bool,
    token_mapping: torch.Tensor | None,
) -> None:
    """create_flashinfer_kv_indices_triton with one token per entry, on the CPU."""
    assert grid[1] == 1 and ENTRY_PAGE_SIZE == 1 and not TOKEN_BLOCK_PARALLEL
    assert token_mapping is None
    flat = req_to_token.reshape(-1)
    for lane in range(grid[0]):
        start = int(req_pool_indices[lane]) * req_to_token_stride
        start += int(kv_start_idx[lane])
        offset, length = int(kv_indptr[lane]), int(page_kernel_lens[lane])
        kv_indices[offset : offset + length] = flat[start : start + length]


class ReferenceKvIndicesKernel:
    def __getitem__(self, grid: tuple[int, int]) -> functools.partial[None]:
        return functools.partial(reference_kv_indices_launch, grid)


DECODE_GRAPH_CONTEXT = 640
FAKE_CHUNK_SIZE_OFFSET = 20


class GraphDecodeWrapper:
    """A CUDA-graph FlashInfer decode wrapper that plans like FlashInfer's CUDA-core decode.

    ``plan`` stands for the wrapper's device int workspace: the split-KV flag,
    the KV chunk size and the work list (request, tile) of every CTA. The host
    copy of the plan holds the chunk size where ``_plan_info`` points.
    """

    is_cuda_graph_enabled = True

    def __init__(self, name: str, kv_indices: torch.Tensor) -> None:
        self.name = name
        self._paged_kv_indices_buf = (  # noqa: leading-underscore  # FlashInfer
            kv_indices
        )
        self._plan_info = None  # noqa: leading-underscore  # FlashInfer's attribute
        # FlashInfer's host copy of the plan bytes.
        self._pin_memory_int_workspace_buffer = torch.zeros(  # noqa: leading-underscore
            64, dtype=torch.uint8
        )
        self.plan: tuple | None = None
        self.calls: list[tuple] = []
        # The backend's indptr, indices and last-page buffers, which plans name.
        self.backend_buffers: tuple[torch.Tensor, ...] = ()
        self.begin_forward = functools.partial(fake_fast_decode_plan, self)


def fake_fast_decode_plan(
    wrapper: GraphDecodeWrapper,
    indptr: torch.Tensor,
    indices: torch.Tensor,
    last_page_len: torch.Tensor,
    *args: object,
    global_override_indptr_cpu: torch.Tensor,
    **kwargs: object,
) -> None:
    """FlashInfer DecodePlan in CUDA-graph mode (scheduler.cuh), with 8 CTAs per request."""
    lengths = global_override_indptr_cpu.diff().tolist()
    wrapper.calls.append(
        (
            *(
                (tensor.data_ptr() - buffer.data_ptr(), tuple(tensor.shape))
                for tensor, buffer in zip(
                    (indptr, indices, last_page_len), wrapper.backend_buffers
                )
            ),
            tuple(lengths),
            args,
            tuple(sorted(kwargs.items())),
        )
    )
    max_grid_size = 96
    split_kv = len(lengths) * 8 < max_grid_size
    if split_kv:
        chunk = 128
        while sum(-(-n // chunk) for n in lengths) * 8 > max_grid_size:
            chunk += 1
    else:
        chunk = max(lengths)
    wrapper.plan = (
        split_kv,
        chunk,
        tuple(
            (row, tile)
            for row, n in enumerate(lengths)
            for tile in range(max(1, -(-n // chunk)))
        ),
    )
    # FlashInfer keeps the chunk size in its host copy of the plan.
    plan_bytes = wrapper._pin_memory_int_workspace_buffer  # noqa: leading-underscore
    plan_bytes[FAKE_CHUNK_SIZE_OFFSET : FAKE_CHUNK_SIZE_OFFSET + 4] = torch.tensor(
        [chunk], dtype=torch.int32
    ).view(torch.uint8)
    # DecodePlanInfo::ToVector(): the chunk size offset, enable_cuda_graph, split_kv.
    wrapper._plan_info = [0] * 7 + [  # noqa: leading-underscore  # FlashInfer's
        FAKE_CHUNK_SIZE_OFFSET,
        1,
        int(split_kv),
    ]


def make_cohere_decode_attention(
    req_to_token: torch.Tensor, registry: CudaGraphBufferRegistry
) -> SimpleNamespace:
    """A cross-attention FlashInfer backend over the decode graph registry's buffers, with SGLang's decode updater.

    ``runner`` holds the SGLang runner fields the decode updater reads when built.
    """
    max_bs = DECODE_GRAPH_BATCH_SIZES[-1]
    runner_ids = object.__new__(runner_ids_module.RunnerIds)
    runner_ids.req_to_token = req_to_token
    runner_ids.space = lambda kind: None
    kv_indptr = [torch.zeros(max_bs + 1, dtype=torch.int32) for _ in range(2)]
    kv_indices = [
        torch.zeros(max_bs * DECODE_GRAPH_CONTEXT, dtype=torch.int32) for _ in range(2)
    ]
    attn_backend = object.__new__(FlashInferAttnBackend)
    attn_backend.dispatch_reason = WrapperDispatch.CROSS_ATTENTION
    attn_backend.runner_ids = runner_ids
    attn_backend.flashinfer_kv_cache_dtype = torch.bfloat16
    attn_backend.kv_indptr = kv_indptr
    attn_backend.kv_last_page_len = torch.ones(max_bs, dtype=torch.int32)
    attn_backend._swa_kv_pool = None  # noqa: leading-underscore  # FlashInfer's
    attn_backend._swa_space = None  # noqa: leading-underscore  # FlashInfer's
    attn_backend.decode_cuda_graph_metadata = {
        bs: [
            GraphDecodeWrapper(f"{wrapper}{bs}", kv_indices[i])
            for i, wrapper in enumerate(("self", "cross"))
        ]
        for bs in DECODE_GRAPH_BATCH_SIZES
    }
    for wrappers in attn_backend.decode_cuda_graph_metadata.values():
        for i, wrapper in enumerate(wrappers):
            wrapper.backend_buffers = (
                kv_indptr[i],
                kv_indices[i],
                attn_backend.kv_last_page_len,
            )
    runner = SimpleNamespace(
        attn_backend=attn_backend,
        model=SimpleNamespace(decode_attention_metadata=None),
        model_config=SimpleNamespace(
            get_max_num_attention_heads=lambda: 8,
            get_num_kv_heads=lambda attn_tp_size, attn_dcp_size: 8,
            head_dim=128,
        ),
        dtype=torch.bfloat16,
        sliding_window_size=None,
    )
    with get_parallel().override(attn_tp_size=1, attn_dcp_size=1):
        attn_backend.indices_updater_decode = FlashInferIndicesUpdaterDecode(
            runner, attn_backend
        )
    return SimpleNamespace(
        attn_backend=attn_backend,
        runner=runner,
        registry=registry,
        buffers=SimpleNamespace(
            **{name: registry.get_slot(name).buffer for name in registry.slot_names()}
        ),
        kv_indptr=kv_indptr,
        kv_indices=kv_indices,
    )


def decode_replay_prep(stack: SimpleNamespace, bs: int, plan: object) -> None:
    """DecodeCudaGraphRunner's replay prep: the backend's out-of-graph metadata from the buffers."""
    buffers = stack.buffers
    stack.attn_backend.indices_updater_decode.update(
        buffers.seq_lens[:bs],
        buffers.seq_lens_cpu[:bs],
        int(buffers.seq_lens_cpu[:bs].sum()),
        stack.attn_backend.decode_cuda_graph_metadata[bs],
        buffers.encoder_lens[:bs],
        None,
        None,
        False,
        plan=plan,
        req_pool_indices=buffers.req_pool_indices[:bs],
    )


def decode_graph_capture(stack: SimpleNamespace) -> None:
    """A decode capture of every bucket, largest first: each prep runs without host lengths."""
    buffers = stack.buffers
    for bs in reversed(DECODE_GRAPH_BATCH_SIZES):
        buffers.seq_lens.fill_(1)
        buffers.seq_lens_cpu.fill_(1)
        buffers.req_pool_indices.zero_()
        decode_replay_prep(stack, bs, plan=object())


def decode_attention_state(stack: SimpleNamespace) -> list[object]:
    """Everything a decode graph replay reads besides its inputs: indptr, indices and each wrapper's plan."""
    return [
        [tensor.tolist() for tensor in stack.kv_indptr],
        [tensor.tolist() for tensor in stack.kv_indices],
        [
            (
                wrapper.name,
                wrapper.plan,
                wrapper._plan_info,  # noqa: leading-underscore  # FlashInfer's
            )
            for wrappers in stack.attn_backend.decode_cuda_graph_metadata.values()
            for wrapper in wrappers
        ],
    ]


def test_cohere_cross_attention_plan_reuse_reads_what_the_fast_replay_fill_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With both decode flags on, every decode graph input, index buffer and plan matches the shared fill and upstream plans.

    post_scheduler_setup installs the fast fill, which skips held batch tensors and
    padding it already reset, and the Cohere updater, which keeps the cross-attention
    plan while the batch is unchanged and plans it from host encoder lengths; both
    wrap the eager load_batch. Covers steady steps, filter, merge, padded rows, eager
    and graph prefills whose requests join or finish at once (four eagerly prefilled
    requests finishing at their first token while three replay bucket four, before
    and after the first plans are checked against the buffer), an in-place write to
    a held tensor, a replay without host lengths and a recapture.
    """
    monkeypatch.setattr(
        runner_ids_module,
        "create_flashinfer_kv_indices_triton",
        ReferenceKvIndicesKernel(),
    )
    monkeypatch.setattr(
        flashinfer_backend, "fast_decode_plan", fake_fast_decode_plan, raising=False
    )
    generator = torch.Generator().manual_seed(0)
    req_to_token = torch.randint(
        0, 1 << 20, (64, DECODE_GRAPH_CONTEXT), generator=generator
    ).to(torch.int32)
    upstream_registry = make_cohere_decode_registry()
    fast_registry = make_cohere_decode_registry()
    upstream_eager_runner = make_cohere_eager_runner(upstream_registry)
    fast_eager_runner = make_cohere_eager_runner(fast_registry)
    upstream = make_cohere_decode_attention(req_to_token, upstream_registry)
    fast = make_cohere_decode_attention(req_to_token, fast_registry)
    stacks = (upstream, fast)
    for stack in stacks:
        decode_graph_capture(stack)
    sglang_runner = make_cohere_sglang_runner(
        fast_registry, fast_eager_runner, fast_eager_runner
    )
    vars(sglang_runner).update(vars(fast.runner))
    graph_runner = sglang_runner.decode_cuda_graph_runner
    graph_runner.attn_backend = fast.attn_backend
    graph_runner.is_encoder_decoder = True
    graph_runner.buffers = SimpleNamespace(encoder_lens=fast.buffers.encoder_lens)
    graph_runner.capture = lambda: decode_graph_capture(fast)
    # Installed after capture, as the engine builds the scheduler.
    set_up_cohere_scheduler(
        sglang_runner,
        reuse_decode_cross_attention_plan=True,
        fast_decode_replay_fill=True,
    )
    replay_fill = fast_registry.fill_from.__self__
    assert isinstance(replay_fill, CohereAsrV2DecodeReplayFill)
    assert isinstance(
        fast.attn_backend.indices_updater_decode, CohereAsrV2DecodeIndicesUpdater
    )
    metadata = sglang_runner.model.decode_attention_metadata

    def prefill(new_slots: torch.Tensor, *, eager: bool) -> None:
        """A prefill plans through the backend's indptr; an eager one also loads the pooled batch buffers."""
        if eager:
            prefill_inputs = make_decode_inputs(
                new_slots, (new_slots * 7 + 31).to(torch.int32), step=9
            )
            NativeEagerRunner.load_batch(upstream_eager_runner, prefill_inputs)
            fast_eager_runner.load_batch(prefill_inputs)
        else:
            pass
        for stack in stacks:
            for kv_indptr, kv_indices in zip(stack.kv_indptr, stack.kv_indices):
                kv_indptr[1:5] = torch.tensor([7, 70, 700, 7000])
                kv_indices[:64] = -1
        # The model's prepare_for_forward.
        metadata.observe_forward(
            SimpleNamespace(forward_mode=ForwardMode.EXTEND, spec_info=None)
        )

    held_buffer = fast_registry.get_slot("req_pool_indices").buffer
    rids = ["a", "b", "c"]
    slots = torch.tensor([1, 3, 5])
    encoder_lens = torch.tensor([120, 40, 375], dtype=torch.int32)
    seq_lens = torch.tensor([120, 9, 10])
    joins = {20: (2, False), 21: (4, True), 26: (6, False), 27: (7, True)}
    held = kept = 0
    verified_cross_plans_at: dict[int, int] = {}
    for step in range(60):
        observed = True
        if step == 6:
            # Four eagerly prefilled requests finish at their first token; the
            # running three replay bucket four over the padded row they loaded.
            prefill(torch.arange(16, 20), eager=True)
        elif step == 12:
            # filter: the first request finished
            rids, slots, encoder_lens, seq_lens = (
                rids[1:],
                slots[1:],
                encoder_lens[1:],
                seq_lens[1:],
            )
        elif step == 15:
            # An eagerly prefilled request finishes at its first token.
            prefill(torch.tensor([9]), eager=True)
        elif step == 33:
            # A graph-prefilled request finishes at its first token.
            prefill(torch.tensor([9]), eager=False)
        elif step in joins:
            # merge: a prefilled request joins behind the running ones
            slot, eager = joins[step]
            prefill(torch.tensor([slot]), eager=eager)
            rids = [*rids, f"r{step}"]
            slots = torch.cat([slots, torch.tensor([slot])])
            encoder_lens = torch.cat(
                [encoder_lens, torch.tensor([200 + step], dtype=torch.int32)]
            )
            seq_lens = torch.cat([seq_lens, torch.tensor([9])])
        elif step == 29:
            # filter inside the bucket: a padded row last held a request
            rids = rids[:2] + rids[3:]
            slots, encoder_lens, seq_lens = (
                torch.cat([tensor[:2], tensor[3:]])
                for tensor in (slots, encoder_lens, seq_lens)
            )
        elif step == 30:
            # Five requests prefill eagerly and join, over every row they load.
            new_slots = torch.arange(10, 15)
            prefill(new_slots, eager=True)
            rids = [*rids, *(f"e{slot}" for slot in new_slots.tolist())]
            slots = torch.cat([slots, new_slots])
            encoder_lens = torch.cat(
                [encoder_lens, (new_slots * 7 + 31).to(torch.int32)]
            )
            seq_lens = torch.cat([seq_lens, torch.full((5,), 9)])
        elif step == 35:
            # In-place writes to the batch-held tensors: a running request keeps
            # its req_to_token row, so another request now holds the last row.
            slots[-1] = 8
            encoder_lens[-1] = 333
            rids = [*rids[:-1], "x35"]
        elif step == 40:
            # The installed capture forgets after it captures.
            decode_graph_capture(upstream)
            graph_runner.capture()
        elif step == 45:
            observed = False
        elif step == 50:
            # Three requests finish; the batch drops to a smaller bucket.
            rids, slots, encoder_lens, seq_lens = (
                rids[3:],
                slots[3:],
                encoder_lens[3:],
                seq_lens[3:],
            )
        elif step == 55:
            # Eight eagerly prefilled requests finish at their first token, now
            # that plans are no longer checked against the buffer.
            prefill(torch.arange(16, 24), eager=True)
        else:
            pass
        verified_cross_plans_at[step] = metadata.verified_cross_plans
        count = slots.shape[0]
        bs = min(size for size in DECODE_GRAPH_BATCH_SIZES if size >= count)
        iteration_ids = object()
        if observed:
            # prepare_for_forward, which SGLang calls before the graph runner loads the batch.
            metadata.observe_forward(
                SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    spec_info=None,
                    iteration_ids=iteration_ids,
                    rids=list(rids),
                    encoder_lens_cpu=encoder_lens.tolist(),
                )
            )
        else:
            pass
        batch = DecodeInputs(
            batch_size=count,
            input_ids=torch.arange(count) + 100 * step,
            positions=seq_lens - 1,
            out_cache_loc=torch.arange(count) * 5 + step,
            req_pool_indices=slots,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens.clone(),
            encoder_lens=encoder_lens,
        )
        wrappers = [
            stack.attn_backend.decode_cuda_graph_metadata[bs] for stack in stacks
        ]
        before = [[len(wrapper.calls) for wrapper in pair] for pair in wrappers]
        held_version = (
            held_buffer._version  # noqa: leading-underscore  # torch's write counter
        )
        # DecodeCudaGraphRunner.load_batch: fill, then the replay prep.
        shape = dict(
            raw_bs=count, padded_bs=bs, raw_num_tokens=count, padded_num_tokens=bs
        )
        CudaGraphBufferRegistry.fill_from(upstream_registry, batch, **shape)
        fast_registry.fill_from(batch, **shape)
        for stack in stacks:
            decode_replay_prep(stack, bs, plan=iteration_ids)
        held += (
            held_buffer._version  # noqa: leading-underscore  # torch's write counter
            == held_version
        )
        for name in upstream_registry.slot_names():
            assert torch.equal(
                fast_registry.get_slot(name).buffer,
                upstream_registry.get_slot(name).buffer,
            ), (step, name)
        assert decode_attention_state(fast) == decode_attention_state(upstream), step
        (upstream_self, upstream_cross), (fast_self, fast_cross) = (
            [wrapper.calls[start:] for wrapper, start in zip(pair, starts)]
            for pair, starts in zip(wrappers, before)
        )
        # Self-attention plans with the upstream arguments; cross-attention too, or not at all.
        assert fast_self == upstream_self and len(upstream_self) == 1, step
        assert fast_cross in ([], upstream_cross), step
        kept += fast_cross == []
        seq_lens = seq_lens + 1
    assert replay_fill.has_filled
    assert held > 0
    assert kept > 0
    assert verified_cross_plans_at[6] < VERIFIED_CROSS_PLAN_COUNT
    assert verified_cross_plans_at[55] == VERIFIED_CROSS_PLAN_COUNT


def test_cohere_decode_graph_head_indices_and_kept_self_attention_plans_match_the_out_of_graph_prep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decode graphs whose head builds the self-attention indices read the indices and plans the out-of-graph prep gives.

    The host plans self-attention, with the prep's arguments, only where the held plan's one KV chunk per row stops covering the rows: rows growing past FlashInfer's 128-token chunk, the long request finishing, bucket changes, a replay without host lengths, a bucket too wide for split-KV and a recapture.
    """
    reference_kernel = ReferenceKvIndicesKernel()
    monkeypatch.setattr(
        runner_ids_module, "create_flashinfer_kv_indices_triton", reference_kernel
    )
    monkeypatch.setattr(
        "sglang_omni.models.cohere_asr_v2.decode_graph_indices."
        "create_flashinfer_kv_indices_triton",
        reference_kernel,
    )
    monkeypatch.setattr(
        flashinfer_backend, "fast_decode_plan", fake_fast_decode_plan, raising=False
    )
    generator = torch.Generator().manual_seed(0)
    req_to_token = torch.randint(
        0, 1 << 20, (64, DECODE_GRAPH_CONTEXT), generator=generator
    ).to(torch.int32)
    upstream = make_cohere_decode_attention(req_to_token, make_cohere_decode_registry())
    graph = make_cohere_decode_attention(req_to_token, make_cohere_decode_registry())
    attn_backend = graph.attn_backend
    attn_backend.decode_backend = "fa2"
    attn_backend.decode_use_tensor_cores = False
    attn_backend.init_forward_metadata_out_graph = (
        lambda forward_batch, in_capture=False: decode_replay_prep(
            graph, forward_batch.batch_size, plan=object()
        )
    )
    graph_runner = object.__new__(DecodeCudaGraphRunner)
    graph_runner.attn_backend = attn_backend
    graph_runner.is_encoder_decoder = True
    graph_runner.captured_req_width = 1
    graph_runner.buffers = graph.buffers
    sglang_runner = SimpleNamespace(
        **vars(graph.runner),
        decode_cuda_graph_runner=graph_runner,
        eager_runner=object.__new__(NativeEagerRunner),
        capture_head_hooks=[],
    )
    graph_indices = install_cohere_asr_v2_decode_graph_indices(
        sglang_runner, model_name="Cohere ASR v2"
    )
    with get_parallel().override(attn_tp_size=1, attn_dcp_size=1):
        install_cohere_asr_v2_decode_cross_attention_plan_reuse(
            sglang_runner, graph_indices
        )
    metadata = sglang_runner.model.decode_attention_metadata

    def capture() -> None:
        """A decode capture of every bucket, largest first; the graph stack's goes through the installed prep and graph head."""
        decode_graph_capture(upstream)
        graph.buffers.seq_lens.fill_(1)
        graph.buffers.seq_lens_cpu.fill_(1)
        graph.buffers.req_pool_indices.zero_()
        for bs in reversed(DECODE_GRAPH_BATCH_SIZES):
            forward_batch = SimpleNamespace(
                forward_mode=ForwardMode.DECODE, batch_size=bs, spec_info=None
            )
            attn_backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)
            for hook in sglang_runner.capture_head_hooks:
                hook(graph_runner, forward_batch)

    capture()
    rids = ["a", "b", "c"]
    slots = torch.tensor([1, 3, 5])
    encoder_lens = torch.tensor([120, 40, 375], dtype=torch.int32)
    seq_lens = torch.tensor([124, 9, 10])
    kept_at: list[int] = []
    for step in range(30):
        observed = True
        if step == 8:
            # The request past 128 tokens finishes; two short rows replay bucket two.
            rids, slots, encoder_lens, seq_lens = (
                rids[1:],
                slots[1:],
                encoder_lens[1:],
                seq_lens[1:],
            )
        elif step == 11:
            # Two requests join: bucket four again, whose last plan split a long row.
            rids = [*rids, "d", "e"]
            slots = torch.cat([slots, torch.tensor([7, 9])])
            encoder_lens = torch.cat(
                [encoder_lens, torch.tensor([200, 210], dtype=torch.int32)]
            )
            seq_lens = torch.cat([seq_lens, torch.tensor([9, 9])])
        elif step == 14:
            observed = False
        elif step == 17:
            # Eight requests join: bucket twelve, too wide for the split-KV branch.
            new_slots = torch.arange(20, 28)
            rids = [*rids, *(f"j{slot}" for slot in new_slots.tolist())]
            slots = torch.cat([slots, new_slots])
            encoder_lens = torch.cat(
                [encoder_lens, (new_slots * 7 + 31).to(torch.int32)]
            )
            seq_lens = torch.cat([seq_lens, torch.full((8,), 9)])
        elif step == 20:
            capture()
        elif step == 22:
            # Eight requests finish; the rest replay bucket four.
            rids, slots, encoder_lens, seq_lens = (
                rids[:4],
                slots[:4],
                encoder_lens[:4],
                seq_lens[:4],
            )
        else:
            pass
        count = slots.shape[0]
        bs = min(size for size in DECODE_GRAPH_BATCH_SIZES if size >= count)
        iteration_ids = object()
        if observed:
            metadata.observe_forward(
                SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    spec_info=None,
                    iteration_ids=iteration_ids,
                    rids=list(rids),
                    encoder_lens_cpu=encoder_lens.tolist(),
                )
            )
        else:
            pass
        batch = DecodeInputs(
            batch_size=count,
            input_ids=torch.arange(count) + 100 * step,
            positions=seq_lens - 1,
            out_cache_loc=torch.arange(count) * 5 + step,
            req_pool_indices=slots,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens.clone(),
            encoder_lens=encoder_lens,
        )
        upstream_self, graph_self = (
            stack.attn_backend.decode_cuda_graph_metadata[bs][0]
            for stack in (upstream, graph)
        )
        upstream_start, graph_start = len(upstream_self.calls), len(graph_self.calls)
        for stack in (upstream, graph):
            stack.registry.fill_from(
                batch,
                raw_bs=count,
                padded_bs=bs,
                raw_num_tokens=count,
                padded_num_tokens=bs,
            )
            decode_replay_prep(stack, bs, plan=iteration_ids)
        # The replay runs the graph head its capture recorded.
        graph_indices.capture_head_hook(
            graph_runner,
            SimpleNamespace(
                forward_mode=ForwardMode.DECODE, batch_size=bs, spec_info=None
            ),
        )
        assert decode_attention_state(graph) == decode_attention_state(upstream), step
        graph_plans = graph_self.calls[graph_start:]
        assert graph_plans in ([], upstream_self.calls[upstream_start:]), step
        if graph_plans:
            pass
        else:
            kept_at.append(step)
        seq_lens = seq_lens + 1
    assert kept_at == [1, 2, 3, 4, 9, 10, 12, 13, 16, *range(23, 30)]


@pytest.mark.accelerator
def test_cohere_decode_kept_self_attention_plan_attends_like_a_fresh_plan() -> None:
    """FlashInfer's graph-mode decode gives the same bits with a kept self-attention plan as with a fresh one, for rows up to its KV chunk, and a longer row is planned again."""
    require_cuda()
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(0)
    # The Cohere ASR v2 decoder's self-attention heads.
    num_qo_heads, num_kv_heads, head_dim = 8, 4, 128
    rows, row_slots = 4, 192
    k_cache, v_cache = (
        torch.randn(
            rows * row_slots,
            1,
            num_kv_heads,
            head_dim,
            generator=generator,
            device=device,
        ).to(torch.bfloat16)
        for _ in range(2)
    )
    query = torch.randn(
        rows, num_qo_heads, head_dim, generator=generator, device=device
    ).to(torch.bfloat16)
    float_workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)

    def make_planner(reuse_self_attention_plans: bool) -> SimpleNamespace:
        kv_indptr = torch.arange(rows + 1, dtype=torch.int32, device=device)
        kv_indices = torch.zeros(rows * row_slots, dtype=torch.int32, device=device)
        kv_last_page_len = torch.ones(rows, dtype=torch.int32, device=device)
        wrapper = flashinfer_backend.BatchDecodeWithPagedKVCacheWrapper(
            float_workspace,
            "NHD",
            backend="fa2",
            use_cuda_graph=True,
            use_tensor_cores=False,
            paged_kv_indptr_buffer=kv_indptr,
            paged_kv_indices_buffer=kv_indices,
            paged_kv_last_page_len_buffer=kv_last_page_len,
        )
        # The capture's first plan, after which the backend plans through the graph-mode fast plan.
        wrapper.plan(
            kv_indptr,
            kv_indices,
            kv_last_page_len,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            1,
            data_type=torch.bfloat16,
            q_data_type=torch.bfloat16,
        )
        planned_lengths: list[list[int]] = []

        def fast_decode_plan(
            *args: object, global_override_indptr_cpu: torch.Tensor, **kwargs: object
        ) -> None:
            planned_lengths.append(global_override_indptr_cpu.diff().tolist())
            flashinfer_backend.fast_decode_plan(
                wrapper,
                *args,
                global_override_indptr_cpu=global_override_indptr_cpu,
                **kwargs,
            )

        wrapper.begin_forward = fast_decode_plan
        return SimpleNamespace(
            graph_indices=CohereAsrV2DecodeGraphIndices(
                SimpleNamespace(
                    runner_ids=SimpleNamespace(req_to_token=torch.zeros(1, 1))
                ),
                reuse_self_attention_plans=reuse_self_attention_plans,
            ),
            updater=SimpleNamespace(
                kv_indptr=[kv_indptr],
                kv_last_page_len=kv_last_page_len,
                num_qo_heads=num_qo_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                data_type=torch.bfloat16,
                q_data_type=torch.bfloat16,
            ),
            wrapper=wrapper,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            planned_lengths=planned_lengths,
        )

    kept, fresh = make_planner(True), make_planner(False)
    steps = [
        [100, 20, 3, 1],
        [127, 21, 4, 1],
        [128, 22, 5, 1],
        [129, 23, 6, 1],
        [60, 24, 7, 1],
        [61, 25, 8, 1],
    ]
    for lengths in steps:
        seq_lens_cpu = torch.tensor(lengths)
        row_indices = torch.cat(
            [
                torch.arange(length, dtype=torch.int32) + row * row_slots
                for row, length in enumerate(lengths)
            ]
        ).to(device)
        outputs = []
        for planner in (kept, fresh):
            planner.graph_indices.plan_self_attention(
                planner.updater, planner.wrapper, seq_lens_cpu, None, False
            )
            # What the graph head writes before the attention reads it.
            planner.kv_indptr[1:] = torch.cumsum(seq_lens_cpu, dim=0).to(device)
            planner.kv_indices[: row_indices.shape[0]] = row_indices
            outputs.append(planner.wrapper.run(query, (k_cache, v_cache)))
        assert torch.equal(outputs[0], outputs[1]), lengths
    assert kept.planned_lengths == [steps[0], steps[3], steps[4]]
    assert fresh.planned_lengths == steps


@pytest.mark.parametrize(
    ("replay", "takes_graph_ids"),
    [
        pytest.param({}, True, id="greedy-replay"),
        pytest.param({"can_run_cuda_graph": False}, False, id="eager-forward"),
        pytest.param({"raw_bs": 2}, False, id="rows-differ-from-the-replay"),
        pytest.param({"bs": 8}, False, id="unrecorded-bucket"),
        pytest.param({"return_logprob": True}, False, id="logprobs"),
        pytest.param({"suppress_tokens": [3]}, False, id="suppress-tokens"),
        pytest.param({"is_all_greedy": False}, False, id="sampled"),
        pytest.param({"sampling_seed": 7}, False, id="seeded"),
        pytest.param({"has_custom_logit_processor": True}, False, id="processor"),
    ],
)
def test_cohere_decode_takes_the_graph_argmax_only_where_the_sampler_returns_it(
    replay: dict[str, bool | int | list[int]], takes_graph_ids: bool
) -> None:
    """A replay's recorded argmax becomes its rows' tokens only when this forward replayed the recorded bucket and the sampler would return the plain argmax."""
    greedy_ids = CohereAsrV2GreedyGraphIds(
        max_rows=8, device=torch.device("cpu"), graph_indices=None
    )
    graph_runner = object.__new__(DecodeCudaGraphRunner)
    graph_runner.captured_req_width = 1
    graph_runner.bs = replay.get("bs", 4)
    graph_runner.raw_bs = replay.get("raw_bs", 3)
    logits = torch.randn(4, 16, generator=torch.Generator().manual_seed(0))
    # The graph tail, as the capture records it and the replay runs it.
    greedy_ids.capture_tail_hook(
        graph_runner,
        LogitsProcessorOutput(next_token_logits=logits),
        SimpleNamespace(forward_mode=ForwardMode.DECODE, spec_info=None, batch_size=4),
        4,
    )
    sampling_info = SimpleNamespace(
        is_all_greedy=replay.get("is_all_greedy", True),
        logit_bias=None,
        grammars=None,
        grammar_mask=None,
        has_custom_logit_processor=replay.get("has_custom_logit_processor", False),
        penalizer_orchestrator=None,
        acc_additive_penalties=None,
        acc_scaling_penalties=None,
        sampling_mask_batch_indices=None,
        sampling_seed=replay.get("sampling_seed"),
        rows_with_seed=None,
        has_watermark_candidates=False,
    )
    requests = [
        SimpleNamespace(
            data=SimpleNamespace(
                return_logprob=row == 0 and replay.get("return_logprob", False),
                suppress_tokens=replay.get("suppress_tokens") if row == 0 else None,
                req=SimpleNamespace(
                    sampling_params=SimpleNamespace(sampling_seed=None)
                ),
            )
        )
        for row in range(3)
    ]

    ids = greedy_ids.recorded_ids(
        SimpleNamespace(
            logits_output=LogitsProcessorOutput(next_token_logits=logits[:3]),
            can_run_cuda_graph=replay.get("can_run_cuda_graph", True),
        ),
        SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            sampling_info=sampling_info,
            return_logprob=False,
            spec_info=None,
            ngram_embedding_info=None,
        ),
        requests,
        sglang_runner=SimpleNamespace(
            decode_cuda_graph_runner=graph_runner,
            sampling_observer=None,
            watermark_state=None,
            canary_manager=None,
            uocr_greedy_graph=None,
        ),
    )

    if takes_graph_ids:
        assert torch.equal(ids, logits[:3].argmax(dim=-1))
    else:
        assert ids is None


def test_cohere_decode_graph_work_stays_off_without_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without CUDA the builder registers no decode graph work and keeps the shared model runner."""
    monkeypatch.setattr(
        "sglang_omni.models.cohere_asr_v2.engine_builder.get_prefill_cuda_graph_backend",
        lambda server_args: None,
    )
    sglang_runner = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(
            req_to_token=torch.zeros((2, 8), dtype=torch.int32), size=2
        ),
        capture_head_hooks=[],
        capture_tail_hooks=[],
    )
    builder = CohereAsrV2EngineBuilder(
        max_running_requests=8,
        stream_emit_interval_s=0.05,
        enable_pre_lm_encoder=False,
        pre_lm_max_batch_size=1,
        pre_lm_max_batch_wait_ms=0.0,
        enable_encoder_cuda_graph=False,
        reuse_decode_cross_attention_plan=True,
        decode_in_graph_metadata=True,
    )

    builder.setup_model(
        model_worker=SimpleNamespace(model_runner=sglang_runner),
        checkpoint_dir="",
        device="cpu",
        gpu_id=0,
        server_args=SimpleNamespace(),
    )

    assert sglang_runner.capture_head_hooks == []
    assert sglang_runner.capture_tail_hooks == []
    shared_runner = SimpleNamespace()
    parent = next(
        builder_class
        for builder_class in CohereAsrV2EngineBuilder.__mro__[1:]
        if "make_model_runner" in vars(builder_class)
    )
    monkeypatch.setattr(
        parent,
        "make_model_runner",
        lambda self, model_worker, output_proc: shared_runner,
    )
    assert (
        builder.make_model_runner(SimpleNamespace(), SimpleNamespace()) is shared_runner
    )
