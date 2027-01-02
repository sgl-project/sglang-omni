# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import collections
import gc
import importlib
import json
import pickle
import threading
import time
import weakref
from array import array
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from queue import Empty, Queue, SimpleQueue
from types import SimpleNamespace
from typing import Literal
from unittest.mock import MagicMock, Mock

import pytest
import sglang.srt.managers.scheduler as sglang_scheduler_module
import sglang.srt.managers.scheduler_components.batch_result_processor as batch_result_processor_module
import sglang.srt.managers.scheduler_components.request_retirer as request_retirer_module
import torch
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, Summary
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.req_types import (
    FINISH_LENGTH,
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.managers.schedule_batch import NextBatchPlan, ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.managers.scheduler_components.inflight_steps import (
    InflightStep,
    InflightSteps,
)
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.managers.scheduler_components.state_check import CheckPhase
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.swa import PureSWATokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    CacheRequestOutcome,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.multimodal.modality import Modality
from sglang.srt.observability.metrics_collector import (
    QueueCount,
    SchedulerMetricsCollector,
    SchedulerStats,
)
from sglang.srt.observability.req_time_stats import SchedulerReqTimeStats
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.tree_slots import tree_slots_of

from sglang_omni.admission import (
    AdminDroppedRequestError,
    ContextExhaustedError,
    QueueFullError,
    SessionCapacityExhaustedError,
)
from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.thinker_model_runner import ThinkerModelRunner
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.interface import OmniPlatform
from sglang_omni.platforms.npu import NPUOmniPlatform
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform
from sglang_omni.profiler import event_recorder
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
)
from sglang_omni.sampling.seed import derive_sampling_seed
from sglang_omni.scheduling import bootstrap as scheduling_bootstrap
from sglang_omni.scheduling import omni_scheduler as omni_scheduler_module
from sglang_omni.scheduling.message import (
    IncomingMessage,
    OutgoingMessage,
    put_messages,
)
from sglang_omni.scheduling.omni_scheduler import (
    DecodeBatchState,
    OmniScheduler,
    PendingDecode,
)
from sglang_omni.scheduling.pd_scheduler import OmniPrefillScheduler
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
from sglang_omni.scheduling.sglang_backend.batch_result_processor import (
    OmniBatchResultProcessor,
)
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.scheduling.stage_cache import StageOutputCache
from sglang_omni.scheduling.threaded_simple_scheduler import ThreadedSimpleScheduler
from sglang_omni.scheduling.tp_broadcast import shared_tensor_pointers
from sglang_omni.scheduling.types import (
    DeferredResult,
    ModelRunnerOutput,
    PreparedResult,
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)
from sglang_omni.serve.openai_errors import is_bad_request_error
from sglang_omni.speculative import min_p_dflash as min_p_dflash_module
from sglang_omni.speculative.dflash_draft import ReducedVocabularyDFlashWorker
from sglang_omni.vendor.sglang.batch_result_processor import release_then_stream
from tests.unit_test.fixtures.pipeline_fakes import DenseModelConfig
from tests.unit_test.fixtures.tiny_speculative_session import run_tiny_engine
from tests.unit_test.pipeline.helpers import run_scheduler


class SchedulerStageMetricsRecorder:
    """Stand-in for the upstream recorder this SGLang build does not ship."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled


@pytest.fixture(autouse=True)
def serving_bag(monkeypatch):
    serving = SimpleNamespace(weight_version=None)
    monkeypatch.setattr(omni_scheduler_module, "get_serving", lambda: serving)
    monkeypatch.setattr(sglang_scheduler_module, "get_serving", lambda: serving)
    monkeypatch.setattr("sglang.srt.managers.utils.get_serving", lambda: serving)
    observability = SimpleNamespace(enable_metrics=False)
    monkeypatch.setattr(
        sglang_scheduler_module, "get_observability", lambda: observability
    )


@pytest.fixture
def published_config():
    with get_context().override_server_args():
        yield


def ingress(*chunks, done: bool = False) -> omni_scheduler_module.PendingStreamIngress:
    entry = omni_scheduler_module.PendingStreamIngress()
    entry.chunks.extend(chunks)
    entry.done = done
    return entry


def req_to_token_pool() -> SimpleNamespace:
    return SimpleNamespace(req_to_token=torch.zeros((2, 4), dtype=torch.int32))


def cpu_pools() -> tuple[ReqToTokenPool, TokenToKVPoolAllocator, UnifiedRadixCache]:
    request_pool = ReqToTokenPool(
        size=2, row_width=128, device="cpu", enable_memory_saver=False
    )
    allocator = TokenToKVPoolAllocator(128, torch.float32, "cpu", None, False)
    tree_cache = UnifiedRadixCache(
        CacheInitParams(
            disable=True,
            req_to_token_pool=request_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            tree_slots=tree_slots_of((ComponentType.FULL,)),
        )
    )
    return request_pool, allocator, tree_cache


def init_sync_request_build_state(scheduler: OmniScheduler) -> None:
    scheduler.enable_overlap = False
    scheduler.inflight_steps = InflightSteps()
    scheduler.request_admission_lock = threading.RLock()
    scheduler.request_build_executor = None
    scheduler.request_build_max_pending = 0
    scheduler.pending_request_builds = {}
    scheduler.pending_request_admissions = {}
    scheduler.backlogged_request_build_payloads = deque()
    scheduler.request_build_max_pending_observed = 0
    scheduler.async_pending = None
    scheduler.enable_priority_scheduling = False
    scheduler.abort_on_priority_when_disabled = False
    scheduler.processed_tokens_counter = 0
    scheduler.enable_lmcache = False
    scheduler.sliding_window_size = None
    scheduler.chunked_prefill_size = None
    if not hasattr(scheduler, "max_queued_requests"):
        scheduler.max_queued_requests = None
    if not hasattr(scheduler, "deferred_request_payloads"):
        scheduler.deferred_request_payloads = {}
    state = vars(scheduler)
    if "page_size" in state and "token_to_kv_pool_allocator" not in state:
        scheduler.token_to_kv_pool_allocator = PagedTokenToKVPoolAllocator(
            scheduler.max_total_num_tokens,
            scheduler.page_size,
            torch.float32,
            "cpu",
            None,
            False,
        )


def init_request_limit_state(scheduler: OmniScheduler) -> None:
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.tree_cache = SimpleNamespace(
        supports_prefix_sharing=lambda: True,
        window_checkpoint_interval=lambda: 0,
        window_reprefill_tail_tokens=lambda req=None: 0,
    )


def init_terminal_output_state(scheduler: OmniScheduler) -> None:
    scheduler.request_admission_lock = threading.RLock()
    scheduler.is_entry_rank = True
    scheduler.model_runner = None
    scheduler.stream_output_builder = None
    scheduler.request_finished_callback = None
    scheduler.completed_request_ids = {}
    scheduler.pending_stream_ingress = {}


def new_stage_payload(request_id: str) -> StagePayload:
    return StagePayload(
        request_id=request_id,
        request=OmniRequest(inputs={}),
        data=None,
    )


@pytest.mark.parametrize(
    ("bypass_generation", "chunk", "reason"),
    [
        (
            True,
            TimedChunk("audio", 0, 20, 0, b"pcm"),
            "generation_bypassed",
        ),
        (
            False,
            TimedChunk("audio", 20, 0, 1, b"", eos=True),
            "finish_input",
        ),
    ],
)
def test_route_session_input_records_authoritative_ar_bypass(
    monkeypatch: pytest.MonkeyPatch,
    bypass_generation: bool,
    chunk: TimedChunk,
    reason: str,
) -> None:
    emit_bypassed = Mock()
    monkeypatch.setattr(
        omni_scheduler_module, "emit_session_stage_bypassed", emit_bypassed
    )
    monkeypatch.setattr(
        omni_scheduler_module,
        "_get_active_stage",
        lambda: "ar-stage",
    )
    identity = SessionIdentity("session-route", 1)
    operation = SessionOperation(
        operation="append",
        session_identity=identity,
        stages=("ar-stage",),
        chunk=chunk,
    )
    payload = StagePayload(
        request_id="request-route",
        request=OmniRequest(
            inputs={}, metadata={SESSION_METADATA_KEY: operation.to_dict()}
        ),
        data=None,
    )
    unit = SimpleNamespace(
        session_identity=identity,
        chunk=chunk,
    )
    eos_payload = StagePayload(
        request_id="request-route",
        request=OmniRequest(inputs={}),
        data={"input_done": True},
    )
    adapter = ARSessionAdapter()
    monkeypatch.setattr(adapter, "finish_input", Mock(return_value=eos_payload))
    bridge = SimpleNamespace(
        continuation_for_append=Mock(return_value=None),
        accept=Mock(return_value=unit),
        prepare_unit=Mock(return_value=bypass_generation),
        complete=Mock(),
        adapter=adapter,
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.session_bridge = bridge
    scheduler.aborted_request_ids = set()
    scheduler.outbox = Queue()

    assert OmniScheduler.route_session_input(scheduler, payload) is False

    assert bridge.complete.call_args.args == (payload.request_id,)
    assert emit_bypassed.call_args.kwargs == {
        "request_id": payload.request_id,
        "session_identity": identity,
        "input_chunk": chunk,
        "reason": reason,
        "stage": "ar-stage",
    }
    message = scheduler.outbox.get_nowait()
    assert (message.request_id, message.type) == (payload.request_id, "result")
    assert message.data is (payload if bypass_generation else eos_payload)
    assert scheduler.outbox.empty()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("should_run_top_priority_stream", [False, True])
def test_start_runs_the_loop_on_the_top_priority_stream_only_when_asked(
    should_run_top_priority_stream: bool,
) -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.enable_async_decode = False
    scheduler.enable_overlap = False
    scheduler.should_run_top_priority_stream = should_run_top_priority_stream
    scheduler.device_module = torch.get_device_module("cuda")
    scheduler.prefill_start_done = set()
    scheduler.request_build_executor = None
    scheduler.request_admission_lock = threading.RLock()
    scheduler.pending_request_admissions = {}
    scheduler.shutdown_lock = threading.Lock()
    scheduler.shutdown_callback = None
    scheduler.async_d2h_worker = None
    outer_stream = torch.cuda.current_stream()
    loop_streams: list[torch.cuda.Stream] = []

    def run_loop() -> None:
        loop_streams.append(torch.cuda.current_stream())
        raise RuntimeError("scheduler loop failed")

    scheduler.event_loop_normal = run_loop
    with pytest.raises(RuntimeError, match="scheduler loop failed"):
        scheduler.start()

    if should_run_top_priority_stream:
        assert loop_streams[0] != outer_stream
        assert loop_streams[0].priority == torch.cuda.Stream.priority_range()[1]
    else:
        assert loop_streams == [outer_stream]
    assert torch.cuda.current_stream() == outer_stream


def test_shutdown_resources_stops_the_borrowed_d2h_copy_worker_once() -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.shutdown_lock = threading.Lock()
    calls: list[str] = []
    scheduler.shutdown_callback = lambda: calls.append("callback")
    scheduler.async_d2h_worker = SimpleNamespace(
        shutdown=lambda: calls.append("worker")
    )

    scheduler.shutdown_resources()
    scheduler.shutdown_resources()

    assert calls == ["worker", "callback"]
    assert scheduler.async_d2h_worker is None
    assert scheduler.shutdown_callback is None


def test_shutdown_resources_without_a_d2h_copy_worker_runs_only_the_callback() -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.shutdown_lock = threading.Lock()
    calls: list[str] = []
    scheduler.shutdown_callback = lambda: calls.append("callback")
    scheduler.async_d2h_worker = None

    scheduler.shutdown_resources()

    assert calls == ["callback"]


def make_abortable_req(request_id: str, **attributes):
    values = {
        "rid": request_id,
        "to_finish": None,
        "finished_reason": None,
        "is_retracted": False,
        "_omni_terminal_claimed": False,
        "return_logprob": False,
        "grammar": None,
        "beam_group": None,
        "owner_list": None,
        "session": None,
        "cache_request_handle": None,
        "kv": ReqKvInfo(),
        "inflight_steps": 0,
        "prefill_weight_versions": None,
        "_plain_cache_salt": lambda: None,
    }
    values.update(attributes)
    req = SimpleNamespace(**values)
    req.finished = lambda: req.finished_reason is not None
    req.get_mm_token_counts = lambda: (0, 0, 0)
    req.release_mm_inputs_on_abort = lambda: None

    def update_finish_state() -> None:
        if req.finished() or req.to_finish is None:
            return
        req.finished_reason = req.to_finish
        req.to_finish = None

    def finish_outside_step(reason) -> None:
        req.finished_reason = reason

    req.update_finish_state = update_finish_state
    req.finish_outside_step = finish_outside_step
    return req


def bind_step_launch(scheduler: OmniScheduler) -> None:
    """Give a scheduler double what the borrowed step launch reads."""
    scheduler.metrics_reporter = SimpleNamespace(
        record_scheduler_active=lambda now_ns: None
    )
    scheduler.scripted_scheduler_hook = None
    scheduler.profiler_manager = SimpleNamespace(
        _profile_batch_predicate=lambda batch: None  # noqa: leading-underscore  # upstream name
    )
    scheduler.invariant_checker = SimpleNamespace(run=lambda phase, batch=None: None)


def skip_sampling_launch_state(scheduler: OmniScheduler) -> None:
    """Let a scheduler double launch batches that hold no sampling rows."""
    scheduler._set_sampling_launch_state = (
        lambda batch: None
    )  # noqa: leading-underscore  # upstream name


def launchable_batch(**fields) -> SimpleNamespace:
    """A batch double that takes a step launch's in-flight count."""
    batch = SimpleNamespace(**fields)
    batch.add_inflight_step = partial(ScheduleBatch.add_inflight_step, batch)
    batch.drop_inflight_step = partial(ScheduleBatch.drop_inflight_step, batch)
    return batch


def bind_request_retirer(
    scheduler: OmniScheduler,
    *,
    beam_coordinator: SimpleNamespace | None = None,
    sends_abort_output: bool = False,
) -> None:
    """Give a scheduler double the retirer production builds; with sends_abort_output it reports aborts through the double's own channel."""
    if sends_abort_output:
        scheduler.output_streamer = SimpleNamespace(
            release_detokenize_state=lambda req: None
        )
        send_abort_output = scheduler.send_abort_output
    else:

        def send_abort_output(abort_req: AbortReq, req: Req) -> None:
            return None

    scheduler.request_retirer = RequestRetirer(
        tree_cache=scheduler.tree_cache,
        beam_coordinator=beam_coordinator
        or SimpleNamespace(retire_group=lambda req: None),
        hisparse_coordinator=None,
        uocr_runtime=None,
        sampling_params_pool=SimpleNamespace(release=lambda req: None),
        send_abort_output=send_abort_output,
        stream_output=lambda reqs, return_logprob: None,
    )


def bind_queueing(scheduler: OmniScheduler) -> None:
    """Give a scheduler double what the borrowed queueing of a request reads."""
    scheduler.invariant_checker = Mock()
    scheduler.enable_unified_cache_external_linker = False
    scheduler.uocr_runtime = None


@pytest.mark.parametrize(
    ("tp_size", "is_entry_rank", "pending_queue"),
    [
        (1, True, "pending_request_builds"),
        (1, True, "pending_request_admissions"),
        (2, True, "pending_request_builds"),
        (2, True, "pending_request_admissions"),
        (2, False, "pending_request_builds"),
    ],
)
def test_scheduler_idle_sleep_yields_to_pending_request_builds(
    monkeypatch, tp_size, is_entry_rank, pending_queue
) -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.tp_size = tp_size
    scheduler.is_entry_rank = is_entry_rank
    scheduler.inbox = Mock()
    scheduler.inbox.get.side_effect = Empty
    scheduler.request_admission_lock = threading.RLock()
    scheduler.pending_request_builds = {}
    scheduler.pending_request_admissions = {}
    sleep_calls: list[float] = []
    monkeypatch.setattr(omni_scheduler_module.time, "sleep", sleep_calls.append)

    scheduler.sleep_during_idle()
    follower = tp_size > 1 and not is_entry_rank
    if follower:
        scheduler.inbox.get.assert_not_called()
        assert sleep_calls == [0.001]
    else:
        scheduler.inbox.get.assert_called_once_with(
            timeout=omni_scheduler_module._IDLE_WAIT_S  # noqa: leading-underscore  # production name
        )
        assert scheduler.idle_wait_message is None
        assert sleep_calls == []

    scheduler.inbox.get.reset_mock()
    getattr(scheduler, pending_queue)["req"] = object()
    scheduler.sleep_during_idle()

    scheduler.inbox.get.assert_not_called()
    assert sleep_calls == ([0.001, 0.0001] if follower else [0.0001])


@pytest.mark.usefixtures("published_config")
@pytest.mark.parametrize(
    (
        "previous_running_requests",
        "previous_queued_requests",
        "previous_tokens_per_second",
        "previous_decode_sequence_tokens",
        "pending_work",
    ),
    [
        pytest.param(1, 1, 12.5, 270, None, id="drained"),
        pytest.param(0, 1, 0.0, 0, None, id="queue-only"),
        pytest.param(0, 0, 12.5, 0, None, id="throughput-only"),
        pytest.param(0, 0, 0.0, 270, None, id="sequence-length-only"),
        pytest.param(1, 0, 12.5, 270, "decode", id="pending-decode"),
        pytest.param(1, 0, 12.5, 270, "pd_lease", id="released-kv-lease"),
    ],
)
def test_idle_scheduler_refreshes_drained_request_metrics(
    previous_running_requests: int,
    previous_queued_requests: int,
    previous_tokens_per_second: float,
    previous_decode_sequence_tokens: int,
    pending_work: Literal["decode", "pd_lease"] | None,
) -> None:
    """Refresh request and pool gauges after pending work drains."""
    scheduler_class = (
        OmniPrefillScheduler if pending_work == "pd_lease" else OmniScheduler
    )
    scheduler = object.__new__(scheduler_class)
    init_sync_request_build_state(scheduler)
    scheduler.running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.max_running_requests = 1
    scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.early_request_builds = False
    scheduler.decode_batch_states = None
    scheduler.previous_pending_decode = None
    scheduler.enable_fpm = False
    scheduler.enable_hierarchical_cache = False
    scheduler.enable_unified_cache_external_linker = False
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.request_receiver = SimpleNamespace(has_pending=lambda: False)
    scheduler.uocr_runtime = None
    scheduler.grammar_manager = omni_scheduler_module.NoOpGrammarManager()
    scheduler.request_lists = lambda: {
        ListKind.WAITING: scheduler.waiting_queue,
        ListKind.GRAMMAR: scheduler.grammar_manager.grammar_queue,
        ListKind.CHUNKED: scheduler.chunked_reqs,
    }
    scheduler.kv_events_publisher = SimpleNamespace(emit_kv_metrics=lambda: None)
    scheduler.pool_stats_observer = Mock(
        streaming_session_count=Mock(return_value=0),
        session_held_tokens=Mock(return_value=0),
    )
    scheduler.new_token_ratio_tracker = Mock()
    scheduler.idle_sleeper = None
    lease = None
    if pending_work == "decode":
        scheduler.async_pending = SimpleNamespace(
            batch=ScheduleBatch(
                reqs=[make_abortable_req("pending-decode")], batch_is_full=False
            )
        )
    elif pending_work == "pd_lease":
        scheduler.pd_due_releases = SimpleQueue()
        scheduler.pd_outstanding_releases = set()
        scheduler.request_retirer = Mock()
        lease = scheduler.lease_pd_kv(make_abortable_req("pending-release"))

        def update_pool_stats(stats: SchedulerStats) -> None:
            has_retained_tokens = bool(scheduler.pd_outstanding_releases)
            stats.num_used_tokens = 8 if has_retained_tokens else 0
            stats.token_usage = 0.25 if has_retained_tokens else 0.0

        scheduler.pool_stats_observer.get_pool_stats.return_value = SimpleNamespace(
            update_scheduler_stats=update_pool_stats
        )

    published_metrics: list[tuple[int, int, float, int, int, float]] = []

    def record_metrics(stats: SchedulerStats) -> None:
        published_metrics.append(
            (
                stats.num_running_reqs.total,
                stats.num_queue_reqs.total,
                stats.gen_throughput,
                stats.decode_sum_seq_lens,
                stats.num_used_tokens,
                stats.token_usage,
            )
        )

    metrics_collector = Mock(
        last_log_time=time.perf_counter(),
        log_stats=Mock(side_effect=record_metrics),
    )
    metrics_reporter = object.__new__(SchedulerMetricsReporter)
    metrics_reporter.scheduler = scheduler
    metrics_reporter.current_scheduler_metrics_enabled = True
    metrics_reporter.scheduler_status_logger = None
    metrics_reporter.metrics_collector = metrics_collector
    metrics_reporter.last_gen_throughput = previous_tokens_per_second
    metrics_reporter.stats = SchedulerStats(
        num_running_reqs=QueueCount(total=previous_running_requests),
        num_queue_reqs=QueueCount(total=previous_queued_requests),
        gen_throughput=previous_tokens_per_second,
        decode_sum_seq_lens=previous_decode_sequence_tokens,
    )
    scheduler.metrics_reporter = metrics_reporter

    scheduler.self_check_during_idle()

    stats = metrics_reporter.stats
    if pending_work == "decode":
        assert published_metrics == []
        assert stats.num_running_reqs.total == previous_running_requests
        assert stats.gen_throughput == previous_tokens_per_second
        assert stats.decode_sum_seq_lens == previous_decode_sequence_tokens
        return

    if lease is not None:
        lease.release()
        scheduler.drain_due_releases()
        scheduler.self_check_during_idle()

    assert published_metrics == [(0, 0, 0.0, 0, 0, 0.0)]
    assert metrics_reporter.last_gen_throughput == 0.0

    scheduler.self_check_during_idle()
    assert published_metrics == [(0, 0, 0.0, 0, 0, 0.0)]


@pytest.mark.parametrize("loop_name", ["event_loop_normal", "event_loop_async_decode"])
def test_event_loops_run_without_autograd(loop_name: str) -> None:
    class StopLoop(Exception):
        pass

    scheduler = object.__new__(OmniScheduler)
    scheduler.enable_overlap = False
    scheduler.running = True
    grad_modes: list[bool] = []

    def process_admin_requests() -> None:
        grad_modes.append(torch.is_grad_enabled())
        raise StopLoop

    scheduler.process_admin_requests = process_admin_requests
    with pytest.raises(StopLoop):
        getattr(scheduler, loop_name)()

    assert grad_modes == [False]
    assert torch.is_grad_enabled()


@pytest.mark.parametrize("loop_name", ["event_loop_normal", "event_loop_async_decode"])
def test_event_loops_release_synchronous_result_before_idle(loop_name: str) -> None:
    """The last synchronous step kept its reporting tokens alive while the scheduler waited."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.running = True
    scheduler.pause_state = PauseState()
    scheduler.enable_overlap = False
    scheduler.async_pending = None
    scheduler.async_prefill = False
    scheduler.model_runner = None
    scheduler.process_admin_requests = lambda: None
    scheduler.drain_ready_requests = lambda: None
    scheduler.self_check_during_idle = lambda: None
    scheduler.self_check_during_busy = lambda: None
    request = multimodal_prefill_request("release", [1])
    prefill = ScheduleBatch(reqs=[request], forward_mode=ForwardMode.EXTEND)
    scheduler.get_next_batch_to_run = iter([prefill, None]).__next__
    scheduler.run_batch = lambda batch: scheduler.make_batch_result(
        ModelRunnerOutput(outputs={}, next_token_ids=torch.tensor([7]))
    )
    consumed_tokens: list[weakref.ReferenceType[torch.Tensor]] = []

    def consume(batch: ScheduleBatch, result: GenerationBatchResult) -> None:
        assert batch is prefill
        assert result.next_token_ids.item() == 7
        consumed_tokens.append(weakref.ref(result.next_token_ids))

    def idle() -> None:
        assert len(consumed_tokens) == 1
        assert consumed_tokens[0]() is None
        scheduler.running = False

    scheduler.process_batch_result = consume
    scheduler.sleep_during_idle = idle
    getattr(scheduler, loop_name)()


def test_normal_event_loop_uses_request_build_aware_idle_sleep(monkeypatch) -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.running = True
    scheduler.pause_state = PauseState()
    scheduler.request_admission_lock = threading.RLock()
    scheduler.pending_request_builds = {"req": object()}
    scheduler.pending_request_admissions = {}
    scheduler.process_admin_requests = lambda: None
    scheduler.recv_requests = lambda: []
    scheduler.take_deferred_request_payloads = lambda: []
    scheduler.process_input_requests = lambda requests: None
    scheduler.self_check_during_idle = lambda: None
    scheduler.self_check_during_busy = lambda: None

    def get_next_batch_to_run():
        scheduler.running = False
        return None

    scheduler.get_next_batch_to_run = get_next_batch_to_run
    sleep_calls: list[float] = []
    monkeypatch.setattr(omni_scheduler_module.time, "sleep", sleep_calls.append)

    scheduler.event_loop_normal()

    assert sleep_calls == [0.0001]


def test_simple_scheduler_batch_and_error_contracts() -> None:
    """Preserves batched success output and per-request batch failure emission."""
    good = SimpleScheduler(
        lambda payload: payload,
        batch_compute_fn=lambda payloads: [payload.upper() for payload in payloads],
        max_batch_size=2,
        max_batch_wait_ms=10,
    )
    outputs = run_scheduler(
        good,
        [
            IncomingMessage("req-1", "new_request", "a"),
            IncomingMessage("req-2", "new_request", "b"),
        ],
        output_count=2,
    )
    assert {out.data for out in outputs} == {"A", "B"}

    bad = SimpleScheduler(
        lambda payload: payload,
        batch_compute_fn=lambda payloads: ["only-one"],
        max_batch_size=2,
        max_batch_wait_ms=10,
    )
    outputs = run_scheduler(
        bad,
        [
            IncomingMessage("req-1", "new_request", "a"),
            IncomingMessage("req-2", "new_request", "b"),
        ],
        output_count=2,
    )
    assert {out.request_id for out in outputs} == {"req-1", "req-2"}
    assert all(
        out.type == "error" and isinstance(out.data, ValueError) for out in outputs
    )


def test_simple_scheduler_arrival_hook_sees_only_new_requests() -> None:
    arrived_payloads: list[str] = []
    scheduler = SimpleScheduler(
        lambda payload: payload, request_arrival_hook=arrived_payloads.append
    )
    scheduler.enqueue(IncomingMessage("req-1", "new_request", "payload"))
    scheduler.enqueue(IncomingMessage("req-1", "stream_chunk", "chunk"))
    assert arrived_payloads == ["payload"]
    assert [scheduler.inbox.get_nowait().type for _ in range(2)] == [
        "new_request",
        "stream_chunk",
    ]


def test_threaded_simple_scheduler_runs_requests_concurrently() -> None:
    """Covers concurrent worker execution before result emission."""
    started: list[str] = []
    lock = threading.Lock()
    both_started = threading.Event()
    release = threading.Event()

    def compute(payload: str) -> str:
        with lock:
            started.append(payload)
            if len(started) == 2:
                both_started.set()
        assert release.wait(timeout=2.0)
        return payload

    def wait_for_both_started() -> None:
        try:
            assert both_started.wait(timeout=2.0)
        finally:
            release.set()

    outputs = run_scheduler(
        ThreadedSimpleScheduler(compute, max_concurrency=2),
        [
            IncomingMessage("req-1", "new_request", "one"),
            IncomingMessage("req-2", "new_request", "two"),
        ],
        output_count=2,
        before_collect=wait_for_both_started,
    )

    assert {output.request_id for output in outputs} == {"req-1", "req-2"}
    assert {output.data for output in outputs} == {"one", "two"}


def test_threaded_simple_scheduler_reports_worker_errors() -> None:
    """Covers worker exception emission as scheduler errors."""

    def compute(payload: str) -> str:
        raise RuntimeError(payload)

    outputs = run_scheduler(
        ThreadedSimpleScheduler(compute, max_concurrency=1),
        [IncomingMessage("req-err", "new_request", "boom")],
        output_count=1,
    )

    assert outputs[0].request_id == "req-err"
    assert outputs[0].type == "error"
    assert isinstance(outputs[0].data, RuntimeError)


def test_take_deferred_request_payloads_is_event_driven() -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.running_batch = None
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.async_pending = None
    scheduler.waiting_queue = []
    scheduler.completed_request_ids = {}
    scheduler.pending_stream_ingress = {}
    payload = object()
    scheduler.deferred_request_payloads = {"req-deferred": payload}
    scheduler.dirty_deferred_request_ids = set()

    assert scheduler.take_deferred_request_payloads() == []
    assert scheduler.deferred_request_payloads == {"req-deferred": payload}
    init_sync_request_build_state(scheduler)
    assert scheduler.active_request_ids() == ["req-deferred"]
    scheduler.max_queued_requests = 1
    assert scheduler.waiting_queue_is_full()

    OmniScheduler.on_stream_chunk(scheduler, "req-deferred", "chunk-1")
    assert scheduler.dirty_deferred_request_ids == {"req-deferred"}
    assert scheduler.take_deferred_request_payloads() == [payload]
    assert not scheduler.waiting_queue_is_full()
    assert scheduler.deferred_request_payloads == {}
    assert scheduler.dirty_deferred_request_ids == set()

    scheduler.deferred_request_payloads["req-deferred"] = payload

    OmniScheduler.on_stream_chunk(scheduler, "req-unknown", "chunk-x")
    assert scheduler.dirty_deferred_request_ids == set()
    assert scheduler.pending_stream_ingress["req-unknown"].chunks == ["chunk-x"]
    assert scheduler.take_deferred_request_payloads() == []

    OmniScheduler.on_stream_done(scheduler, "req-deferred")
    assert scheduler.dirty_deferred_request_ids == {"req-deferred"}
    assert scheduler.take_deferred_request_payloads() == [payload]
    assert scheduler.dirty_deferred_request_ids == set()


def test_tp_deferred_streams_resume_in_a_rank_independent_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Identical stream completions could produce different row orders across TP ranks."""

    class ReverseRequestIds(set[str]):
        def __iter__(self) -> Iterator[str]:
            return iter(sorted(super().__iter__(), reverse=True))

    install_tp_broadcast(monkeypatch)
    ranks = [tp_rank_scheduler(rank, 2, "waiting") for rank in range(2)]
    ranks[0].dirty_deferred_request_ids = ReverseRequestIds()
    request_ids = [f"stream-{index}" for index in range(8)]
    for scheduler in ranks:
        for request_id in request_ids:
            scheduler.deferred_request_payloads[request_id] = new_stage_payload(
                request_id
            )
        scheduler.deferred_request_payloads["idle"] = new_stage_payload("idle")
    for request_id in reversed(request_ids):
        ranks[0].inbox.put(IncomingMessage(request_id, "stream_done"))

    for scheduler in ranks:
        assert scheduler.recv_requests() == []
        ready = scheduler.take_deferred_request_payloads()
        assert [payload.request_id for payload in ready] == request_ids
        assert list(scheduler.deferred_request_payloads) == ["idle"]


def test_omni_scheduler_run_batch_failure_emits_error_and_aborts(monkeypatch) -> None:
    """Forward failures are owned by the scheduler, not model executors."""
    release_calls: list[tuple[str, object, bool]] = []
    tree_cache = object()
    model_path_events: list[tuple[str, str, str | None]] = []
    monkeypatch.setattr(
        omni_scheduler_module,
        "_emit_model_path_start",
        lambda rid: model_path_events.append(("start", rid, None)),
    )
    monkeypatch.setattr(
        omni_scheduler_module,
        "_emit_model_path_end",
        lambda rid, *, status: model_path_events.append(("end", rid, status)),
    )

    def release_kv_cache(req, cache, *, checkpoint) -> None:
        skip_insert = getattr(req, "skip_radix_cache_insert", False)
        release_calls.append((req.rid, cache, skip_insert))
        if len(release_calls) == 1:
            # note (Richard Wang): the coordinator's abort echo can land mid release
            scheduler.abort(req.rid)

    monkeypatch.setattr(request_retirer_module, "release_kv_cache", release_kv_cache)

    class BoomModelRunner:
        def execute(self, sched_output):
            assert [req.request_id for req in sched_output.requests] == [
                "req-1",
                "req-2",
            ]
            raise RuntimeError("cuda out of memory")

    scheduler = object.__new__(OmniScheduler)
    scheduler.model_runner = BoomModelRunner()
    scheduler.stream_output_builder = None
    scheduler.outbox = Queue()
    scheduler.inbox = Queue()
    scheduler.is_entry_rank = True
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.pending_stream_ingress = {
        "req-1": ingress("stale"),
        "req-2": ingress(done=True),
    }
    scheduler.deferred_request_payloads = {"req-1": object()}
    scheduler.dirty_deferred_request_ids = {"req-1"}
    scheduler.abort_callback = None
    scheduler.tree_cache = tree_cache
    bind_request_retirer(scheduler)
    scheduler.waiting_queue = []
    scheduler.last_batch = None
    scheduler.forward_ct = 0
    scheduler._sched_idled = False  # noqa: leading-underscore  # production name
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()

    bind_step_launch(scheduler)
    skip_sampling_launch_state(scheduler)
    batch = launchable_batch(
        forward_mode=ForwardMode.DECODE,
        reqs=[
            make_abortable_req(
                "req-1",
                omni_data=SimpleNamespace(),
                kv=ReqKvInfo(req_pool_idx=1),
            ),
            make_abortable_req(
                "req-2",
                omni_data=SimpleNamespace(),
                kv=ReqKvInfo(req_pool_idx=2),
            ),
        ],
        batch_is_full=True,
        is_prefill_only=True,
        is_extend_in_batch=False,
        extend_num_tokens=None,
        spec_algorithm=SpeculativeAlgorithm.NONE,
    )
    failed_reqs = list(batch.reqs)
    for req in failed_reqs:
        req.omni_data.req = req
    scheduler.running_batch = batch
    scheduler.cur_batch = batch
    scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    move([failed_reqs[1]], scheduler.chunked_reqs)
    init_sync_request_build_state(scheduler)

    result = scheduler.run_batch(batch)

    assert (
        result is omni_scheduler_module._FAILED_BATCH_RESULT
    )  # noqa: leading-underscore  # production name
    outputs = [scheduler.outbox.get_nowait(), scheduler.outbox.get_nowait()]
    assert {output.request_id for output in outputs} == {"req-1", "req-2"}
    assert all(output.type == "error" for output in outputs)
    assert all(isinstance(output.data, RuntimeError) for output in outputs)
    assert all("cuda out of memory" in str(output.data) for output in outputs)
    assert scheduler.aborted_request_ids == {"req-1", "req-2"}
    assert batch.reqs == failed_reqs
    assert all(req.finished() for req in failed_reqs)
    assert all(req.omni_data is None for req in failed_reqs)
    assert all(req.inflight_steps == 0 for req in failed_reqs)
    assert release_calls == [("req-1", tree_cache, True), ("req-2", tree_cache, True)]
    assert scheduler.chunked_req is None
    assert scheduler.pending_stream_ingress == {}
    assert scheduler.deferred_request_payloads == {}
    assert scheduler.dirty_deferred_request_ids == set()
    assert model_path_events == [
        ("start", "req-1", None),
        ("start", "req-2", None),
        ("end", "req-1", "error"),
        ("end", "req-2", "error"),
    ]


def test_upstream_queue_limit_abort_is_translated_to_omni_output() -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.is_entry_rank = True
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.enable_priority_scheduling = False
    scheduler.abort_on_priority_when_disabled = False
    scheduler.rust_server = None
    scheduler.max_queued_requests = 0
    scheduler.waiting_queue = []
    scheduler.enable_hicache_storage = False
    scheduler.enable_lmcache = False
    scheduler.enable_hierarchical_cache = False
    cache_finishes: list[tuple[CacheRequestHandle, CacheRequestOutcome]] = []
    scheduler.tree_cache = SimpleNamespace(
        finish=lambda handle, outcome: cache_finishes.append((handle, outcome))
    )
    aborts: list[tuple[str, bool]] = []
    scheduler.abort = lambda rid, *, defer_running_cleanup=True: aborts.append(
        (rid, defer_running_cleanup)
    )
    scheduler.send_to_detokenizer = omni_scheduler_module.NoOpSender()
    scheduler.ipc_channels = omni_scheduler_module.OmniIpcChannels(scheduler)
    bind_queueing(scheduler)
    bind_request_retirer(scheduler, sends_abort_output=True)
    trace_aborts: list[dict] = []
    req = make_abortable_req(
        "req-over-limit",
        cache_request_handle=CacheRequestHandle(rid="req-over-limit", attempt_id=0),
        priority=None,
        weight_version_events=[],
        output_ids=[],
        time_stats=SimpleNamespace(
            trace_ctx=SimpleNamespace(
                abort=lambda *, abort_info: trace_aborts.append(abort_info)
            ),
        ),
    )

    omni_scheduler_module._Upstream._add_request_to_queue(
        scheduler, req
    )  # noqa: leading-underscore  # production name

    output = scheduler.outbox.get_nowait()
    assert output.request_id == req.rid
    assert output.type == "error"
    assert "queue is full" in str(output.data)
    assert aborts == [(req.rid, False)]
    assert trace_aborts == [{"reason": "The request queue is full."}]
    assert scheduler.waiting_queue == []
    assert cache_finishes == [(req.cache_request_handle, CacheRequestOutcome.ABORT)]


def requeue_scheduler() -> OmniScheduler:
    scheduler = object.__new__(OmniScheduler)
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.enable_priority_scheduling = False
    scheduler.abort_on_priority_when_disabled = False
    scheduler.rust_server = None
    scheduler.max_queued_requests = None
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.enable_hicache_storage = False
    scheduler.enable_lmcache = False
    scheduler.enable_hierarchical_cache = False
    scheduler.processed_tokens_counter = 0
    bind_queueing(scheduler)
    return scheduler


def history_request(
    *, is_retracted: bool, snapshots: list[torch.Tensor], row: int
) -> SimpleNamespace:
    data = SGLangARRequestData()
    data.decode_input_embeds = [snapshot[row] for snapshot in snapshots]
    return SimpleNamespace(
        rid=f"req-{row}",
        priority=None,
        is_retracted=is_retracted,
        omni_data=data,
        time_stats=SimpleNamespace(set_wait_queue_entry_time=lambda: None),
        owner_list=None,
    )


@pytest.mark.parametrize("requeue_kwargs", [{"is_retracted": True}, {}])
def test_retracted_request_history_gets_its_own_storage_before_requeue(
    requeue_kwargs: dict,
) -> None:
    snapshots = [
        torch.arange(8, dtype=torch.float32).reshape(4, 2) + 10 * step
        for step in range(3)
    ]
    snapshot_storages = {
        snapshot.untyped_storage().data_ptr() for snapshot in snapshots
    }
    retracted = history_request(is_retracted=True, snapshots=snapshots, row=1)
    fresh = history_request(is_retracted=False, snapshots=snapshots, row=2)
    expected = torch.stack([snapshot[1] for snapshot in snapshots])
    retracted_request_ids: list[str] = []
    scheduler = requeue_scheduler()
    scheduler.model_runner = SimpleNamespace(
        on_request_retracted=retracted_request_ids.append
    )

    OmniScheduler._add_request_to_queue(
        scheduler, retracted, **requeue_kwargs
    )  # noqa: leading-underscore  # production name
    OmniScheduler._add_request_to_queue(
        scheduler, fresh
    )  # noqa: leading-underscore  # production name

    assert list(scheduler.waiting_queue) == [retracted, fresh]
    assert retracted_request_ids == [retracted.rid]
    history = retracted.omni_data.decode_input_embeds
    assert torch.equal(torch.stack(history), expected)
    storages = {row.untyped_storage().data_ptr() for row in history}
    assert len(storages) == 1
    assert storages.isdisjoint(snapshot_storages)
    assert (
        history[0].untyped_storage().nbytes()
        == expected.numel() * expected.element_size()
    )
    fresh_storages = [
        row.untyped_storage().data_ptr() for row in fresh.omni_data.decode_input_embeds
    ]
    assert fresh_storages == [
        snapshot.untyped_storage().data_ptr() for snapshot in snapshots
    ]


def test_retracted_request_without_history_is_requeued_untouched() -> None:
    scheduler = requeue_scheduler()
    retracted = history_request(is_retracted=True, snapshots=[], row=0)

    OmniScheduler._add_request_to_queue(
        scheduler, retracted, is_retracted=True
    )  # noqa: leading-underscore  # production name

    assert list(scheduler.waiting_queue) == [retracted]
    assert retracted.omni_data.decode_input_embeds == []


@pytest.mark.parametrize(
    "module_name, class_name",
    [
        ("sglang_omni.models.moss_tts.request_builders", "MossTTSSGLangRequestData"),
        (
            "sglang_omni.models.moss_tts_local.request_builders",
            "MossTTSLocalSGLangRequestData",
        ),
    ],
)
def test_retracted_request_with_model_owned_data_is_requeued(
    module_name: str, class_name: str
) -> None:
    data_cls = getattr(importlib.import_module(module_name), class_name)
    scheduler = requeue_scheduler()
    retracted = SimpleNamespace(
        rid="req-model-owned",
        priority=None,
        is_retracted=True,
        omni_data=data_cls(),
        time_stats=SimpleNamespace(set_wait_queue_entry_time=lambda: None),
        owner_list=None,
    )

    OmniScheduler._add_request_to_queue(
        scheduler, retracted, is_retracted=True
    )  # noqa: leading-underscore  # production name

    assert list(scheduler.waiting_queue) == [retracted]
    assert retracted.omni_data.decode_input_embeds == []
    assert retracted.omni_data.prefill_input_embeds is None


def retractable_request(
    request_id: str, *, is_finished: bool = False
) -> SimpleNamespace:
    return SimpleNamespace(
        rid=request_id,
        priority=None,
        is_retracted=False,
        omni_data=SGLangARRequestData(),
        time_stats=SimpleNamespace(set_wait_queue_entry_time=lambda: None),
        finished=lambda: is_finished,
        beam_group=None,
        owner_list=None,
    )


@dataclass
class RunningBatchStub:
    """The ScheduleBatch surface a retract reads, its pools included."""

    reqs: list[SimpleNamespace]
    req_to_token_pool: Mock
    token_to_kv_pool_allocator: Mock
    tree_cache: Mock
    batch_is_full: bool = True
    hisparse_coordinator: None = None
    forward_mode: ForwardMode = ForwardMode.DECODE
    beam_tail: None = None

    def is_empty(self) -> bool:
        return not self.reqs

    def filter_batch(self) -> None:
        self.reqs = [request for request in self.reqs if not request.finished()]


def retract_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    *,
    running_requests: list[SimpleNamespace],
    last_batch: SimpleNamespace | None,
    chunked_request: SimpleNamespace | None,
) -> tuple[OmniScheduler, list[list[SimpleNamespace]]]:
    """A scheduler whose retract_all records each released batch instead of freeing."""
    released_batches: list[list[SimpleNamespace]] = []
    scheduler = requeue_scheduler()

    def record_retract(
        *,
        reqs: list[SimpleNamespace],
        request_retirer: RequestRetirer,
    ) -> list[SimpleNamespace]:
        assert request_retirer is scheduler.request_retirer
        released_batches.append(list(reqs))
        return []

    monkeypatch.setattr(omni_scheduler_module, "retract_all", record_retract)
    scheduler.req_to_token_pool = Mock()
    scheduler.token_to_kv_pool_allocator = Mock()
    scheduler.tree_cache = Mock()
    bind_request_retirer(scheduler)
    scheduler.hisparse_coordinator = None
    scheduler.async_pending = None
    scheduler.inflight_steps = InflightSteps()
    scheduler.running_batch = RunningBatchStub(
        reqs=running_requests,
        req_to_token_pool=scheduler.req_to_token_pool,
        token_to_kv_pool_allocator=scheduler.token_to_kv_pool_allocator,
        tree_cache=scheduler.tree_cache,
    )
    scheduler.last_batch = last_batch
    scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    if chunked_request is not None:
        move([chunked_request], scheduler.chunked_reqs)
    else:
        pass
    return scheduler, released_batches


def test_retract_releases_a_request_cut_between_its_extends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Between its two extends, a chunked request is only in last_batch and chunked_req."""
    chunked_request = retractable_request("chunked")
    scheduler, released_batches = retract_scheduler(
        monkeypatch,
        running_requests=[],
        last_batch=SimpleNamespace(
            reqs=[chunked_request], forward_mode=ForwardMode.EXTEND
        ),
        chunked_request=chunked_request,
    )

    assert OmniScheduler.retract_running_requests(scheduler) == 1

    assert released_batches == [[chunked_request]]
    assert list(scheduler.waiting_queue) == [chunked_request]
    assert scheduler.last_batch is None
    assert scheduler.chunked_req is None


def test_retract_releases_and_requeues_each_unfinished_request_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoding_request = retractable_request("decoding")
    finished_request = retractable_request("finished", is_finished=True)
    prefilled_request = retractable_request("prefilled")
    chunked_request = retractable_request("chunked")
    scheduler, released_batches = retract_scheduler(
        monkeypatch,
        running_requests=[decoding_request, finished_request],
        last_batch=SimpleNamespace(
            reqs=[prefilled_request, chunked_request], forward_mode=ForwardMode.EXTEND
        ),
        chunked_request=chunked_request,
    )

    assert OmniScheduler.retract_running_requests(scheduler) == 3

    retracted_requests = [decoding_request, prefilled_request, chunked_request]
    assert released_batches == [retracted_requests]
    assert list(scheduler.waiting_queue) == retracted_requests
    assert scheduler.running_batch.reqs == []
    assert not scheduler.running_batch.batch_is_full
    assert scheduler.last_batch is None
    assert scheduler.chunked_req is None


def test_retract_pause_ends_beam_requests_and_requeues_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A beam group cannot be requeued, so a retracting pause ends it as an admin drop."""
    greedy_request = retractable_request("greedy")
    beam_request = retractable_request("beam")
    beam_request.beam_group = SimpleNamespace()
    scheduler, released_batches = retract_scheduler(
        monkeypatch,
        running_requests=[greedy_request, beam_request],
        last_batch=None,
        chunked_request=None,
    )
    aborted: list[tuple[str, bool]] = []
    errors: list[tuple[str, Exception]] = []
    stripped: list[RunningBatchStub] = []
    scheduler.abort = lambda request_id, *, defer_running_cleanup: aborted.append(
        (request_id, defer_running_cleanup)
    )
    scheduler.emit_request_error = lambda request_id, error: errors.append(
        (request_id, error)
    )
    monkeypatch.setattr(
        omni_scheduler_module, "strip_encoder_beam_tail", stripped.append
    )
    running_batch = scheduler.running_batch

    assert OmniScheduler.retract_running_requests(scheduler) == 1

    assert aborted == [("beam", False)]
    assert [(request_id, type(error)) for request_id, error in errors] == [
        ("beam", AdminDroppedRequestError)
    ]
    assert released_batches == [[greedy_request]]
    assert list(scheduler.waiting_queue) == [greedy_request]
    assert len(stripped) == 1 and stripped[0] is running_batch
    assert running_batch.reqs == []


def test_retract_takes_only_the_running_batch_after_a_decode_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoding_request = retractable_request("decoding")
    scheduler, released_batches = retract_scheduler(
        monkeypatch,
        running_requests=[decoding_request],
        last_batch=None,
        chunked_request=None,
    )
    scheduler.last_batch = scheduler.running_batch

    assert OmniScheduler.retract_running_requests(scheduler) == 1

    assert released_batches == [[decoding_request]]
    assert list(scheduler.waiting_queue) == [decoding_request]
    assert scheduler.last_batch is None


def enqueue_limit_scheduler(monkeypatch):
    events: list[str] = []
    monkeypatch.setattr(
        omni_scheduler_module,
        "_emit_event",
        lambda **kwargs: events.append(kwargs["event_name"]),
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.is_entry_rank = True
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.enable_priority_scheduling = True
    scheduler.schedule_low_priority_values_first = False
    scheduler.abort_on_priority_when_disabled = False
    scheduler.rust_server = None
    scheduler.max_queued_requests = 1
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.enable_hicache_storage = False
    scheduler.enable_lmcache = False
    scheduler.enable_hierarchical_cache = False
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.deferred_request_payloads = {}
    scheduler.pending_stream_ingress = {}
    scheduler.request_admission_lock = threading.RLock()
    scheduler.abort_callback = None
    aborts: list[str] = []
    scheduler.abort = lambda rid, *, defer_running_cleanup=True: aborts.append(rid)
    scheduler.send_to_detokenizer = omni_scheduler_module.NoOpSender()
    scheduler.ipc_channels = omni_scheduler_module.OmniIpcChannels(scheduler)
    scheduler.tree_cache = Mock()
    bind_queueing(scheduler)
    bind_request_retirer(scheduler, sends_abort_output=True)
    scheduler.request_kv_capacity_error = lambda req, **_kwargs: None
    scheduler.initialize_request_stream_state = lambda req_data, payload: None
    scheduler.append_stream_chunk = lambda *args, **kwargs: None
    scheduler.mark_stream_done = lambda *args, **kwargs: None
    return scheduler, events, aborts


def admission_req(rid: str, token_ids: list[int]) -> SimpleNamespace:
    return make_abortable_req(
        rid,
        priority=None,
        weight_version_events=[],
        output_ids=[],
        origin_input_ids=array("q", token_ids),
        origin_input_ids_unpadded=array("q", token_ids),
        time_stats=SchedulerReqTimeStats(),
    )


def test_single_row_request_records_phase_latencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed single-row prefill exports processing and forward latencies."""
    scheduler, _, _ = enqueue_limit_scheduler(monkeypatch)
    registry = CollectorRegistry()
    labels = {"omni_stage": "asr", "moe_ep_rank": "0"}

    class PrivateRegistryCollector(SchedulerMetricsCollector):
        _counter_cls = partial(
            Counter, registry=registry
        )  # noqa: leading-underscore  # SGLang's hook
        _gauge_cls = partial(
            Gauge, registry=registry
        )  # noqa: leading-underscore  # SGLang's hook
        _histogram_cls = partial(
            Histogram, registry=registry
        )  # noqa: leading-underscore  # SGLang's hook
        _summary_cls = partial(
            Summary, registry=registry
        )  # noqa: leading-underscore  # SGLang's hook

    with get_context().override_server_args() as server_args:
        scheduler.metrics_collector = PrivateRegistryCollector(
            labels=labels, server_args=server_args
        )
    payload = StagePayload(
        request_id="asr-request", request=OmniRequest(inputs={}), data={}
    )
    request = Req(
        rid=payload.request_id,
        origin_input_text="",
        origin_input_ids=[1, 2],
        sampling_params=SamplingParams(max_new_tokens=3),
        vocab_size=128,
    )
    request_data = SGLangARRequestData(req=request, enforce_request_limits=False)
    time_stats = request.time_stats
    received_seconds = time_stats.scheduler_recv_time
    with monkeypatch.context() as clock:
        clock.setattr(time, "perf_counter", lambda: received_seconds + 0.001)
        scheduler.enqueue_built_request(payload, False, request_data)
    assert list(scheduler.waiting_queue) == [request]
    time_stats.set_forward_entry_time(received_seconds + 0.003)
    time_stats.set_prefill_finished_time(received_seconds + 0.009)

    assert (
        registry.get_sample_value(
            "sglang:per_stage_req_latency_seconds_count",
            {**labels, "stage": "request_process"},
        )
        == 1
    )
    assert (
        registry.get_sample_value(
            "sglang:per_stage_req_latency_seconds_count",
            {**labels, "stage": "prefill_forward"},
        )
        == 1
    )
    assert registry.get_sample_value(
        "sglang:queue_time_seconds_sum", labels
    ) == pytest.approx(0.002)


def test_enqueue_built_request_honors_max_queued_requests(monkeypatch) -> None:
    scheduler, events, aborts = enqueue_limit_scheduler(monkeypatch)

    first, second = admission_req("req-ok", [1]), admission_req("req-reject", [1])
    for req in (first, second):
        OmniScheduler.enqueue_built_request(
            scheduler,
            SimpleNamespace(request_id=req.rid),
            False,
            SimpleNamespace(req=req, enforce_request_limits=False, beam_search=None),
        )

    assert [req.rid for req in scheduler.waiting_queue] == ["req-ok"]
    assert first.priority is not None
    assert second.priority is not None
    assert events.count("scheduler_queue_enter") == 1
    reject = scheduler.outbox.get_nowait()
    assert reject.request_id == "req-reject"
    assert reject.type == "error"
    assert "queue is full" in str(reject.data)
    assert aborts == ["req-reject"]


def test_single_row_waiting_timeout_without_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-row requests stayed in the queue past their deadline when metrics were disabled."""
    scheduler, _, _ = enqueue_limit_scheduler(monkeypatch)
    scheduler.max_queued_requests = 2
    monkeypatch.setenv("SGLANG_REQ_WAITING_TIMEOUT", "10")
    monkeypatch.setenv("SGLANG_REQ_RUNNING_TIMEOUT", "0")
    for request_id, enqueue_seconds in (("expired", 100.0), ("fresh", 105.0)):
        monkeypatch.setattr(time, "perf_counter", lambda: enqueue_seconds)
        request = Req(
            rid=request_id,
            origin_input_text="",
            origin_input_ids=[1, 2],
            sampling_params=SamplingParams(max_new_tokens=3),
        )
        scheduler.enqueue_built_request(
            StagePayload(request_id, OmniRequest(inputs=None), None),
            False,
            SGLangARRequestData(req=request, enforce_request_limits=False),
        )
    assert [row.rid for row in scheduler.waiting_queue] == ["expired", "fresh"]
    monkeypatch.setattr(time, "perf_counter", lambda: 112.0)
    assert [abort.rid for abort in scheduler.poll_request_timeout_aborts()] == [
        "expired"
    ]


@pytest.mark.parametrize(
    "loop_name",
    ["event_loop_normal", "event_loop_async_decode", "event_loop_spec_overlap"],
)
def test_deferred_stream_keeps_its_queue_slot_when_a_new_request_arrives(
    monkeypatch: pytest.MonkeyPatch, loop_name: str
) -> None:
    """A new arrival displaced a queued stream in the pass that received its final chunk."""
    scheduler, _, aborts = enqueue_limit_scheduler(monkeypatch)
    init_sync_request_build_state(scheduler)
    scheduler.tp_size = 1
    scheduler.inbox = Queue()
    scheduler.idle_wait_message = None
    scheduler.completed_request_ids = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.running_batch = scheduler.cur_batch = scheduler.last_batch = None
    scheduler.is_request_build_ready = (
        lambda payload, *, pending_stream_done: pending_stream_done
    )
    scheduler.request_builder = lambda payload: SGLangARRequestData(
        req=admission_req(payload.request_id, [1]), enforce_request_limits=False
    )
    scheduler.process_input_requests([new_stage_payload("stream")])
    assert scheduler.waiting_queue_is_full()
    scheduler.inbox.put(IncomingMessage("stream", "stream_done"))
    scheduler.inbox.put(IncomingMessage("new", "new_request", new_stage_payload("new")))

    scheduler.running = True
    scheduler.pause_state = PauseState()
    scheduler.process_admin_requests = lambda: None
    scheduler.should_process_last_batch_early = lambda batch: False
    scheduler.prefill_drain_below_batch_size = 1
    scheduler.get_next_batch_to_run = Mock(side_effect=StopIteration)
    with pytest.raises(StopIteration):
        getattr(scheduler, loop_name)()

    assert [request.rid for request in scheduler.waiting_queue] == ["stream"]
    assert aborts == ["new"]
    error = scheduler.outbox.get_nowait()
    assert error.request_id == "new"
    assert isinstance(error.data, QueueFullError)


def test_enqueue_built_request_rejects_a_prompt_without_tokens(monkeypatch) -> None:
    scheduler, events, aborts = enqueue_limit_scheduler(monkeypatch)
    req = admission_req("req-empty", [])

    OmniScheduler.enqueue_built_request(
        scheduler,
        SimpleNamespace(request_id=req.rid),
        False,
        SimpleNamespace(req=req, enforce_request_limits=False, beam_search=None),
    )

    reject = scheduler.outbox.get_nowait()
    assert reject.request_id == "req-empty"
    assert reject.type == "error"
    assert is_bad_request_error(RuntimeError(str(reject.data)))
    assert aborts == ["req-empty"]
    assert list(scheduler.waiting_queue) == []
    assert "scheduler_queue_enter" not in events


@pytest.mark.usefixtures("published_config")
@pytest.mark.parametrize("stage", ["thinker", "talker"])
def test_kv_capacity_error_names_its_stage_and_stays_a_bad_request(
    stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(omni_scheduler_module, "_get_active_stage", lambda: stage)
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(max_total_tokens=None, mem_fraction_static=0.813),
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.draft_worker = None
    scheduler.model_config = SimpleNamespace(context_len=8192)
    scheduler.max_total_num_tokens = 4096
    scheduler.max_req_len = 4096
    scheduler.page_size = 1
    scheduler.token_to_kv_pool_allocator = Mock()
    scheduler.tp_worker = SimpleNamespace(kv_cache_bytes=None)
    request = admission_req("req-long", [1] * 4080)
    request.sampling_params = SimpleNamespace(max_new_tokens=26)

    message = OmniScheduler.request_kv_capacity_error(scheduler, request)

    assert message.startswith(
        f"Request requires more tokens than the {stage} KV cache can hold "
        "(input_tokens=4080, max_new_tokens=26, required_tokens=4105, "
        "kv_capacity=4095)."
    ), "the message names the stage whose KV ran out"
    assert (
        f"{stage}.engine." in message
    ), "the recovery hint qualifies the engine setting with the stage"
    assert is_bad_request_error(
        RuntimeError(message)
    ), "the rejection stays a bad request"


def test_enqueue_built_request_admits_an_empty_session_append_with_history(
    monkeypatch,
) -> None:
    scheduler, _, aborts = enqueue_limit_scheduler(monkeypatch)
    capacity_checks = []
    scheduler.request_kv_capacity_error = lambda req, **kwargs: (
        capacity_checks.append((req, kwargs)) or None
    )
    unit = SimpleNamespace(
        is_enqueued=False,
        is_draft=False,
        is_continuation=False,
        waiting_request_id=None,
    )
    session_request = admission_req("req-append", [1, 2, 3])

    def create_session_request(payload, request_data) -> None:
        request_data.req = session_request

    scheduler.session_bridge = SimpleNamespace(
        sessions={},
        units_by_request_id={"req-append": unit},
        create_session_request=create_session_request,
        check_session_capacity=lambda request_id, request_data: None,
    )

    OmniScheduler.enqueue_built_request(
        scheduler,
        SimpleNamespace(request_id="req-append"),
        False,
        SimpleNamespace(
            req=admission_req("req-append", []),
            enforce_request_limits=False,
            beam_search=None,
        ),
    )

    assert list(scheduler.waiting_queue) == [session_request]
    assert unit.is_enqueued
    assert scheduler.outbox.empty()
    assert aborts == []
    assert capacity_checks == [
        (session_request, {"session_capacity_checked": True, "decode_path": "plain"})
    ]


def test_batch_selection_ends_the_session_unit_the_prefill_budget_refused(
    monkeypatch,
) -> None:
    scheduler, _, aborts = enqueue_limit_scheduler(monkeypatch)
    scheduler.enable_plain_fallback = False
    scheduler.running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
    scheduler.last_batch = None
    scheduler.session_bridge = SimpleNamespace(sessions={}, units_by_request_id={})
    scheduler.waiting_queue = [
        SimpleNamespace(
            rid=request_id,
            omni_data=SimpleNamespace(kv_admission_refused=kv_admission_refused),
        )
        for request_id, kv_admission_refused in [
            ("unit-waiting", False),
            ("unit-refused", True),
        ]
    ]
    monkeypatch.setattr(
        sglang_scheduler_module.Scheduler,
        "get_next_batch_to_run",
        lambda current_scheduler, running_batch, last_batch: NextBatchPlan(
            batch_to_run=None, running_batch=running_batch
        ),
    )

    assert scheduler.get_next_batch_to_run() is None

    reject = scheduler.outbox.get_nowait()
    assert reject.request_id == "unit-refused"
    assert reject.type == "error"
    assert isinstance(reject.data, SessionCapacityExhaustedError)
    assert (
        str(reject.data) == "session_capacity_exhausted: session KV capacity exhausted"
    )
    assert scheduler.outbox.empty(), "the unit still waiting for room is left alone"
    assert aborts == ["unit-refused"]


@pytest.mark.parametrize(
    "capacity_message",
    [
        "session KV capacity exhausted",
        "session request-to-token slots exhausted "
        "(one slot kept for a session that already holds KV)",
    ],
)
def test_enqueue_built_request_reports_a_full_session_capacity_as_overload(
    monkeypatch, capacity_message: str
) -> None:
    scheduler, _, aborts = enqueue_limit_scheduler(monkeypatch)
    released: list[str] = []
    session_request = admission_req("req-append", [1, 2, 3])

    def create_session_request(payload, request_data) -> None:
        request_data.req = session_request

    scheduler.session_bridge = SimpleNamespace(
        sessions={},
        units_by_request_id={
            "req-append": SimpleNamespace(
                is_enqueued=False,
                is_draft=False,
                is_continuation=False,
                waiting_request_id=None,
            )
        },
        create_session_request=create_session_request,
        check_session_capacity=lambda request_id, request_data: capacity_message,
        release_append_unit=released.append,
    )

    OmniScheduler.enqueue_built_request(
        scheduler,
        SimpleNamespace(request_id="req-append"),
        False,
        SimpleNamespace(
            req=admission_req("req-append", []),
            enforce_request_limits=False,
            beam_search=None,
        ),
    )

    reject = scheduler.outbox.get_nowait()
    assert reject.type == "error"
    assert isinstance(reject.data, SessionCapacityExhaustedError)
    assert str(reject.data) == f"session_capacity_exhausted: {capacity_message}"
    assert SessionCapacityExhaustedError.matches(RuntimeError(str(reject.data)))
    assert not ContextExhaustedError.matches(RuntimeError(str(reject.data)))
    assert released == ["req-append"]
    assert aborts == ["req-append"]
    assert list(scheduler.waiting_queue) == []


def test_process_input_requests_rejects_before_build_when_waiting_queue_is_full() -> (
    None
):
    built: list[str] = []
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.is_entry_rank = True
    scheduler.max_queued_requests = 1
    scheduler.waiting_queue = [SimpleNamespace(rid="req-occupant")]
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    init_sync_request_build_state(scheduler)
    aborts: list[str] = []
    scheduler.abort = lambda rid, *, defer_running_cleanup=True: aborts.append(rid)
    scheduler.request_builder = lambda payload: built.append(payload.request_id)

    scheduler.process_input_requests([new_stage_payload("req-new")])

    assert built == []
    assert [req.rid for req in scheduler.waiting_queue] == ["req-occupant"]
    output = scheduler.outbox.get_nowait()
    assert output.request_id == "req-new"
    assert output.type == "error"
    assert str(output.data) == QueueFullError.MESSAGE
    assert isinstance(output.data, QueueFullError)
    assert aborts == ["req-new"]


def staging_scheduler(
    *,
    max_queued_requests: int,
    waiting: bool = False,
    pending: tuple[str, ...] = (),
    admission_pending: tuple[str, ...] = (),
    backlog: tuple[str, ...] = (),
    request_build_max_pending: int = 4,
    backlog_limit: int = 4,
) -> OmniScheduler:
    scheduler = object.__new__(OmniScheduler)
    scheduler.request_admission_lock = threading.RLock()
    scheduler.request_build_executor = object()
    scheduler.request_build_max_pending = request_build_max_pending
    scheduler.request_build_backlog_limit = backlog_limit
    scheduler.pending_request_builds = {
        rid: (object(), False, object()) for rid in pending
    }
    scheduler.pending_request_admissions = {
        rid: (object(), False, object()) for rid in admission_pending
    }
    scheduler.backlogged_request_build_payloads = deque(
        [new_stage_payload(rid) for rid in backlog]
    )
    scheduler.deferred_request_payloads = {}
    scheduler.aborted_request_ids = set()
    scheduler.max_queued_requests = max_queued_requests
    scheduler.waiting_queue = [SimpleNamespace(rid="req-occupant")] if waiting else []
    return scheduler


def stage_ids(payloads) -> list[str]:
    return [payload.request_id for payload in payloads]


@pytest.mark.parametrize(
    "setup, recv, selected, rejected, leftover_backlog",
    [
        pytest.param(
            {
                "max_queued_requests": 1,
                "waiting": True,
                "pending": ("req-busy",),
                "backlog": ("req-backlog",),
                "request_build_max_pending": 1,
                "backlog_limit": 1,
            },
            ["req-new"],
            [],
            ["req-backlog", "req-new"],
            [],
            id="waiting-full-dumps-backlog",
        ),
        pytest.param(
            {"max_queued_requests": 1, "pending": ("req-busy",)},
            ["req-new"],
            [],
            ["req-new"],
            [],
            id="pending-counts-toward-limit",
        ),
        pytest.param(
            {"max_queued_requests": 1, "admission_pending": ("req-busy",)},
            ["req-new"],
            [],
            ["req-new"],
            [],
            id="pending-admission-counts-toward-limit",
        ),
        pytest.param(
            {"max_queued_requests": 1},
            ["req-a", "req-b"],
            ["req-a"],
            ["req-b"],
            [],
            id="does-not-over-select",
        ),
    ],
)
def test_stage_request_build_payloads(
    setup: dict,
    recv: list[str],
    selected: list[str],
    rejected: list[str],
    leftover_backlog: list[str],
) -> None:
    scheduler = staging_scheduler(**setup)
    got_selected, got_rejected = OmniScheduler.stage_request_build_payloads(
        scheduler, [new_stage_payload(rid) for rid in recv]
    )
    assert stage_ids(got_selected) == selected
    assert stage_ids(got_rejected) == rejected
    assert stage_ids(scheduler.backlogged_request_build_payloads) == leftover_backlog


def test_upstream_kv_exhaustion_abort_is_translated_to_omni_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.is_entry_rank = True
    scheduler.enable_hierarchical_cache = False
    scheduler.forward_ct = 1
    scheduler.enable_skip_finishing_decode = False
    scheduler.rust_server = None
    scheduler.server_args = SimpleNamespace()
    scheduler.decode_offload_manager = None
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(available_size=lambda: 0)
    scheduler.tree_cache = Mock()
    scheduler.tree_cache.token_to_kv_pool_allocator.state_slots = None
    scheduler.new_token_ratio_tracker = SimpleNamespace(current=0.5)
    scheduler.metrics_reporter = SimpleNamespace(
        num_retracted_reqs=0,
        enable_metrics=False,
    )
    scheduler.beam_coordinator = SimpleNamespace(retire_group=lambda req: None)
    aborts: list[tuple[str, bool]] = []
    scheduler.abort = lambda rid, *, defer_running_cleanup=True: aborts.append(
        (rid, defer_running_cleanup)
    )
    scheduler.send_to_detokenizer = omni_scheduler_module.NoOpSender()
    scheduler.ipc_channels = omni_scheduler_module.OmniIpcChannels(scheduler)
    bind_request_retirer(
        scheduler, beam_coordinator=scheduler.beam_coordinator, sends_abort_output=True
    )

    req = make_abortable_req(
        "req-kv-exhausted",
        to_finish=omni_scheduler_module.FINISH_ABORT("decode KV exhausted"),
        weight_version_events=[],
        output_ids=[],
    )

    class ExhaustedBatch:
        def __init__(self) -> None:
            self.reqs = [req]
            self.batch_is_full = True

        def batch_size(self) -> int:
            return len(self.reqs)

        def filter_batch(self, *, reqs_to_exclude: set[Req]) -> None:
            assert not reqs_to_exclude

        def is_empty(self) -> bool:
            return not self.reqs

        def check_decode_mem(self) -> bool:
            return False

    def abort_last_request(
        *, batch: ExhaustedBatch, request_retirer: RequestRetirer
    ) -> tuple[list[Req], float, list[SimpleNamespace]]:
        assert request_retirer is scheduler.request_retirer
        batch.reqs = []
        return [], 0.5, [req]

    monkeypatch.setattr(sglang_scheduler_module, "retract_decode", abort_last_request)
    batch = ExhaustedBatch()
    result = omni_scheduler_module._Upstream.update_running_batch(
        scheduler, batch
    )  # noqa: leading-underscore  # production name

    output = scheduler.outbox.get_nowait()
    assert result is batch
    assert output.request_id == req.rid
    assert output.type == "error"
    assert "decode KV exhausted" in str(output.data)
    assert aborts == [(req.rid, False)]
    assert batch.reqs == []


def test_upstream_abort_translation_emits_only_on_entry_rank() -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.is_entry_rank = False
    aborts: list[tuple[str, bool]] = []
    scheduler.abort = lambda rid, *, defer_running_cleanup=True: aborts.append(
        (rid, defer_running_cleanup)
    )
    sender = omni_scheduler_module.UpstreamAbortSender(scheduler)

    sender.send_output(
        AbortReq(
            rid="req-follower",
            finished_reason={"type": "abort", "message": "out of KV"},
        )
    )

    assert scheduler.outbox.empty()
    assert aborts == [("req-follower", False)]


def test_omni_scheduler_custom_runner_stamps_upstream_launch_metadata() -> None:
    """OmniScheduler overrides upstream run_batch, so it must count forwards
    itself; otherwise forward_ct stays 0 and the SGLANG_TEST_RETRACT_INTERVAL
    gate (forward_ct % INTERVAL == 0) fires every step. One forward per
    sync run_batch and per async launch; resolve does no forward.
    """

    class FakeModelRunner:
        def execute(self, sched_output):
            return ModelRunnerOutput(
                outputs={},
                can_run_cuda_graph=False,
                next_token_ids=torch.tensor([1], dtype=torch.int32),
            )

        def execute_launch(self, sched_output):
            return SimpleNamespace()

    scheduler = object.__new__(OmniScheduler)
    scheduler.model_runner = FakeModelRunner()
    scheduler.stream_output_builder = None
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.forward_ct = 0
    scheduler._sched_idled = True  # noqa: leading-underscore  # production name
    scheduler.processed_tokens_counter = 0
    bind_step_launch(scheduler)
    skip_sampling_launch_state(scheduler)

    def batch(extend_num_tokens: int | None, forward_mode: ForwardMode):
        return launchable_batch(
            reqs=[
                SimpleNamespace(
                    rid="r",
                    omni_data=SimpleNamespace(),
                    inflight_steps=0,
                )
            ],
            is_prefill_only=False,
            is_extend_in_batch=False,
            extend_num_tokens=extend_num_tokens,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            forward_mode=forward_mode,
        )

    sync_batch = batch(extend_num_tokens=7, forward_mode=ForwardMode.EXTEND)
    scheduler.run_batch(sync_batch)
    assert scheduler.forward_ct == 1, "sync run_batch must advance forward_ct"
    assert sync_batch.forward_iter == 1
    assert isinstance(sync_batch.launch_ts, float)
    assert sync_batch.after_idle_gap is True
    assert scheduler.processed_tokens_counter == 7
    assert sync_batch.reqs[0].inflight_steps == 1

    async_batch = batch(extend_num_tokens=5, forward_mode=ForwardMode.DECODE)
    scheduler.run_batch_launch(async_batch)
    assert scheduler.forward_ct == 2, "async launch must advance forward_ct"
    assert async_batch.forward_iter == 2
    assert async_batch.launch_ts >= sync_batch.launch_ts
    assert async_batch.after_idle_gap is False
    assert scheduler.processed_tokens_counter == 7
    assert async_batch.reqs[0].inflight_steps == 1


@pytest.mark.usefixtures("published_config")
@pytest.mark.parametrize("lookahead", [False, True])
def test_a_readmitted_request_launches_with_its_whole_output_penalized_once(
    monkeypatch: pytest.MonkeyPatch, lookahead: bool
) -> None:
    """A retracted request keeps its output, which its next launch must penalize once, neither twice nor from an empty history."""
    applied_penalties: list[list[float]] = []

    def apply_penalties(sched_output: SchedulerOutput) -> SimpleNamespace:
        logits = torch.zeros(1, 8)
        sched_output.batch_data.sampling_info.penalties.apply(logits)
        applied_penalties.append(logits[0].tolist())
        return SimpleNamespace(
            can_run_cuda_graph=False,
            next_token_ids=torch.tensor([1], dtype=torch.int32),
            host_token_ids=None,
        )

    scheduler = construct_omni_scheduler(monkeypatch)
    scheduler.enable_overlap = True
    scheduler.model_runner = SimpleNamespace(
        execute=apply_penalties, execute_launch=apply_penalties
    )
    scheduler.sampling_params_pool = SamplingParamsPool(4, 8, "cpu")
    bind_step_launch(scheduler)

    request = Req(
        rid="retracted",
        origin_input_text="",
        origin_input_ids=[1, 2],
        sampling_params=SamplingParams(frequency_penalty=0.5, max_new_tokens=8),
    )
    request.omni_data = SGLangARRequestData(req=request)
    request.kv.req_pool_idx = 2
    scheduler.sampling_params_pool.admit([request])
    request.output_ids.extend([3, 3, 5])
    request.kv.req_pool_idx = 1
    scheduler.sampling_params_pool.admit([request])

    batch = launchable_batch(
        reqs=[request],
        forward_mode=ForwardMode.DECODE if lookahead else ForwardMode.EXTEND,
        req_pool_indices=torch.tensor([1]),
        req_pool_indices_cpu=torch.tensor([1]),
        num_prefill_rows=lambda: 0 if lookahead else 1,
        decode_rows=None,
        sampling_info=SamplingBatchInfo(vocab_size=8, device="cpu"),
        is_prefill_only=False,
        is_extend_in_batch=False,
        extend_num_tokens=None if lookahead else 5,
        spec_algorithm=SpeculativeAlgorithm.NONE,
    )
    launch = scheduler.run_batch_launch if lookahead else scheduler.run_batch
    launch(batch)
    launch(batch)

    assert applied_penalties == [[0.0, 0.0, 0.0, -1.0, 0.0, -0.5, 0.0, 0.0]] * 2


@pytest.mark.parametrize(
    ("forward_mode", "streamed"),
    [(ForwardMode.EXTEND, ["req-new"]), (ForwardMode.DECODE, [])],
)
def test_a_launched_prefill_streams_what_needs_no_host_read(
    forward_mode: ForwardMode, streamed: list[str]
) -> None:
    class FakeModelRunner:
        def execute_launch(self, sched_output):
            return SimpleNamespace()

        def requests_streaming_at_launch(self, sched_output):
            return sched_output.requests[:1]

    scheduler = object.__new__(OmniScheduler)
    scheduler.model_runner = FakeModelRunner()
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.session_bridge = None
    scheduler.stream_output_builder = lambda rid, data, output: [
        SimpleNamespace(request_id=rid, type="stream")
    ]
    scheduler.prefill_start_done = set()
    scheduler.forward_ct = 0
    scheduler._sched_idled = False  # noqa: leading-underscore  # production name
    scheduler.processed_tokens_counter = 0
    bind_step_launch(scheduler)
    skip_sampling_launch_state(scheduler)
    batch = launchable_batch(
        reqs=[
            SimpleNamespace(
                rid=rid, omni_data=SimpleNamespace(req=object()), inflight_steps=0
            )
            for rid in ("req-new", "req-running")
        ],
        is_prefill_only=False,
        is_extend_in_batch=False,
        extend_num_tokens=5,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        forward_mode=forward_mode,
        chunked_req=None,
    )

    scheduler.run_batch_launch(batch)

    assert [message.request_id for message in scheduler.outbox.queue] == streamed


def test_a_failed_lookahead_step_leaves_no_step_in_flight() -> None:
    """A lookahead step that fails at its launch or at its resolve leaves its requests counted with a step in flight."""

    class FailingModelRunner:
        def execute_launch(self, sched_output):
            raise RuntimeError("launch failed")

        def execute_resolve(self, pending_step):
            raise RuntimeError("resolve failed")

    scheduler = object.__new__(OmniScheduler)
    scheduler.model_runner = FailingModelRunner()
    scheduler.session_bridge = None
    scheduler.prefill_start_done = set()
    scheduler.forward_ct = 0
    scheduler._sched_idled = True  # noqa: leading-underscore  # production name
    scheduler.processed_tokens_counter = 0
    bind_step_launch(scheduler)
    skip_sampling_launch_state(scheduler)
    request = SimpleNamespace(
        rid="r",
        omni_data=SimpleNamespace(),
        inflight_steps=0,
        finished=lambda: False,
        is_retracted=False,
    )
    batch = launchable_batch(
        reqs=[request],
        is_prefill_only=False,
        is_extend_in_batch=False,
        extend_num_tokens=None,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        forward_mode=ForwardMode.DECODE,
    )

    with pytest.raises(RuntimeError, match="launch failed"):
        scheduler.run_batch_launch(batch)
    assert request.inflight_steps == 0

    batch.add_inflight_step()
    with pytest.raises(RuntimeError, match="resolve failed"):
        scheduler.resolve_and_process(batch, object(), object())
    assert request.inflight_steps == 0


def test_omni_scheduler_fast_path_drops_retracted_req() -> None:
    """The synchronous fast path runs after _resolve_pending_async, whose drain can
    retract a req still present in the stale batch. The fast path must drop finished
    AND retracted reqs (not only finished) before run_batch, or a retracted req is
    forwarded/finalized again. The dropped rows' step slots are not freed here:
    the drain's release_kv_cache already covered them (see the real-pool test in
    test_async_decode.py).
    """
    captured: dict = {}

    class FakeBatch:
        def __init__(self, reqs):
            self.reqs = reqs
            self.out_cache_loc = torch.arange(100, 100 + len(reqs))
            self.decoding_reqs = None
            self.forward_mode = None
            self.beam_tail = None

        def filter_batch(self, keep_indices=None):
            captured["keep_indices"] = keep_indices
            self.reqs = [self.reqs[i] for i in keep_indices]
            self.out_cache_loc = None

    scheduler = object.__new__(OmniScheduler)
    keep = SimpleNamespace(rid="keep", finished=lambda: False, is_retracted=False)
    retr = SimpleNamespace(rid="retr", finished=lambda: False, is_retracted=True)

    # retracted (not finished) must be dropped from the stale batch
    out = scheduler.drop_stale_overrun(FakeBatch([keep, retr]))
    assert captured["keep_indices"] == [0]
    assert [r.rid for r in out.reqs] == ["keep"]
    assert out.out_cache_loc.tolist() == [100]

    # all dropped -> None so run_batch is skipped
    fin = SimpleNamespace(rid="fin", finished=lambda: True, is_retracted=False)
    assert scheduler.drop_stale_overrun(FakeBatch([retr, fin])) is None

    # nothing stale -> batch returned unchanged, filter_batch never called
    captured.clear()
    clean = FakeBatch([keep])
    assert scheduler.drop_stale_overrun(clean) is clean
    assert "keep_indices" not in captured


def test_immediate_finish_keeps_async_snapshot_aligned_until_resolve() -> None:
    reqs = [
        make_abortable_req(
            f"req-{index}",
        )
        for index in range(2)
    ]
    live_batch = SimpleNamespace(reqs=list(reqs))
    snapshot = SimpleNamespace(reqs=list(reqs))
    scheduler = object.__new__(OmniScheduler)
    scheduler.inflight_steps = InflightSteps()
    scheduler.running_batch = live_batch
    scheduler.cur_batch = live_batch
    scheduler.last_batch = None
    scheduler.async_pending = PendingDecode(
        batch=snapshot, scheduler_output=object(), device_step=object()
    )
    captured = {}

    def resolve(batch, sched_output, _pending_step, *, skip_rids):
        assert batch.reqs == reqs
        captured["skip_rids"] = skip_rids
        return SimpleNamespace(next_token_ids=torch.tensor([10, 20]))

    def process(batch, result):
        captured["reqs"] = list(batch.reqs)
        captured["tokens"] = result.next_token_ids.tolist()

    scheduler.run_batch_resolve = resolve
    scheduler.process_batch_result = process

    matches = scheduler.mark_request_finished_immediately(
        "req-0", include_finished=False
    )

    assert matches == [reqs[0]]
    assert live_batch.reqs == reqs
    assert snapshot.reqs == reqs

    scheduler.resolve_and_process(snapshot, object(), object())

    assert captured["skip_rids"] == {"req-0"}
    assert captured["reqs"] == reqs
    assert captured["tokens"] == [10, 20]


def test_omni_scheduler_abort_propagates_immediate_kv_cleanup_failure(
    monkeypatch,
) -> None:
    """Immediate abort cleanup must not hide allocator failures."""

    def fail_release(_req, _cache, *, checkpoint) -> None:
        raise RuntimeError("kv cleanup failed")

    monkeypatch.setattr(request_retirer_module, "release_kv_cache", fail_release)
    scheduler = object.__new__(OmniScheduler)
    scheduler.abort_callback = None
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.inbox = Queue()
    scheduler.waiting_queue = []
    scheduler.tree_cache = object()
    bind_request_retirer(scheduler)

    req = make_abortable_req(
        "req-fail",
        omni_data=SimpleNamespace(),
        kv=ReqKvInfo(req_pool_idx=1),
    )
    batch = SimpleNamespace(reqs=[req], batch_is_full=True)
    scheduler.running_batch = batch
    scheduler.cur_batch = batch
    scheduler.last_batch = None
    init_sync_request_build_state(scheduler)

    with pytest.raises(RuntimeError, match="kv cleanup failed"):
        scheduler.abort("req-fail", defer_running_cleanup=False)

    assert batch.reqs == [req]
    assert req.finished_reason.to_json()["type"] == "abort"


def test_immediate_abort_frees_a_beam_group_before_the_leader_kv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Freeing the member rows reads the leader's KV lengths, so the group goes first."""
    events: list[str] = []
    monkeypatch.setattr(
        request_retirer_module,
        "release_kv_cache",
        lambda req, _cache, *, checkpoint: events.append(f"release {req.rid}"),
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.abort_callback = None
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.inbox = Queue()
    scheduler.waiting_queue = []
    scheduler.tree_cache = object()
    scheduler.beam_coordinator = SimpleNamespace(
        abort_group=lambda req: events.append(f"abort group {req.rid}"),
        retire_group=lambda req: None,
    )
    bind_request_retirer(scheduler, beam_coordinator=scheduler.beam_coordinator)
    req = make_abortable_req(
        "beam-req",
        omni_data=SimpleNamespace(),
        kv=ReqKvInfo(req_pool_idx=1),
        beam_group=SimpleNamespace(),
    )
    batch = SimpleNamespace(reqs=[req], batch_is_full=True)
    scheduler.running_batch = batch
    scheduler.cur_batch = batch
    scheduler.last_batch = None
    init_sync_request_build_state(scheduler)

    scheduler.abort("beam-req", defer_running_cleanup=False)

    assert events == ["abort group beam-req", "release beam-req"]
    assert req.finished_reason.to_json()["type"] == "abort"


def test_omni_scheduler_abort_marks_running_request_for_finish(monkeypatch) -> None:
    """Running aborts follow upstream SGLang's deferred KV cleanup path."""
    cleaned: list[str] = []
    release_calls: list[str] = []
    monkeypatch.setattr(
        request_retirer_module,
        "release_kv_cache",
        lambda req, _cache, *, checkpoint: release_calls.append(req.rid),
    )
    model_path_ends: list[tuple[str, str]] = []
    monkeypatch.setattr(
        omni_scheduler_module,
        "_emit_model_path_end",
        lambda rid, *, status: model_path_ends.append((rid, status)),
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.abort_callback = cleaned.append
    scheduler.request_finished_callback = None
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.completed_request_ids = {}
    scheduler.pending_stream_ingress = {"req-run": ingress("stale", done=True)}
    scheduler.deferred_request_payloads = {"req-run": object()}
    scheduler.dirty_deferred_request_ids = {"req-run"}
    scheduler.first_emit_done = {"req-run"}
    scheduler.prefill_start_done = {"req-run"}
    scheduler.prefill_end_done = set()
    scheduler.inbox = Queue()
    scheduler.waiting_queue = []

    req = SimpleNamespace(
        rid="req-run",
        to_finish=None,
        finished_reason=None,
        kv=ReqKvInfo(req_pool_idx=1),
        is_retracted=False,
        finished=lambda: False,
        _omni_terminal_claimed=False,
    )
    batch = SimpleNamespace(reqs=[req], batch_is_full=True)
    scheduler.running_batch = batch
    scheduler.cur_batch = batch
    scheduler.last_batch = None
    init_sync_request_build_state(scheduler)

    scheduler.abort("req-run")

    assert req in batch.reqs
    assert req.to_finish.to_json()["type"] == "abort"
    assert cleaned == []
    assert release_calls == []
    assert scheduler.aborted_request_ids == {"req-run"}
    assert scheduler.pending_stream_ingress == {}
    assert scheduler.deferred_request_payloads == {}
    assert scheduler.dirty_deferred_request_ids == set()
    assert scheduler.first_emit_done == set()
    # The model-path interval closes at abort time rather than waiting for
    # stream_output, which a running abort is not guaranteed to reach.
    assert scheduler.prefill_start_done == set()
    assert model_path_ends == [("req-run", "aborted")]
    req.finished = lambda: True
    scheduler.stream_output([req])
    assert cleaned == ["req-run"]
    assert scheduler.prefill_start_done == set()
    assert model_path_ends == [("req-run", "aborted")]


@pytest.mark.parametrize("on_scheduler_thread", [False, True])
def test_omni_scheduler_abort_cleans_queued_request_immediately(
    monkeypatch: pytest.MonkeyPatch, on_scheduler_thread: bool
) -> None:
    """Queued aborts have no KV allocation, so callback cleanup can run now."""
    cleaned: list[str] = []
    model_path_ends: list[tuple[str, str]] = []
    monkeypatch.setattr(
        omni_scheduler_module,
        "_emit_model_path_end",
        lambda rid, *, status: model_path_ends.append((rid, status)),
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.abort_callback = cleaned.append
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.inbox = Queue()

    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.tree_cache = SimpleNamespace(finish=lambda handle, outcome: None)
    bind_request_retirer(scheduler)
    req = make_abortable_req("req-wait")
    request_data = SimpleNamespace(req=req)
    req.omni_data = request_data
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    move([req], scheduler.waiting_queue)
    scheduler.running_batch = SimpleNamespace(reqs=[], batch_is_full=False)
    scheduler.cur_batch = None
    scheduler.last_batch = None
    init_sync_request_build_state(scheduler)
    scheduler.scheduler_thread_id = (
        threading.get_ident() if on_scheduler_thread else None
    )

    scheduler.abort("req-wait")

    assert list(scheduler.waiting_queue) == []
    assert cleaned == ["req-wait"]
    assert scheduler.inbox.empty()
    assert req.omni_data is None
    assert request_data.req is req


def test_omni_scheduler_abort_treats_retracted_alias_as_waiting_owned() -> None:
    cleaned: list[str] = []
    scheduler = object.__new__(OmniScheduler)
    scheduler.abort_callback = cleaned.append
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.inbox = Queue()
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.tree_cache = SimpleNamespace(finish=lambda handle, outcome: None)
    bind_request_retirer(scheduler)

    req = make_abortable_req(
        "req-retracted",
        is_retracted=True,
        kv=ReqKvInfo(),
    )
    request_data = SimpleNamespace(req=req)
    req.omni_data = request_data
    other_req = SimpleNamespace(rid="req-other")
    stale_batch = SimpleNamespace(
        reqs=[req, other_req],
        req_pool_indices=torch.tensor([10, 11]),
        input_ids=torch.tensor([20, 21]),
        batch_is_full=True,
    )
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    move([req], scheduler.waiting_queue)
    scheduler.running_batch = SimpleNamespace(reqs=[], batch_is_full=False)
    scheduler.cur_batch = None
    scheduler.last_batch = stale_batch
    init_sync_request_build_state(scheduler)

    scheduler.abort("req-retracted")

    assert list(scheduler.waiting_queue) == []
    assert stale_batch.reqs == [req, other_req]
    assert stale_batch.req_pool_indices.tolist() == [10, 11]
    assert stale_batch.input_ids.tolist() == [20, 21]
    assert req.finished_reason.to_json()["type"] == "abort"
    assert req.to_finish is None
    assert req.omni_data is None
    assert request_data.req is req
    assert cleaned == ["req-retracted"]


def test_omni_scheduler_emit_stream_output_skips_aborted_requests() -> None:
    """A mid-step abort must not ship one more chunk to the vocoder."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = {"req-aborted"}
    scheduler.first_emit_done = set()
    scheduler.stream_output_builder = lambda rid, data, output: [
        SimpleNamespace(request_id=rid, type="stream")
    ]

    sched_output = SimpleNamespace(
        requests=[
            SimpleNamespace(request_id="req-live", data=SimpleNamespace(req=object())),
            SimpleNamespace(request_id="req-aborted", data=None),
        ],
        chunked_request=None,
    )
    mr_output = SimpleNamespace(outputs={"req-live": object(), "req-aborted": object()})

    scheduler.emit_stream_output(sched_output, mr_output)

    assert scheduler.outbox.get_nowait().request_id == "req-live"
    assert scheduler.outbox.empty()


@pytest.mark.parametrize(
    ("forward_mode", "streamed"),
    [
        (ForwardMode.EXTEND, ["req-complete"]),
        (ForwardMode.DECODE, ["req-complete", "req-chunked"]),
    ],
)
def test_omni_scheduler_emit_stream_output_skips_a_prompt_chunk_before_the_last(
    forward_mode: ForwardMode, streamed: list[str]
) -> None:
    """A prompt chunk before the last one streams nothing, while a decode batch's leftover chunked request still streams."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.stream_output_builder = lambda rid, data, output: [
        SimpleNamespace(request_id=rid, type="stream")
    ]
    complete = SchedulerRequest(
        request_id="req-complete", data=SimpleNamespace(req=object())
    )
    chunked = SchedulerRequest(
        request_id="req-chunked", data=SimpleNamespace(req=object())
    )
    sched_output = SchedulerOutput(
        requests=[complete, chunked],
        batch_data=SimpleNamespace(
            forward_mode=forward_mode, chunked_req=chunked.data.req
        ),
    )
    mr_output = SimpleNamespace(
        outputs={"req-complete": object(), "req-chunked": object()}
    )

    scheduler.emit_stream_output(sched_output, mr_output)

    assert [scheduler.outbox.get_nowait().request_id for _ in streamed] == streamed
    assert scheduler.outbox.empty()


@pytest.mark.parametrize("async_decode", [False, True])
@pytest.mark.parametrize("lazy_failure", [False, True])
def test_stream_builder_failure_preserves_other_requests(
    async_decode: bool, lazy_failure: bool
) -> None:
    """A failing stream must not abort its batch or publish partial generator output."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.inbox = Queue()
    scheduler.is_entry_rank = True
    scheduler.session_bridge = None
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.completed_request_ids = {}
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.waiting_queue = []
    scheduler.last_batch = None
    scheduler.forward_ct = 0
    scheduler._sched_idled = False  # noqa: leading-underscore  # production name
    cleaned: list[str] = []
    scheduler.abort_callback = cleaned.append
    scheduler.request_finished_callback = None
    init_sync_request_build_state(scheduler)

    def failing_chunks() -> Iterable[OutgoingMessage]:
        yield OutgoingMessage(request_id="bad", type="stream", data="partial")
        raise RuntimeError("Incremental ASR decoding changed an emitted prefix")

    def build_stream(
        request_id: str,
        request_data: SGLangARRequestData,
        request_output: RequestOutput,
    ) -> Iterable[OutgoingMessage]:
        if request_id == "bad":
            if lazy_failure:
                return failing_chunks()
            else:
                raise RuntimeError("Incremental ASR decoding changed an emitted prefix")
        else:
            return [
                OutgoingMessage(request_id=request_id, type="stream", data="healthy")
            ]

    scheduler.stream_output_builder = build_stream
    bind_step_launch(scheduler)
    skip_sampling_launch_state(scheduler)
    requests = [
        make_abortable_req(request_id, omni_data=SGLangARRequestData(), output_ids=[7])
        for request_id in ("bad", "good")
    ]
    for request in requests:
        request.omni_data.req = request
    batch = launchable_batch(
        forward_mode=ForwardMode.DECODE,
        reqs=requests,
        batch_is_full=True,
        is_prefill_only=False,
        is_extend_in_batch=False,
        extend_num_tokens=0,
        spec_algorithm=SpeculativeAlgorithm.NONE,
    )
    scheduler.running_batch = batch
    scheduler.cur_batch = batch
    runner_output = ModelRunnerOutput(
        outputs={
            request.rid: RequestOutput(request.rid, data=7) for request in requests
        },
        next_token_ids=torch.tensor([7, 7]),
    )
    scheduler.model_runner = SimpleNamespace(
        execute=lambda schedule: runner_output,
        execute_resolve=lambda pending: runner_output,
        on_request_finished=lambda request_id, request_data: None,
    )
    scheduler.result_adapter = lambda request_data: request_data.output_ids

    if async_decode:
        result = scheduler.run_batch_resolve(
            batch, scheduler.build_sched_output(batch), SimpleNamespace()
        )
    else:
        result = scheduler.run_batch(batch)

    assert result.next_token_ids.tolist() == [7, 7]
    messages = [scheduler.outbox.get_nowait(), scheduler.outbox.get_nowait()]
    assert [(message.request_id, message.type) for message in messages] == [
        ("bad", "error"),
        ("good", "stream"),
    ]
    assert "changed an emitted prefix" in str(messages[0].data)
    assert messages[1].data == "healthy"
    assert scheduler.outbox.empty()
    assert scheduler.aborted_request_ids == {"bad"}
    assert requests[0].to_finish.to_json()["type"] == "abort"
    assert requests[1].to_finish is None
    assert scheduler.first_emit_done == {"good"}
    assert batch.reqs == requests
    assert cleaned == []

    requests[0].update_finish_state()
    scheduler.stream_output(requests)
    assert cleaned == ["bad"]
    assert requests[0].omni_data is None
    assert requests[1].omni_data is not None
    assert scheduler.outbox.empty()

    requests[1].finished_reason = FINISH_LENGTH(1)
    scheduler.stream_output([requests[1]])
    completed = scheduler.outbox.get_nowait()
    assert (completed.request_id, completed.type, completed.data) == (
        "good",
        "result",
        [7],
    )
    assert requests[1].omni_data is None
    assert scheduler.outbox.empty()


def test_put_messages_wakes_the_consumer_once_every_message_is_queued() -> None:
    outbox: Queue[OutgoingMessage] = Queue()
    queued_at_notify: list[int] = []
    notify = outbox.not_empty.notify

    def recording_notify(count: int = 1) -> None:
        queued_at_notify.append(len(outbox.queue))
        notify(count)

    outbox.not_empty.notify = recording_notify
    messages = [
        OutgoingMessage(request_id=f"req-{index}", type="stream", data=index)
        for index in range(3)
    ]

    put_messages(outbox, messages)

    assert queued_at_notify == [3]
    assert [outbox.get_nowait() for _ in messages] == messages
    for _ in messages:
        outbox.task_done()
    outbox.join()


def test_put_messages_wakes_a_blocked_consumer() -> None:
    outbox: Queue[OutgoingMessage] = Queue()
    received: list[OutgoingMessage] = []
    waiting = threading.Event()
    woken: list[bool] = []
    wait = outbox.not_empty.wait

    def recording_wait(timeout: float | None = None) -> bool:
        waiting.set()
        woken.append(wait(timeout))
        return woken[-1]

    outbox.not_empty.wait = recording_wait

    def consume() -> None:
        received.append(outbox.get(timeout=10.0))
        received.append(outbox.get_nowait())

    consumer = threading.Thread(target=consume)
    consumer.start()
    assert waiting.wait(timeout=10.0)
    messages = [
        OutgoingMessage(request_id="req", type="stream", data=index)
        for index in range(2)
    ]

    put_messages(outbox, messages)
    consumer.join()

    assert woken == [True]
    assert received == messages


def test_omni_scheduler_emit_stream_output_enqueues_the_step_together(
    monkeypatch,
) -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.session_bridge = None
    scheduler.stream_output_builder = lambda rid, data, output: [
        OutgoingMessage(request_id=rid, type="stream", data=frame, target="vocoder")
        for frame in range(2)
    ]
    enqueued: list[list[str]] = []

    def recording_put_messages(outbox, messages) -> None:
        enqueued.append(
            [f"{message.request_id}:{message.data}" for message in messages]
        )
        put_messages(outbox, messages)

    monkeypatch.setattr(omni_scheduler_module, "put_messages", recording_put_messages)
    sched_output = SimpleNamespace(
        requests=[
            SimpleNamespace(request_id="req-a", data=SimpleNamespace(req=object())),
            SimpleNamespace(request_id="req-b", data=SimpleNamespace(req=object())),
        ],
        chunked_request=None,
    )
    mr_output = SimpleNamespace(outputs={"req-a": object(), "req-b": object()})

    scheduler.emit_stream_output(sched_output, mr_output)

    assert enqueued == [["req-a:0", "req-a:1", "req-b:0", "req-b:1"]]
    assert scheduler.first_emit_done == {"req-a", "req-b"}


def test_omni_scheduler_flushes_stream_before_terminal_result(monkeypatch) -> None:
    scheduler = object.__new__(OmniScheduler)
    init_terminal_output_state(scheduler)
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.first_emit_done = {"req-finished"}
    scheduler.prefill_start_done = {"req-finished"}
    scheduler.prefill_end_done = set()
    calls: list[str] = []
    model_path_ends: list[tuple[str, str]] = []
    monkeypatch.setattr(
        omni_scheduler_module,
        "_emit_model_path_end",
        lambda rid, *, status: model_path_ends.append((rid, status)),
    )

    request_data = SimpleNamespace(
        prefill_input_embeds=None,
        decode_input_embeds=None,
    )
    req = SimpleNamespace(
        rid="req-finished",
        omni_data=request_data,
        output_ids=[1, 2],
        beam_group=None,
        finished=lambda: True,
        finished_reason=None,
        _omni_terminal_claimed=False,
    )
    request_data.req = req

    def stream_output_builder(rid, data, output):
        raise AssertionError("terminal flush must use the explicit flush hook")

    def flush_stream_output(rid, data):
        assert rid == "req-finished"
        assert data is request_data
        calls.append("flush")
        return [SimpleNamespace(request_id=rid, type="stream")]

    stream_output_builder.flush = flush_stream_output

    def result_adapter(data):
        assert data is request_data
        calls.append("result")
        return {"text": "AB"}

    scheduler.stream_output_builder = stream_output_builder
    scheduler.result_adapter = result_adapter

    scheduler.stream_output([req])

    assert calls == ["flush", "result"]
    assert scheduler.outbox.get_nowait().type == "stream"
    assert scheduler.outbox.get_nowait().type == "result"
    assert req.omni_data is None
    assert request_data.req is req
    assert model_path_ends == [("req-finished", "success")]


@pytest.mark.parametrize(
    ("num_draft_tokens", "adaptive", "expected_rate"),
    [
        (4, False, {"spec_accept_rate": 2 / 6, "spec_num_proposed_drafts": 6}),
        # A width-1 verify proposes no drafts, so the rate has no denominator.
        (1, False, {}),
        # Adaptive widths change between verifies, so the final width cannot count them.
        (4, True, {}),
    ],
)
def test_speculative_stream_output_emits_each_committed_token_before_the_result(
    monkeypatch, num_draft_tokens: int, adaptive: bool, expected_rate: dict
) -> None:
    scheduler = object.__new__(OmniScheduler)
    init_terminal_output_state(scheduler)
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = {"req-spec"}
    scheduler.prefill_end_done = set()
    scheduler.draft_worker = SimpleNamespace(
        speculative_num_draft_tokens=num_draft_tokens
    )
    monkeypatch.setattr(
        omni_scheduler_module, "_emit_model_path_end", lambda rid, *, status: None
    )
    monkeypatch.setattr(
        omni_scheduler_module,
        "get_spec",
        lambda: SimpleNamespace(speculative_adaptive=adaptive),
    )
    calls: list[tuple[str, object]] = []

    class Runner:
        def on_speculative_tokens(self, scheduler_request, token_ids):
            calls.append(("runner", list(token_ids)))

        def on_request_finished(self, rid, data):
            calls.append(("finished", rid))

    scheduler.model_runner = Runner()
    request_data = SimpleNamespace(
        prefill_input_embeds=None,
        decode_input_embeds=None,
        emitted_token_count=1,
        verify_token_logprobs=[],
        generation_steps=1,
    )
    finished = False
    req = SimpleNamespace(
        rid="req-spec",
        beam_group=None,
        omni_data=request_data,
        output_ids=[5, 6, 7],
        output_ids_through_stop=[5, 6, 7],
        finished=lambda: finished,
        finished_reason=None,
        _omni_terminal_claimed=False,
        spec_verify_ct=0,
        spec_num_correct_drafts=0,
        spec_correct_drafts_histogram=[],
    )
    request_data.req = req

    def stream_output_builder(rid, data, output):
        calls.append(("stream", output.data))
        return [SimpleNamespace(request_id=rid, type="stream", data=output.data)]

    scheduler.stream_output_builder = stream_output_builder
    scheduler.result_adapter = lambda data: (
        calls.append(("result", list(data.output_ids))) or {"done": True}
    )

    scheduler.stream_output([req])
    # The next verify accepts drafts past the stop token 9, which finishing trims.
    finished = True
    req.output_ids = [5, 6, 7, 9, 8, 8]
    req.output_ids_through_stop = [5, 6, 7, 9]
    req.spec_verify_ct = 2
    req.spec_num_correct_drafts = 2
    req.spec_correct_drafts_histogram = [1, 0, 1]
    scheduler.stream_output([req])

    assert calls == [
        ("runner", [6, 7]),
        ("stream", 6),
        ("stream", 7),
        ("runner", [9]),
        ("stream", 9),
        ("finished", "req-spec"),
        ("result", [5, 6, 7, 9]),
    ]
    assert request_data.generation_steps == 4
    outputs = [scheduler.outbox.get_nowait() for _ in range(4)]
    assert [output.type for output in outputs] == [
        "stream",
        "stream",
        "stream",
        "result",
    ]
    # Drafts accepted past the stop token are trimmed, so they do not count.
    assert request_data.spec_tokens_details == {
        "spec_accept_length": 4 / 2,
        "spec_num_correct_drafts": 2,
        "spec_verify_ct": 2,
        "spec_correct_drafts_histogram": [1, 0, 1],
        **expected_rate,
    }


def test_speculative_logprobs_follow_the_committed_tokens_through_the_stop(
    monkeypatch,
) -> None:
    """Each committed token carries its verify row's logprob, a row's unaccepted tail and the run past the stop are dropped, and a finished request's overlap row is never held."""
    scheduler = object.__new__(OmniScheduler)
    init_terminal_output_state(scheduler)
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = {"req-logprob"}
    scheduler.prefill_end_done = set()
    scheduler.draft_worker = SimpleNamespace(speculative_num_draft_tokens=4)
    scheduler.model_runner = SimpleNamespace(
        on_speculative_tokens=lambda scheduler_request, token_ids: None,
        on_request_finished=lambda rid, data: None,
    )
    scheduler.stream_output_builder = None
    monkeypatch.setattr(
        omni_scheduler_module, "_emit_model_path_end", lambda rid, *, status: None
    )
    monkeypatch.setattr(
        omni_scheduler_module,
        "get_spec",
        lambda: SimpleNamespace(speculative_adaptive=False),
    )
    results: list[list[list[float | int]]] = []
    scheduler.result_adapter = lambda data: results.append(
        [list(entry) for entry in data.output_token_logprobs]
    )
    # The runner's sampler logged the prefill token 5, which emission already handed on.
    request_data = SimpleNamespace(
        return_logprob=True,
        output_token_logprobs=[[-0.1, 5]],
        verify_token_logprobs=[],
        emitted_token_count=1,
        generation_steps=1,
        prefill_input_embeds=None,
        decode_input_embeds=None,
    )
    finished = False
    request = SimpleNamespace(
        rid="req-logprob",
        beam_group=None,
        omni_data=request_data,
        output_ids=[5],
        output_ids_through_stop=[5],
        finished=lambda: finished,
        finished_reason=None,
        is_retracted=False,
        _omni_terminal_claimed=False,
        spec_verify_ct=1,
        spec_num_correct_drafts=0,
        spec_correct_drafts_histogram=[],
    )
    request_data.req = request
    batch = SimpleNamespace(reqs=[request])

    def verify(row: list[float]) -> SimpleNamespace:
        return SimpleNamespace(
            copy_done=SimpleNamespace(synchronize=lambda: None),
            logits_output=SimpleNamespace(next_token_logprobs=torch.tensor([row])),
        )

    # The first verify accepts 6 and 7; its last row was never accepted.
    scheduler.hold_verify_token_logprobs(batch, verify([-0.25, -0.5, -8.0]))
    request.output_ids = request.output_ids_through_stop = [5, 6, 7]
    scheduler.stream_output([request])
    # The second accepts the stop 9 and two drafts past it, which finishing trims.
    scheduler.hold_verify_token_logprobs(batch, verify([-0.75, -1.0, -2.0]))
    finished = True
    request.output_ids = [5, 6, 7, 9, 8, 8]
    request.output_ids_through_stop = [5, 6, 7, 9]
    scheduler.stream_output([request])
    # Under overlap the finished row comes back once more.
    scheduler.hold_verify_token_logprobs(batch, verify([-3.0, -3.0, -3.0]))

    assert results == [[[-0.1, 5], [-0.25, 6], [-0.5, 7], [-0.75, 9]]]
    assert request_data.verify_token_logprobs == []


def test_speculative_emission_failure_fails_only_its_request() -> None:
    scheduler = object.__new__(OmniScheduler)
    init_terminal_output_state(scheduler)
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.is_entry_rank = True
    scheduler.draft_worker = SimpleNamespace()
    scheduler.stream_output_builder = None
    emitted: list[tuple[str, list[int]]] = []
    hook_error = RuntimeError("vocoder chunker failed")

    class Runner:
        def on_speculative_tokens(self, scheduler_request, token_ids):
            if scheduler_request.request_id == "req-bad":
                raise hook_error
            else:
                emitted.append((scheduler_request.request_id, list(token_ids)))

    scheduler.model_runner = Runner()

    def running_request(request_id: str) -> SimpleNamespace:
        return SimpleNamespace(
            rid=request_id,
            omni_data=SimpleNamespace(
                emitted_token_count=1, generation_steps=1, verify_token_logprobs=[]
            ),
            output_ids_through_stop=[5, 6],
            finished=lambda: False,
            finished_reason=None,
            to_finish=None,
            _omni_terminal_claimed=False,
        )

    bad_request = running_request("req-bad")
    good_request = running_request("req-good")

    scheduler.stream_output([bad_request, good_request])

    assert emitted == [("req-good", [6])]
    assert isinstance(bad_request.to_finish, omni_scheduler_module.FINISH_ABORT)
    error = scheduler.outbox.get_nowait()
    assert (error.request_id, error.type, error.data) == (
        "req-bad",
        "error",
        hook_error,
    )
    assert good_request.to_finish is None


def test_abort_during_speculative_emission_lands_before_or_after_the_step(
    monkeypatch,
) -> None:
    """An abort arriving mid-emission no longer lands between the liveness check and
    the enqueue, so a cancelled request ships no tokens after the abort is recorded."""

    class ObservedRLock:
        def __init__(self):
            self.lock = threading.RLock()
            self.owner: int | None = None
            self.contender_waiting = threading.Event()

        def __enter__(self):
            thread_id = threading.get_ident()
            if self.owner is not None and self.owner != thread_id:
                self.contender_waiting.set()
            self.lock.acquire()
            self.owner = thread_id
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            self.owner = None
            self.lock.release()

    monkeypatch.setattr(
        omni_scheduler_module, "_emit_model_path_end", lambda rid, *, status: None
    )
    scheduler = object.__new__(OmniScheduler)
    init_sync_request_build_state(scheduler)
    lock = ObservedRLock()
    scheduler.request_admission_lock = lock
    scheduler.draft_worker = SimpleNamespace()
    scheduler.outbox = Queue()
    scheduler.inbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.waiting_queue = []
    request_data = SimpleNamespace(
        emitted_token_count=1, generation_steps=1, verify_token_logprobs=[]
    )
    req = SimpleNamespace(
        rid="req-spec-abort",
        omni_data=request_data,
        output_ids_through_stop=[5, 6, 7],
        finished=lambda: False,
        finished_reason=None,
        is_retracted=False,
        to_finish=None,
        kv=ReqKvInfo(req_pool_idx=1),
        _omni_terminal_claimed=False,
    )
    batch = SimpleNamespace(reqs=[req], batch_is_full=True)
    scheduler.running_batch = batch
    scheduler.cur_batch = batch
    scheduler.last_batch = None
    abort_errors: list[BaseException] = []

    def abort_from_listener() -> None:
        try:
            scheduler.abort(req.rid)
        except BaseException as exc:
            abort_errors.append(exc)

    abort_thread = threading.Thread(target=abort_from_listener)
    enqueue_aborted: list[bool] = []

    class Runner:
        def on_speculative_tokens(self, scheduler_request, token_ids):
            abort_thread.start()
            # The listener's abort reaches the lock while this step is mid-emission.
            assert lock.contender_waiting.wait(timeout=1)

    scheduler.model_runner = Runner()

    def stream_output_builder(rid, data, output):
        enqueue_aborted.append(rid in scheduler.aborted_request_ids)
        return [SimpleNamespace(request_id=rid, type="stream", data=output.data)]

    scheduler.stream_output_builder = stream_output_builder

    scheduler.stream_output([req])
    abort_thread.join(timeout=1)
    req.output_ids_through_stop = [5, 6, 7, 8, 9]
    scheduler.stream_output([req])

    assert not abort_thread.is_alive()
    assert abort_errors == []
    assert enqueue_aborted == [False, False]
    assert isinstance(req.to_finish, omni_scheduler_module.FINISH_ABORT)
    assert [scheduler.outbox.get_nowait().data for _ in range(2)] == [6, 7]
    assert scheduler.outbox.empty()


def assert_refusal_is_a_caller_error(refusal: str) -> None:
    """Refusals cross the stage boundary as text, and chunked transcription wraps that text."""
    assert is_bad_request_error(RuntimeError(refusal))
    assert is_bad_request_error(RuntimeError(f"chunk 0 failed: {refusal}"))


def test_speculative_reserve_rejection_names_the_reserve(monkeypatch) -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.draft_worker = SimpleNamespace()
    scheduler.max_req_len = 101
    scheduler.model_config = SimpleNamespace(context_len=200)
    scheduler.token_to_kv_pool_allocator = Mock()
    monkeypatch.setattr(omni_scheduler_module, "get_decode_ahead", lambda: 16)

    def request(max_new_tokens: int) -> SimpleNamespace:
        return SimpleNamespace(
            origin_input_ids=[0] * 50,
            sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens),
            session=None,
        )

    assert scheduler.request_kv_capacity_error(request(35)) is None
    message = scheduler.request_kv_capacity_error(request(40))
    assert "16-token speculative decoding reserve" in message
    assert "Lower max_tokens" in message
    assert_refusal_is_a_caller_error(message)


@pytest.mark.parametrize(
    ("context_len", "pool_tokens", "max_total_tokens", "has_draft", "expected_hint"),
    [
        (
            8192,
            4096,
            4096,
            False,
            "thinker.engine.max_total_tokens=4096 caps the KV pool",
        ),
        (
            8192,
            4096,
            1_000_000,
            False,
            "Current thinker.engine.mem_fraction_static is 0.813",
        ),
        (
            8192,
            4096,
            None,
            False,
            "Current thinker.engine.mem_fraction_static is 0.813",
        ),
        (8192, 151_718, None, False, "The 8192-token model context sets this limit"),
        (8192, 151_718, None, True, "a speculative draft keeps it within the draft's"),
    ],
)
def test_kv_capacity_rejection_names_the_setting_that_sets_the_limit(
    monkeypatch: pytest.MonkeyPatch,
    context_len: int,
    pool_tokens: int,
    max_total_tokens: int | None,
    has_draft: bool,
    expected_hint: str,
) -> None:
    """A KV-capacity refusal told users to raise --thinker-mem-fraction-static, which sgl-omni serve rejects, whether engine.max_total_tokens, the model context or a speculative draft's context set the limit."""
    monkeypatch.setattr(omni_scheduler_module, "_get_active_stage", lambda: "thinker")
    scheduler = object.__new__(OmniScheduler)
    scheduler.draft_worker = SimpleNamespace() if has_draft else None
    monkeypatch.setattr(omni_scheduler_module, "get_decode_ahead", lambda: 16)
    scheduler.model_config = SimpleNamespace(context_len=context_len)
    scheduler.max_total_num_tokens = pool_tokens
    scheduler.max_req_len = min(context_len, pool_tokens)
    scheduler.page_size = 1
    scheduler.token_to_kv_pool_allocator = Mock()
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(
            max_total_tokens=max_total_tokens, mem_fraction_static=0.813
        ),
    )
    message = scheduler.request_kv_capacity_error(
        SimpleNamespace(
            origin_input_ids=[0] * 9009,
            sampling_params=SimpleNamespace(max_new_tokens=64),
            session=None,
        )
    )
    assert expected_hint in message
    assert "--thinker-mem-fraction-static" not in message
    assert_refusal_is_a_caller_error(message)


def test_streaming_pure_swa_uses_context_instead_of_physical_kv_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.draft_worker = None
    scheduler.max_req_len = 3405
    scheduler.model_config = SimpleNamespace(context_len=8192)
    scheduler.tp_worker = SimpleNamespace(kv_cache_bytes=1)
    scheduler.token_to_kv_pool_allocator = object.__new__(PureSWATokenToKVPoolAllocator)
    monkeypatch.setattr(omni_scheduler_module, "_get_active_stage", lambda: "thinker")
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(mem_fraction_static=0.76),
    )

    def request(input_tokens: int, *, streaming: bool) -> SimpleNamespace:
        return SimpleNamespace(
            origin_input_ids=[0] * input_tokens,
            sampling_params=SimpleNamespace(max_new_tokens=1),
            session=SimpleNamespace(streaming=streaming),
        )

    assert (
        scheduler.request_kv_capacity_error(
            request(3405, streaming=True), session_capacity_checked=True
        )
        is None
    )
    context_error = scheduler.request_kv_capacity_error(
        request(8192, streaming=True), session_capacity_checked=True
    )
    assert context_error.startswith("context_exhausted:")
    assert ContextExhaustedError.matches(ValueError(context_error))
    assert "thinker context" in context_error
    assert "context_capacity=8191" in context_error

    for kv_error in (
        scheduler.request_kv_capacity_error(request(3405, streaming=False)),
        scheduler.request_kv_capacity_error(request(3405, streaming=True)),
    ):
        assert "thinker KV cache" in kv_error
        assert "kv_capacity=3404" in kv_error

    scheduler.draft_worker = SimpleNamespace()
    monkeypatch.setattr(omni_scheduler_module, "get_decode_ahead", lambda: 16)
    speculative_error = scheduler.request_kv_capacity_error(
        request(3405, streaming=True), session_capacity_checked=True
    )
    assert "thinker KV cache" in speculative_error
    assert "kv_capacity=3404" in speculative_error


@pytest.mark.usefixtures("published_config")
def test_unset_max_tokens_is_accepted_for_every_admitted_prompt_length() -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.model_config = SimpleNamespace(context_len=64)
    scheduler.max_req_len = scheduler.model_config.context_len
    scheduler.max_req_input_len = scheduler.max_req_len - 3
    scheduler.max_new_tokens_limit = None
    scheduler.page_size = 1
    scheduler.max_total_num_tokens = 1024
    init_sync_request_build_state(scheduler)
    init_request_limit_state(scheduler)

    for input_tokens in range(1, scheduler.max_req_input_len + 1):
        req = SimpleNamespace(
            rid=f"req-{input_tokens}",
            origin_input_ids=[0] * input_tokens,
            multimodal_inputs=None,
            bidir_prefix_len=-1,
            sampling_params=SimpleNamespace(max_new_tokens=None, min_new_tokens=0),
        )
        req_data = SimpleNamespace(req=req, max_new_tokens=None)

        assert scheduler.prepare_request_limits(req_data) is None
        assert scheduler.request_kv_capacity_error(req) is None
        assert req_data.max_new_tokens > 0
        assert (
            input_tokens + req_data.max_new_tokens <= scheduler.model_config.context_len
        )


VERIFY_GRAPH_MAX_BATCH_SIZE = 8
DRAFT_TOKENS_PER_VERIFY = 4


class FoldedAcceptDraftWorker:
    """Publishes next sequence lengths as a view of its static verify buffer."""

    speculative_num_draft_tokens = DRAFT_TOKENS_PER_VERIFY

    def __init__(self, accepted_token_counts: list[int]) -> None:
        self.accepted_token_counts = torch.tensor(accepted_token_counts)
        self.sequence_lengths_buffer = torch.zeros(
            VERIFY_GRAPH_MAX_BATCH_SIZE, dtype=torch.int64
        )

    def forward_batch_generation(self, batch: ScheduleBatch) -> GenerationBatchResult:
        batch_size = len(batch.seq_lens)
        self.sequence_lengths_buffer[:batch_size] = (
            batch.seq_lens + self.accepted_token_counts
        )
        return GenerationBatchResult(
            next_token_ids=torch.zeros(batch_size, dtype=torch.int64),
            new_seq_lens=self.sequence_lengths_buffer[:batch_size],
        )


def test_speculative_step_lengths_survive_the_next_verify_replay() -> None:
    """A batch that adopted a view of the worker's verify buffer saw its lengths move when the next verify replayed."""
    sequence_lengths = [5, 9, 3]
    accepted_token_counts = [3, 1, 2]
    committed_sequence_lengths = [8, 10, 5]
    scheduler = object.__new__(OmniScheduler)
    scheduler.device = "cpu"
    scheduler.enable_overlap = False
    scheduler.future_map = SimpleNamespace(
        spec_algo=SpeculativeAlgorithm.DSPARK,
        takes_deferred_relay=lambda batch: False,
        flush_deferred_relay=lambda: None,
    )
    draft_worker = FoldedAcceptDraftWorker(accepted_token_counts)
    scheduler.draft_worker = draft_worker
    scheduler.tp_worker = SimpleNamespace(
        speculative_target_worker=SimpleNamespace(verify_requests=[])
    )
    scheduler.model_runner = SimpleNamespace(
        speculative_verify_takes_logits_hooks=False,
        after_speculative_step=lambda *args, **kwargs: None,
        record_speculative_output=lambda *args, **kwargs: None,
        speculative_repetition_penalty_owner=None,
    )
    batch = ScheduleBatch(
        reqs=[],
        device="cpu",
        forward_mode=ForwardMode.DECODE,
        spec_algorithm=SpeculativeAlgorithm.DSPARK,
        seq_lens=torch.tensor(sequence_lengths),
        seq_lens_cpu=torch.tensor(sequence_lengths),
        seq_lens_sum=sum(sequence_lengths),
    )

    with get_context().override_server_args(disable_overlap_schedule=True):
        scheduler.run_speculative_batch(batch)
        draft_worker.forward_batch_generation(batch)

    assert batch.seq_lens.tolist() == committed_sequence_lengths, "seq_lens moved"
    assert batch.seq_lens_cpu.tolist() == committed_sequence_lengths, "host copy moved"


@pytest.mark.parametrize(
    (
        "sampling_overrides",
        "return_logprob",
        "return_hidden_states",
        "repetition_penalty_owner",
        "refused_option",
    ),
    [
        ({}, False, False, None, None),
        ({}, True, False, None, "logprobs"),
        ({}, False, True, None, "return_hidden_states"),
        ({"min_p": 0.05}, False, False, None, None),
        ({"frequency_penalty": 0.5}, False, False, None, "frequency_penalty"),
        (
            {"frequency_penalty": 0.5},
            False,
            False,
            "verify_logits",
            "frequency_penalty",
        ),
        ({"presence_penalty": 0.5}, False, False, None, "presence_penalty"),
        ({"presence_penalty": 0.5}, False, False, "verify_logits", None),
        ({"presence_penalty": 0.5}, True, False, "verify_logits", "logprobs"),
        ({"presence_penalty": 0.5}, False, False, "draft_worker", "presence_penalty"),
        ({"repetition_penalty": 1.2}, False, False, None, "repetition_penalty"),
        ({"repetition_penalty": 1.2}, False, False, "draft_worker", None),
        ({"repetition_penalty": 1.2}, False, False, "verify_logits", None),
        ({"sampling_seed": 42}, False, False, None, "seed"),
        ({"sampling_seed": 42, "top_k": 1}, False, False, None, None),
        ({"repetition_penalty": 1.2, "max_new_tokens": 1}, False, False, None, None),
        ({"sampling_seed": 42, "max_new_tokens": 1}, False, False, None, None),
    ],
)
def test_speculative_admission_refuses_sampling_the_draft_cannot_reproduce(
    sampling_overrides: dict[str, float],
    return_logprob: bool,
    return_hidden_states: bool,
    repetition_penalty_owner: Literal["draft_worker", "verify_logits"] | None,
    refused_option: str | None,
) -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.draft_worker = SimpleNamespace()
    scheduler.spec_algorithm = SpeculativeAlgorithm.DSPARK
    scheduler.draft_algorithm = SpeculativeAlgorithm.DSPARK
    scheduler.model_runner = SimpleNamespace(
        speculative_repetition_penalty_owner=repetition_penalty_owner,
        speculative_ignores_request_seed=True,
    )
    sampling_params = {
        "min_p": 0.0,
        "top_p": 1.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "sampling_seed": None,
        "top_k": -1,
        "max_new_tokens": 2,
    }
    sampling_params.update(sampling_overrides)
    request = SimpleNamespace(
        sampling_params=SimpleNamespace(**sampling_params),
        return_hidden_states=return_hidden_states,
    )
    request_data = SimpleNamespace(return_logprob=return_logprob)

    with envs.SGLANG_RAGGED_VERIFY_MODE.override("static"):
        error = scheduler.speculative_request_error(request, request_data)

        if refused_option is None:
            assert error is None
        else:
            assert refused_option in error
            assert_refusal_is_a_caller_error(error)
        scheduler.model_runner.speculative_ignores_request_seed = False
        assert (scheduler.speculative_request_error(request, request_data) is None) == (
            refused_option in (None, "seed")
        ), "only a runner whose verify ignores the seed refuses it"
        scheduler.draft_worker = None
        assert scheduler.speculative_request_error(request, request_data) is None


@pytest.mark.parametrize(
    (
        "draft_algorithm",
        "platform",
        "dflash_verify_samples",
        "has_selector",
        "top_k",
        "refused",
    ),
    [
        (SpeculativeAlgorithm.DFLASH, "xpu", False, False, -1, True),
        (SpeculativeAlgorithm.DFLASH, "xpu", False, False, 1, False),
        (SpeculativeAlgorithm.DFLASH, "xpu", True, False, -1, False),
        (SpeculativeAlgorithm.DFLASH, "xpu", False, True, -1, False),
        (SpeculativeAlgorithm.DFLASH, "npu", False, False, -1, False),
        (SpeculativeAlgorithm.DFLASH, "cuda", False, False, -1, False),
        (SpeculativeAlgorithm.DFLASH, "rocm", False, False, -1, False),
        (SpeculativeAlgorithm.EAGLE3, "xpu", False, False, -1, True),
        (SpeculativeAlgorithm.STANDALONE, "xpu", False, False, -1, True),
        (SpeculativeAlgorithm.EAGLE, "xpu", False, False, -1, True),
        (SpeculativeAlgorithm.FROZEN_KV_MTP, "xpu", False, False, -1, True),
        (SpeculativeAlgorithm.NGRAM, "xpu", False, False, -1, True),
        (SpeculativeAlgorithm.EAGLE3, "xpu", False, False, 1, False),
        (SpeculativeAlgorithm.EAGLE3, "cuda", True, False, -1, False),
        (SpeculativeAlgorithm.EAGLE3, "npu", False, False, -1, False),
        (SpeculativeAlgorithm.DSPARK, "xpu", False, False, -1, False),
    ],
)
def test_a_verify_that_cannot_sample_refuses_a_sampled_request(
    monkeypatch: pytest.MonkeyPatch,
    draft_algorithm: SpeculativeAlgorithm,
    platform: str,
    dflash_verify_samples: bool,
    has_selector: bool,
    top_k: int,
    refused: bool,
) -> None:
    """On XPU, DFlash verify without its sampling kernel or a sampling candidate selector, and EAGLE-family verify, commit argmax, so a sampled request would silently decode greedily; its refusal names XPU and serving without the draft, a one-token request samples in the target prefill and is admitted, and other platforms keep admitting it."""
    monkeypatch.setattr(
        omni_scheduler_module,
        "is_dflash_sampling_verify_available",
        lambda: dflash_verify_samples,
    )
    for device_type in ("cuda", "xpu", "npu", "rocm"):
        monkeypatch.setattr(
            omni_scheduler_module.current_platform,
            f"is_{device_type}",
            lambda device_type=device_type: platform == device_type,
        )
    scheduler = object.__new__(OmniScheduler)
    scheduler.draft_worker = SimpleNamespace(
        selector=SimpleNamespace() if has_selector else None
    )
    scheduler.draft_algorithm = draft_algorithm
    scheduler.model_runner = SimpleNamespace(
        speculative_repetition_penalty_owner=None,
        speculative_ignores_request_seed=False,
    )
    request = SimpleNamespace(
        sampling_params=SimpleNamespace(
            min_p=0.0,
            top_p=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            sampling_seed=None,
            top_k=top_k,
            max_new_tokens=2,
        ),
        return_hidden_states=False,
    )
    request_data = SimpleNamespace(return_logprob=False)

    error = scheduler.speculative_request_error(request, request_data)

    if refused:
        assert "temperature" in error
        assert "Intel XPU" in error
        assert "--<stage>.engine.disable_speculative_decoding true" in error
        assert_refusal_is_a_caller_error(error)
    else:
        assert error is None
    request.sampling_params.frequency_penalty = 0.5
    penalty_error = scheduler.speculative_request_error(request, request_data)
    assert "frequency_penalty" in penalty_error
    assert ("disable_speculative_decoding" in penalty_error) is refused
    request.sampling_params.frequency_penalty = 0.0
    request.sampling_params.max_new_tokens = 1
    assert scheduler.speculative_request_error(request, request_data) is None


@pytest.fixture
def dflash_scheduler(
    monkeypatch: pytest.MonkeyPatch, speculative_forward: OmniScheduler
) -> Iterator[OmniScheduler]:
    platform = CUDAOmniPlatform()
    monkeypatch.setattr(min_p_dflash_module, "current_platform", platform)
    monkeypatch.setattr(omni_scheduler_module, "current_platform", platform)
    monkeypatch.setattr(min_p_dflash_module, "SIMULATE_ACC_LEN", 0)
    worker = object.__new__(ReducedVocabularyDFlashWorker)
    worker.selector = worker.lilicorr = worker.corrector = None
    worker.get_confidence_budget_prepare = Mock(return_value=None)
    scheduler = speculative_forward
    scheduler.draft_worker = worker
    scheduler.model_runner = object.__new__(ModelRunner)
    scheduler.model_runner.sampling_seed_batch_key = ()
    scheduler.model_runner.sampling_seed_batch_tensor = None
    with get_context().override_server_args(
        speculative_algorithm="DFLASH", enable_deterministic_inference=False
    ):
        yield scheduler


def test_dflash_seed_requires_point_mass_verify(
    dflash_scheduler: OmniScheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse sampled seeds whenever the worker cannot honor them."""
    scheduler = dflash_scheduler
    worker = scheduler.draft_worker
    request = Req("seeded", "", [1], SamplingParams(sampling_seed=0, max_new_tokens=2))
    request_data = SGLangARRequestData(req=request)
    assert scheduler.speculative_request_error(request, request_data) is None

    for owner, field, value in (
        (min_p_dflash_module, "current_platform", CPUOmniPlatform()),
        (min_p_dflash_module, "SIMULATE_ACC_LEN", 2),
        (worker, "selector", Mock()),
        (worker, "lilicorr", Mock()),
        (worker, "corrector", Mock()),
        (worker, "get_confidence_budget_prepare", Mock(return_value=Mock())),
        (scheduler.model_runner, "speculative_ignores_request_seed", True),
        (scheduler, "draft_worker", object.__new__(DFlashWorkerV2)),
    ):
        with monkeypatch.context() as change:
            change.setattr(owner, field, value)
            error = scheduler.speculative_request_error(request, request_data)
            assert error is not None and "seed" in error, field
            assert_refusal_is_a_caller_error(error)


@pytest.mark.parametrize(
    ("seed", "top_k", "max_new_tokens"), [(0, 1, 2), (0, -1, 1), (None, -1, 2)]
)
def test_native_dflash_admits_requests_without_seeded_verify(
    dflash_scheduler: OmniScheduler, seed: int | None, top_k: int, max_new_tokens: int
) -> None:
    dflash_scheduler.draft_worker = object.__new__(DFlashWorkerV2)
    sampling = SamplingParams(
        sampling_seed=seed, top_k=top_k, max_new_tokens=max_new_tokens
    )
    request = Req("native", "", [1], sampling)
    error = dflash_scheduler.speculative_request_error(
        request, SGLangARRequestData(req=request)
    )
    assert error is None


@pytest.mark.parametrize(
    ("draft_algorithm", "is_refused"),
    [
        (SpeculativeAlgorithm.DFLASH, False),
        (SpeculativeAlgorithm.EAGLE3, False),
        (SpeculativeAlgorithm.DSPARK, True),
    ],
)
def test_speculative_admission_takes_logprobs_only_from_drafts_whose_verify_scores_them(
    monkeypatch: pytest.MonkeyPatch,
    draft_algorithm: SpeculativeAlgorithm,
    is_refused: bool,
) -> None:
    monkeypatch.setattr(omni_scheduler_module.current_platform, "is_xpu", lambda: False)
    scheduler = object.__new__(OmniScheduler)
    scheduler.draft_worker = SimpleNamespace()
    scheduler.draft_algorithm = draft_algorithm
    scheduler.model_runner = SimpleNamespace(
        speculative_repetition_penalty_owner=None,
        speculative_ignores_request_seed=False,
    )
    request = SimpleNamespace(
        rid="request",
        sampling_params=SimpleNamespace(
            min_p=0.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            sampling_seed=None,
            top_k=-1,
            max_new_tokens=2,
        ),
        return_hidden_states=False,
    )
    request_data = SimpleNamespace(return_logprob=True)

    with envs.SGLANG_RAGGED_VERIFY_MODE.override("static"):
        error = scheduler.speculative_request_error(request, request_data)

    assert (error is not None) == is_refused
    if is_refused:
        assert "logprobs" in error
    else:
        pass


@pytest.mark.parametrize(
    ("verify_mode", "repetition_penalty", "takes_logits_hooks", "is_refused"),
    [
        ("static", 1.2, True, False),
        ("compact", 1.0, False, False),
        ("compact", 1.2, False, True),
        ("compact", 1.0, True, True),
    ],
)
def test_a_compact_verify_refuses_requests_whose_verify_hooks_would_change_rows(
    verify_mode: str,
    repetition_penalty: float,
    takes_logits_hooks: bool,
    is_refused: bool,
) -> None:
    """Its graph epilogue copies the logits before the shared verify hooks scale them."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.draft_worker = SimpleNamespace()
    scheduler.spec_algorithm = SpeculativeAlgorithm.DSPARK
    scheduler.draft_algorithm = SpeculativeAlgorithm.DSPARK
    scheduler.model_runner = SimpleNamespace(
        speculative_repetition_penalty_owner="verify_logits",
        speculative_ignores_request_seed=True,
        verify_rows_take_logits_hooks=lambda requests: takes_logits_hooks,
    )
    request = SimpleNamespace(
        rid="request",
        sampling_params=SimpleNamespace(
            min_p=0.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            repetition_penalty=repetition_penalty,
            sampling_seed=None,
            top_k=-1,
            max_new_tokens=2,
        ),
        return_hidden_states=False,
    )
    request_data = SimpleNamespace(return_logprob=False)

    with envs.SGLANG_RAGGED_VERIFY_MODE.override(verify_mode):
        error = scheduler.speculative_request_error(request, request_data)

    if is_refused:
        assert "under a compact verify" in error
        assert_refusal_is_a_caller_error(error)
    else:
        assert error is None


@pytest.mark.parametrize(
    ("temperature", "repetition_penalty", "expected_path", "expected_fallback_reason"),
    [
        (0.0, 1.0, "spec", None),
        (0.7, 1.0, "spec", None),
        (0.7, 1.2, "plain", "repetition_penalty"),
    ],
)
def test_plain_fallback_admission_preserves_sampling_contract(
    monkeypatch: pytest.MonkeyPatch,
    temperature: float,
    repetition_penalty: float,
    expected_path: Literal["plain", "spec"],
    expected_fallback_reason: str | None,
) -> None:
    """Unsupported sampling must select plain before any draft prefill runs."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.enable_plain_fallback = True
    scheduler.max_req_len = 100
    monkeypatch.setattr(omni_scheduler_module, "get_decode_ahead", lambda: 16)
    monkeypatch.setattr(
        omni_scheduler_module, "is_dflash_sampling_verify_available", lambda: True
    )
    scheduler.draft_worker = SimpleNamespace()
    scheduler.draft_algorithm = SpeculativeAlgorithm.DFLASH
    scheduler.model_runner = SimpleNamespace(
        speculative_repetition_penalty_owner=None,
        speculative_ignores_request_seed=False,
    )
    request = Req(
        rid="fallback",
        origin_input_text="",
        origin_input_ids=[1, 2],
        sampling_params=SamplingParams(
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            max_new_tokens=8,
        ),
    )
    request_data = SGLangARRequestData(req=request, temperature=temperature)
    normalized_temperature = request.sampling_params.temperature
    assert scheduler.select_decode_path(request, request_data) is None
    assert request_data.decode_path == expected_path
    if expected_fallback_reason is None:
        assert request_data.fallback_reason is None
    else:
        assert expected_fallback_reason in request_data.fallback_reason
    assert request.sampling_params.repetition_penalty == repetition_penalty
    assert request.sampling_params.temperature == normalized_temperature


@pytest.mark.parametrize(
    (
        "repetition_penalty_owner",
        "draft_algorithm",
        "verify_mode",
        "expected_path",
    ),
    [
        ("verify_logits", SpeculativeAlgorithm.DFLASH, "static", "spec"),
        (None, SpeculativeAlgorithm.DFLASH, "static", "plain"),
        ("verify_logits", SpeculativeAlgorithm.DSPARK, "compact", "plain"),
    ],
)
def test_spec_admission_leaves_presence_penalty_to_the_sampling_stages(
    monkeypatch: pytest.MonkeyPatch,
    repetition_penalty_owner: Literal["draft_worker", "verify_logits"] | None,
    draft_algorithm: SpeculativeAlgorithm,
    verify_mode: str,
    expected_path: Literal["plain", "spec"],
) -> None:
    """The stages read presence_penalty off the request, so a path that took it away would sample without it."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.enable_plain_fallback = True
    scheduler.max_req_len = 100
    monkeypatch.setattr(omni_scheduler_module, "get_decode_ahead", lambda: 16)
    scheduler.draft_worker = SimpleNamespace()
    scheduler.draft_algorithm = draft_algorithm
    scheduler.model_runner = SimpleNamespace(
        speculative_repetition_penalty_owner=repetition_penalty_owner,
        speculative_ignores_request_seed=False,
        verify_rows_take_logits_hooks=lambda requests: False,
    )
    request = Req(
        rid="presence",
        origin_input_text="",
        origin_input_ids=[1, 2],
        sampling_params=SamplingParams(
            presence_penalty=0.5, min_new_tokens=4, max_new_tokens=8
        ),
    )
    request_data = SGLangARRequestData(req=request)

    with envs.SGLANG_RAGGED_VERIFY_MODE.override(verify_mode):
        assert scheduler.select_decode_path(request, request_data) is None

    assert request_data.decode_path == expected_path
    assert request.sampling_params.presence_penalty == 0.5
    assert request.sampling_params.min_new_tokens == 4


@pytest.mark.parametrize("enable_plain_fallback", [False, True])
def test_requests_with_and_without_media_share_one_cache_namespace(
    monkeypatch: pytest.MonkeyPatch, enable_plain_fallback: bool
) -> None:
    """Under separate namespaces a request with media reuses no text prefix of a request without."""
    scheduler = construct_omni_scheduler(monkeypatch)
    scheduler.enable_plain_fallback = enable_plain_fallback
    text_request, media_request = (
        Req(
            rid=request_id,
            origin_input_text="",
            origin_input_ids=[1, 2, last_token_id],
            sampling_params=SamplingParams(max_new_tokens=8),
        )
        for request_id, last_token_id in (("text", 3), ("media", MM_PAD_SHIFT_VALUE))
    )
    item = MultimodalDataItem(modality=Modality.AUDIO)
    item.set_identity(bytes(32))
    media_request.multimodal_inputs = MultimodalInputs(mm_items=[item])
    media_request.bind_multimodal_cache_namespace()
    assert media_request.cache_salt != text_request.cache_salt

    for request in (text_request, media_request):
        request_data = SGLangARRequestData(req=request)
        assert scheduler.select_decode_path(request, request_data) is None

    assert media_request.cache_salt == text_request.cache_salt


@pytest.mark.parametrize(
    ("max_new_tokens", "expected_path"),
    [(35, "spec"), (36, "plain"), (51, "plain"), (52, "spec")],
)
def test_plain_fallback_accepts_requests_without_room_for_draft_reserve(
    monkeypatch: pytest.MonkeyPatch,
    max_new_tokens: int,
    expected_path: Literal["plain", "spec"],
) -> None:
    """A request that fits plain must not be refused for draft-only KV reserves."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.enable_plain_fallback = True
    scheduler.draft_worker = SimpleNamespace()
    scheduler.max_req_len = 101
    scheduler.model_config = SimpleNamespace(context_len=200)
    scheduler.token_to_kv_pool_allocator = Mock()
    monkeypatch.setattr(
        scheduler, "speculative_request_error", lambda request, request_data: None
    )
    monkeypatch.setattr(omni_scheduler_module, "get_decode_ahead", lambda: 16)
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(mem_fraction_static=0.76, max_total_tokens=None),
    )
    request = Req(
        rid="capacity-boundary",
        origin_input_text="",
        origin_input_ids=[0] * 50,
        sampling_params=SamplingParams(max_new_tokens=max_new_tokens),
    )
    request_data = SGLangARRequestData(req=request)

    assert scheduler.select_decode_path(request, request_data) is None
    assert request_data.decode_path == expected_path
    capacity_error = scheduler.request_kv_capacity_error(
        request, decode_path=request_data.decode_path
    )
    if max_new_tokens <= 51:
        assert capacity_error is None
    else:
        assert "KV cache" in capacity_error
    if expected_path == "plain":
        assert request_data.fallback_reason == "speculative_kv_reserve"
        assert request.cache_salt.startswith("omni:plain:")
    else:
        assert request_data.fallback_reason is None


def plain_fallback_scheduler() -> tuple[OmniScheduler[SGLangARRequestData], Req, Req]:
    """Create one active spec request and one queued plain request."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.enable_plain_fallback = True
    scheduler.decode_path = "spec"
    scheduler.speculative_steps_since_plain = 1
    scheduler.draft_algorithm = SpeculativeAlgorithm.DFLASH
    scheduler.speculative_future_map = Mock()
    scheduler.plain_future_map = Mock()
    request = Req(
        rid="spec",
        origin_input_text="",
        origin_input_ids=[1],
        sampling_params=SamplingParams(max_new_tokens=8),
    )
    request.omni_data = SGLangARRequestData(req=request, decode_path="spec")
    request._omni_terminal_claimed = (
        False  # noqa: leading-underscore  # scheduler request contract
    )
    scheduler.running_batch = ScheduleBatch(reqs=[request], batch_is_full=False)
    scheduler.last_batch = scheduler.running_batch
    scheduler.cur_batch = None
    scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    scheduler._pending_chunked_abort_req = (
        None  # noqa: leading-underscore  # upstream scheduler contract
    )
    scheduler.async_pending = None
    scheduler.inflight_steps = InflightSteps()
    scheduler.decode_batch_states = {
        "spec": omni_scheduler_module.DecodeBatchState(
            running_batch=scheduler.running_batch,
            chunked_reqs=scheduler.chunked_reqs,
        ),
        "plain": omni_scheduler_module.DecodeBatchState(
            running_batch=ScheduleBatch(reqs=[], batch_is_full=False),
            chunked_reqs=IndexedReqList(ListKind.CHUNKED),
        ),
    }
    plain_request = Req(
        rid="plain",
        origin_input_text="",
        origin_input_ids=[1],
        sampling_params=SamplingParams(max_new_tokens=8),
    )
    plain_request.omni_data = SGLangARRequestData(
        req=plain_request, decode_path="plain"
    )
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    move([plain_request], scheduler.waiting_queue)
    init_sync_request_build_state(scheduler)
    return scheduler, request, plain_request


@pytest.mark.parametrize("speculative_rows", [1, 20])
def test_plain_fallback_weights_sparse_traffic_without_starvation(
    speculative_rows: int,
) -> None:
    """A lone plain row must not take half the turns from a large spec batch."""
    scheduler, request, plain_request = plain_fallback_scheduler()
    scheduler.running_batch.reqs = [request] + [
        Req(
            rid=f"spec-{index}",
            origin_input_text="",
            origin_input_ids=[1],
            sampling_params=SamplingParams(max_new_tokens=8),
        )
        for index in range(speculative_rows - 1)
    ]
    selected_paths = []
    for _ in range(10):
        scheduler.select_next_decode_path()
        selected_paths.append(scheduler.decode_path)
    assert "plain" in selected_paths
    assert "spec" in selected_paths
    assert selected_paths.count("plain") == (5 if speculative_rows == 1 else 3)
    move([plain_request], KeyedReqList(ListKind.PREFILL_LAUNCHED))
    scheduler.select_next_decode_path()
    assert scheduler.decode_path == "spec"


def test_plain_fallback_rotates_paths_and_cancels_parked_requests() -> None:
    """A sparse plain request must run while a speculative request stays live."""
    scheduler, request, _ = plain_fallback_scheduler()
    scheduler.select_next_decode_path()
    assert scheduler.spec_algorithm.is_none()
    assert scheduler.future_map is scheduler.plain_future_map
    assert scheduler.find_request_data("spec") is request.omni_data
    assert scheduler.flush_cache() is False
    assert scheduler.mark_running_request_aborted("spec")
    assert request.to_finish is not None
    scheduler.select_next_decode_path()
    assert scheduler.running_batch.reqs == [request]
    assert scheduler.spec_algorithm == SpeculativeAlgorithm.DFLASH
    assert scheduler.future_map is scheduler.speculative_future_map


@pytest.mark.parametrize("ready_path", ["plain", "spec", None])
def test_plain_fallback_does_not_idle_on_a_blocked_path(
    monkeypatch: pytest.MonkeyPatch, ready_path: Literal["plain", "spec"] | None
) -> None:
    """An inadmissible queued path must not idle a different running path."""
    scheduler, request, waiting_request = plain_fallback_scheduler()
    if ready_path == "plain":
        scheduler.speculative_steps_since_plain = 0
        scheduler.decode_path = "plain"
        request.omni_data.decode_path = "plain"
        waiting_request.omni_data.decode_path = "spec"
        scheduler.decode_batch_states = {
            "plain": omni_scheduler_module.DecodeBatchState(
                running_batch=scheduler.running_batch,
                chunked_reqs=scheduler.chunked_reqs,
                last_batch=scheduler.last_batch,
            ),
            "spec": omni_scheduler_module.DecodeBatchState(
                running_batch=ScheduleBatch(reqs=[], batch_is_full=False),
                chunked_reqs=IndexedReqList(ListKind.CHUNKED),
            ),
        }
    else:
        pass
    attempted_paths: list[str] = []

    def prepare_batch(
        current_scheduler: OmniScheduler[SGLangARRequestData],
        running_batch: ScheduleBatch,
        last_batch: ScheduleBatch | None,
    ) -> NextBatchPlan:
        attempted_paths.append(current_scheduler.decode_path)
        assert len(attempted_paths) <= 2
        return NextBatchPlan(
            batch_to_run=(
                running_batch if current_scheduler.decode_path == ready_path else None
            ),
            running_batch=running_batch,
        )

    monkeypatch.setattr(
        sglang_scheduler_module.Scheduler, "get_next_batch_to_run", prepare_batch
    )

    batch = scheduler.get_next_batch_to_run()

    if ready_path is None:
        assert batch is None
        assert scheduler.last_batch is None
    else:
        assert len(attempted_paths) == 2
        assert attempted_paths[0] != attempted_paths[1]
        assert batch.reqs == [request]
        assert scheduler.decode_path == ready_path
        assert batch is scheduler.running_batch


@pytest.mark.parametrize("last_row_fits", [True, False])
def test_plain_fallback_retracts_active_rows_before_touching_parked_kv(
    monkeypatch: pytest.MonkeyPatch, last_row_fits: bool
) -> None:
    scheduler, request, parked_request = plain_fallback_scheduler()
    active_batch = scheduler.running_batch
    retracted_request = Req(
        rid="second-spec",
        origin_input_text="",
        origin_input_ids=[2],
        sampling_params=SamplingParams(max_new_tokens=8),
    )
    active_batch.reqs.append(retracted_request)
    request.kv.req_pool_idx = 0
    retracted_request.kv.req_pool_idx = 1
    parked_request.kv.req_pool_idx = 2
    parked_batch = ScheduleBatch(reqs=[parked_request], batch_is_full=False)
    scheduler.decode_batch_states["plain"] = omni_scheduler_module.DecodeBatchState(
        running_batch=parked_batch,
        chunked_reqs=IndexedReqList(ListKind.CHUNKED),
        last_batch=parked_batch,
    )
    scheduler.waiting_queue = []

    def filter_active_batch(*, keep_indices: list[int] | None = None) -> None:
        if keep_indices is not None:
            active_batch.reqs = [active_batch.reqs[index] for index in keep_indices]

    active_batch.filter_batch = filter_active_batch
    active_batch.check_decode_mem = Mock(
        side_effect=[False, last_row_fits, last_row_fits]
    )
    monkeypatch.setattr(
        omni_scheduler_module, "decode_retraction_order", lambda reqs: [0, 1]
    )
    scheduler.new_token_ratio_tracker = Mock()
    scheduler.metrics_reporter = SimpleNamespace(
        num_retracted_reqs=0, enable_metrics=True, metrics_collector=Mock()
    )
    scheduler.req_to_token_pool = Mock()
    scheduler.token_to_kv_pool_allocator = Mock()
    scheduler.tree_cache = Mock()
    bind_request_retirer(scheduler)
    scheduler.request_retirer.retract = Mock(return_value=True)
    scheduler.hisparse_coordinator = None
    release_parked_requests = Mock(return_value=[])
    monkeypatch.setattr(omni_scheduler_module, "retract_all", release_parked_requests)
    monkeypatch.setattr(
        scheduler,
        "_add_request_to_queue",  # noqa: leading-underscore
        lambda request, is_retracted: scheduler.waiting_queue.append(request),
    )
    native_update = Mock(return_value=active_batch)
    monkeypatch.setattr(
        sglang_scheduler_module.Scheduler, "update_running_batch", native_update
    )

    assert scheduler.update_running_batch(active_batch) is active_batch

    scheduler.request_retirer.retract.assert_called_once_with(
        retracted_request, evict_for_req_count=1, offload_kv=False
    )
    native_update.assert_called_once_with(scheduler, active_batch)
    assert active_batch.reqs == [request]
    if last_row_fits:
        release_parked_requests.assert_not_called()
        assert scheduler.waiting_queue == [retracted_request]
        assert scheduler.decode_batch_states["plain"].running_batch is parked_batch
    else:
        assert release_parked_requests.call_args.kwargs["reqs"] == [parked_request]
        assert scheduler.waiting_queue == [retracted_request, parked_request]
        assert scheduler.decode_batch_states["plain"].running_batch.is_empty()
        assert scheduler.decode_batch_states["plain"].last_batch is None
    assert parked_request.omni_data.decode_path == "plain"


def test_omni_scheduler_fish_abort_during_step_suppresses_chunk_and_result() -> None:
    """A Fish abort landing mid-step defers per-request cleanup to the
    upstream FINISH_ABORT path, leaves the buffered codes unconsumed, and
    ships neither the pending stream chunk nor the terminal result."""
    from sglang_omni.models.fishaudio_s2_pro.request_builders import (
        make_tts_scheduler_adapters,
    )
    from tests.unit_test.fixtures.fish_fakes import (
        FakeFishTokenizer,
        make_s2pro_payload,
    )

    _, result_adapter, stream_output_builder = make_tts_scheduler_adapters(
        tokenizer=FakeFishTokenizer()
    )
    adapted: list = []
    cleaned: list = []
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.inbox = Queue()
    scheduler.abort_callback = cleaned.append
    scheduler.request_finished_callback = None
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.completed_request_ids = {}
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.stream_output_builder = stream_output_builder

    def tracking_result_adapter(data):
        adapted.append(data)
        return result_adapter(data)

    scheduler.result_adapter = tracking_result_adapter
    scheduler.waiting_queue = []
    init_sync_request_build_state(scheduler)

    codes = torch.full((11, 1), 7, dtype=torch.long)
    data = SimpleNamespace(
        stage_payload=make_s2pro_payload(
            request_id="req-fish", params={"stream": True}
        ),
        latest_stream_code_chunk=codes,
        output_codes=[codes],
    )
    req = SimpleNamespace(
        rid="req-fish",
        to_finish=None,
        finished=lambda: False,
        finished_reason=None,
        kv=ReqKvInfo(req_pool_idx=1),
        is_retracted=False,
        omni_data=data,
        _omni_terminal_claimed=False,
    )
    data.req = req
    batch = SimpleNamespace(reqs=[req], batch_is_full=True)
    scheduler.running_batch = batch
    scheduler.cur_batch = batch
    scheduler.last_batch = None

    scheduler.abort("req-fish")

    assert req in batch.reqs
    assert req.to_finish.to_json()["type"] == "abort"
    assert cleaned == []

    sched_output = SimpleNamespace(
        requests=[SimpleNamespace(request_id="req-fish", data=data)],
        chunked_request=None,
    )
    mr_output = SimpleNamespace(outputs={"req-fish": object()})
    scheduler.emit_stream_output(sched_output, mr_output)

    assert scheduler.outbox.empty()
    assert data.latest_stream_code_chunk is codes
    assert len(data.output_codes) == 1 and data.output_codes[0] is codes

    req.finished = lambda: True
    scheduler.stream_output([req])

    assert adapted == []
    assert cleaned == ["req-fish"]
    assert scheduler.outbox.empty()
    assert req.omni_data is None
    assert data.req is req


def test_stream_output_sets_finish_reason_and_drains_runner_before_terminal() -> None:
    """The runner hook must fire on a non-abort finish, and strictly before the
    terminal payload lands on the shared outbox."""
    calls: list[tuple[str, object, str | None, int]] = []
    scheduler = object.__new__(OmniScheduler)
    init_terminal_output_state(scheduler)
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.result_adapter = lambda data: {"ok": True}

    data = SimpleNamespace(prefill_input_embeds=None, decode_input_embeds=None)
    scheduler.model_runner = SimpleNamespace(
        on_request_finished=lambda rid, req_data: calls.append(
            (rid, req_data, req_data.finish_reason, scheduler.outbox.qsize())
        )
    )
    finished_reason = SimpleNamespace(to_json=lambda: {"type": "stop"})
    req = SimpleNamespace(
        rid="req-1",
        beam_group=None,
        finished=lambda: True,
        finished_reason=finished_reason,
        output_ids=[7],
        omni_data=data,
        _omni_terminal_claimed=False,
    )
    data.req = req

    scheduler.stream_output([req])

    # qsize 0 at call time proves the flush is ordered ahead of the result.
    assert calls == [("req-1", data, "stop", 0)]
    assert scheduler.outbox.qsize() == 1
    assert scheduler.outbox.get().type == "result"
    assert req.omni_data is None
    assert data.req is req


def test_crash_propagates_while_deferred_copies_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stuck copy delayed the scheduler error that the stage reports to every request."""
    scheduler = object.__new__(OmniScheduler)
    init_sync_request_build_state(scheduler)
    scheduler.enable_async_decode = False
    scheduler.should_run_top_priority_stream = False
    scheduler.prefill_start_done = {"active", "queued"}
    end_trace = Mock()
    monkeypatch.setattr(omni_scheduler_module, "_emit_model_path_end", end_trace)
    scheduler.aborted_request_ids = set()
    scheduler.max_running_requests = 2
    scheduler.outbox = Queue()
    scheduler.shutdown_lock = threading.Lock()
    scheduler.shutdown_callback = None
    scheduler.async_d2h_worker = None
    copying = threading.Event()
    release = threading.Event()
    queued_copy = threading.Event()
    finish = Mock()

    def wait_for_copy() -> None:
        copying.set()
        assert release.wait(timeout=5)

    def fail_loop() -> None:
        active = DeferredResult(
            lambda: PreparedResult(wait_for_copy=wait_for_copy, finish=finish),
            buffer_bytes=8,
        )
        queued = DeferredResult(
            lambda: PreparedResult(wait_for_copy=queued_copy.set, finish=finish),
            buffer_bytes=8,
        )
        assert scheduler.reserve_request_result("active", 8)
        scheduler.defer_request_result("active", active)
        assert copying.wait(timeout=5)
        assert scheduler.reserve_request_result("queued", 8)
        scheduler.defer_request_result("queued", queued)
        raise RuntimeError("scheduler failed")

    scheduler.event_loop_normal = fail_loop
    with (
        ThreadPoolExecutor(max_workers=1) as results,
        ThreadPoolExecutor(max_workers=1) as stage,
    ):
        scheduler.result_executor = results
        run = stage.submit(scheduler.start)
        try:
            with pytest.raises(RuntimeError, match="scheduler failed"):
                run.result(timeout=2)
            assert set(scheduler.pending_results) == {"active", "queued"}
            assert not queued_copy.is_set()
            assert [
                (event.args[0], event.kwargs["status"])
                for event in end_trace.call_args_list
            ] == [("active", "error"), ("queued", "error")]
        finally:
            release.set()
    assert queued_copy.is_set()
    finish.assert_not_called()
    assert not scheduler.pending_results
    assert end_trace.call_count == 2
    assert scheduler.outbox.empty()


def test_copy_finishing_during_scheduler_failure_keeps_error_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy that finished during crash cleanup reported an abort instead of the scheduler error."""
    scheduler = object.__new__(OmniScheduler)
    init_sync_request_build_state(scheduler)
    scheduler.enable_async_decode = False
    scheduler.should_run_top_priority_stream = False
    scheduler.prefill_start_done = {"pending"}
    scheduler.aborted_request_ids = set()
    scheduler.max_running_requests = 1
    scheduler.outbox = Queue()
    scheduler.shutdown_lock = threading.Lock()
    scheduler.shutdown_callback = None
    scheduler.async_d2h_worker = None
    end_trace = Mock()
    monkeypatch.setattr(omni_scheduler_module, "_emit_model_path_end", end_trace)

    def fail_loop() -> None:
        assert scheduler.reserve_request_result("pending", 8)
        raise RuntimeError("scheduler failed")

    def finish_during_shutdown() -> None:
        results.submit(scheduler.complete_request_result, "pending", None).result(
            timeout=5
        )

    scheduler.event_loop_normal = fail_loop
    scheduler.shutdown_request_build_executor = finish_during_shutdown
    with ThreadPoolExecutor(max_workers=1) as results:
        scheduler.result_executor = results
        with pytest.raises(RuntimeError, match="scheduler failed"):
            scheduler.start()
    end_trace.assert_called_once()
    assert end_trace.call_args.kwargs["status"] == "error"
    assert not scheduler.pending_results
    assert scheduler.outbox.empty()


@pytest.mark.parametrize("status", ["success", "error", "aborted"])
def test_deferred_result_keeps_scheduler_trace_stage(
    status: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A result worker or off-thread abort attributed the end event to the default stage."""
    scheduler = object.__new__(OmniScheduler)
    init_terminal_output_state(scheduler)
    scheduler.running = True
    scheduler.prefill_start_done = {"slow"}
    scheduler.session_bridge = None
    scheduler.aborted_request_ids = set()
    scheduler.max_running_requests = 1
    scheduler.outbox = Queue()
    recorder = event_recorder.RequestEventRecorder()
    monkeypatch.setattr(event_recorder, "RECORDER", recorder)
    path = recorder.start("deferred", str(tmp_path), "coordinator")
    token = event_recorder.set_active_stage("asr")
    try:
        event_recorder.emit_model_path_start("slow")
        assert scheduler.reserve_request_result("slow", 8)
        message = OutgoingMessage(
            request_id="slow",
            type="error" if status == "error" else "result",
            data=None,
        )
        with ThreadPoolExecutor(max_workers=1) as worker:
            if status == "aborted":
                worker.submit(scheduler.abort, "slow").result()
            else:
                pass
            worker.submit(scheduler.complete_request_result, "slow", message).result()
    finally:
        event_recorder.reset_active_stage(token)
        recorder.stop(wait=True)
    events = [json.loads(line) for line in Path(path).read_text().splitlines()]
    assert [(event["event_name"], event["stage"]) for event in events] == [
        ("model_path_start", "asr"),
        ("model_path_end", "asr"),
    ]
    assert events[-1]["metadata"]["status"] == status


@pytest.mark.parametrize(
    "outcome",
    [
        "complete",
        "abort",
        "abort_during_copy",
        "pause",
        "error",
        "prepare_error",
        "bytes",
        "stop",
    ],
)
def test_slow_host_result_does_not_hold_up_other_requests(
    outcome: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow result must release its request and let ordinary results overtake it."""
    scheduler = object.__new__(OmniScheduler)
    init_terminal_output_state(scheduler)
    init_sync_request_build_state(scheduler)
    scheduler.admin_lock = threading.Lock()
    scheduler.pause_state = PauseState()
    scheduler.waiting_queue = []
    scheduler.cur_batch = scheduler.running_batch = scheduler.last_batch = None
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.shutdown_lock = threading.Lock()
    scheduler.shutdown_callback = None
    scheduler.async_d2h_worker = None
    scheduler.running = True
    scheduler.max_running_requests = 2 if outcome == "pause" else 1
    if outcome == "bytes":
        scheduler.max_running_requests = 8
        scheduler.max_pending_result_bytes = 15
    else:
        pass
    traces = []
    monkeypatch.setattr(
        omni_scheduler_module,
        "_emit_model_path_end",
        lambda rid, *, status, stage=None: traces.append((rid, status)),
    )
    started = threading.Event()
    release = threading.Event()

    prepared = []
    finished = []
    copies = []
    queued_copy_started = threading.Event()
    copy_done = threading.Event()

    def prepare(rid: str):
        prepared.append(rid)
        if rid == "failed":
            raise ValueError("preparation failed")
        else:
            pass

        def finish() -> StagePayload:
            finished.append(rid)
            started.set()
            assert release.wait(timeout=5)
            if outcome == "error":
                raise ValueError("alignment failed")
            else:
                return new_stage_payload(rid)

        def wait_for_copy() -> None:
            copies.append(rid)
            if rid == "queued":
                queued_copy_started.set()
                assert copy_done.wait(timeout=5)
            elif outcome == "abort_during_copy":
                started.set()
                assert copy_done.wait(timeout=5)
            else:
                pass

        return PreparedResult(wait_for_copy=wait_for_copy, finish=finish)

    def completed_request(request_id: str) -> SimpleNamespace:
        scheduler.prefill_start_done.add(request_id)
        data = SimpleNamespace(prefill_input_embeds=None, decode_input_embeds=None)
        data.req = SimpleNamespace(
            rid=request_id,
            beam_group=None,
            finished=lambda: True,
            finished_reason=None,
            output_ids=[1],
            omni_data=data,
            _omni_terminal_claimed=False,
        )
        return data.req

    slow = completed_request("slow")
    scheduler.result_adapter = lambda data: DeferredResult(
        lambda: prepare(data.req.rid), buffer_bytes=8
    )
    try:
        if outcome == "prepare_error":
            scheduler.stream_output([completed_request("failed")])
            failed = scheduler.outbox.get_nowait()
            assert failed.type == "error"
            assert str(failed.data) == "preparation failed"
            assert scheduler.active_request_ids() == []
            assert not scheduler.pending_results
            assert traces == [("failed", "error")]
            traces.clear()
            prepared.clear()
        else:
            pass
        scheduler.stream_output([slow])
        assert started.wait(timeout=5)
        assert slow.omni_data is None
        assert scheduler.active_request_ids() == ["slow"]
        if outcome == "pause":
            scheduler.stream_output([completed_request("queued")])
            assert scheduler.active_request_ids() == ["queued", "slow"]
        else:
            pass
        assert not traces
        scheduler.stream_output([completed_request("overflow")])
        assert traces == [("overflow", "error")]
        assert prepared == (["slow", "queued"] if outcome == "pause" else ["slow"])
        rejected = scheduler.outbox.get_nowait()
        assert rejected.request_id == "overflow"
        assert rejected.type == "error"
        assert isinstance(rejected.data, QueueFullError)
        scheduler.result_adapter = lambda data: new_stage_payload("plain")
        scheduler.stream_output([completed_request("plain")])
        plain = scheduler.outbox.get_nowait()
        assert plain.request_id == "plain"
        assert plain.type == "result"
        assert scheduler.outbox.empty()
        assert traces == [("overflow", "error"), ("plain", "success")]
        if outcome == "stop":
            scheduler.scheduler_thread_id = threading.get_ident()
            stopped = threading.Event()

            def stop_from_stage() -> None:
                scheduler.stop()
                stopped.set()

            stage = threading.Thread(target=stop_from_stage)
            stage.start()
            assert stopped.wait(timeout=2)
            stage.join(timeout=2)
            assert scheduler.result_executor is not None
        elif outcome in {"abort", "abort_during_copy"}:
            scheduler.enable_overlap = True
            scheduler.abort("slow")
            assert scheduler.active_request_ids() == []
            assert scheduler.pending_results["slow"].buffer_bytes == 8
        elif outcome == "pause":
            response = scheduler.admin_pause_generation({"mode": "abort"})
            assert response["success"]
            assert response["data"]["num_paused_requests"] == 2
            assert scheduler.active_request_ids() == []
            for rid in ("queued", "slow"):
                dropped = scheduler.outbox.get_nowait()
                assert dropped.request_id == rid
                assert dropped.type == "error"
                assert isinstance(dropped.data, AdminDroppedRequestError)
            assert (
                scheduler.admin_pause_generation({"mode": "abort"})["data"][
                    "num_paused_requests"
                ]
                == 0
            )
            release.set()
            assert queued_copy_started.wait(timeout=5)
            assert "queued" in scheduler.pending_results
            assert scheduler.pending_results["queued"].buffer_bytes == 8
            scheduler.max_running_requests = 1
            with pytest.raises(QueueFullError):
                scheduler.reserve_request_result("over-limit", 1)
        else:
            pass
    finally:
        copy_done.set()
        release.set()
        scheduler.shutdown_resources()
    assert copies == (["slow", "queued"] if outcome == "pause" else ["slow"])
    assert finished == ([] if outcome == "abort_during_copy" else ["slow"])
    assert not scheduler.pending_results
    assert scheduler.active_request_ids() == []
    if outcome in {"abort", "abort_during_copy", "pause", "stop"}:
        assert scheduler.outbox.empty()
        assert sorted(traces[2:]) == (
            [("queued", "aborted"), ("slow", "aborted")]
            if outcome == "pause"
            else [("slow", "aborted")]
        )
    else:
        assert traces[2:] == [("slow", "error" if outcome == "error" else "success")]
        terminal = scheduler.outbox.get_nowait()
        assert terminal.request_id == "slow"
        if outcome == "error":
            assert terminal.type == "error"
            assert str(terminal.data) == "alignment failed"
        else:
            assert terminal.type == "result"
            assert terminal.data.request_id == "slow"
    assert scheduler.outbox.empty()


def test_stream_output_cleans_request_when_runner_finish_hook_fails() -> None:
    scheduler = object.__new__(OmniScheduler)
    init_terminal_output_state(scheduler)
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    cleanup_calls: list[str] = []
    scheduler.request_finished_callback = cleanup_calls.append

    def fail_finish_hook(_rid, _data):
        raise RuntimeError("finish hook failed")

    scheduler.model_runner = SimpleNamespace(on_request_finished=fail_finish_hook)
    data = SimpleNamespace(prefill_input_embeds=None, decode_input_embeds=None)
    req = SimpleNamespace(
        rid="req-hook-error",
        finished=lambda: True,
        finished_reason=None,
        output_ids=[],
        omni_data=data,
        _omni_terminal_claimed=False,
    )
    data.req = req

    scheduler.stream_output([req])

    assert req.omni_data is None
    assert data.req is req
    assert cleanup_calls == ["req-hook-error"]
    error = scheduler.outbox.get_nowait()
    assert error.type == "error"
    assert "finish hook failed" in str(error.data)


def test_stream_output_releases_request_when_terminal_flush_fails() -> None:
    scheduler = object.__new__(OmniScheduler)
    init_terminal_output_state(scheduler)
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    cleanup_calls: list[str] = []
    scheduler.request_finished_callback = cleanup_calls.append

    def fail_flush(_rid, _data):
        raise RuntimeError("flush failed")

    scheduler.stream_output_builder = SimpleNamespace(flush=fail_flush)
    scheduler.result_adapter = lambda _data: pytest.fail(
        "the result adapter must not run after a failed terminal flush"
    )
    data = SimpleNamespace(prefill_input_embeds=None, decode_input_embeds=None)
    req = SimpleNamespace(
        rid="req-flush-error",
        beam_group=None,
        finished=lambda: True,
        finished_reason=None,
        output_ids=[],
        omni_data=data,
        _omni_terminal_claimed=False,
    )
    data.req = req

    scheduler.stream_output([req])

    assert cleanup_calls == ["req-flush-error"]
    assert req.omni_data is None
    error = scheduler.outbox.get_nowait()
    assert error.type == "error"
    assert "flush failed" in str(error.data)


def test_stream_output_atomically_claims_request_data_against_abort() -> None:
    data_read_started = threading.Event()
    abort_started = threading.Event()
    abort_done = threading.Event()

    class InstrumentedRLock:
        def __init__(self):
            self.lock = threading.RLock()
            self.owner: int | None = None
            self.contender_waiting = threading.Event()

        def __enter__(self):
            thread_id = threading.get_ident()
            if self.owner is not None and self.owner != thread_id:
                self.contender_waiting.set()
            self.lock.acquire()
            self.owner = thread_id
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            self.owner = None
            self.lock.release()

        def is_owned_by_current_thread(self) -> bool:
            return self.owner == threading.get_ident()

    terminal_lock = InstrumentedRLock()

    class Request:
        def __init__(self, data):
            self.rid = "req-terminal-abort-race"
            self.beam_group = None
            self.omni_data_value = data
            self.output_ids = []
            self.finished_reason = None
            self.is_retracted = False
            self.to_finish = None
            self.kv = ReqKvInfo()
            self._omni_terminal_claimed = (
                False  # noqa: leading-underscore  # production name
            )

        @property
        def omni_data(self):
            data_read_started.set()
            assert abort_started.wait(timeout=1)
            if terminal_lock.is_owned_by_current_thread():
                # New code: prove abort has reached and is blocked on the lock
                # before allowing the terminal data read to complete.
                assert terminal_lock.contender_waiting.wait(timeout=1)
            else:
                # Negative control for the old unlocked code: wait until abort
                # has detached the request, so this read deterministically
                # returns None and exposes the race.
                assert abort_done.wait(timeout=1)
            return self.omni_data_value

        @omni_data.setter
        def omni_data(self, value):
            self.omni_data_value = value

        def finished(self):
            return True

    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.inbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.completed_request_ids = {}
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    abort_cleanup: list[str] = []
    finished_cleanup: list[str] = []
    scheduler.abort_callback = abort_cleanup.append
    scheduler.request_finished_callback = finished_cleanup.append
    scheduler.result_adapter = lambda _data: {"ok": True}
    scheduler.model_runner = None
    scheduler.stream_output_builder = None
    scheduler.tree_cache = None
    scheduler.waiting_queue = []
    init_sync_request_build_state(scheduler)
    scheduler.request_admission_lock = terminal_lock

    data = SimpleNamespace(
        prefill_input_embeds=None,
        decode_input_embeds=None,
    )
    req = Request(data)
    data.req = req
    batch = SimpleNamespace(reqs=[req], batch_is_full=True)
    scheduler.running_batch = batch
    scheduler.cur_batch = batch
    scheduler.last_batch = None

    def abort_request() -> None:
        assert data_read_started.wait(timeout=1)
        abort_started.set()
        scheduler.abort(req.rid)
        abort_done.set()

    abort_thread = threading.Thread(target=abort_request)
    abort_thread.start()
    scheduler.stream_output([req])
    abort_thread.join(timeout=1)

    assert not abort_thread.is_alive()
    assert abort_done.is_set()
    assert req.omni_data_value is None
    assert data.req is req
    assert finished_cleanup == [req.rid]
    assert abort_cleanup == [req.rid]
    assert scheduler.outbox.get_nowait().type == "result"


def test_an_abort_before_the_release_leaves_a_finished_request_to_its_result_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancel between a request's finish and its release must not free its KV, which the scheduler thread is about to release."""
    releases: list[tuple[str, int]] = []
    monkeypatch.setattr(
        request_retirer_module,
        "release_kv_cache",
        lambda req, _cache, *, checkpoint: releases.append(
            (req.rid, threading.get_ident())
        ),
    )
    scheduler = construct_omni_scheduler(monkeypatch)
    bind_request_retirer(scheduler)
    sent, cancelled = (
        make_abortable_req(
            request_id,
            omni_data=SimpleNamespace(
                prefill_input_embeds=None, decode_input_embeds=None
            ),
            finished_reason=FINISH_LENGTH(length=1),
            finished_len=1,
            output_ids=[7],
            kv=ReqKvInfo(req_pool_idx=row),
        )
        for row, request_id in enumerate(("sent", "cancelled"))
    )
    batch = SimpleNamespace(reqs=[sent, cancelled], batch_is_full=True)
    scheduler.running_batch = batch
    scheduler.cur_batch = batch
    scheduler.last_batch = None

    def cancel_the_other_request() -> None:
        abort_thread = threading.Thread(target=scheduler.abort, args=(cancelled.rid,))
        abort_thread.start()
        abort_thread.join(timeout=1)
        assert not abort_thread.is_alive()

    scheduler.result_adapter = lambda _data: {"ok": True}
    release_then_stream(
        stream=lambda: scheduler.stream_output(batch.reqs),
        reqs=batch.reqs,
        release_ops=[
            partial(scheduler.release_request_kv_cache, sent),
            cancel_the_other_request,
            partial(scheduler.release_request_kv_cache, cancelled),
        ],
    )

    scheduler_thread_id = threading.get_ident()
    assert releases == [
        ("sent", scheduler_thread_id),
        ("cancelled", scheduler_thread_id),
    ]


def test_abort_after_terminal_close_runs_its_own_cleanup() -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.inbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.completed_request_ids = {}
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.waiting_queue = []
    scheduler.tree_cache = None
    cleaned: list[str] = []
    scheduler.abort_callback = cleaned.append
    init_sync_request_build_state(scheduler)

    data = SimpleNamespace()
    req = make_abortable_req(
        "req-abort-after-close",
        omni_data=data,
        _omni_terminal_claimed=True,
        finished_reason=object(),
        kv=ReqKvInfo(),
    )
    data.req = req
    batch = SimpleNamespace(reqs=[req], batch_is_full=True)
    scheduler.running_batch = batch
    scheduler.cur_batch = batch
    scheduler.last_batch = None

    assert scheduler.close_completed_request(req) is False
    assert req.omni_data is None
    assert batch.reqs == [req]

    scheduler.abort(req.rid)

    assert cleaned == [req.rid]
    assert batch.reqs == [req]


def test_abort_publishes_request_id_before_marking_terminal_finish() -> None:
    class ObservedRLock:
        def __init__(self):
            self.lock = threading.RLock()
            self.owner: int | None = None
            self.contender_waiting = threading.Event()

        def __enter__(self):
            thread_id = threading.get_ident()
            if self.owner is not None and self.owner != thread_id:
                self.contender_waiting.set()
            self.lock.acquire()
            self.owner = thread_id
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            self.owner = None
            self.lock.release()

    scheduler = object.__new__(OmniScheduler)
    init_sync_request_build_state(scheduler)
    scheduler.request_admission_lock = ObservedRLock()
    scheduler.outbox = Queue()
    scheduler.inbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.completed_request_ids = {}
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    cleaned: list[str] = []
    scheduler.abort_callback = cleaned.append
    scheduler.request_finished_callback = None
    scheduler.result_adapter = lambda _data: pytest.fail(
        "an abort-winning terminal request must not be adapted"
    )
    scheduler.tree_cache = None
    scheduler.waiting_queue = []

    data = SimpleNamespace(prefill_input_embeds=None, decode_input_embeds=None)
    req = SimpleNamespace(
        rid="req-abort-wins",
        output_ids=[],
        finished_reason=None,
        is_retracted=False,
        to_finish=None,
        kv=ReqKvInfo(),
        omni_data=data,
        _omni_terminal_claimed=False,
    )
    req.finished = lambda: req.to_finish is not None
    data.req = req
    batch = SimpleNamespace(reqs=[req], batch_is_full=True)
    scheduler.running_batch = batch
    scheduler.cur_batch = batch
    scheduler.last_batch = None

    mark_started = threading.Event()

    def controlled_mark(request_id: str) -> bool:
        assert request_id in scheduler.aborted_request_ids
        req.to_finish = object()
        mark_started.set()
        assert scheduler.request_admission_lock.contender_waiting.wait(timeout=1)
        return True

    scheduler.mark_running_request_aborted = controlled_mark
    thread_errors: list[BaseException] = []

    def run_in_thread(fn) -> None:
        try:
            fn()
        except BaseException as exc:
            thread_errors.append(exc)

    abort_thread = threading.Thread(
        target=run_in_thread,
        args=(lambda: scheduler.abort(req.rid),),
    )
    abort_thread.start()
    assert mark_started.wait(timeout=1)

    terminal_thread = threading.Thread(
        target=run_in_thread,
        args=(lambda: scheduler.stream_output([req]),),
    )
    terminal_thread.start()
    abort_thread.join(timeout=1)
    terminal_thread.join(timeout=1)

    assert not abort_thread.is_alive()
    assert not terminal_thread.is_alive()
    assert thread_errors == []
    assert scheduler.aborted_request_ids == {req.rid}
    assert req.omni_data is None
    assert cleaned == [req.rid]
    assert scheduler.outbox.empty()


def test_terminal_request_data_is_collectable_without_cyclic_gc() -> None:
    class Request:
        pass

    class RequestData:
        pass

    scheduler = object.__new__(OmniScheduler)
    init_terminal_output_state(scheduler)
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.result_adapter = lambda _data: None

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        req = Request()
        req.rid = "req-collectable"
        req.finished = lambda: True
        req.finished_reason = None
        req.output_ids = []
        req.beam_group = None
        req._omni_terminal_claimed = (
            False  # noqa: leading-underscore  # production name
        )
        data = RequestData()
        data.prefill_input_embeds = None
        data.decode_input_embeds = None
        req.omni_data = data
        data.req = req
        req_ref = weakref.ref(req)
        data_ref = weakref.ref(data)

        scheduler.stream_output([req])

        del req
        del data
        assert req_ref() is None
        assert data_ref() is None
    finally:
        if gc_was_enabled:
            gc.enable()


def test_stream_output_skips_runner_hook_for_aborted_requests() -> None:
    calls: list[str] = []
    scheduler = object.__new__(OmniScheduler)
    init_terminal_output_state(scheduler)
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = {"req-1"}
    scheduler.abort_callback = None
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.model_runner = SimpleNamespace(
        on_request_finished=lambda rid, _data: calls.append(rid)
    )
    data = SimpleNamespace()
    req = SimpleNamespace(
        rid="req-1",
        finished=lambda: True,
        finished_reason=None,
        omni_data=data,
        _omni_terminal_claimed=False,
    )
    data.req = req

    scheduler.stream_output([req])

    assert calls == []
    assert scheduler.outbox.empty()
    assert req.omni_data is None
    assert data.req is req


def test_stream_output_closes_late_stream_ingress() -> None:
    scheduler = object.__new__(OmniScheduler)
    init_terminal_output_state(scheduler)
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.result_adapter = lambda _data: {"ok": True}

    data = SimpleNamespace(prefill_input_embeds=None, decode_input_embeds=None)
    req = SimpleNamespace(
        rid="req-late-stream",
        finished=lambda: True,
        finished_reason=None,
        output_ids=[],
        omni_data=data,
        _omni_terminal_claimed=False,
    )
    data.req = req

    scheduler.stream_output([req])
    scheduler.on_stream_chunk(req.rid, "late")
    scheduler.on_stream_done(req.rid)

    assert req.rid in scheduler.completed_request_ids
    assert req.rid not in scheduler.pending_stream_ingress


@pytest.mark.parametrize("received_during_idle", [False, True])
def test_completed_request_id_is_cleared_on_explicit_readmission(
    received_during_idle: bool,
) -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.tp_size = 1
    scheduler.is_entry_rank = True
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.completed_request_ids = {"req-complete": None}
    scheduler.pending_stream_ingress = {}
    scheduler.inbox = Queue()
    message = IncomingMessage(
        request_id="req-complete",
        type="new_request",
        data=object(),
    )
    scheduler.idle_wait_message = message if received_during_idle else None
    if not received_during_idle:
        scheduler.inbox.put(message)

    new_reqs = scheduler.recv_requests()

    assert new_reqs == [message.data]
    assert "req-complete" not in scheduler.completed_request_ids
    assert scheduler.outbox.empty()
    assert scheduler.idle_wait_message is None
    assert scheduler.recv_requests() == []


def tp_rank_scheduler(tp_rank: int, tp_size: int, placement: str) -> OmniScheduler:
    """One TP rank that owns an expired and a fresh request of its own."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.tp_size = tp_size
    scheduler.is_entry_rank = tp_rank == 0
    scheduler.tp_group = SimpleNamespace(rank=tp_rank, ranks=list(range(tp_size)))
    scheduler.tp_cpu_group = None
    scheduler.device = "cpu"
    scheduler.outbox = Queue()
    scheduler.inbox = Queue()
    scheduler.idle_wait_message = None
    scheduler.abort_callback = None
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.completed_request_ids = {}
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    init_sync_request_build_state(scheduler)

    long_ago = time.perf_counter() - 60.0
    just_now = time.perf_counter()
    expired = make_abortable_req(
        "req-expired",
        time_stats=SimpleNamespace(
            wait_queue_entry_time=long_ago, forward_entry_time=long_ago
        ),
    )
    fresh = make_abortable_req(
        "req-fresh",
        time_stats=SimpleNamespace(
            wait_queue_entry_time=just_now, forward_entry_time=just_now
        ),
    )
    queued = [expired, fresh] if placement == "waiting" else []
    running = [expired, fresh] if placement == "running" else []
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    move(queued, scheduler.waiting_queue)
    scheduler.running_batch = SimpleNamespace(reqs=running, batch_is_full=False)
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.tree_cache = Mock()
    bind_request_retirer(scheduler)
    return scheduler


def schedulable_request_ids(scheduler: OmniScheduler) -> list[str]:
    queued = [request.rid for request in scheduler.waiting_queue]
    running = [
        request.rid
        for request in scheduler.running_batch.reqs
        if request.to_finish is None
    ]
    return queued + running


def install_tp_broadcast(monkeypatch: pytest.MonkeyPatch) -> None:
    published: dict[str, bytes] = {}

    def broadcast_pyobj(
        messages: list[IncomingMessage], rank: int, dist_group: None, src: int
    ) -> list[IncomingMessage]:
        if rank == src:
            published["messages"] = pickle.dumps(messages)
            return messages
        else:
            return pickle.loads(published["messages"])

    monkeypatch.setattr(omni_scheduler_module, "broadcast_pyobj", broadcast_pyobj)


def test_tp_broadcast_sends_large_tensors_through_shared_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pickled view carries its whole relay buffer, once for every tensor, and stops decoding for seconds."""
    published: Queue[bytes] = Queue()
    both_ranks = threading.Barrier(2, timeout=30)
    serialized: list[bytes] = []

    def broadcast_pyobj(
        messages: list[IncomingMessage], rank: int, dist_group: None, src: int
    ) -> list[IncomingMessage]:
        if rank == src:
            published.put(pickle.dumps(messages))
            return messages
        else:
            serialized.append(published.get(timeout=30))
            return pickle.loads(serialized[0])

    monkeypatch.setattr(omni_scheduler_module, "broadcast_pyobj", broadcast_pyobj)
    monkeypatch.setattr(
        omni_scheduler_module.dist, "barrier", lambda group: both_ranks.wait()
    )
    entry = tp_rank_scheduler(0, 2, "waiting")
    follower = tp_rank_scheduler(1, 2, "waiting")
    relay_buffer = torch.arange(3 * 2**19, dtype=torch.float32)
    video_embeds, deepstack_embeds = relay_buffer[: 2**20].view(2, 1024, 512).unbind()
    video_grid = relay_buffer[-3:]
    payload = new_stage_payload("req-video")
    payload.data = {
        "video_embeds": video_embeds,
        "deepstack": [deepstack_embeds, video_embeds],
        "video_grid": video_grid,
    }
    payload.prefetched_stream_done = True
    entry.inbox.put(IncomingMessage(payload.request_id, "new_request", payload))

    with ThreadPoolExecutor(max_workers=1) as entry_thread:
        entry_messages = entry_thread.submit(entry.recv_scheduler_messages)
        (received,) = follower.recv_scheduler_messages()
        (kept,) = entry_messages.result(timeout=30)

    assert len(serialized[0]) < 64 * 1024
    assert kept.data is payload
    assert payload.data["video_embeds"] is video_embeds
    assert received.data.prefetched_stream_done
    data = received.data.data
    assert data["deepstack"][1] is data["video_embeds"]
    assert torch.equal(data["video_embeds"], video_embeds)
    assert torch.equal(data["deepstack"][0], deepstack_embeds)
    assert torch.equal(data["video_grid"], video_grid)
    for pointer in shared_tensor_pointers(pickle.loads(serialized[0])):
        with pytest.raises(RuntimeError, match="FileNotFoundError"):
            pointer.materialize()


def abort_from_stage_thread(scheduler: OmniScheduler, request_id: str) -> None:
    thread_errors: list[BaseException] = []

    def abort_request() -> None:
        try:
            scheduler.abort(request_id)
        except BaseException as exc:
            thread_errors.append(exc)

    thread = threading.Thread(target=abort_request)
    thread.start()
    thread.join(timeout=1)
    assert not thread.is_alive()
    assert thread_errors == []


@pytest.mark.parametrize(
    "tp_size,recheck,expected",
    [(1, True, ["first", "second"]), (1, False, ["first"]), (2, True, ["first"])],
)
def test_scheduler_admits_arrivals_before_prefill_only_when_requested(
    monkeypatch: pytest.MonkeyPatch, tp_size: int, recheck: bool, expected: list[str]
) -> None:
    install_tp_broadcast(monkeypatch)
    scheduler = tp_rank_scheduler(0, tp_size, "idle")
    scheduler.running = True
    scheduler.pause_state = PauseState()
    scheduler.process_admin_requests = lambda: None
    scheduler.get_next_batch_to_run = Mock(side_effect=StopIteration)
    admitted: list[str] = []

    def admit(payloads: list[StagePayload]) -> None:
        admitted.extend(payload.request_id for payload in payloads)
        if len(admitted) == 1:
            scheduler.recheck_inbox_before_prefill = recheck
            scheduler.enqueue(
                IncomingMessage("second", "new_request", new_stage_payload("second"))
            )
        else:
            pass

    scheduler.process_input_requests = admit
    scheduler.enqueue(
        IncomingMessage("first", "new_request", new_stage_payload("first"))
    )
    with pytest.raises(StopIteration):
        scheduler.event_loop_normal()
    assert admitted == expected


@pytest.mark.parametrize("tp_size", [1, 2])
def test_normal_loop_finishes_the_current_tp_step_on_shutdown(tp_size: int) -> None:
    scheduler = tp_rank_scheduler(0, tp_size, "idle")
    scheduler.running = True
    scheduler.pause_state = PauseState()
    scheduler.process_admin_requests = lambda: None
    payload = new_stage_payload("in-flight")

    def receive_during_shutdown() -> list[StagePayload]:
        scheduler.running = False
        return [payload]

    scheduler.recv_requests = receive_during_shutdown
    scheduler.process_input_requests = Mock()
    scheduler.get_next_batch_to_run = lambda: scheduler.running_batch
    scheduler.run_batch = Mock()
    scheduler.process_batch_result = Mock()
    scheduler.event_loop_normal()

    if tp_size == 1:
        scheduler.process_input_requests.assert_not_called()
        scheduler.run_batch.assert_not_called()
    else:
        scheduler.process_input_requests.assert_called_once_with([payload])
        scheduler.run_batch.assert_called_once_with(scheduler.running_batch)


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize(
    "timeout_env,placement",
    [
        ("SGLANG_REQ_WAITING_TIMEOUT", "waiting"),
        ("SGLANG_REQ_RUNNING_TIMEOUT", "running"),
    ],
)
def test_request_timeout_fails_only_the_expired_request(
    monkeypatch: pytest.MonkeyPatch, timeout_env: str, placement: str, tp_size: int
) -> None:
    """The entry rank fails an expired request once, and every rank drops it."""
    monkeypatch.setattr(time, "perf_counter", lambda: 120.0)
    install_tp_broadcast(monkeypatch)
    ranks = [tp_rank_scheduler(rank, tp_size, placement) for rank in range(tp_size)]

    with getattr(envs, timeout_env).override(30.0):
        first_pass = [scheduler.recv_requests() for scheduler in ranks]
        after_first_pass = [schedulable_request_ids(scheduler) for scheduler in ranks]
        second_pass = [scheduler.recv_requests() for scheduler in ranks]

    assert first_pass == second_pass == [[]] * tp_size
    assert after_first_pass == [["req-fresh"]] * tp_size
    failures = []
    while not ranks[0].outbox.empty():
        failures.append(ranks[0].outbox.get_nowait())
    assert [(out.request_id, out.type) for out in failures] == [
        ("req-expired", "error")
    ]
    assert "timeout" in str(failures[0].data)
    assert all(scheduler.outbox.empty() for scheduler in ranks[1:])


@pytest.mark.parametrize(
    "tp_size,has_session_bridge", [(2, False), (2, True), (1, True), (1, False)]
)
@pytest.mark.parametrize("placement", ["waiting", "running"])
def test_off_thread_abort_lands_on_every_tp_rank_in_one_pass(
    monkeypatch: pytest.MonkeyPatch,
    placement: str,
    tp_size: int,
    has_session_bridge: bool,
) -> None:
    """Ranks see a stage thread abort at different times but drop it in one pass."""
    install_tp_broadcast(monkeypatch)
    ranks = [tp_rank_scheduler(rank, tp_size, placement) for rank in range(tp_size)]
    for scheduler in ranks:
        scheduler.scheduler_thread_id = threading.get_ident()
        if has_session_bridge:
            scheduler.session_bridge = SimpleNamespace(
                sessions={}, cancelling_request_id=None, units_by_request_id={}
            )
        else:
            pass

    for follower in ranks[1:]:
        abort_from_stage_thread(follower, "req-expired")
        assert schedulable_request_ids(follower) == ["req-expired", "req-fresh"]
        assert follower.inbox.empty()
    abort_from_stage_thread(ranks[0], "req-expired")
    assert schedulable_request_ids(ranks[0]) == ["req-expired", "req-fresh"]
    for scheduler in ranks:
        assert scheduler.aborted_request_ids == set()
    for scheduler in ranks:
        assert scheduler.recv_requests() == []
    assert [schedulable_request_ids(scheduler) for scheduler in ranks] == [
        ["req-fresh"]
    ] * tp_size
    assert all(scheduler.inbox.empty() for scheduler in ranks)


@pytest.mark.parametrize("tp_size,enable_overlap", [(1, False), (1, True), (2, False)])
def test_stage_abort_before_alignment_reservation(
    monkeypatch: pytest.MonkeyPatch, tp_size: int, enable_overlap: bool
) -> None:
    install_tp_broadcast(monkeypatch)
    ranks = [tp_rank_scheduler(rank, tp_size, "running") for rank in range(tp_size)]
    for scheduler in ranks:
        scheduler.scheduler_thread_id = threading.get_ident()
        scheduler.enable_overlap = enable_overlap
    entry = ranks[0]
    entry.max_running_requests = 2
    entry.running = True
    entry.prefill_start_done.add("req-expired")
    traces = []
    monkeypatch.setattr(
        omni_scheduler_module,
        "_emit_model_path_end",
        lambda rid, *, status: traces.append((rid, status)),
    )

    stage = threading.Thread(target=entry.abort, args=("req-expired",))
    stage.start()
    stage.join(timeout=2)
    assert not stage.is_alive()
    assert not entry.aborted_request_ids
    assert entry.queued_result_aborts == {"req-expired"}
    assert entry.inbox.qsize() == 1
    assert all(scheduler.inbox.empty() for scheduler in ranks[1:])
    assert not entry.reserve_request_result("req-expired", 8)
    assert traces == [("req-expired", "aborted")]
    assert not entry.pending_results
    assert all(
        schedulable_request_ids(s) == ["req-expired", "req-fresh"] for s in ranks
    )

    for scheduler in ranks:
        assert scheduler.recv_requests() == []
        assert schedulable_request_ids(scheduler) == ["req-fresh"]
    assert not entry.queued_result_aborts
    assert all(scheduler.inbox.empty() for scheduler in ranks)
    assert traces == [("req-expired", "aborted")]


def test_repeated_stage_abort_during_inbox_drain(monkeypatch) -> None:
    install_tp_broadcast(monkeypatch)
    ranks = [tp_rank_scheduler(rank, 2, "waiting") for rank in range(2)]
    for scheduler in ranks:
        scheduler.scheduler_thread_id = threading.get_ident()
    entry = ranks[0]
    attempts = []

    def abort_from_stage(rid: str) -> None:
        stage = threading.Thread(target=entry.abort, args=(rid,))
        stage.start()
        stage.join(timeout=2)
        assert not stage.is_alive()
        attempts.append(rid)

    # note (zhumengzhiren): The callback runs after the first abort is applied but before its inbox drain.
    entry.abort_callback = abort_from_stage
    abort_from_stage("req-expired")
    for scheduler in ranks:
        assert scheduler.recv_requests() == []
        assert schedulable_request_ids(scheduler) == ["req-fresh"]
    assert attempts == ["req-expired", "req-expired"]
    assert entry.inbox.empty()
    assert not entry.queued_result_aborts


@pytest.mark.parametrize("abort_after_move", [False, True])
def test_off_thread_abort_during_batch_selection(abort_after_move: bool) -> None:
    """An abort during batch formation leaves selected request data intact."""
    scheduler = tp_rank_scheduler(0, 1, "waiting")
    scheduler.scheduler_thread_id = threading.get_ident()
    selected = list(scheduler.waiting_queue)
    request_data = [SimpleNamespace(request_id=request.rid) for request in selected]
    for request, data in zip(selected, request_data):
        request.omni_data = data

    selected_owner = IndexedReqList(ListKind.PREFILL_LAUNCHED)
    if abort_after_move:
        move(selected, selected_owner)
    else:
        pass
    abort_from_stage_thread(scheduler, "req-expired")
    if not abort_after_move:
        move(selected, selected_owner)
    else:
        pass

    batch = SimpleNamespace(reqs=list(selected_owner))
    scheduler.cur_batch = batch
    sched_output = scheduler.build_sched_output(batch)
    assert [request.request_id for request in sched_output.requests] == [
        "req-expired",
        "req-fresh",
    ]
    assert all(
        request.data is data
        for request, data in zip(sched_output.requests, request_data)
    )

    assert scheduler.recv_requests() == []
    assert isinstance(selected[0].to_finish, omni_scheduler_module.FINISH_ABORT)
    assert selected[1].to_finish is None
    assert selected[1].finished_reason is None
    assert selected[1].omni_data is request_data[1]
    assert scheduler.inbox.empty()


def test_overlap_abort_before_scheduler_start_is_queued() -> None:
    """Overlap aborts wait for the scheduler even before its thread starts."""
    scheduler = tp_rank_scheduler(0, 1, "waiting")
    scheduler.enable_overlap = True
    scheduler.scheduler_thread_id = None

    scheduler.abort("req-expired")

    assert schedulable_request_ids(scheduler) == ["req-expired", "req-fresh"]
    assert scheduler.inbox.qsize() == 1
    scheduler.scheduler_thread_id = threading.get_ident()
    assert scheduler.recv_requests() == []
    assert schedulable_request_ids(scheduler) == ["req-fresh"]
    assert scheduler.inbox.empty()


@pytest.mark.parametrize("late_follower", [False, True])
def test_tp_admin_action_lands_on_every_rank_in_one_pass(
    monkeypatch: pytest.MonkeyPatch, late_follower: bool
) -> None:
    """Ranks get an admin action at different times but apply it in one pass."""
    install_tp_broadcast(monkeypatch)
    ranks = [tp_rank_scheduler(rank, 2, "waiting") for rank in range(2)]
    applied: list[int] = []
    waiters = [Queue(maxsize=1) for _ in ranks]
    for rank, scheduler in enumerate(ranks):
        scheduler.admin_queue = Queue()
        scheduler.tp_admin_waiters = deque()
        scheduler.tp_admin_results = deque()
        scheduler.run_admin_action = lambda action, payload, rank=rank: (
            applied.append(rank) or {"success": True, "message": action}
        )

    def queue_admin(rank: int) -> None:
        ranks[rank].admin_queue.put(("pause_generation", {}, waiters[rank]))
        ranks[rank].process_admin_requests()

    queue_admin(0)
    if not late_follower:
        queue_admin(1)
    else:
        pass
    assert applied == []
    for scheduler in ranks:
        scheduler.recv_requests()
    if late_follower:
        queue_admin(1)
    else:
        pass

    assert applied == [0, 1]
    assert [waiter.get_nowait()["message"] for waiter in waiters] == [
        "pause_generation"
    ] * 2


def test_pending_stream_requests_are_bounded(monkeypatch, caplog) -> None:
    monkeypatch.setattr(omni_scheduler_module, "_PENDING_STREAM_REQUEST_LIMIT", 3)
    monkeypatch.setattr(omni_scheduler_module, "_PENDING_STREAM_REQUEST_RETAINED", 2)
    scheduler = object.__new__(OmniScheduler)
    scheduler.inflight_steps = InflightSteps()
    scheduler.running_batch = None
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.async_pending = None
    scheduler.waiting_queue = []
    scheduler.completed_request_ids = {}
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()

    for index in range(4):
        scheduler.on_stream_chunk(f"req-{index}", index)

    # Eviction is oldest-first: the still-fresh req-2 survives alongside the
    # arrival that triggered the eviction.
    assert list(scheduler.pending_stream_ingress) == ["req-2", "req-3"]
    assert scheduler.pending_stream_ingress["req-3"].chunks == [3]
    assert "evicted 2 pending stream request(s)" in caplog.text


def test_completed_request_tombstones_evict_oldest(monkeypatch) -> None:
    monkeypatch.setattr(omni_scheduler_module, "_COMPLETED_REQUEST_ID_LIMIT", 3)
    scheduler = object.__new__(OmniScheduler)
    scheduler.completed_request_ids = {}
    scheduler.pending_stream_ingress = {}

    for request_id in ("r0", "r1", "r2", "r3"):
        scheduler.remember_completed_request(request_id)

    assert list(scheduler.completed_request_ids) == ["r1", "r2", "r3"]


def test_stream_output_drops_stale_terminal_alias_without_raising() -> None:
    scheduler = object.__new__(OmniScheduler)
    init_terminal_output_state(scheduler)
    scheduler.outbox = Queue()
    scheduler.aborted_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()

    req = SimpleNamespace(
        rid="req-stale-terminal",
        finished=lambda: True,
        finished_reason=None,
        omni_data=None,
        _omni_terminal_claimed=False,
    )

    scheduler.stream_output([req])

    assert req.rid in scheduler.completed_request_ids
    assert scheduler.outbox.empty()


def test_omni_scheduler_abort_caps_aborted_id_set() -> None:
    """The aborted-id set is trimmed instead of growing without bound."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.abort_callback = None
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    for i in range(
        omni_scheduler_module._ABORTED_REQUEST_ID_LIMIT
    ):  # noqa: leading-underscore  # production name
        scheduler.aborted_request_ids.add(f"req-{i}")
        scheduler.aborted_request_id_order.append(f"req-{i}")
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.inbox = Queue()
    scheduler.waiting_queue = []
    scheduler.running_batch = SimpleNamespace(reqs=[], batch_is_full=False)
    scheduler.cur_batch = None
    scheduler.last_batch = None
    init_sync_request_build_state(scheduler)

    scheduler.abort("req-overflow")

    assert "req-overflow" in scheduler.aborted_request_ids
    assert "req-0" not in scheduler.aborted_request_ids
    newest = f"req-{omni_scheduler_module._ABORTED_REQUEST_ID_LIMIT - 1}"  # noqa: leading-underscore  # production name
    assert newest in scheduler.aborted_request_ids
    assert (
        len(scheduler.aborted_request_ids)
        == omni_scheduler_module._ABORTED_REQUEST_ID_RETAINED  # noqa: leading-underscore  # production name
    )


def test_omni_scheduler_distinguishes_queue_enter_from_prefill_start(
    monkeypatch,
) -> None:
    """Queueing a built request must not report actual prefill execution."""
    events: list[dict] = []
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler._emit_event",
        lambda **kwargs: events.append(kwargs),
    )
    model_path_starts: list[str] = []
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler._emit_model_path_start",
        model_path_starts.append,
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.max_req_len = 16
    scheduler.max_req_input_len = 16
    init_sync_request_build_state(scheduler)

    req = SimpleNamespace(
        rid="req-delayed",
        time_stats=SchedulerReqTimeStats(),
        origin_input_ids=[1, 2, 3],
        origin_input_ids_unpadded=[1, 2, 3],
        _plain_cache_salt=lambda: None,
        sampling_params=SimpleNamespace(max_new_tokens=1, min_new_tokens=0),
        output_ids=[],
        priority=None,
        owner_list=None,
    )
    scheduler.request_builder = lambda payload: SimpleNamespace(
        req=req,
        enforce_request_limits=False,
        beam_search=None,
        max_new_tokens=1,
    )

    scheduler.process_input_requests([new_stage_payload("req-delayed")])

    names = [event["event_name"] for event in events]
    assert "scheduler_queue_enter" in names
    assert "scheduler_prefill_start" not in names
    assert list(scheduler.waiting_queue) == [req]

    batch = SimpleNamespace(reqs=[req], is_prefill_only=True, is_extend_in_batch=False)
    scheduler.emit_prefill_start_for_batch(batch)
    scheduler.emit_prefill_start_for_batch(batch)

    names = [event["event_name"] for event in events]
    assert names.count("scheduler_prefill_start") == 1
    assert names.index("scheduler_queue_enter") < names.index("scheduler_prefill_start")
    assert model_path_starts == ["req-delayed"]


def scheduler_with_build_pool(monkeypatch, builder) -> OmniScheduler:
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler._emit_event", lambda **kwargs: None
    )
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler._emit_model_path_start",
        lambda _request_id: None,
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.max_req_len = 16
    scheduler.max_req_input_len = 16
    init_sync_request_build_state(scheduler)
    scheduler.request_build_executor = ThreadPoolExecutor(max_workers=1)
    # note (luojiaxuan): a fresh pool runs its first submit before the caller
    # continues, which would let the fast build land without any wait.
    scheduler.request_build_executor.submit(lambda: None).result()
    scheduler.request_build_max_pending = 4
    scheduler.request_build_backlog_limit = None
    scheduler.request_builder = builder
    return scheduler


def built_request(request_id: str) -> SimpleNamespace:
    req = SimpleNamespace(
        rid=request_id,
        time_stats=SchedulerReqTimeStats(),
        origin_input_ids=[1, 2, 3],
        origin_input_ids_unpadded=[1, 2, 3],
        _plain_cache_salt=lambda: None,
        sampling_params=SimpleNamespace(max_new_tokens=1, min_new_tokens=0),
        output_ids=[],
        priority=None,
        owner_list=None,
    )
    return SimpleNamespace(
        req=req, enforce_request_limits=False, beam_search=None, max_new_tokens=1
    )


def test_a_fast_request_build_joins_the_waiting_queue_in_the_same_iteration(
    monkeypatch,
) -> None:
    built = built_request("req-fast")
    scheduler = scheduler_with_build_pool(monkeypatch, lambda payload: built)

    try:
        scheduler.process_input_requests([new_stage_payload("req-fast")])
    finally:
        scheduler.request_build_executor.shutdown()

    assert list(scheduler.waiting_queue) == [built.req]
    assert scheduler.pending_request_builds == {}


def test_a_slow_request_build_does_not_hold_the_loop(monkeypatch) -> None:
    release = threading.Event()
    built = built_request("req-slow")

    def slow_builder(payload):
        release.wait(timeout=5)
        return built

    scheduler = scheduler_with_build_pool(monkeypatch, slow_builder)
    try:
        started = time.monotonic()
        scheduler.process_input_requests([new_stage_payload("req-slow")])
        elapsed = time.monotonic() - started

        assert elapsed < 0.5
        assert list(scheduler.waiting_queue) == []
        assert "req-slow" in scheduler.pending_request_builds

        release.set()
        scheduler.pending_request_builds["req-slow"][2].result(timeout=5)
        scheduler.process_input_requests([])
    finally:
        release.set()
        scheduler.request_build_executor.shutdown()

    assert list(scheduler.waiting_queue) == [built.req]


def scheduler_with_early_builds(monkeypatch, builder) -> OmniScheduler:
    scheduler = scheduler_with_build_pool(monkeypatch, builder)
    scheduler.inbox = Queue()
    scheduler.early_request_builds = True
    scheduler.early_request_build_futures = {}
    scheduler.early_request_build_declined_ids = set()
    scheduler.early_request_build_stage = None
    scheduler.early_request_build_stage_known = True
    scheduler.reserved_request_build_ids = set()
    scheduler.pause_state = PauseState()
    return scheduler


def enqueue_new_request(scheduler: OmniScheduler, request_id: str) -> None:
    scheduler.enqueue(
        IncomingMessage(request_id, "new_request", new_stage_payload(request_id))
    )


def drain_inbox_payloads(scheduler: OmniScheduler) -> list[StagePayload]:
    payloads: list[StagePayload] = []
    while not scheduler.inbox.empty():
        payloads.append(scheduler.inbox.get_nowait().data)
    return payloads


def test_backlog_keeps_its_admission_slot_at_the_queue_limit() -> None:
    """Polling a full queue used to reject a request admitted on the previous pass."""
    scheduler = staging_scheduler(
        max_queued_requests=3, pending=("a", "b"), request_build_max_pending=2
    )
    _, rejected = scheduler.stage_request_build_payloads([new_stage_payload("c")])
    assert not rejected
    _, rejected = scheduler.stage_request_build_payloads([])
    assert not rejected
    _, rejected = scheduler.stage_request_build_payloads([new_stage_payload("d")])
    assert stage_ids(rejected) == ["d"]
    scheduler.pending_request_builds.pop("a")
    selected, rejected = scheduler.stage_request_build_payloads([])
    assert stage_ids(selected) == ["c"]
    assert not rejected


def test_early_build_counts_once_before_and_after_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An early build could consume the last slot without closing admission."""
    scheduler = scheduler_with_early_builds(
        monkeypatch, lambda payload: built_request(payload.request_id)
    )
    scheduler.max_queued_requests = 1
    try:
        enqueue_new_request(scheduler, "first")
        scheduler.early_request_build_futures["first"].result(timeout=5)
        assert scheduler.waiting_queue_is_full()
        enqueue_new_request(scheduler, "second")
        assert list(scheduler.early_request_build_futures) == ["first"]
        first, second = drain_inbox_payloads(scheduler)
        selected, rejected = scheduler.stage_request_build_payloads([first, second])
        assert stage_ids(selected) == ["first"]
        assert stage_ids(rejected) == ["second"]
        scheduler.process_input_requests([first])
        assert [request.rid for request in scheduler.waiting_queue] == ["first"]
        assert scheduler.queued_admission_count() == 1
    finally:
        scheduler.request_build_executor.shutdown()


def test_an_early_request_build_starts_on_arrival_and_the_loop_takes_it(
    monkeypatch,
) -> None:
    built = built_request("req-early")
    build_calls: list[str] = []

    def builder(payload):
        build_calls.append(payload.request_id)
        return built

    scheduler = scheduler_with_early_builds(monkeypatch, builder)
    try:
        enqueue_new_request(scheduler, "req-early")
        scheduler.early_request_build_futures["req-early"].result(timeout=5)
        assert build_calls == ["req-early"]

        scheduler.process_input_requests(drain_inbox_payloads(scheduler))
    finally:
        scheduler.request_build_executor.shutdown()

    assert build_calls == ["req-early"]
    assert list(scheduler.waiting_queue) == [built.req]
    assert scheduler.early_request_build_futures == {}


def test_requests_after_one_left_to_the_loop_are_left_to_the_loop(
    monkeypatch,
) -> None:
    scheduler = scheduler_with_early_builds(
        monkeypatch, lambda payload: built_request(payload.request_id)
    )
    scheduler.early_request_build_stage_known = False
    try:
        enqueue_new_request(scheduler, "req-first")
        scheduler.early_request_build_stage_known = True
        enqueue_new_request(scheduler, "req-second")
        assert scheduler.early_request_build_futures == {}

        scheduler.process_input_requests(drain_inbox_payloads(scheduler))
        assert scheduler.early_request_build_declined_ids == set()
        for request_build in list(scheduler.pending_request_builds.values()):
            request_build[2].result(timeout=5)
        scheduler.process_input_requests([])

        enqueue_new_request(scheduler, "req-third")
        assert list(scheduler.early_request_build_futures) == ["req-third"]
    finally:
        scheduler.request_build_executor.shutdown()

    assert [req.rid for req in scheduler.waiting_queue] == ["req-first", "req-second"]


def test_an_abort_cancels_a_queued_early_request_build(monkeypatch) -> None:
    release = threading.Event()

    def blocking_builder(payload):
        release.wait(timeout=5)
        return built_request(payload.request_id)

    scheduler = scheduler_with_early_builds(monkeypatch, blocking_builder)
    scheduler.abort_callback = lambda request_id: None
    scheduler.first_emit_done = set()
    scheduler.running_batch = SimpleNamespace(reqs=[], batch_is_full=False)
    scheduler.cur_batch = None
    scheduler.last_batch = None
    try:
        enqueue_new_request(scheduler, "req-running")
        enqueue_new_request(scheduler, "req-queued")
        queued_future = scheduler.early_request_build_futures["req-queued"]

        scheduler.abort("req-queued")

        assert queued_future.cancelled()
        assert list(scheduler.early_request_build_futures) == ["req-running"]
    finally:
        release.set()
        scheduler.request_build_executor.shutdown()


def allow_weight_updates(scheduler: OmniScheduler, update_weights_from_disk) -> None:
    scheduler.tp_size = 1
    scheduler.model_worker = SimpleNamespace(
        weight_update_blocked_reason=lambda: None,
        update_weights_from_disk=update_weights_from_disk,
    )
    scheduler.admin_lock = threading.Lock()
    scheduler.session_bridge = None
    scheduler.draft_worker = None
    scheduler.last_pause_mode = None
    scheduler.prompt_cache_epoch = 0
    scheduler.resolve_pending_async = lambda: None
    scheduler.is_entry_rank = True
    scheduler.abort_callback = lambda request_id: None
    scheduler.first_emit_done = set()
    scheduler.running_batch = SimpleNamespace(
        reqs=[], batch_is_full=False, filter_batch=lambda: None
    )
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.decode_batch_states = {}
    scheduler.decode_path = "spec"


@pytest.mark.parametrize("abort_all_requests", [False, True])
def test_a_weight_update_sees_an_early_build_the_loop_has_not_taken(
    monkeypatch, abort_all_requests: bool
) -> None:
    weight_updates: list[dict[str, object]] = []
    scheduler = scheduler_with_early_builds(
        monkeypatch, lambda payload: built_request(payload.request_id)
    )
    allow_weight_updates(
        scheduler,
        lambda payload: weight_updates.append(payload) or (True, "ok"),
    )
    try:
        enqueue_new_request(scheduler, "req-early")
        scheduler.early_request_build_futures["req-early"].result(timeout=5)

        result = scheduler.admin_update_weights_from_disk(
            {
                "model_path": "/tmp/new-model",
                "flush_cache": False,
                "abort_all_requests": abort_all_requests,
            }
        )
        scheduler.process_input_requests(drain_inbox_payloads(scheduler))
    finally:
        scheduler.request_build_executor.shutdown()

    if abort_all_requests:
        assert result["success"] is True
        assert len(weight_updates) == 1
        assert list(scheduler.waiting_queue) == []
    else:
        assert result["success"] is False
        assert result["data"]["active_request_ids"] == ["req-early"]
        assert weight_updates == []
        assert [req.rid for req in scheduler.waiting_queue] == ["req-early"]


def test_a_request_that_arrives_during_a_weight_update_is_built_on_the_new_weights(
    monkeypatch,
) -> None:
    weights = ["old"]
    build_weights: list[str] = []

    def builder(payload):
        build_weights.append(weights[0])
        return built_request(payload.request_id)

    scheduler = scheduler_with_early_builds(monkeypatch, builder)

    def update_weights_from_disk(payload):
        enqueue_new_request(scheduler, "req-during-update")
        weights[0] = "new"
        return True, "ok"

    allow_weight_updates(scheduler, update_weights_from_disk)
    try:
        result = scheduler.admin_update_weights_from_disk(
            {"model_path": "/tmp/new-model", "flush_cache": False}
        )
        assert scheduler.early_request_build_futures == {}

        scheduler.process_input_requests(drain_inbox_payloads(scheduler))
        for request_build in list(scheduler.pending_request_builds.values()):
            request_build[2].result(timeout=5)
        scheduler.process_input_requests([])
    finally:
        scheduler.request_build_executor.shutdown()

    assert result["success"] is True
    assert build_weights == ["new"]
    assert [req.rid for req in scheduler.waiting_queue] == ["req-during-update"]


def test_an_arrival_while_the_loop_submits_a_backlogged_build_waits_behind_it(
    monkeypatch,
) -> None:
    release = threading.Event()

    def blocking_builder(payload):
        release.wait(timeout=5)
        return built_request(payload.request_id)

    scheduler = scheduler_with_early_builds(monkeypatch, blocking_builder)
    scheduler.request_build_max_pending = 2
    stage_request_build_payloads = scheduler.stage_request_build_payloads

    def stage_then_take_an_arrival(recv_reqs):
        staged = stage_request_build_payloads(recv_reqs)
        enqueue_new_request(scheduler, "req-late")
        return staged

    try:
        scheduler.process_input_requests([new_stage_payload("req-running")])
        scheduler.backlogged_request_build_payloads.append(
            new_stage_payload("req-backlogged")
        )
        scheduler.stage_request_build_payloads = stage_then_take_an_arrival

        scheduler.process_input_requests([])

        assert scheduler.early_request_build_futures == {}
        assert list(scheduler.pending_request_builds) == [
            "req-running",
            "req-backlogged",
        ]
        assert scheduler.reserved_request_build_ids == set()

        scheduler.stage_request_build_payloads = stage_request_build_payloads
        release.set()
        for request_build in list(scheduler.pending_request_builds.values()):
            request_build[2].result(timeout=5)
        scheduler.process_input_requests(drain_inbox_payloads(scheduler))
        for request_build in list(scheduler.pending_request_builds.values()):
            request_build[2].result(timeout=5)
        scheduler.process_input_requests([])
    finally:
        release.set()
        scheduler.request_build_executor.shutdown()

    assert [req.rid for req in scheduler.waiting_queue] == [
        "req-running",
        "req-backlogged",
        "req-late",
    ]


def test_an_early_build_holds_its_slot_before_the_loop_takes_its_request(
    monkeypatch,
) -> None:
    release = threading.Event()

    def blocking_builder(payload):
        release.wait(timeout=5)
        return built_request(payload.request_id)

    scheduler = scheduler_with_early_builds(monkeypatch, blocking_builder)
    scheduler.request_build_max_pending = 2
    try:
        scheduler.process_input_requests([new_stage_payload("req-running")])
        enqueue_new_request(scheduler, "req-early")
        assert list(scheduler.early_request_build_futures) == ["req-early"]
        scheduler.backlogged_request_build_payloads.append(
            new_stage_payload("req-backlogged")
        )

        scheduler.process_input_requests([])

        assert list(scheduler.pending_request_builds) == ["req-running"]
        assert [
            payload.request_id
            for payload in scheduler.backlogged_request_build_payloads
        ] == ["req-backlogged"]

        scheduler.process_input_requests(drain_inbox_payloads(scheduler))

        assert list(scheduler.pending_request_builds) == ["req-running", "req-early"]
        assert scheduler.early_request_build_futures == {}
    finally:
        release.set()
        scheduler.request_build_executor.shutdown()


def test_omni_scheduler_normalizes_req_token_arrays() -> None:
    origin = [1, 2, 3]
    req = SimpleNamespace(
        origin_input_ids=origin,
        origin_input_ids_unpadded=origin,
    )

    OmniScheduler.normalize_req_token_arrays(req)

    assert isinstance(req.origin_input_ids, array)
    assert req.origin_input_ids.tolist() == origin
    assert req.origin_input_ids_unpadded is req.origin_input_ids

    OmniScheduler.normalize_req_token_arrays(req)
    assert req.origin_input_ids.tolist() == origin


def construct_omni_scheduler(
    monkeypatch,
    *,
    return_runtime_context: bool = False,
    server_max_queued_requests: int | None = 7,
    prefill_decode_interval: int | None = 0,
    is_hybrid_swa: bool = False,
    speculative_worker: object | None = None,
    **kwargs,
) -> OmniScheduler | tuple[OmniScheduler, object]:
    """Build an OmniScheduler over the minimum stub surface __init__ touches."""
    monkeypatch.setattr(
        OmniScheduler,
        "init_parallel_state",
        lambda self, _tp_worker: None,
    )
    monkeypatch.setattr(
        OmniScheduler,
        "init_metrics_collector",
        lambda self, *args, **_kwargs: None,
        raising=False,
    )
    monkeypatch.setattr(
        OmniScheduler,
        "init_metrics_reporter",
        lambda self, *args, **_kwargs: setattr(
            self,
            "metrics_reporter",
            SimpleNamespace(
                reset_metrics=lambda: None,
                is_stats_logging_rank=False,
                scheduler_stage_metrics=SchedulerStageMetricsRecorder(enabled=False),
            ),
        ),
        raising=False,
    )

    server_args = SimpleNamespace(
        tp_size=1,
        pp_size=1,
        dp_size=1,
        moe_dp_size=1,
        attn_cp_size=1,
        dcp_size=1,
        page_size=1,
        max_prefill_tokens=32,
        max_running_requests=2,
        max_queued_requests=server_max_queued_requests,
        context_length=128,
        chunked_prefill_size=0,
        enable_mixed_chunk=False,
        schedule_policy="fcfs",
        enable_hierarchical_cache=False,
        enable_hisparse=False,
        enable_priority_scheduling=False,
        disable_priority_preemption=False,
        schedule_low_priority_values_first=False,
        priority_scheduling_preemption_threshold=0,
        schedule_conservativeness=1.0,
        enable_metrics=False,
        enable_metrics_for_all_schedulers=False,
        enable_prefill_weight_versions=False,
        prefill_decode_interval=prefill_decode_interval,
        prefill_decode_interval_min_bs=0,
        shortest_prefill_aging_factor=0.0,
        uniboost_gamma=10.0,
        enable_uniboost_gamma_ada=False,
    )

    class StrictParallelContext:
        def __init__(self) -> None:
            object.__setattr__(self, "pp_max_micro_batch_size", None)
            object.__setattr__(self, "attn_dcp_size", 1)
            for name in (
                "tp_size",
                "pp_size",
                "dp_size",
                "moe_dp_size",
                "attn_cp_size",
            ):
                object.__setattr__(self, name, getattr(server_args, name))

        def __setattr__(self, name, value) -> None:
            raise AttributeError(f"bare mutation of {name}")

    class StrictRuntimeContext:
        def __init__(self, parallel) -> None:
            self.parallel = parallel
            self.override_calls = []

        def override(self, source, **fields) -> None:
            self.override_calls.append((source, dict(fields)))
            for name, value in fields.items():
                object.__setattr__(self.parallel, name, value)

    parallel_context = StrictParallelContext()
    runtime_context = StrictRuntimeContext(parallel_context)
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel",
        lambda: parallel_context,
    )
    monkeypatch.setattr(
        omni_scheduler_module,
        "get_parallel",
        lambda: parallel_context,
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_context",
        lambda: runtime_context,
    )
    monkeypatch.setattr("sglang.srt.runtime_context.get_schedule", lambda: server_args)
    monkeypatch.setattr("sglang.srt.runtime_context.get_memory", lambda: server_args)
    monkeypatch.setattr(
        "sglang.srt.managers.scheduler.get_observability",
        lambda: SimpleNamespace(
            kv_events_config=None,
            load_publish_endpoint=None,
            load_snapshot_publish_interval=1,
        ),
    )
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler.get_observability",
        lambda: SimpleNamespace(log_schedule_decisions=False),
    )
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler.get_device",
        lambda: SimpleNamespace(gc_freeze_on_idle_secs=0.0),
    )
    tp_worker = SimpleNamespace(
        gpu_id=0,
        tp_rank=0,
        model_runner=SimpleNamespace(
            max_total_num_tokens=128,
            effective_max_total_num_tokens=64,
            max_running_requests=1,
            is_hybrid_swa=is_hybrid_swa,
            full_max_total_num_tokens=0,
            swa_max_total_num_tokens=128,
            sliding_window_size=8,
            sampling_params_pool=None,
        ),
        random_seed=0,
        device=torch.device("cpu"),
        speculative_worker=speculative_worker,
    )
    monkeypatch.setattr(
        "sglang.srt.managers.scheduler_components.new_token_ratio_tracker.get_schedule",
        lambda: SimpleNamespace(
            schedule_conservativeness=server_args.schedule_conservativeness
        ),
    )

    request_pool, allocator, tree_cache = cpu_pools()
    with get_parallel().override(
        tp_group=SimpleNamespace(cpu_group=None), attn_dp_enabled=False
    ):
        scheduler = OmniScheduler(
            tp_worker=tp_worker,
            tree_cache=tree_cache,
            req_to_token_pool=request_pool,
            token_to_kv_pool_allocator=allocator,
            server_args=server_args,
            model_config=DenseModelConfig(context_len=128),
            **kwargs,
        )

    if return_runtime_context:
        return scheduler, runtime_context
    return scheduler


@pytest.mark.parametrize("is_hybrid_swa", [False, True])
def test_omni_scheduler_initializes_window_memory(
    monkeypatch: pytest.MonkeyPatch, is_hybrid_swa: bool
) -> None:
    scheduler = construct_omni_scheduler(monkeypatch, is_hybrid_swa=is_hybrid_swa)
    assert scheduler.is_hybrid_swa is is_hybrid_swa
    assert scheduler.max_req_len == 64
    assert scheduler.max_req_input_len == 61
    if is_hybrid_swa:
        assert scheduler.full_tokens_per_layer == 0
        assert scheduler.swa_tokens_per_layer == 128
        assert scheduler.sliding_window_size == 8
    else:
        assert scheduler.full_tokens_per_layer is None
        assert scheduler.swa_tokens_per_layer is None
        assert scheduler.sliding_window_size is None


def construct_omni_scheduler_with_a_draft_on(
    monkeypatch: pytest.MonkeyPatch, platform: OmniPlatform
) -> OmniScheduler:
    """Build a DFlash draft stage's scheduler on platform, asking for async decode."""
    monkeypatch.setattr(scheduling_bootstrap, "current_platform", platform)
    monkeypatch.setattr(omni_scheduler_module, "current_platform", platform)
    monkeypatch.setattr(
        omni_scheduler_module,
        "get_spec",
        lambda: SimpleNamespace(speculative_algorithm="DFLASH"),
    )
    return construct_omni_scheduler(
        monkeypatch, speculative_worker=object(), enable_async_decode=True
    )


def test_an_overlapped_verify_gets_the_output_its_queued_results_still_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a barrier on the target worker a timestamp processor reads a history one round short."""
    monkeypatch.setattr(
        "sglang_omni.model_runner.sglang_execution.SGLangExecutionBridge",
        lambda **kwargs: kwargs,
    )
    request = Req("processed", "", [1, 2], SamplingParams(max_new_tokens=8))
    request.custom_logit_processor = "processor"
    target_worker = SimpleNamespace(attach_runner=lambda model_runner: None)
    scheduler = construct_omni_scheduler(monkeypatch)
    scheduler.enable_overlap = True
    scheduler.draft_worker = object()
    scheduler.draft_algorithm = SpeculativeAlgorithm.DFLASH
    scheduler.tp_worker = SimpleNamespace(speculative_target_worker=target_worker)
    move([request], scheduler.running_reqs)
    scheduler.batch_result_processor = SimpleNamespace(
        resolve_output_ids=lambda result, batch: [[5, 6]]
    )
    scheduler.inflight_steps.push(
        InflightStep(
            SimpleNamespace(
                reqs=[request],
                forward_mode=ForwardMode.DECODE,
                is_prefill_only=False,
                has_grammar=False,
            ),
            None,
        )
    )

    scheduler.bind_model_runner(
        SimpleNamespace(
            blocking_completion=False,
            supports_speculative_async_decode=True,
            bind_execution_bridge=lambda bridge: None,
        )
    )

    assert target_worker.sampling_barrier() == {request: [5, 6]}


def test_an_xpu_draft_scheduler_asked_to_overlap_decodes_synchronously(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """XPU has no speculative overlap, so the scheduler drops the async decode a draft stage asks for instead of refusing the stage."""
    scheduler = construct_omni_scheduler_with_a_draft_on(monkeypatch, XPUOmniPlatform())

    assert scheduler.enable_overlap is False
    assert scheduler.enable_async_decode is False


@pytest.mark.parametrize(
    "platform", [NPUOmniPlatform(), ROCMOmniPlatform(), CPUOmniPlatform()]
)
def test_a_draft_scheduler_asked_to_overlap_off_cuda_and_xpu_is_refused(
    monkeypatch: pytest.MonkeyPatch, platform: OmniPlatform
) -> None:
    """Only XPU turns a draft stage's async decode into synchronous decoding; the other platforms without CUDA still refuse the stage."""
    with pytest.raises(ValueError, match="Speculative async decode requires CUDA"):
        construct_omni_scheduler_with_a_draft_on(monkeypatch, platform)


def test_omni_scheduler_initializes_upstream_queue_limit(monkeypatch) -> None:
    """Upstream requeue helpers read max_queued_requests on OmniScheduler."""
    with get_parallel().override(pp_max_micro_batch_size=8):
        scheduler, runtime_context = construct_omni_scheduler(
            monkeypatch, return_runtime_context=True
        )

    assert (
        scheduler._pending_chunked_abort_req is None
    )  # noqa: leading-underscore  # production name
    assert scheduler.new_token_ratio_tracker is not None
    assert scheduler.dp_attn_adapter is not None
    assert scheduler.pool_stats_observer is not None
    assert scheduler.load_inquirer is not None
    assert scheduler.min_free_slots_delayer is None
    assert scheduler.max_queued_requests == 7
    assert scheduler.max_running_requests == 1
    assert scheduler.max_req_len == 64
    assert runtime_context.parallel.pp_max_micro_batch_size == 1
    assert runtime_context.override_calls == [
        (
            "sglang_omni.scheduler.pp_max_micro_batch_size_default",
            {"pp_max_micro_batch_size": 1},
        )
    ]
    assert (
        scheduler._abort_on_queued_limit(object()) is False
    )  # noqa: leading-underscore  # upstream name


def test_unset_prefill_decode_interval_never_defers_prefill(monkeypatch) -> None:
    """An unset interval leaves the borrowed prefill deferral disarmed."""
    scheduler = construct_omni_scheduler(monkeypatch, prefill_decode_interval=None)
    extend_batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True))

    scheduler._arm_prefill_decode_interval(
        extend_batch
    )  # noqa: leading-underscore  # upstream name

    assert (
        scheduler._should_defer_prefill(scheduler.running_batch) is False
    )  # noqa: leading-underscore  # upstream name


def test_first_prefill_result_counts_its_tokens_and_busy_time(monkeypatch) -> None:
    """The borrowed step counter runs on a scheduler built by the real init."""
    scheduler = construct_omni_scheduler(monkeypatch)
    prefill_batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        reqs=[SimpleNamespace(rid="request-1")],
        forward_iter=1,
        launch_ts=time.monotonic() - 0.01,
        after_idle_gap=False,
        extend_num_tokens=5,
    )

    scheduler._record_step_counters(
        prefill_batch, None
    )  # noqa: leading-underscore  # upstream name

    assert scheduler.total_prefill_uncached_tokens == 5
    assert scheduler.total_prefill_busy_us > 0
    assert scheduler.total_prefill_steps == 1


def test_request_build_pending_limit_does_not_cap_unconfigured_backlog(
    monkeypatch,
) -> None:
    scheduler = construct_omni_scheduler(
        monkeypatch,
        server_max_queued_requests=None,
        request_build_max_workers=2,
        request_build_max_pending=16,
    )
    payloads = [new_stage_payload(f"req-{index}") for index in range(40)]

    try:
        selected, rejected = scheduler.stage_request_build_payloads(payloads)
    finally:
        scheduler.request_build_executor.shutdown()

    assert scheduler.request_build_backlog_limit is None
    assert len(selected) == 16
    assert len(scheduler.backlogged_request_build_payloads) == 24
    assert rejected == []


def test_request_build_backlog_honors_configured_queue_limit(monkeypatch) -> None:
    """Queued occupancy includes pending builds, so a full limit rejects extras."""
    scheduler = construct_omni_scheduler(
        monkeypatch,
        server_max_queued_requests=16,
        request_build_max_workers=2,
        request_build_max_pending=16,
    )
    payloads = [new_stage_payload(f"req-{index}") for index in range(40)]

    try:
        selected, rejected = scheduler.stage_request_build_payloads(payloads)
    finally:
        scheduler.request_build_executor.shutdown()

    assert scheduler.request_build_backlog_limit == 16
    assert len(selected) == 16
    assert len(scheduler.backlogged_request_build_payloads) == 0
    assert len(rejected) == 24


@pytest.mark.parametrize("bind_late", [False, True])
@pytest.mark.parametrize("blocking_completion", [False, True])
def test_omni_scheduler_binds_one_execution_bridge_to_any_runner(
    monkeypatch,
    bind_late,
    blocking_completion,
) -> None:
    """Initial and late runners receive the same execution bridge contract."""
    monkeypatch.setattr(
        OmniScheduler,
        "init_parallel_state",
        lambda self, _tp_worker: None,
    )
    monkeypatch.setattr(
        OmniScheduler,
        "init_metrics_collector",
        lambda self, *args, **_kwargs: None,
        raising=False,
    )
    monkeypatch.setattr(
        OmniScheduler,
        "init_metrics_reporter",
        lambda self, *args, **_kwargs: setattr(
            self,
            "metrics_reporter",
            SimpleNamespace(
                reset_metrics=lambda: None,
                is_stats_logging_rank=False,
                scheduler_stage_metrics=SchedulerStageMetricsRecorder(enabled=False),
            ),
        ),
        raising=False,
    )
    bridge_parallel = SimpleNamespace(
        pp_max_micro_batch_size=None,
        attn_dcp_size=1,
        tp_size=1,
        pp_size=1,
        dp_size=1,
        moe_dp_size=1,
        attn_cp_size=1,
    )

    def override(source, **fields) -> None:
        for name, value in fields.items():
            setattr(bridge_parallel, name, value)

    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel",
        lambda: bridge_parallel,
    )
    monkeypatch.setattr(
        omni_scheduler_module,
        "get_parallel",
        lambda: bridge_parallel,
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_context",
        lambda: SimpleNamespace(override=override),
    )

    observed = []

    class ExecutionBridge:
        def __init__(self, **kwargs):
            self.future_map = kwargs["future_map"]
            self.blocking_completion = kwargs["blocking_completion"]

    monkeypatch.setattr(
        "sglang_omni.model_runner.sglang_execution.SGLangExecutionBridge",
        ExecutionBridge,
    )
    model_runner = SimpleNamespace(
        blocking_completion=blocking_completion,
        bind_execution_bridge=lambda bridge: observed.append(bridge),
    )
    tp_worker = SimpleNamespace(
        gpu_id=0,
        tp_rank=0,
        model_runner=SimpleNamespace(
            max_total_num_tokens=128,
            effective_max_total_num_tokens=64,
            max_running_requests=1,
            is_hybrid_swa=False,
            sampling_params_pool=None,
        ),
        random_seed=0,
        device=torch.device("cpu"),
        speculative_worker=None,
    )
    server_args = SimpleNamespace(
        tp_size=1,
        pp_size=1,
        dp_size=1,
        moe_dp_size=1,
        attn_cp_size=1,
        dcp_size=1,
        page_size=1,
        max_prefill_tokens=32,
        max_running_requests=2,
        max_queued_requests=7,
        context_length=128,
        chunked_prefill_size=0,
        enable_mixed_chunk=False,
        schedule_policy="fcfs",
        enable_hierarchical_cache=False,
        enable_hisparse=False,
        enable_priority_scheduling=False,
        disable_priority_preemption=False,
        schedule_low_priority_values_first=False,
        priority_scheduling_preemption_threshold=0,
        schedule_conservativeness=1.0,
        enable_metrics=False,
        enable_metrics_for_all_schedulers=False,
        enable_prefill_weight_versions=False,
        prefill_decode_interval=0,
        prefill_decode_interval_min_bs=0,
        shortest_prefill_aging_factor=0.0,
        uniboost_gamma=10.0,
        enable_uniboost_gamma_ada=False,
    )
    monkeypatch.setattr(
        "sglang.srt.managers.scheduler_components.new_token_ratio_tracker.get_schedule",
        lambda: SimpleNamespace(
            schedule_conservativeness=server_args.schedule_conservativeness
        ),
    )

    monkeypatch.setattr("sglang.srt.runtime_context.get_schedule", lambda: server_args)
    monkeypatch.setattr("sglang.srt.runtime_context.get_memory", lambda: server_args)
    monkeypatch.setattr(
        "sglang.srt.managers.scheduler.get_observability",
        lambda: SimpleNamespace(
            kv_events_config=None,
            load_publish_endpoint=None,
            load_snapshot_publish_interval=1,
        ),
    )
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler.get_observability",
        lambda: SimpleNamespace(log_schedule_decisions=False),
    )
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler.get_device",
        lambda: SimpleNamespace(gc_freeze_on_idle_secs=0.0),
    )

    request_pool, allocator, tree_cache = cpu_pools()
    with get_parallel().override(
        tp_group=SimpleNamespace(cpu_group=None), attn_dp_enabled=False
    ):
        scheduler = OmniScheduler(
            tp_worker=tp_worker,
            tree_cache=tree_cache,
            req_to_token_pool=request_pool,
            token_to_kv_pool_allocator=allocator,
            server_args=server_args,
            model_config=DenseModelConfig(context_len=128),
            model_runner=None if bind_late else model_runner,
            enable_async_decode=True,
        )
    future_map = scheduler.future_map
    if bind_late:
        scheduler.bind_model_runner(model_runner)

    assert observed == [scheduler.execution_bridge]
    assert (
        scheduler.execution_bridge.blocking_completion
        == model_runner.blocking_completion
    )
    assert scheduler.future_map is future_map
    assert scheduler.execution_bridge.future_map is future_map
    assert scheduler.beam_coordinator.future_map is future_map
    assert model_runner.async_enabled is True


@pytest.fixture
def spec_overlap_scheduler(monkeypatch: pytest.MonkeyPatch) -> OmniScheduler:
    monkeypatch.setenv("SGLANG_DISABLE_OVERLAP_AFTER_PREFILL", "0")
    monkeypatch.setenv("SGLANG_FORCE_COARSE_WAR_BARRIER", "0")
    scheduler = object.__new__(OmniScheduler)
    scheduler.enable_overlap = True
    scheduler.async_decode_min_batch_size = 1
    scheduler.prefill_drain_below_batch_size = 1
    scheduler.running_batch = SimpleNamespace(reqs=[])
    scheduler.running = True
    scheduler.pause_state = PauseState()
    scheduler.require_mlp_sync = False
    scheduler.last_batch = None
    scheduler.inflight_steps = InflightSteps()
    scheduler.is_mixed_chunk = False
    scheduler.process_admin_requests = lambda: None
    scheduler.recv_requests = lambda: []
    scheduler.take_deferred_request_payloads = lambda: []
    scheduler.process_input_requests = lambda requests: None
    scheduler.draft_worker = SimpleNamespace(
        last_shared_read_runner=SimpleNamespace(shared_read_done_event=None)
    )
    scheduler.forward_stream = object()
    scheduler.schedule_stream = SimpleNamespace(wait_stream=lambda stream: None)
    scheduler.self_check_during_idle = lambda: None
    scheduler.sleep_during_idle = lambda: setattr(scheduler, "running", False)
    return scheduler


@pytest.mark.parametrize("forward_mode", [ForwardMode.DECODE, ForwardMode.EXTEND])
@pytest.mark.parametrize("resolve_before_prefill", [False, True])
@pytest.mark.parametrize("fine_read_barrier", [False, True])
def test_spec_overlap_orders_launch_consumption_and_shared_reads(
    monkeypatch: pytest.MonkeyPatch,
    spec_overlap_scheduler: OmniScheduler,
    forward_mode: ForwardMode,
    resolve_before_prefill: bool,
    fine_read_barrier: bool,
) -> None:
    """A next launch may pass result consumption, but shared writes must wait for reads."""
    monkeypatch.setenv(
        "SGLANG_DISABLE_OVERLAP_AFTER_PREFILL", str(int(resolve_before_prefill))
    )
    events: list[str] = []
    batches = []
    for index in range(2):
        batch = SimpleNamespace(
            index=index,
            reqs=[SimpleNamespace()],
            forward_mode=forward_mode,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            grammar_needs_sync=lambda: False,
            custom_logit_processor_needs_sync=lambda *, mixed_chunk: False,
        )
        batch.copy = lambda batch=batch: batch
        batches.append(batch)
    selected_batches = iter([*batches, None])
    scheduler = spec_overlap_scheduler
    scheduler.get_next_batch_to_run = lambda: next(selected_batches)
    shared_reader = scheduler.draft_worker.last_shared_read_runner
    scheduler.schedule_stream = SimpleNamespace(
        wait_event=lambda event: events.append(f"read {event}"),
        wait_stream=lambda stream: events.append("read stream"),
    )

    def launch(batch: SimpleNamespace) -> int:
        events.append(f"launch {batch.index}")
        shared_reader.shared_read_done_event = (
            batch.index if fine_read_barrier else None
        )
        return batch.index

    scheduler.run_batch = launch
    scheduler.process_batch_result = lambda batch, result: events.append(
        f"consume {result}"
    )
    scheduler.event_loop_spec_overlap()
    scheduler.resolve_pending_async()

    first = ["launch 0", "read 0" if fine_read_barrier else "read stream"]
    second = ["launch 1", "read 1" if fine_read_barrier else "read stream"]
    if forward_mode == ForwardMode.EXTEND and resolve_before_prefill:
        expected = first + ["consume 0"] + second + ["consume 1"]
    else:
        expected = first + second + ["consume 0", "consume 1"]
    assert events == expected
    assert not scheduler.inflight_steps
    assert shared_reader.shared_read_done_event is None


@pytest.mark.parametrize(
    "early_prefill, drain_minimum",
    [(False, 1), (True, 1), (False, 2)],
    ids=["overlap", "early-prefill", "drain-small-prefill"],
)
def test_spec_overlap_releases_consumed_batches_before_idle(
    monkeypatch: pytest.MonkeyPatch,
    spec_overlap_scheduler: OmniScheduler,
    early_prefill: bool,
    drain_minimum: int,
) -> None:
    """Consumed prefill and synchronous decode snapshots and results stayed live while idle."""
    monkeypatch.setenv("SGLANG_DISABLE_OVERLAP_AFTER_PREFILL", str(int(early_prefill)))
    scheduler = spec_overlap_scheduler
    scheduler.prefill_drain_below_batch_size = drain_minimum
    scheduler.async_decode_min_batch_size = 2
    request = multimodal_prefill_request("release", [1])
    batches = [
        ScheduleBatch(
            reqs=[request],
            forward_mode=mode,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            forward_iter=index,
        )
        for index, mode in enumerate([ForwardMode.EXTEND, ForwardMode.DECODE])
    ]
    snapshots: list[weakref.ReferenceType[ScheduleBatch]] = []
    results: list[weakref.ReferenceType[GenerationBatchResult]] = []

    def consume(batch: ScheduleBatch, result: GenerationBatchResult) -> None:
        assert result.next_token_ids.item() == batch.forward_iter == len(results)
        snapshots.append(weakref.ref(batch))
        results.append(weakref.ref(result))

    def idle() -> None:
        assert len(results) == 2
        assert all(snapshot() is None for snapshot in snapshots)
        assert all(result() is None for result in results)
        scheduler.running = False

    scheduler.get_next_batch_to_run = iter([*batches, None]).__next__
    scheduler.run_batch = lambda batch: GenerationBatchResult(
        next_token_ids=torch.tensor([batch.forward_iter])
    )
    scheduler.process_batch_result = consume
    scheduler.sleep_during_idle = idle
    scheduler.event_loop_spec_overlap()


@pytest.mark.parametrize(
    "min_batch_size, expected",
    [
        (
            1,
            "S0 L0 S1 L1 C0 S2 L2 C1 S3 L3 C2 S4 L4 C3 S5 L5 C4 S6 L6 C5 S7 L7 C6 S8 L8 C7 S9 L9 C8 C9",
        ),
        (
            3,
            "S0 L0 C0 S1 L1 C1 S2 L2 S3 L3 C2 S4 L4 C3 C4 S5 L5 C5 S6 L6 S7 L7 C6 S8 L8 C7 S9 L9 C8 C9",
        ),
    ],
    ids=["overlap-every-batch", "synchronous-below-3"],
)
def test_spec_overlap_runs_decode_batches_below_the_minimum_synchronously(
    spec_overlap_scheduler: OmniScheduler,
    min_batch_size: int,
    expected: str,
) -> None:
    """S is choosing a batch, L a launch, C a consumed result, and ! a launch of a request a consumed result already finished.

    With the minimum at 3, A's prefill is consumed before A's first decode is chosen, and that decode right after its launch. B and C's prefill brings the decode set to the minimum, so it overlaps, and so does the decode of A, B and C. That round finishes B and C after D's prefill launches, so only A and D are left and D's prefill is consumed before their decode is chosen. E's prefill brings the set back to the minimum. Round 7 finishes D, so batch 9 holds A and E; round 8 finishes A, and batch 9 still launches before round 8 is consumed.
    """
    events: list[str] = []
    requests = {name: SimpleNamespace(omni_data=name) for name in "ABCDE"}
    for request in requests.values():
        request.finished = lambda request=request: request.omni_data is None
    finished_by_round = {3: "BC", 7: "D", 8: "A"}
    batches = []
    for index, (forward_mode, request_names) in enumerate(
        [
            (ForwardMode.EXTEND, "A"),
            (ForwardMode.DECODE, "A"),
            (ForwardMode.EXTEND, "BC"),
            (ForwardMode.DECODE, "ABC"),
            (ForwardMode.EXTEND, "D"),
            (ForwardMode.DECODE, "AD"),
            (ForwardMode.EXTEND, "E"),
            (ForwardMode.DECODE, "ADE"),
            (ForwardMode.DECODE, "ADE"),
            (ForwardMode.DECODE, "AE"),
        ]
    ):
        batch = SimpleNamespace(
            index=index,
            reqs=[requests[name] for name in request_names],
            forward_mode=forward_mode,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            grammar_needs_sync=lambda: False,
            custom_logit_processor_needs_sync=lambda *, mixed_chunk: False,
        )
        batch.copy = lambda batch=batch: batch
        batches.append(batch)
    selected_batches = iter([*batches, None])
    scheduler = spec_overlap_scheduler
    scheduler.async_decode_min_batch_size = min_batch_size
    scheduler.prefill_drain_below_batch_size = min_batch_size

    def select() -> SimpleNamespace | None:
        # note (Haoling Pu): native batch selection drops finished requests from the running batch every step.
        scheduler.running_batch = SimpleNamespace(
            reqs=[
                request
                for request in scheduler.running_batch.reqs
                if not request.finished()
            ]
        )
        batch = next(selected_batches)
        if batch is None:
            pass
        else:
            events.append(f"S{batch.index}")
            if batch.forward_mode == ForwardMode.DECODE:
                scheduler.running_batch = batch
            else:
                pass
        return batch

    scheduler.get_next_batch_to_run = select

    def launch(batch: SimpleNamespace) -> int:
        is_detached = any(request.omni_data is None for request in batch.reqs)
        events.append(f"L{batch.index}{'!' if is_detached else ''}")
        return batch.index

    def consume(batch: SimpleNamespace, result: int) -> None:
        events.append(f"C{result}")
        for name in finished_by_round.get(result, ""):
            requests[name].omni_data = None

    scheduler.run_batch = launch
    scheduler.process_batch_result = consume
    scheduler.event_loop_spec_overlap()
    scheduler.resolve_pending_async()

    assert " ".join(events) == expected
    assert not scheduler.inflight_steps


@pytest.mark.parametrize(
    "min_batch_size, prefill_drain_below_batch_size, expected_events",
    [
        (1, 2, "S0 L0 C0 S1 L1 S2 L2 C1 C2"),
        (3, 0, "S0 L0 S1 L1 C0 C1 S2 L2 C2"),
    ],
    ids=["drain-without-synchronous-decode", "synchronous-decode-without-drain"],
)
def test_spec_overlap_sets_the_prefill_drain_apart_from_the_decode_minimum(
    spec_overlap_scheduler: OmniScheduler,
    min_batch_size: int,
    prefill_drain_below_batch_size: int,
    expected_events: str,
) -> None:
    """S selects batch N, L launches it and C consumes its result; batch 0 is a prefill, batches 1 and 2 are decodes.

    The drain alone consumes the prefill before batch 1 is selected and still overlaps both decodes. The decode minimum alone consumes the prefill after the next launch and each decode right after its own launch. Before this change, either setting turned on both.
    """
    events: list[str] = []
    request = SimpleNamespace(omni_data="A")
    request.finished = lambda: False
    batches = []
    for index, forward_mode in enumerate(
        [ForwardMode.EXTEND, ForwardMode.DECODE, ForwardMode.DECODE]
    ):
        batch = SimpleNamespace(
            index=index,
            reqs=[request],
            forward_mode=forward_mode,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            grammar_needs_sync=lambda: False,
            custom_logit_processor_needs_sync=lambda *, mixed_chunk: False,
        )
        batch.copy = lambda batch=batch: batch
        batches.append(batch)
    selected_batches = iter([*batches, None])
    scheduler = spec_overlap_scheduler
    scheduler.async_decode_min_batch_size = min_batch_size
    scheduler.prefill_drain_below_batch_size = prefill_drain_below_batch_size

    def select() -> SimpleNamespace | None:
        batch = next(selected_batches)
        if batch is None:
            pass
        else:
            events.append(f"S{batch.index}")
            if batch.forward_mode == ForwardMode.DECODE:
                scheduler.running_batch = batch
            else:
                pass
        return batch

    def launch(batch: SimpleNamespace) -> int:
        events.append(f"L{batch.index}")
        return batch.index

    scheduler.get_next_batch_to_run = select
    scheduler.run_batch = launch
    scheduler.process_batch_result = lambda batch, result: events.append(f"C{result}")
    scheduler.event_loop_spec_overlap()

    assert " ".join(events) == expected_events
    assert not scheduler.inflight_steps


@pytest.fixture
def spec_prefill_scheduler(
    spec_overlap_scheduler: OmniScheduler,
    published_config: None,
    monkeypatch: pytest.MonkeyPatch,
) -> OmniScheduler:
    scheduler = spec_overlap_scheduler
    scheduler.is_generation = True
    scheduler.token_to_kv_pool_allocator = Mock()
    scheduler.tree_cache = MagicMock()
    scheduler.output_streamer = Mock()
    scheduler.batch_result_processor = OmniBatchResultProcessor(
        is_generation=True,
        model_config=SimpleNamespace(
            think_end_ids=None, self_opened_think_start_ids=None
        ),
        token_to_kv_pool_allocator=scheduler.token_to_kv_pool_allocator,
        tree_cache=scheduler.tree_cache,
        hisparse_coordinator=None,
        req_to_token_pool=None,
        kv_weight_version_tracker=None,
        decode_offload_manager=None,
        metrics_collector=None,
        metrics_reporter=Mock(),
        draft_worker=scheduler.draft_worker,
        model_worker=None,
        logprob_result_processor=None,
        output_streamer=scheduler.output_streamer,
        beam_coordinator=None,
        request_retirer=Mock(),
        abort_request=scheduler.abort,
        prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
        still_in_batch=lambda req: True,
    )
    scheduler.process_batch_result = (
        scheduler.batch_result_processor.process_batch_result_prefill
    )
    monkeypatch.setattr(
        batch_result_processor_module,
        "checkpoint_kv_cache",
        lambda request, cache: None,
    )
    return scheduler


def multimodal_prefill_request(request_id: str, prompt_token_ids: list[int]) -> Req:
    sampling_params = SamplingParams(max_new_tokens=8, ignore_eos=True)
    sampling_params.normalize(None)
    request = Req(
        rid=request_id,
        origin_input_text="",
        origin_input_ids=array("q", prompt_token_ids),
        sampling_params=sampling_params,
    )
    request.omni_model_inputs = {"image_embeds": torch.ones(1, 4)}
    request._omni_consumed = None  # noqa: leading-underscore  # model cursor
    request._omni_mm_positions = None  # noqa: leading-underscore  # model positions
    request._omni_terminal_claimed = (
        False  # noqa: leading-underscore  # terminal ownership
    )
    return request


@pytest.mark.parametrize("chunk_count", [2, 3])
def test_spec_overlap_final_prefill_chunk_releases_multimodal_inputs(
    spec_prefill_scheduler: OmniScheduler, chunk_count: int
) -> None:
    """A pending chunk's snapshot survives batch filtering, and only each request's final chunk releases its prompt inputs."""
    runner = object.__new__(ThinkerModelRunner)
    runner.embed_tokens = torch.nn.Embedding(16, 4)
    runner.image_token_id = 8
    runner.video_token_id = 9
    runner.audio_token_id = 10
    request = multimodal_prefill_request(
        "chunked", [runner.image_token_id] + [1] * (chunk_count - 1)
    )
    complete_request = multimodal_prefill_request("complete", [runner.image_token_id])
    batches = []
    for index in range(chunk_count):
        requests = [complete_request, request] if index == 0 else [request]
        batch = ScheduleBatch(
            reqs=requests,
            forward_iter=index,
            forward_mode=ForwardMode.EXTEND,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            extend_lens=[1] * len(requests),
            prefix_lens=[0] * len(requests) if index == 0 else [index],
            device="cpu",
            chunked_req=request if index < chunk_count - 1 else None,
        )
        batches.append(batch)
    selected_batches = iter([*batches, None])
    scheduler = spec_prefill_scheduler

    def select_batch() -> ScheduleBatch | None:
        if scheduler.last_batch is not None:
            # note (YzXiao): the next selection may filter the original batch while its result still owns a snapshot.
            scheduler.last_batch.reqs.clear()
        else:
            pass
        return next(selected_batches)

    def launch(batch: ScheduleBatch) -> GenerationBatchResult:
        is_middle_chunk = batch.forward_iter < chunk_count - 1
        forward_batch = SimpleNamespace(
            input_ids=torch.tensor(
                [
                    batch_request.origin_input_ids[prefix]
                    for batch_request, prefix in zip(batch.reqs, batch.prefix_lens)
                ]
            ),
            extend_seq_lens_cpu=batch.extend_lens,
            extend_prefix_lens_cpu=batch.prefix_lens,
        )
        runner.inject_multimodal_embeds(forward_batch, batch)
        assert (request.omni_model_inputs is not None) == is_middle_chunk
        assert complete_request.omni_model_inputs is None
        return GenerationBatchResult(next_token_ids=torch.tensor([7] * len(batch.reqs)))

    scheduler.get_next_batch_to_run = select_batch
    scheduler.run_batch = launch
    scheduler.event_loop_spec_overlap()
    scheduler.resolve_pending_async()
    assert not scheduler.inflight_steps
    assert list(request.output_ids) == [7]
    assert list(complete_request.output_ids) == [7]
    assert request.omni_model_inputs is None
    assert request._omni_consumed is None  # noqa: leading-underscore  # model cursor
    assert (
        request._omni_mm_positions is None
    )  # noqa: leading-underscore  # model positions


@pytest.mark.parametrize("forward_mode", [ForwardMode.EXTEND, ForwardMode.DECODE])
def test_a_step_releases_a_finished_request_before_it_sends(
    spec_prefill_scheduler: OmniScheduler, forward_mode: ForwardMode
) -> None:
    """A send wakes the stage thread, and a release after it would wait for the interpreter lock while the card is idle."""
    events: list[tuple[str, list[str]]] = []
    processor = replace(
        spec_prefill_scheduler.batch_result_processor,
        request_retirer=SimpleNamespace(
            release=lambda request, checkpoint: events.append(
                ("release", [request.rid])
            )
        ),
        output_streamer=SimpleNamespace(
            stream_output=lambda requests, return_logprob, skip_req=None: (
                events.append(("send", [request.rid for request in requests]))
            )
        ),
        metrics_reporter=SimpleNamespace(
            num_generated_tokens=0,
            forward_ct_decode=0,
            report_decode_stats=lambda *args, **kwargs: None,
        ),
    )
    finishing = multimodal_prefill_request("finishing", [1])
    finishing.sampling_params.max_new_tokens = 1
    running = multimodal_prefill_request("running", [1])
    batch = ScheduleBatch(
        reqs=[finishing, running],
        forward_mode=forward_mode,
        spec_algorithm=SpeculativeAlgorithm.NONE,
    )
    process_batch_result = (
        processor.process_batch_result_prefill
        if forward_mode == ForwardMode.EXTEND
        else processor.process_batch_result_decode
    )

    process_batch_result(
        batch, GenerationBatchResult(next_token_ids=torch.tensor([7, 7]))
    )

    assert finishing.finished() and not running.finished()
    assert events == [
        ("release", ["finishing"]),
        ("send", ["finishing", "running"]),
    ]


def test_legacy_overlap_loop_refuses_direct_calls() -> None:
    """Removing the guard would expose a loop that bypasses Omni's prefill boundary."""
    scheduler = object.__new__(OmniScheduler)
    with pytest.raises(NotImplementedError):
        scheduler.event_loop_overlap()


def test_spec_overlap_abort_finds_a_chunk_owned_only_by_the_pending_snapshot(
    spec_prefill_scheduler: OmniScheduler,
) -> None:
    """Filtering the original batch must not hide an in-flight chunk from cancellation or commit its placeholder token."""
    scheduler = spec_prefill_scheduler
    request = multimodal_prefill_request("cancelled", [8, 1])
    batch = ScheduleBatch(
        reqs=[request],
        forward_mode=ForwardMode.EXTEND,
        spec_algorithm=SpeculativeAlgorithm.DFLASH,
        chunked_req=request,
    )
    scheduler.inflight_steps.push(
        InflightStep(
            batch.copy(), GenerationBatchResult(next_token_ids=torch.tensor([7]))
        )
    )
    batch.reqs.clear()
    scheduler.running_batch = batch
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.previous_pending_decode = None
    scheduler.async_pending = None

    assert scheduler.mark_running_request_aborted(request.rid)
    assert request.to_finish.to_json()["type"] == "abort"
    scheduler.resolve_pending_async()

    assert not scheduler.inflight_steps
    assert not request.output_ids
    assert request.to_finish.to_json()["type"] == "abort"
    scheduler.token_to_kv_pool_allocator.free.assert_not_called()


def test_spec_overlap_pause_consumes_a_middle_chunk_before_resuming(
    spec_prefill_scheduler: OmniScheduler,
) -> None:
    """Pausing between chunks must consume the pending result without committing its placeholder token."""
    scheduler = spec_prefill_scheduler
    scheduler.admin_lock = threading.Lock()
    request = multimodal_prefill_request("paused", [8, 1])
    batch = ScheduleBatch(
        reqs=[request],
        forward_mode=ForwardMode.EXTEND,
        spec_algorithm=SpeculativeAlgorithm.DFLASH,
        chunked_req=request,
    )
    scheduler.inflight_steps.push(
        InflightStep(
            batch.copy(), GenerationBatchResult(next_token_ids=torch.tensor([7]))
        )
    )

    assert scheduler.admin_pause_generation({"mode": "in_place"})["success"]
    assert scheduler.pause_state.paused
    assert not scheduler.inflight_steps
    assert not request.output_ids
    assert request.omni_model_inputs is not None

    assert scheduler.admin_continue_generation({"torch_empty_cache": False})["success"]
    assert not scheduler.pause_state.paused
    assert scheduler.last_pause_mode is None


@pytest.mark.parametrize("enable_overlap", [False, True])
def test_partial_spec_launch_failure_does_not_reclaim_inflight_kv(
    enable_overlap: bool,
) -> None:
    """An overlap failure can leave GPU work queued against the batch's KV slots."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.enable_overlap = enable_overlap
    scheduler._run_batch = Mock(
        side_effect=RuntimeError("partial launch")
    )  # noqa: leading-underscore  # native runner entry point
    scheduler.handle_batch_failure = Mock()
    batch = SimpleNamespace()
    if enable_overlap:
        with pytest.raises(RuntimeError, match="partial launch"):
            scheduler.run_batch(batch)
        scheduler.handle_batch_failure.assert_not_called()
    else:
        scheduler.run_batch(batch)
        assert scheduler.handle_batch_failure.call_args.args[0] is batch


def test_spec_prefill_completion_precedes_host_result_processing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefill lifecycle events and CPU consumption must wait for the result copy."""
    events: list[str] = []
    scheduler = object.__new__(OmniScheduler)
    scheduler.enable_overlap = True
    scheduler.emit_prefill_end_for_batch = lambda batch: events.append("prefill end")
    monkeypatch.setattr(
        sglang_scheduler_module.Scheduler,
        "process_batch_result",
        lambda self, batch, result: events.append("consume"),
    )
    scheduler.process_batch_result(
        SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[]),
        SimpleNamespace(
            copy_done=SimpleNamespace(synchronize=lambda: events.append("copy done"))
        ),
    )
    assert events == ["copy done", "prefill end", "consume"]


@pytest.fixture
def speculative_forward(monkeypatch: pytest.MonkeyPatch) -> OmniScheduler:
    """Run the scheduler's forward isolation without the device relay."""
    monkeypatch.setattr(omni_scheduler_module, "resolve_forward_inputs", Mock())
    monkeypatch.setattr(
        sglang_scheduler_module.Scheduler, "_relay_forward_payload", Mock()
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.draft_algorithm = SpeculativeAlgorithm.DFLASH
    scheduler.enable_overlap = True
    scheduler.enable_async_d2h_copy = False
    scheduler._confidence_budget_prepare = (
        None  # noqa: leading-underscore  # native scheduler contract
    )
    scheduler.future_map = SimpleNamespace(resolve_seq_lens_cpu=Mock(), publish=Mock())
    return scheduler


@pytest.mark.parametrize("overlap", [False, True])
def test_dflash_seeds_follow_rows_only_during_forward(
    dflash_scheduler: OmniScheduler, overlap: bool
) -> None:
    """Only the forward copy can hold a seed when a request changes rows."""
    scheduler = dflash_scheduler
    scheduler.draft_worker.speculative_num_draft_tokens = 3
    target = SimpleNamespace(verify_requests=[])
    scheduler.tp_worker = SimpleNamespace(speculative_target_worker=target)
    scheduler.device = "cpu"
    scheduler.device_module = torch.cpu
    scheduler.enable_overlap = overlap
    scheduler.batch_record_ct = 0
    scheduler.batch_record_buf = [None, None]
    scheduler.uocr_runtime = None
    scheduler.forward_stream_ctx = scheduler.copy_stream_ctx = nullcontext()
    scheduler.schedule_stream = scheduler.forward_stream = scheduler.copy_stream = (
        torch.cpu.current_stream()
    )
    scheduler.sampling_params_pool = SamplingParamsPool(3, 32, "cpu")
    seen: list[tuple[list[str], list[int] | None]] = []

    def forward_batch_generation(
        batch: ScheduleBatch, *, on_publish: partial[None] | None = None
    ) -> GenerationBatchResult:
        seeds = batch.sampling_info.sampling_seeds
        assert batch.sampling_info.facts.seeded is (seeds is not None)
        ids = [request.request_id for request in target.verify_requests]
        seen.append((ids, None if seeds is None else seeds.tolist()))
        return GenerationBatchResult(
            next_token_ids=torch.zeros(len(batch.reqs), dtype=torch.long),
            next_draft_input=batch.spec_info,
        )

    scheduler.draft_worker.forward_batch_generation = forward_batch_generation

    seeded = Req("seeded", "", [1, 1], SamplingParams(sampling_seed=0))
    neighbor = Req("neighbor", "", [2], SamplingParams())
    greedy = Req("greedy", "", [3], SamplingParams(temperature=0, sampling_seed=9))
    for slot, request in enumerate((seeded, neighbor, greedy)):
        request.omni_data = SGLangARRequestData(req=request)
        request.kv.req_pool_idx = slot
    scheduler.sampling_params_pool.admit([seeded, neighbor, greedy])

    def launch(
        *requests: Req, forward_mode: ForwardMode = ForwardMode.DECODE
    ) -> ScheduleBatch:
        slots = torch.tensor([request.kv.req_pool_idx for request in requests])
        lengths = torch.tensor([len(request.origin_input_ids) for request in requests])
        draft_input = DFlashDraftInputV2.create_idle_input(slots.device)
        draft_input.future_indices = slots
        batch = ScheduleBatch(
            reqs=list(requests),
            device="cpu",
            model_config=SimpleNamespace(is_encoder_decoder=False),
            forward_mode=forward_mode,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            spec_info=draft_input,
            req_pool_indices=slots,
            req_pool_indices_cpu=slots,
            seq_lens=lengths,
            orig_seq_lens=lengths.int(),
            sampling_info=SamplingBatchInfo(vocab_size=32, device="cpu"),
        )
        scheduler._set_sampling_launch_state(
            batch
        )  # noqa: leading-underscore  # upstream scheduler contract
        return batch

    def run_step(*requests: Req) -> None:
        batch = launch(*requests)
        scheduler.run_speculative_batch(batch)
        assert batch.sampling_info.sampling_seeds is None
        assert not batch.sampling_info.facts.seeded

    prefill = launch(seeded, neighbor, forward_mode=ForwardMode.EXTEND)
    scheduler.publish_verify_requests(prefill)
    assert prefill.sampling_info.sampling_seeds is None
    assert target.verify_requests == []
    run_step(seeded, neighbor)
    run_step(neighbor)
    run_step(neighbor, seeded)
    scheduler.model_runner.speculative_ignores_request_seed = True
    scheduler.model_runner.speculative_verify_takes_logits_hooks = True
    run_step(neighbor, seeded)
    scheduler.model_runner.speculative_ignores_request_seed = False
    scheduler.model_runner.speculative_verify_takes_logits_hooks = False
    run_step(neighbor, greedy)

    fallback = derive_sampling_seed("sglang-omni-unseeded-row", "neighbor")
    assert seen == [
        (["seeded", "neighbor"], [0, fallback]),
        ([], None),
        (["neighbor", "seeded"], [fallback, 0]),
        (["neighbor", "seeded"], None),
        ([], None),
    ]
    assert neighbor.sampling_params.sampling_seed is None

    # Deterministic inference seeds every row itself, and an explicit peer must not change that.
    with get_context().override_server_args(
        speculative_algorithm="DFLASH", enable_deterministic_inference=True
    ):
        scheduler.sampling_params_pool.admit([seeded, neighbor])
        for requests, seeds in (([neighbor, seeded], [42, 0]), ([neighbor], [42])):
            deterministic = launch(*requests)
            scheduler.publish_verify_requests(deterministic)
            assert deterministic.sampling_info.sampling_seeds.tolist() == seeds
            assert [r.request_id for r in target.verify_requests] == [
                request.rid for request in requests
            ]


@pytest.mark.parametrize("is_prefill", [False, True])
@pytest.mark.parametrize(
    ("takes_logits_hooks", "verify_ids"),
    [(False, []), (True, ["req-overlap"])],
)
def test_run_speculative_batch_overlap_runs_hooks_and_step_callback_in_forward_stream(
    speculative_forward: OmniScheduler,
    is_prefill: bool,
    takes_logits_hooks: bool,
    verify_ids: list[str],
) -> None:
    """Overlap speculative batches bind verify requests before forward, never leave an earlier step's list for the verify, and capture hidden rows before the copy stream waits."""
    events: list[tuple[str, tuple[str, ...]]] = []
    active_streams: list[str] = []

    @contextmanager
    def stream_scope(stream_name: str) -> Iterator[None]:
        active_streams.append(stream_name)
        yield
        assert active_streams.pop() == stream_name

    target_worker = SimpleNamespace(
        verify_requests=[SchedulerRequest(request_id="earlier-step")]
    )
    request = multimodal_prefill_request("req-overlap", [1, 2])
    request.omni_data = (
        SGLangARRequestData()
    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    batch = ScheduleBatch(
        reqs=[request],
        forward_mode=ForwardMode.EXTEND if is_prefill else ForwardMode.DECODE,
        spec_algorithm=SpeculativeAlgorithm.DFLASH,
        req_pool_indices=torch.tensor([3]),
        input_ids=torch.tensor([5]),
        device="cpu",
    )
    draft_result = SimpleNamespace(
        extra_keep_alive_refs=None,
        next_draft_input=SimpleNamespace(dsa_topk_indices=None),
        side_stream_done=None,
        copy_to_cpu=lambda *, return_logprob, return_hidden_states: events.append(
            ("copy_to_cpu", tuple(active_streams))
        ),
    )

    def forward_batch_generation(
        step_batch: ScheduleBatch, *, on_publish: partial[None]
    ) -> SimpleNamespace:
        on_publish("published")
        actual_ids = [req.request_id for req in target_worker.verify_requests]
        assert actual_ids == verify_ids
        step_batch.input_ids = torch.tensor([99])
        events.append(("forward", tuple(active_streams)))
        return draft_result

    def after_speculative_step(
        step_batch: ScheduleBatch,
        *,
        is_prefill: bool,
        num_draft_tokens: int,
        verify_layout: SimpleNamespace | None,
    ) -> None:
        assert torch.equal(step_batch.input_ids, torch.tensor([5]))
        assert (is_prefill, num_draft_tokens) == (batch.forward_mode.is_extend(), 3)
        assert verify_layout is None, "a static verify has no ragged layout"
        events.append(("after_step", tuple(active_streams)))

    def record_speculative_output(
        step_batch: ScheduleBatch, step_result: SimpleNamespace, *, is_prefill: bool
    ) -> None:
        assert (step_batch, step_result, is_prefill) == (
            batch,
            draft_result,
            batch.forward_mode.is_extend(),
        )
        events.append(("record_output", tuple(active_streams)))

    scheduler = speculative_forward
    scheduler.forward_stream = SimpleNamespace(wait_stream=lambda stream: None)
    scheduler.schedule_stream = SimpleNamespace()
    scheduler.copy_stream = SimpleNamespace(
        wait_stream=lambda stream: events.append(("copy_wait", tuple(active_streams)))
    )
    scheduler.forward_stream_ctx = stream_scope("forward")
    scheduler.copy_stream_ctx = stream_scope("copy")
    scheduler.record_batch_in_overlap = lambda recorded_batch: None
    scheduler.device_module = SimpleNamespace(Event=lambda: SimpleNamespace())
    scheduler.tp_worker = SimpleNamespace(speculative_target_worker=target_worker)
    scheduler.draft_worker = SimpleNamespace(
        speculative_num_draft_tokens=3,
        forward_batch_generation=forward_batch_generation,
    )
    scheduler.model_runner = SimpleNamespace(
        speculative_verify_takes_logits_hooks=takes_logits_hooks,
        after_speculative_step=after_speculative_step,
        record_speculative_output=record_speculative_output,
    )

    assert scheduler.run_speculative_batch(batch) is draft_result
    assert events == [
        ("forward", ("forward",)),
        ("after_step", ("forward",)),
        ("record_output", ("forward",)),
        ("copy_wait", ("forward",)),
        ("copy_to_cpu", ("forward", "copy")),
    ]


def test_omni_scheduler_normalizes_prefill_coalesce_args(monkeypatch) -> None:
    """Defaults keep the gate off; the wait is stored in seconds."""
    scheduler = construct_omni_scheduler(monkeypatch)
    assert scheduler.prefill_coalesce_requests == 0
    assert scheduler.prefill_coalesce_wait_s == pytest.approx(0.06)

    enabled = construct_omni_scheduler(
        monkeypatch, prefill_coalesce_requests=32.0, prefill_coalesce_wait_ms=300
    )
    assert enabled.prefill_coalesce_requests == 32
    assert enabled.prefill_coalesce_wait_s == pytest.approx(0.3)


def test_stage_output_cache_eviction_uses_lru_order() -> None:
    cache = StageOutputCache(max_size=2)

    cache.put("a", torch.tensor([1]))
    cache.put("b", torch.tensor([2]))
    assert torch.equal(cache.get("a"), torch.tensor([1]))

    cache.put("c", torch.tensor([3]))

    assert cache.get("b") is None
    assert torch.equal(cache.get("a"), torch.tensor([1]))
    assert torch.equal(cache.get("c"), torch.tensor([3]))


def test_stage_output_cache_tracks_bytes_and_detaches() -> None:
    cache = StageOutputCache(max_bytes=8, cache_device="cpu")

    cache.put("fit", {"x": torch.ones(2, dtype=torch.float32, requires_grad=True)})
    cached = cache.get("fit")

    assert cache.current_bytes == 8
    assert cached["x"].device.type == "cpu"
    assert cached["x"].requires_grad is False

    cache.put("too-large", torch.ones(3, dtype=torch.float32))

    assert cache.get("too-large") is None
    assert cache.current_bytes == 8


def test_stop_before_start_does_not_restart_a_closed_scheduler() -> None:
    """A delayed start entered the serving loop after the stage had released its resources."""
    scheduler = object.__new__(OmniScheduler)
    init_sync_request_build_state(scheduler)
    scheduler.shutdown_lock = threading.Lock()
    scheduler.shutdown_callback = Mock()
    scheduler.async_d2h_worker = None
    scheduler.enable_async_decode = False
    scheduler.should_run_top_priority_stream = False
    scheduler.prefill_start_done = set()
    scheduler.event_loop_normal = Mock()

    scheduler.stop()
    scheduler.start()

    scheduler.event_loop_normal.assert_not_called()
    assert not scheduler.running


def test_async_decode_skips_admission_when_receiving_stop() -> None:
    """A stop received with a new request still let that request reach admission."""
    scheduler = tp_rank_scheduler(0, 1, "waiting")
    scheduler.running = True
    scheduler.pause_state = PauseState()
    scheduler.process_admin_requests = lambda: None
    scheduler.inbox.put(IncomingMessage("new", "new_request", new_stage_payload("new")))
    scheduler.inbox.put(IncomingMessage("", "stop"))
    scheduler.process_input_requests = Mock(
        side_effect=AssertionError("admitted after stop")
    )

    scheduler.event_loop_async_decode()

    assert not scheduler.running
    scheduler.process_input_requests.assert_not_called()


def test_omni_scheduler_stop_runs_shutdown_callback_once() -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.enable_overlap = False
    shutdowns: list[None] = []
    scheduler.running = True
    scheduler.request_admission_lock = threading.RLock()
    scheduler.pending_request_admissions = {}
    scheduler.shutdown_lock = threading.Lock()
    scheduler.shutdown_callback = lambda: shutdowns.append(None)
    scheduler.async_d2h_worker = None

    scheduler.stop()
    scheduler.stop()

    assert scheduler.running is False
    assert shutdowns == [None]


def test_stop_runs_shutdown_on_scheduler_thread_after_async_decode_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = construct_omni_scheduler(monkeypatch, enable_async_decode=True)
    batch = ScheduleBatch(
        reqs=[make_abortable_req("req")], forward_mode=ForwardMode.DECODE
    )
    started = threading.Event()
    resume = threading.Event()
    events: list[tuple[str, int]] = []
    run_loop = scheduler.event_loop_async_decode

    def launch(batch: ScheduleBatch) -> tuple[None, None]:
        started.set()
        assert resume.wait(timeout=5)
        return None, None

    def run_until_stop() -> None:
        run_loop()
        events.append(("exit", threading.get_ident()))

    scheduler.increment_scheduler_iterations = lambda: None
    scheduler.recv_requests = lambda: []
    scheduler.get_next_batch_to_run = lambda: batch
    scheduler.run_batch_launch = launch
    scheduler.event_loop_async_decode = run_until_stop
    scheduler.shutdown_callback = lambda: events.append(
        ("shutdown", threading.get_ident())
    )

    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(scheduler.start)
        entered = started.wait(timeout=5)
        thread_id = scheduler.scheduler_thread_id
        scheduler.stop()
        resume.set()
        worker.result(timeout=5)

    assert entered
    assert events == [("exit", thread_id), ("shutdown", thread_id)]
    assert scheduler.async_pending is None


@pytest.mark.parametrize(
    ("loop_error", "expected_status"),
    [
        (None, "aborted"),
        (RuntimeError("scheduler loop failed"), "error"),
    ],
)
def test_omni_scheduler_start_closes_active_model_paths(
    monkeypatch,
    loop_error,
    expected_status,
) -> None:
    model_path_ends: list[tuple[str, str]] = []
    monkeypatch.setattr(
        omni_scheduler_module,
        "_emit_model_path_end",
        lambda rid, *, status: model_path_ends.append((rid, status)),
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.enable_async_decode = False
    scheduler.enable_overlap = False
    scheduler.should_run_top_priority_stream = False
    scheduler.prefill_start_done = {"req-1", "req-2"}
    scheduler.prefill_end_done = set()
    scheduler.request_build_executor = None
    scheduler.request_admission_lock = threading.RLock()
    scheduler.pending_request_admissions = {}
    scheduler.shutdown_lock = threading.Lock()
    scheduler.shutdown_callback = None
    scheduler.async_d2h_worker = None

    def run_loop() -> None:
        if loop_error is not None:
            raise loop_error
        scheduler.running = False

    scheduler.event_loop_normal = run_loop

    if loop_error is None:
        scheduler.start()
    else:
        with pytest.raises(RuntimeError, match="scheduler loop failed"):
            scheduler.start()

    assert set(model_path_ends) == {
        ("req-1", expected_status),
        ("req-2", expected_status),
    }
    assert scheduler.prefill_start_done == set()


def test_omni_scheduler_request_builder_errors_do_not_stop_loop() -> None:
    """Covers per-request build errors before an SGLang Req exists."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.waiting_queue = []
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.running_batch = SimpleNamespace(reqs=[], batch_is_full=False)
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.abort_callback = None
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.inbox = Queue()
    scheduler.tree_cache = None
    init_sync_request_build_state(scheduler)

    def request_builder(payload: SimpleNamespace) -> None:
        raise ValueError(payload.request_id)

    scheduler.request_builder = request_builder

    scheduler.is_entry_rank = True
    scheduler.process_input_requests([new_stage_payload("req-err")])

    output = scheduler.outbox.get_nowait()
    assert output.request_id == "req-err"
    assert output.type == "error"
    assert isinstance(output.data, ValueError)
    assert scheduler.waiting_queue == []


def test_omni_scheduler_follower_request_builder_errors_do_not_emit() -> None:
    """TP followers clean local state but do not emit user-visible errors."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.waiting_queue = []
    scheduler.pending_stream_ingress = {"req-err": ingress(done=True)}
    scheduler.deferred_request_payloads = {"req-err": object()}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.is_entry_rank = False
    scheduler.running_batch = SimpleNamespace(reqs=[], batch_is_full=False)
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.abort_callback = None
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.inbox = Queue()
    scheduler.tree_cache = None
    init_sync_request_build_state(scheduler)

    def request_builder(payload: SimpleNamespace) -> None:
        raise ValueError(payload.request_id)

    scheduler.request_builder = request_builder

    scheduler.process_input_requests([new_stage_payload("req-err")])

    assert scheduler.outbox.empty()
    assert scheduler.waiting_queue == []
    assert scheduler.pending_stream_ingress == {}
    assert scheduler.deferred_request_payloads == {}


@pytest.mark.usefixtures("published_config")
def test_omni_scheduler_prepares_custom_request_token_budget() -> None:
    """Preserves upstream max_new_tokens clamping for custom request builders."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.max_req_len = 7
    scheduler.max_req_input_len = 4
    scheduler.max_new_tokens_limit = None
    scheduler.page_size = 1
    scheduler.max_total_num_tokens = 128
    init_sync_request_build_state(scheduler)
    init_request_limit_state(scheduler)

    sampling_params = SimpleNamespace(max_new_tokens=10, min_new_tokens=0)
    req = SimpleNamespace(
        rid="req-ok",
        time_stats=SchedulerReqTimeStats(),
        origin_input_ids=[1, 2, 3],
        origin_input_ids_unpadded=[1, 2, 3],
        _plain_cache_salt=lambda: None,
        multimodal_inputs=None,
        bidir_prefix_len=-1,
        sampling_params=sampling_params,
        output_ids=[],
        priority=None,
        owner_list=None,
    )
    req_data = SimpleNamespace(
        req=req, max_new_tokens=10, enforce_request_limits=True, beam_search=None
    )
    scheduler.request_builder = lambda payload: req_data

    scheduler.process_input_requests([new_stage_payload("req-ok")])

    assert list(scheduler.waiting_queue) == [req]
    assert req.omni_data is req_data
    assert req.sampling_params.max_new_tokens == 4
    assert req_data.max_new_tokens == 4
    assert scheduler.outbox.empty()


@pytest.mark.usefixtures("published_config")
def test_omni_scheduler_clamps_request_to_strict_prefill_budget() -> None:
    """Clamp requests that pass the surface KV check but cannot be prefetched."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.max_req_len = 24
    scheduler.max_req_input_len = 21
    scheduler.max_new_tokens_limit = None
    scheduler.page_size = 4
    scheduler.max_total_num_tokens = 24
    init_sync_request_build_state(scheduler)
    init_request_limit_state(scheduler)

    requested_max_new_tokens = 15
    sampling_params = SimpleNamespace(
        max_new_tokens=requested_max_new_tokens,
        min_new_tokens=0,
    )
    req = SimpleNamespace(
        rid="req-near-capacity",
        time_stats=SchedulerReqTimeStats(),
        origin_input_ids=[1] * 9,
        origin_input_ids_unpadded=[1] * 9,
        _plain_cache_salt=lambda: None,
        multimodal_inputs=None,
        bidir_prefix_len=-1,
        sampling_params=sampling_params,
        output_ids=[],
        priority=None,
        owner_list=None,
    )
    req_data = SimpleNamespace(
        req=req,
        max_new_tokens=requested_max_new_tokens,
        enforce_request_limits=True,
        beam_search=None,
    )
    scheduler.request_builder = lambda payload: req_data

    scheduler.process_input_requests([new_stage_payload("req-near-capacity")])

    input_tokens = len(req.origin_input_ids)
    paged_input_tokens = 12
    assert input_tokens + requested_max_new_tokens == scheduler.max_req_len
    assert (
        paged_input_tokens + requested_max_new_tokens + scheduler.page_size
        >= scheduler.max_total_num_tokens
    )
    assert req.sampling_params.max_new_tokens == 7
    assert req_data.max_new_tokens == 7
    assert (
        paged_input_tokens + req.sampling_params.max_new_tokens + scheduler.page_size
        < scheduler.max_total_num_tokens
    )
    assert list(scheduler.waiting_queue) == [req]
    assert scheduler.outbox.empty()


@pytest.mark.usefixtures("published_config")
def test_omni_scheduler_rejects_custom_request_over_context() -> None:
    """Covers context-length validation for custom request builders."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.waiting_queue = []
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.max_req_len = 7
    scheduler.max_req_input_len = 4
    scheduler.max_new_tokens_limit = None
    scheduler.page_size = 1
    scheduler.max_total_num_tokens = 128
    scheduler.running_batch = SimpleNamespace(reqs=[], batch_is_full=False)
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.abort_callback = None
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.inbox = Queue()
    init_sync_request_build_state(scheduler)
    init_request_limit_state(scheduler)

    req = SimpleNamespace(
        rid="req-long",
        origin_input_ids=[1, 2, 3, 4, 5],
        origin_input_ids_unpadded=[1, 2, 3, 4, 5],
        multimodal_inputs=None,
        bidir_prefix_len=-1,
        sampling_params=SimpleNamespace(max_new_tokens=10, min_new_tokens=0),
        output_ids=[],
    )
    request_data = SimpleNamespace(
        req=req,
        enforce_request_limits=True,
        beam_search=None,
        max_new_tokens=10,
    )
    scheduler.request_builder = lambda payload: request_data

    scheduler.is_entry_rank = True
    scheduler.process_input_requests([new_stage_payload("req-long")])

    output = scheduler.outbox.get_nowait()
    assert output.request_id == "req-long"
    assert output.type == "error"
    assert isinstance(output.data, ValueError)
    assert "Input length (5 tokens) exceeds" in str(output.data)
    assert scheduler.waiting_queue == []
    assert not hasattr(req, "omni_data")
    assert request_data.req is req


@pytest.mark.usefixtures("published_config")
def test_omni_scheduler_follower_rejections_do_not_emit_errors(monkeypatch) -> None:
    """Request-limit and KV-capacity rejections are entry-rank emissions only."""
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(
            mem_fraction_static=0.85,
            max_total_tokens=None,
            chunked_prefill_size=None,
            disable_overlap_schedule=False,
            launches_before_result=True,
        ),
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.waiting_queue = []
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.is_entry_rank = False
    scheduler.running_batch = SimpleNamespace(reqs=[], batch_is_full=False)
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.abort_callback = None
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.inbox = Queue()
    scheduler.max_req_len = 7
    scheduler.max_req_input_len = 4
    scheduler.max_new_tokens_limit = None
    scheduler.page_size = 1
    scheduler.max_total_num_tokens = 128
    scheduler.model_config = SimpleNamespace(context_len=7)
    scheduler.server_args = SimpleNamespace(mem_fraction_static=0.85)
    init_sync_request_build_state(scheduler)
    init_request_limit_state(scheduler)

    over_context_req = SimpleNamespace(
        rid="req-long",
        origin_input_ids=[1, 2, 3, 4, 5],
        origin_input_ids_unpadded=[1, 2, 3, 4, 5],
        multimodal_inputs=None,
        bidir_prefix_len=-1,
        sampling_params=SimpleNamespace(max_new_tokens=10, min_new_tokens=0),
        output_ids=[],
    )
    scheduler.request_builder = lambda payload: SimpleNamespace(
        req=over_context_req,
        enforce_request_limits=True,
        beam_search=None,
        max_new_tokens=10,
    )

    scheduler.process_input_requests([new_stage_payload("req-long")])

    assert scheduler.outbox.empty()
    assert scheduler.waiting_queue == []

    over_kv_req = SimpleNamespace(
        rid="req-kv",
        origin_input_ids=[1, 2, 3],
        origin_input_ids_unpadded=[1, 2, 3],
        _plain_cache_salt=lambda: None,
        sampling_params=SimpleNamespace(max_new_tokens=5, min_new_tokens=0),
        output_ids=[],
    )
    scheduler.request_builder = lambda payload: SimpleNamespace(
        req=over_kv_req,
        enforce_request_limits=False,
        beam_search=None,
        max_new_tokens=5,
    )

    scheduler.process_input_requests([new_stage_payload("req-kv")])

    assert scheduler.outbox.empty()
    assert scheduler.waiting_queue == []


def test_omni_scheduler_leaves_request_budget_unchanged_without_opt_in() -> None:
    """Keeps existing OmniScheduler users on their original request semantics."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.max_req_len = 7
    scheduler.max_req_input_len = 4
    scheduler.max_new_tokens_limit = None
    scheduler.page_size = 1
    scheduler.max_total_num_tokens = 128
    init_sync_request_build_state(scheduler)

    sampling_params = SimpleNamespace(max_new_tokens=3, min_new_tokens=0)
    req = SimpleNamespace(
        rid="req-original",
        time_stats=SchedulerReqTimeStats(),
        origin_input_ids=[1, 2, 3],
        origin_input_ids_unpadded=[1, 2, 3],
        _plain_cache_salt=lambda: None,
        sampling_params=sampling_params,
        output_ids=[],
        priority=None,
        owner_list=None,
    )
    req_data = SimpleNamespace(
        req=req,
        max_new_tokens=3,
        enforce_request_limits=False,
        beam_search=None,
    )
    scheduler.request_builder = lambda payload: req_data

    scheduler.process_input_requests([new_stage_payload("req-original")])

    assert list(scheduler.waiting_queue) == [req]
    assert req.sampling_params.max_new_tokens == 3
    assert req_data.max_new_tokens == 3
    assert scheduler.outbox.empty()


def test_omni_scheduler_result_adapter_failure_emits_error_without_raise(
    monkeypatch,
) -> None:
    """Finished-request adapter failures remain request-local."""
    scheduler = object.__new__(OmniScheduler)
    init_terminal_output_state(scheduler)
    scheduler.outbox = Queue()
    scheduler.is_entry_rank = True
    scheduler.aborted_request_ids = set()
    scheduler.first_emit_done = {"req-adapter"}
    scheduler.prefill_start_done = {"req-adapter"}
    scheduler.prefill_end_done = set()
    model_path_ends: list[tuple[str, str]] = []
    monkeypatch.setattr(
        omni_scheduler_module,
        "_emit_model_path_end",
        lambda rid, *, status: model_path_ends.append((rid, status)),
    )

    def fail_adapter(_data):
        raise RuntimeError("adapter failed")

    scheduler.result_adapter = fail_adapter
    request_data = SimpleNamespace(
        prefill_input_embeds=torch.ones(1),
        decode_input_embeds=[torch.ones(1)],
    )
    req = SimpleNamespace(
        rid="req-adapter",
        beam_group=None,
        omni_data=request_data,
        _omni_terminal_claimed=False,
        output_ids=[1, 2],
        finished=lambda: True,
        finished_reason=None,
    )
    request_data.req = req

    scheduler.stream_output([req])

    output = scheduler.outbox.get_nowait()
    assert output.request_id == "req-adapter"
    assert output.type == "error"
    assert isinstance(output.data, RuntimeError)
    assert scheduler.first_emit_done == set()
    assert scheduler.prefill_start_done == set()
    assert model_path_ends == [("req-adapter", "error")]
    assert request_data.prefill_input_embeds is None
    assert request_data.decode_input_embeds is None
    assert req.omni_data is None
    assert request_data.req is req


def test_a_draft_unit_reports_no_error_to_the_client() -> None:
    """An error on a draft unit stays inside; the same error on a real unit goes out."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.is_entry_rank = True
    scheduler.outbox = Queue()
    scheduler.session_bridge = SimpleNamespace(
        sessions={},
        units_by_request_id={
            "draft": SimpleNamespace(
                is_draft=True, is_continuation=False, waiting_request_id=None
            )
        },
    )
    error = RuntimeError("forward failed")

    OmniScheduler.emit_request_error(scheduler, "draft", error)
    OmniScheduler.emit_request_error(scheduler, "real", error)

    message = scheduler.outbox.get_nowait()
    assert (message.request_id, message.type, message.data) == ("real", "error", error)
    assert scheduler.outbox.empty()


def test_omni_scheduler_running_abort_does_not_leak_prefill_dedup_state(
    monkeypatch,
) -> None:
    """A running abort that never reaches stream_output must not leak.

    The rid used to stay in the set that also dedups prefill_start, so the set
    grew without bound and a later prefill_start for the same id was silently
    swallowed.
    """
    ends: list[tuple[str, str]] = []
    monkeypatch.setattr(
        omni_scheduler_module,
        "_emit_model_path_end",
        lambda rid, *, status: ends.append((rid, status)),
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.mark_running_request_aborted = lambda _rid: True
    scheduler.enable_overlap = False
    scheduler.request_admission_lock = threading.Lock()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = collections.deque()
    scheduler.pending_request_builds = {}
    scheduler.pending_request_admissions = {}
    scheduler.backlogged_request_build_payloads = []
    scheduler.waiting_queue = []
    scheduler.abort_callback = None
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = {"req-1"}
    scheduler.prefill_start_done = {"req-1"}
    scheduler.prefill_end_done = set()
    scheduler.drain_inbox_for_request = lambda _rid: None

    scheduler.abort("req-1")

    assert ends == [("req-1", "aborted")]
    assert scheduler.prefill_start_done == set()
    assert scheduler.prefill_start_done == set()


def test_prefill_end_emission_skips_when_no_request_is_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    emitted: list[str] = []
    monkeypatch.setattr(
        omni_scheduler_module,
        "_emit_event",
        lambda **kwargs: emitted.append(kwargs["request_id"]),
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.prefill_start_done = {"r1"}
    scheduler.prefill_end_done = {"r1"}

    class ExplodingBatch:
        # note (luojiaxuan): the O(1) fast path must return before touching
        # the batch at all -- steady-state decode pays this on every step.
        @property
        def reqs(self):
            raise AssertionError("fast path must not scan the batch")

        @property
        def is_extend_in_batch(self):
            raise AssertionError("fast path must not build metadata")

    scheduler.emit_prefill_end_for_batch(ExplodingBatch())
    assert emitted == []

    scheduler.prefill_start_done = {"r1", "r2"}
    batch = SimpleNamespace(reqs=[SimpleNamespace(rid="r2")], is_extend_in_batch=True)
    scheduler.emit_prefill_end_for_batch(batch)
    assert emitted == ["r2"]
    assert scheduler.prefill_end_done == {"r1", "r2"}


@pytest.mark.accelerator
def test_a_request_is_in_one_list_at_each_step_and_in_none_after_it_finishes(
    tmp_path: Path,
) -> None:
    list_kinds_by_step = run_tiny_engine(tmp_path, "run_tiny_request_lists")
    assert list_kinds_by_step[0] == ["WAITING"]
    assert ["CHUNKED"] in list_kinds_by_step
    assert ["DECODING"] in list_kinds_by_step
    assert all(len(list_kinds) == 1 for list_kinds in list_kinds_by_step[:-1])
    assert list_kinds_by_step[-1] == []


@pytest.mark.accelerator
def test_an_immediate_abort_before_its_decode_result_gets_no_token_and_frees_once(
    tmp_path: Path,
) -> None:
    """A request aborted with immediate cleanup while its decode result is queued gets no further token and its KV is released once."""
    counts = run_tiny_engine(tmp_path, "run_tiny_immediate_abort")
    assert counts["output_count_after_result"] == counts["output_count_at_abort"]
    assert counts["free_slot_count_change"] == 0
    assert counts["free_request_row_count_change"] == 0


@pytest.mark.accelerator
def test_every_request_has_no_step_in_flight_after_each_result_with_an_abort(
    tmp_path: Path,
) -> None:
    inflight_steps_by_result = run_tiny_engine(tmp_path, "run_tiny_inflight_steps")
    assert len(inflight_steps_by_result) >= 4
    assert all(counts == [0, 0] for counts in inflight_steps_by_result)


def test_the_launch_check_counts_decode_rows_held_outside_the_running_batch(
    monkeypatch,
) -> None:
    """A parked path's prefill batch and chunked request are reported as decode rows in the wrong list."""
    scheduler = construct_omni_scheduler(monkeypatch)
    parked_request, prefill_request, chunked_request = (
        Req(request_id, "", [1, 2], SamplingParams(max_new_tokens=4))
        for request_id in ("parked", "parked-prefill", "parked-chunked")
    )
    move([parked_request], scheduler.running_reqs)
    move([prefill_request], scheduler.prefill_launched_reqs)
    parked_chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    move([chunked_request], parked_chunked_reqs)
    scheduler.decode_path = "spec"
    scheduler.decode_batch_states = {
        "plain": DecodeBatchState(
            running_batch=ScheduleBatch(reqs=[parked_request], batch_is_full=False),
            chunked_reqs=parked_chunked_reqs,
            last_batch=ScheduleBatch(reqs=[prefill_request], batch_is_full=False),
        )
    }
    with envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.override(True):
        scheduler.invariant_checker.run(
            CheckPhase.LAUNCH, ScheduleBatch(reqs=[], batch_is_full=False)
        )


def test_omni_scheduler_defers_dflash_triton_kernel_import() -> None:
    import subprocess
    import sys

    code = (
        "import sys, sglang_omni.scheduling.omni_scheduler; "
        "assert 'sglang_omni.speculative.min_p_dflash' not in sys.modules; "
        "assert 'sglang_omni.sampling.speculative_noise_kernel' not in sys.modules; "
        "import sglang_omni.speculative.min_p_dflash; "
        "assert 'sglang_omni.sampling.speculative_noise_kernel' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
