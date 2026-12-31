# SPDX-License-Identifier: Apache-2.0
"""OmniScheduler — stage-facing AR scheduler using composition.

Uses SGLang's batch selection and result processing logic via **unbound
method calls** on the upstream Scheduler class.  No inheritance.

When an upstream method (e.g. get_next_batch_to_run) internally calls
self.get_new_batch_prefill(), Python finds it through
OmniScheduler.__getattr__ → looks it up on the upstream class → binds
it to this instance.  This gives us the full scheduling MRO without
inheriting from SGLangScheduler.
"""

from __future__ import annotations

import contextlib
import logging
import queue as _queue_mod
import threading
import time
import types
from array import array
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass
from functools import partial
from itertools import islice
from typing import Any, Callable, Generic, Literal

import sglang.srt.runtime_context as runtime_context
import torch
import torch.distributed as dist
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.layers.cp.base import get_cp_strategy, is_cp_sharded_padded
from sglang.srt.layers.cp.utils import from_cp_sharded
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.overlap_utils import resolve_forward_inputs
from sglang.srt.managers.schedule_batch import (
    FINISH_ABORT,
    NextBatchPlan,
    Req,
    ScheduleBatch,
    retract_all,
)
from sglang.srt.managers.schedule_policy import PrefillAdder
from sglang.srt.managers.scheduler import (
    TEST_RETRACT,
    TEST_RETRACT_NO_PREFILL_BS,
    GenerationBatchResult,
)
from sglang.srt.managers.scheduler import Scheduler as _Upstream
from sglang.srt.managers.scheduler import validate_input_length
from sglang.srt.managers.scheduler_components.deferred_responses import (
    DeferredResponses,
)
from sglang.srt.managers.scheduler_components.gc_freezer import GCFreezer
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
)
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    PrefillStats,
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.profiler_manager import (
    SchedulerProfilerManager,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.managers.utils import allocate_distinct_stream, make_abort_req
from sglang.srt.mem_cache.allocation_sizing import get_decode_reserve
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.swa import PureSWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.kv.state_storage import StateSlotsExhausted
from sglang.srt.mem_cache.kv_weight_version_tracker import KvWeightVersionTracker
from sglang.srt.mem_cache.memory_pool import (
    HybridReqToTokenPool,
    MHATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.observability.metrics_collector import (
    DPCooperationInfo,
    SchedulerMetricsCollector,
)
from sglang.srt.runtime_context import (
    get_device,
    get_model,
    get_observability,
    get_parallel,
    get_serving,
    get_spec,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.session.session_controller import SessionController
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_utils import is_dflash_sampling_verify_available
from sglang.srt.speculative.ragged_verify import ragged_verify_compact_enabled
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import DynamicGradMode, broadcast_pyobj
from typing_extensions import TypedDict

from sglang_omni.admission import (
    AdminDroppedRequestError,
    ContextExhaustedError,
    QueueFullError,
    SessionCapacityExhaustedError,
)
from sglang_omni.model_runner.base import ModelRunner, PendingStep
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.weight_checker import WeightCheckResult
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.platforms import current_platform
from sglang_omni.profiler.duplex_events import emit_session_stage_bypassed
from sglang_omni.profiler.event_recorder import emit as _emit_event
from sglang_omni.profiler.event_recorder import (
    emit_model_path_end as _emit_model_path_end,
)
from sglang_omni.profiler.event_recorder import (
    emit_model_path_start as _emit_model_path_start,
)
from sglang_omni.profiler.event_recorder import get_active_stage as _get_active_stage
from sglang_omni.proto.admin import (
    ADMIN_CACHE_STATS,
    ADMIN_CONTINUE_GENERATION,
    ADMIN_DESTROY_WEIGHTS_UPDATE_GROUP,
    ADMIN_FLUSH_CACHE,
    ADMIN_INIT_WEIGHTS_UPDATE_GROUP,
    ADMIN_MODEL_INFO,
    ADMIN_PAUSE_GENERATION,
    ADMIN_UPDATE_WEIGHTS_FROM_DISK,
    ADMIN_UPDATE_WEIGHTS_FROM_DISTRIBUTED,
    ADMIN_UPDATE_WEIGHTS_FROM_TENSOR,
    ADMIN_WEIGHTS_CHECKER,
    PrefixCacheStats,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.proto.session import find_session_operation
from sglang_omni.scheduling.beam_search import (
    OmniBeamCoordinator,
    beam_hypotheses,
    install_encoder_beam_tail,
    strip_encoder_beam_tail,
)
from sglang_omni.scheduling.bootstrap import resolve_speculative_async_decode
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    get_prefill_cuda_graph_backend,
)
from sglang_omni.scheduling.message import (
    IncomingMessage,
    OutgoingMessage,
    put_messages,
)
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionAdapter,
    ARSessionBridge,
    SessionUnit,
    is_close_request,
)
from sglang_omni.scheduling.sglang_backend.history_cut import DraftSessionKV
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.state_slot_admission import (
    StateSlotPrefillAdder,
    StateSlotSessionPrefillAdder,
)
from sglang_omni.scheduling.stream_ingress_budget import (
    StreamIngressByteBudget,
    StreamIngressStats,
    StreamPayloadBytes,
    measure_stream_item_bytes,
)
from sglang_omni.scheduling.types import (
    ARRequestData,
    CompletionFuture,
    DeferredAdmission,
    DeferredResult,
    ModelRunnerOutput,
    PreparedResult,
    RequestDataT,
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
    SpecTokensDetailsDict,
    StreamOutputBuilder,
)
from sglang_omni.serve.openai_errors import is_bad_request_error
from sglang_omni.utils.process import terminate_gpu_worker
from sglang_omni.vendor.sglang.environ import keep_flag_values

logger = logging.getLogger(__name__)


class RequiredAdminActionResult(TypedDict):
    success: bool
    message: str


class AdminActionResult(RequiredAdminActionResult, total=False):
    data: dict[str, object] | WeightCheckResult
    error: str | None


@dataclass(kw_only=True)
class OmniSchedulerMetricsReporter(SchedulerMetricsReporter):
    """Retain prefill log counters across flushes and metrics resets."""

    prefix_cache_new_tokens: int = 0
    prefix_cache_cached_tokens: int = 0

    def report_prefill_stats(
        self,
        batch: ScheduleBatch | None,
        prefill_stats: PrefillStats,
        can_run_cuda_graph: bool,
        dp_cooperation_info: DPCooperationInfo | None = None,
    ) -> None:
        super().report_prefill_stats(
            batch, prefill_stats, can_run_cuda_graph, dp_cooperation_info
        )
        self.prefix_cache_new_tokens += prefill_stats.log_input_tokens
        self.prefix_cache_cached_tokens += prefill_stats.log_hit_tokens

    def prefix_cache_stats(self) -> PrefixCacheStats:
        new_tokens = self.prefix_cache_new_tokens
        cached_tokens = self.prefix_cache_cached_tokens
        total_tokens = new_tokens + cached_tokens
        return {
            "new_tokens": new_tokens,
            "cached_tokens": cached_tokens,
            "cached_share": cached_tokens / total_tokens if total_tokens else None,
        }


TorchProfiler = current_platform.get_torch_profiler()

_FAILED_BATCH_RESULT = object()

_ABORTED_REQUEST_ID_LIMIT = 10000
_ABORTED_REQUEST_ID_RETAINED = 5000
_COMPLETED_REQUEST_ID_LIMIT = 10000
_PENDING_STREAM_REQUEST_LIMIT = 10000
_PENDING_STREAM_REQUEST_RETAINED = 5000
_IDLE_WAIT_S = 0.02
# note (0xjeffro): wake_on_admission_ready blocks on an event while admissions are pending; this bounds the wait for anything that does not signal it (admin actions, futures without add_done_callback).
_ADMISSION_WAKE_TIMEOUT_S = 0.002
MAX_STREAM_ALLOCATION_ATTEMPTS = 65
ADMIN_TORCH_PROFILER_START = "torch_profiler_start"
ADMIN_TORCH_PROFILER_STOP = "torch_profiler_stop"
# note (Estella Liu): the admin queue drains every loop step, so far below the 300s generic admin timeout that would pin the stage control thread.
PROFILER_ADMIN_TIMEOUT_S = 30.0
SCHEDULER_THREAD_READY_POLL_S = 0.01


@dataclass(frozen=True, kw_only=True)
class RequestTimeoutAbort:
    """One request the scheduler clock says has run too long."""

    rid: str
    abort_message: str


@dataclass(slots=True)
class PendingResult:
    request_id: str
    buffer_bytes: int
    traced: bool
    cancelled: bool = False
    stage: str | None = None

    def end_trace(self, status: str) -> None:
        if self.traced:
            self.traced = False
            _emit_model_path_end(self.request_id, status=status, stage=self.stage)
        else:
            pass

    def cancel(self, *, status: str = "aborted") -> None:
        self.cancelled = True
        self.end_trace(status)


@dataclass(kw_only=True)
class PendingDecode:
    """Launched decode batch and the state needed to collect its result."""

    batch: ScheduleBatch
    scheduler_output: SchedulerOutput
    device_step: PendingStep


class PendingStreamIngress:
    """Stream input buffered for a request the scheduler has not admitted."""

    __slots__ = ("chunks", "done", "host_bytes", "device_bytes")

    def __init__(self) -> None:
        self.chunks: list[StreamItem] = []
        self.done = False
        self.host_bytes: int = 0
        self.device_bytes: int = 0


def compact_decode_input_history(data: ARRequestData) -> None:
    """A decode input row is a view of the batch snapshot it was written in,
    so a request that leaves the running batch would keep every snapshot of
    its run alive while it waits. One copy gives it storage of its own."""
    history = data.decode_input_embeds
    if not history:
        return
    else:
        pass
    data.decode_input_embeds = list(torch.stack(history).unbind(0))


STATE_SLOT_PREFILL_ATTEMPT_LIMIT = 3


def run_state_slot_prefill_plan(
    scheduler: object, running_batch: ScheduleBatch
) -> NextBatchPlan:
    """Call SGLang's prefill entry and recover a state-slot allocation failure.

    SGLang's fixed-pool prefill budget does not price recurrent state slots, so
    a prefill can still raise StateSlotsExhausted out of prepare_for_extend.
    Catch it here and requeue the admitted requests instead of letting it end
    the scheduler process.
    """
    launched_before = {
        id(req) for req in getattr(scheduler, "prefill_launched_reqs", ())
    }
    chunked_before = {id(req) for req in getattr(scheduler, "chunked_reqs", ())}
    waiting_order = {
        id(req): position
        for position, req in enumerate(getattr(scheduler, "waiting_queue", ()))
    }
    try:
        return _Upstream.get_new_batch_prefill(scheduler, running_batch)
    except StateSlotsExhausted as error:
        recover_state_slot_prefill_failure(
            scheduler,
            error,
            launched_before=launched_before,
            chunked_before=chunked_before,
            waiting_order=waiting_order,
        )
        return NextBatchPlan(batch_to_run=None, running_batch=running_batch)


def recover_state_slot_prefill_failure(
    scheduler: object,
    error: Exception,
    *,
    launched_before: set[int],
    chunked_before: set[int],
    waiting_order: dict[int, int],
) -> None:
    """Requeue requests whose prefill recurrent state-slot allocation failed.

    StateStorage.acquire takes its slots in one allocation and acquire_rows
    returns the bound rows before StateSlotsExhausted surfaces, so a failed
    batch holds no state slots. Requests admitted in this pass go back to the
    waiting queue; one that keeps failing is aborted with a clear error
    instead of keeping the scheduler in a retry loop.
    """
    failed = [
        req
        for req in getattr(scheduler, "prefill_launched_reqs", ())
        if id(req) not in launched_before
    ]
    failed.extend(
        req
        for req in getattr(scheduler, "chunked_reqs", ())
        if id(req) not in chunked_before
    )
    failed.sort(key=lambda req: waiting_order.get(id(req), len(waiting_order)))
    if not failed:
        logger.error(
            "Prefill recurrent state-slot allocation failed with no admitted "
            f"request: {error}"
        )
        return
    else:
        pass
    attempts = getattr(scheduler, "state_slot_prefill_attempts", None)
    if attempts is None:
        attempts = scheduler.state_slot_prefill_attempts = {}
    else:
        pass
    to_abort = []
    for req in failed:
        attempts[req.rid] = attempts.get(req.rid, 0) + 1
        if attempts[req.rid] >= STATE_SLOT_PREFILL_ATTEMPT_LIMIT:
            to_abort.append(req)
        else:
            pass
    move(failed, scheduler.waiting_queue, at=0)
    logger.warning(
        "Prefill recurrent state-slot allocation failed for "
        f"{len(failed)} request(s): {error}"
    )
    emit_request_error = getattr(scheduler, "emit_request_error", None)
    abort = getattr(scheduler, "abort", None)
    for req in to_abort:
        attempts.pop(req.rid, None)
        message = RuntimeError(
            "Request kept failing recurrent state-slot allocation during "
            f"prefill after {STATE_SLOT_PREFILL_ATTEMPT_LIMIT} attempts: {error}"
        )
        if emit_request_error is not None:
            emit_request_error(req.rid, message)
        else:
            logger.error(f"{req.rid}: {message}")
        if abort is not None:
            abort(req.rid)
        else:
            pass


def detach_request_data(req: Req) -> None:
    """Break Req -> data; async snapshots retain the one-way data -> Req edge."""
    req.omni_data = None  # noqa: leading-underscore  # upstream spelling, or the public name is already taken


def mixes_prefill_with_decode(
    chunked_prefill_size: int | None,
    enable_mixed_chunk: bool,
    mixed_prefill_decode: bool,
) -> bool:
    """Whether a prefill batch takes the running decode rows into its forward.

    SGLang mixes only chunked prefills; mixed_prefill_decode also mixes whole-prompt prefills when chunking is off.
    """
    if chunked_prefill_size is None:
        return mixed_prefill_decode
    else:
        return enable_mixed_chunk


def align_mixed_encoder_cached(batch: ScheduleBatch) -> None:
    """Mark the decode rows of a mixed batch encoder-cached.

    merge_batch appends the decode rows' encoder lengths but not their cached flags, which prepare_for_decode set to True.
    """
    decode_rows = len(batch.decoding_reqs)
    encoder_cached = batch.encoder_cached
    if encoder_cached is None:
        return
    elif len(encoder_cached) + decode_rows == len(batch.reqs):
        batch.encoder_cached = encoder_cached + [True] * decode_rows
    else:
        pass
    assert (
        len(batch.encoder_cached) == len(batch.reqs) == len(batch.encoder_lens_cpu)
    ), (len(batch.encoder_cached), len(batch.reqs), len(batch.encoder_lens_cpu))


class NoOpSender:
    """Stub for send_to_detokenizer — stream_output handles emission."""

    def send_output(self, *args: object, **kwargs: object) -> None:
        pass


class UpstreamAbortSender(Generic[RequestDataT]):
    """Translate upstream scheduler abort notifications into stage output."""

    def __init__(self, scheduler: "OmniScheduler[RequestDataT]") -> None:
        self.scheduler = scheduler

    def send_output(self, msg: object, req: Req | None = None) -> None:
        if not isinstance(msg, AbortReq):
            raise RuntimeError(
                f"Unexpected upstream scheduler IPC output: {type(msg).__name__}"
            )
        else:
            pass

        request_id = msg.rid
        finished_reason = msg.finished_reason
        message = (
            finished_reason.get("message")
            if isinstance(finished_reason, dict)
            else None
        )
        if message is None:
            message = msg.abort_message or "Request aborted by the scheduler"
        else:
            pass

        scheduler = self.scheduler
        if req is not None and req.rid == request_id:
            request_id = scheduler.request_id_for_row(req.rid)
        else:
            pass
        scheduler.emit_request_error(request_id, RuntimeError(message))
        scheduler.abort(request_id, defer_running_cleanup=False)


class OmniIpcChannels(Generic[RequestDataT]):
    """Subset of upstream SchedulerIpcChannels reachable from Omni."""

    def __init__(self, scheduler: "OmniScheduler[RequestDataT]") -> None:
        self.send_to_tokenizer = UpstreamAbortSender(scheduler)
        self.send_to_detokenizer = scheduler.send_to_detokenizer


class NoOpGrammarManager:
    """Stub — OmniScheduler never uses constrained decoding."""

    def __init__(self) -> None:
        # note (ratish): the borrowed request_lists maps the grammar kind to this queue, and its readers expect a request list.
        self.grammar_queue = IndexedReqList(ListKind.GRAMMAR)

    def has_waiting_grammars(self) -> bool:
        return False

    def get_ready_grammar_requests(self) -> list:
        return []

    def abort_requests(self, recv_req: AbortReq) -> None:
        pass

    def clear(self) -> None:
        pass

    def __len__(self) -> int:
        return 0


# note (luojiaxuan): a build done this soon joins the next batch, not the one after.
_REQUEST_BUILD_ADMISSION_WAIT_S = 0.002


@dataclass(kw_only=True)
class DecodeBatchState:
    """Batch ownership retained while the other decode path runs."""

    running_batch: ScheduleBatch
    chunked_reqs: IndexedReqList
    last_batch: ScheduleBatch | None = None
    pending_chunked_abort_request: Req | None = None


class OmniSchedulerArguments(TypedDict, Generic[RequestDataT], total=False):
    tp_worker: ModelWorker
    tree_cache: BasePrefixCache
    req_to_token_pool: ReqToTokenPool
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator
    server_args: ServerArgs
    model_config: ModelConfig
    model_runner: ModelRunner[RequestDataT] | None
    request_builder: (
        Callable[[StagePayload], RequestDataT | DeferredAdmission[RequestDataT]] | None
    )
    session_adapter: ARSessionAdapter | None
    result_adapter: Callable[[RequestDataT], StagePayload | DeferredResult] | None
    stream_output_builder: StreamOutputBuilder[RequestDataT] | None
    stream_chunk_handler: (
        Callable[[RequestDataT | SGLangARRequestData, StreamItem], None] | None
    )
    stream_done_handler: Callable[[RequestDataT | SGLangARRequestData], None] | None
    abort_callback: Callable[[str], None] | None
    request_finished_callback: Callable[[str], None] | None
    enable_async_decode: bool
    enable_plain_fallback: bool
    async_decode_min_batch_size: int
    prefill_drain_below_batch_size: int | None
    async_decode_resolve_before_prefill: bool
    async_prefill: bool
    should_run_top_priority_stream: bool
    request_build_admission_wait_s: float
    prefill_coalesce_requests: int
    prefill_coalesce_wait_ms: float
    prefill_coalesce_when_idle: bool
    prefill_coalesce_requires_pending_builds: bool
    prefill_coalesce_after_builds_during_decode: bool
    request_build_max_workers: int
    request_build_max_pending: int | None
    early_request_builds: bool
    shutdown_callback: Callable[[], None] | None
    continuation_aware_admission: bool
    wake_on_admission_ready: bool
    mixed_prefill_decode: bool
    skip_prefill_batch_log: bool


class AdmissionWakeQueue(_queue_mod.Queue):
    """Inbox that also wakes a scheduler parked on pending admissions."""

    def __init__(self, wake_event: threading.Event) -> None:
        super().__init__()
        self.wake_event = wake_event

    def put(
        self, item: object, block: bool = True, timeout: float | None = None
    ) -> None:
        # put_nowait calls put, and the item is queued before the event is set.
        super().put(item, block, timeout)
        self.wake_event.set()


class OmniScheduler(Generic[RequestDataT]):
    """Stage-facing scheduler for AR stages.

    Public contract (used by Stage):
        inbox, outbox, start(), stop(), abort(request_id)

    Composition strategy:
        SGLang scheduling methods (get_next_batch_to_run,
        process_batch_result, …) are looked up on the upstream
        Scheduler *class* via __getattr__ and called with this
        instance as self.  Methods we override (recv_requests,
        process_input_requests, run_batch, send_to_tokenizer)
        are defined directly on this class and take precedence.

    Session admission:
        A queued session unit whose retained KV holds a request row reuses
        that row, so a prefill batch admits it beyond the free rows: the
        session bridge counts the queued units that reuse a row.
        continuation_aware_admission=False leaves the count to upstream,
        which credits a unit's held row once the unit is in the batch, so a
        batch admits such units only when it has a free row for the first
        one; the KV is still retained and the row still reused.
    """

    model_runner: ModelRunner[RequestDataT] | None = None
    metrics_collector: SchedulerMetricsCollector | None = None
    session_bridge: ARSessionBridge | None = None
    scheduler_thread_id: int | None = None
    stop_requested: bool = False
    result_executor: ThreadPoolExecutor | None = None
    # note (zhumengzhiren): Cancelled jobs still own their host buffers until the worker discards them.
    max_pending_result_bytes = 128 * 1024 * 1024
    pending_results: dict[str, PendingResult] | None = None
    queued_result_aborts: set[str] | None = None
    previous_pending_decode: PendingDecode | None = None
    async_decode_resolve_before_prefill: bool = False
    early_request_builds: bool = False
    draft_worker: BaseSpecWorker | None = None
    # Installed by init_beam_coordinator; shared with the runner and the result processor.
    beam_coordinator: OmniBeamCoordinator | None = None
    async_prefill: bool = False
    mixed_prefill_decode: bool = False
    mixed_prefill_decode_logged: bool = False
    request_build_admission_wait_s: float = _REQUEST_BUILD_ADMISSION_WAIT_S
    enable_plain_fallback: bool = False
    speculative_steps_since_plain: int = 0
    decode_batch_states: dict[Literal["plain", "spec"], DecodeBatchState] | None = None
    chunked_req = _Upstream.chunked_req

    def __init__(
        self,
        tp_worker: ModelWorker,
        tree_cache: BasePrefixCache,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        server_args: ServerArgs,
        model_config: ModelConfig,
        *,
        model_runner: ModelRunner[RequestDataT] | None = None,
        request_builder: (
            Callable[[StagePayload], RequestDataT | DeferredAdmission[RequestDataT]]
            | None
        ) = None,
        session_adapter: ARSessionAdapter | None = None,
        result_adapter: (
            Callable[[RequestDataT], StagePayload | DeferredResult] | None
        ) = None,
        stream_output_builder: StreamOutputBuilder[RequestDataT] | None = None,
        stream_chunk_handler: (
            Callable[[RequestDataT | SGLangARRequestData, StreamItem], None] | None
        ) = None,
        stream_done_handler: (
            Callable[[RequestDataT | SGLangARRequestData], None] | None
        ) = None,
        abort_callback: Callable[[str], None] | None = None,
        request_finished_callback: Callable[[str], None] | None = None,
        enable_async_decode: bool = False,
        enable_plain_fallback: bool = False,
        async_decode_min_batch_size: int = 1,
        prefill_drain_below_batch_size: int | None = None,
        async_decode_resolve_before_prefill: bool = False,
        async_prefill: bool = False,
        should_run_top_priority_stream: bool = False,
        request_build_admission_wait_s: float = _REQUEST_BUILD_ADMISSION_WAIT_S,
        prefill_coalesce_requests: int = 0,
        prefill_coalesce_wait_ms: float = 60.0,
        prefill_coalesce_when_idle: bool = False,
        prefill_coalesce_requires_pending_builds: bool = False,
        prefill_coalesce_after_builds_during_decode: bool = False,
        request_build_max_workers: int = 1,
        request_build_max_pending: int | None = None,
        early_request_builds: bool = False,
        shutdown_callback: Callable[[], None] | None = None,
        continuation_aware_admission: bool = True,
        wake_on_admission_ready: bool = False,
        mixed_prefill_decode: bool = False,
        skip_prefill_batch_log: bool = False,
        max_pending_stream_host_bytes: int | None = None,
        max_pending_stream_device_bytes: int | None = None,
    ) -> None:
        # note (0xjeffro): while requests wait on pending builds or deferred admissions, the idle loop blocks on this event, set by an inbox put or a pending future's completion, instead of polling every 0.1 ms.
        self.admission_wake_event: threading.Event | None = (
            threading.Event() if wake_on_admission_ready else None
        )
        self.admission_wake_watched: dict[int, object] = {}
        self.inbox: _queue_mod.Queue[IncomingMessage] = (
            _queue_mod.Queue()
            if self.admission_wake_event is None
            else AdmissionWakeQueue(self.admission_wake_event)
        )
        self.outbox: _queue_mod.Queue[OutgoingMessage] = _queue_mod.Queue()
        self.requires_tp_work_fanout: bool = False

        # --- Request builder: StagePayload → SGLangARRequestData ----------
        self.session_adapter = session_adapter
        self.session_bridge: ARSessionBridge | None = None
        self.continuation_aware_admission = continuation_aware_admission
        if session_adapter is not None and not server_args.enable_streaming_session:
            raise ValueError("session_adapter requires enable_streaming_session")
        elif session_adapter is not None and enable_plain_fallback:
            raise ValueError("Plain fallback does not support sessions")
        else:
            pass
        self.request_builder = request_builder
        self.result_adapter = result_adapter
        self.model_runner: ModelRunner[RequestDataT] | None = None
        self.stream_output_builder = stream_output_builder
        self.stream_chunk_handler = stream_chunk_handler
        self.stream_done_handler = stream_done_handler
        self.abort_callback = abort_callback
        self.request_finished_callback = request_finished_callback
        self.shutdown_callback = shutdown_callback
        self.shutdown_lock = threading.Lock()
        self.request_admission_lock = threading.RLock()
        self.prompt_cache_epoch = 0
        from sglang.srt.runtime_context import get_memory, get_schedule

        self.request_build_max_workers = max(1, int(request_build_max_workers))
        if self.request_build_max_workers > 1 and int(get_parallel().tp_size) > 1:
            logger.warning(
                "OmniScheduler request-build workers are disabled for "
                f"tp_size={get_parallel().tp_size} to preserve identical request "
                "admission order on every TP rank"
            )
            self.request_build_max_workers = 1
        else:
            pass
        if self.request_build_max_workers > 1:
            max_pending = (
                self.request_build_max_workers
                if request_build_max_pending is None
                else int(request_build_max_pending)
            )
            self.request_build_max_pending = max(1, max_pending)
            max_queued_requests = int(server_args.max_queued_requests or 0)
            self.request_build_backlog_limit = (
                max(self.request_build_max_pending, max_queued_requests)
                if max_queued_requests > 0
                else None
            )
            self.request_build_executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
                max_workers=self.request_build_max_workers,
                thread_name_prefix="omni-request-build",
            )
        else:
            self.request_build_max_pending = 0
            self.request_build_backlog_limit = 0
            self.request_build_executor = None
        self.pending_request_builds: dict[
            str,
            tuple[
                StagePayload,
                bool,
                Future[RequestDataT | DeferredAdmission[RequestDataT]],
            ],
        ] = {}
        self.aborted_build_futures: dict[int, Future[Any]] = {}
        self.aborted_completion_futures: dict[int, CompletionFuture] = {}
        self.pending_request_admissions: dict[
            str, tuple[StagePayload, bool, DeferredAdmission[RequestDataT]]
        ] = {}
        self.backlogged_request_build_payloads: deque[StagePayload] = deque()
        self.request_build_max_pending_observed = 0

        # --- Core scheduling state (read/written by upstream methods) -----
        self.server_args = server_args
        self.model_config = model_config
        self.gpu_id = tp_worker.gpu_id
        self.tp_rank = tp_worker.tp_rank
        self.tp_size = get_parallel().tp_size
        # note (wilsonzheng0327): a build started as its request arrives skips the wait for the loop's next pass, a whole round under speculative decoding.
        self.early_request_builds = (
            early_request_builds
            and self.request_build_executor is not None
            and self.tp_size == 1
        )
        self.early_request_build_futures: dict[
            str, Future[RequestDataT | DeferredAdmission[RequestDataT]]
        ] = {}
        self.early_request_build_declined_ids: set[str] = set()
        self.early_request_build_stage: str | None = None
        self.early_request_build_stage_known = False
        self.reserved_request_build_ids: set[str] = set()
        self.pp_rank = 0
        self.pp_size = get_parallel().pp_size
        self.attn_cp_size = get_parallel().attn_cp_size
        self.page_size = get_schedule().page_size
        self.logical_page_size = self.page_size
        if is_cp_sharded_padded():
            self.logical_page_size *= get_cp_strategy().cp_size
        else:
            pass
        if tp_worker.speculative_worker is not None:
            enable_async_decode = resolve_speculative_async_decode(enable_async_decode)
        else:
            pass
        self.enable_overlap = (
            tp_worker.speculative_worker is not None and enable_async_decode
        )
        self.enable_async_decode = enable_async_decode
        # note (Haoling Pu): decode batches with fewer requests run synchronously, so a light load streams each round's tokens without waiting on the next launch.
        self.async_decode_min_batch_size = int(async_decode_min_batch_size)
        # note (Zhenning Guo): unset follows async_decode_min_batch_size, so existing configs keep their behavior.
        self.prefill_drain_below_batch_size = (
            self.async_decode_min_batch_size
            if prefill_drain_below_batch_size is None
            else int(prefill_drain_below_batch_size)
        )
        self.async_decode_resolve_before_prefill = async_decode_resolve_before_prefill
        # Plain prefill batches join the lookahead: launch, then resolve after
        # the next launch, so the host never blocks on a prefill's tokens.
        self.async_prefill = async_prefill
        # note (ratish): a stage can prioritize compute when sharing the device with other work.
        self.should_run_top_priority_stream = should_run_top_priority_stream
        if request_build_admission_wait_s < 0:
            raise ValueError("request_build_admission_wait_s must be nonnegative")
        else:
            pass
        self.request_build_admission_wait_s = request_build_admission_wait_s

        # Range and type are enforced at configuration validation
        # (FactoryArgs); only the TP interaction is this scheduler's call.
        requests = int(prefill_coalesce_requests)
        wait_ms = float(prefill_coalesce_wait_ms)
        if requests > 1 and int(get_parallel().tp_size) > 1:
            logger.warning(
                "Prefill admission coalescing is disabled for "
                f"tp_size={get_parallel().tp_size}: the wait deadline reads each "
                "rank's local clock, so ranks could disagree on expiry and "
                "break lockstep scheduling"
            )
            requests = 0
        else:
            pass
        self.prefill_coalesce_requests = requests
        self.prefill_coalesce_wait_s = wait_ms / 1e3
        self.prefill_coalesce_when_idle = bool(prefill_coalesce_when_idle)
        self.prefill_coalesce_requires_pending_builds = bool(
            prefill_coalesce_requires_pending_builds
        )
        self.prefill_coalesce_after_builds_during_decode = bool(
            prefill_coalesce_after_builds_during_decode
        )

        # Token / memory info (upstream reads from tp_worker.get_worker_info)
        mr = tp_worker.model_runner
        self.max_total_num_tokens = mr.max_total_num_tokens
        self.max_prefill_tokens = server_args.max_prefill_tokens
        self.max_running_requests = mr.max_running_requests
        self.max_queued_requests = server_args.max_queued_requests
        effective_max_total_num_tokens = mr.effective_max_total_num_tokens
        self.max_req_len = min(
            model_config.context_len - 1,
            effective_max_total_num_tokens - 1,
        )
        self.max_req_input_len = self.max_req_len - 1
        self.random_seed = tp_worker.random_seed
        self.device = tp_worker.device
        self.is_hybrid_swa = mr.is_hybrid_swa
        if self.is_hybrid_swa:
            self.full_tokens_per_layer = mr.full_max_total_num_tokens
            self.swa_tokens_per_layer = mr.swa_max_total_num_tokens
            self.sliding_window_size = mr.sliding_window_size
        else:
            self.full_tokens_per_layer = None
            self.swa_tokens_per_layer = None
            self.sliding_window_size = None
        self.min_free_slots_delayer = None
        self.enable_fpm = False
        self.enable_skip_finishing_decode = False

        from sglang.srt.runtime_context import get_context

        if not get_parallel().pp_max_micro_batch_size:
            get_context().override(
                "sglang_omni.scheduler.pp_max_micro_batch_size_default",
                pp_max_micro_batch_size=max(
                    self.max_running_requests // self.pp_size,
                    1,
                ),
            )
        else:
            pass

        # Workers
        self.tp_worker = tp_worker
        self.model_worker = tp_worker

        # Cache / memory management
        self.tree_cache = tree_cache
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator

        # Batch state
        self.waiting_queue = IndexedReqList(
            ListKind.WAITING,
            abort=self._abort_waiting,  # noqa: leading-underscore  # upstream scheduler contract
        )
        self.log_schedule_decisions = get_observability().log_schedule_decisions
        self.running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
        self.running_reqs = KeyedReqList(ListKind.DECODING)
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self.cur_batch = None
        self.last_batch = None
        # Async decode (one-step lookahead): the launched-but-not-resolved
        # decode batch, or None. Tracked here (not just a loop local) so abort
        # can reach the in-flight step. See _event_loop_async_decode.
        self.async_pending: PendingDecode | None = None
        self.previous_pending_decode = None
        self.result_queue: deque[tuple[ScheduleBatch, GenerationBatchResult]] = deque()
        self.forward_ct = 0
        self.return_health_check_ct = 0
        self.num_retracted_reqs = 0
        self.num_paused_reqs = 0
        self.sessions: dict = {}
        self.forward_sleep_time = None
        self.pause_state = PauseState()
        self.admin_lock = threading.Lock()
        self.admin_queue = _queue_mod.Queue()
        self.tp_admin_waiters: deque[_queue_mod.Queue[AdminActionResult]] = deque()
        self.tp_admin_results: deque[AdminActionResult] = deque()
        self.scheduler_thread_id: int | None = None
        self.last_pause_mode: str | None = None
        self.stage_busy_check: Callable[[Mapping[str, object] | None], bool] | None = (
            None
        )

        # Chunked prefill
        self.chunked_prefill_size = get_schedule().chunked_prefill_size
        if self.chunked_prefill_size is not None and self.chunked_prefill_size <= 0:
            self.chunked_prefill_size = None
        else:
            pass
        self.chunked_reqs = IndexedReqList(
            ListKind.CHUNKED,
            abort=self._abort_chunked,  # noqa: leading-underscore  # upstream scheduler contract
        )
        self._pending_chunked_abort_req = None  # noqa: leading-underscore
        self.is_mixed_chunk = mixes_prefill_with_decode(
            self.chunked_prefill_size,
            get_schedule().enable_mixed_chunk,
            mixed_prefill_decode,
        )
        self.mixed_prefill_decode = (
            mixed_prefill_decode and self.chunked_prefill_size is None
        )
        if self.mixed_prefill_decode:
            logger.info(
                "OmniScheduler mixes prefill and decode rows without chunked prefill"
            )
        else:
            pass
        self.dynamic_chunk_sizer = None
        self.prefill_decode_interval = get_schedule().prefill_decode_interval or 0
        self.prefill_decode_interval_min_bs = (
            get_schedule().prefill_decode_interval_min_bs
        )
        self._prefill_decode_interval_remaining = 0  # noqa: leading-underscore
        self.processed_tokens_counter = 0

        # Schedule policy
        from sglang.srt.managers.schedule_policy import SchedulePolicy

        self.schedule_policy = server_args.schedule_policy
        self.policy = SchedulePolicy(
            self.schedule_policy,
            self.tree_cache,
            get_memory().enable_hierarchical_cache,
            server_args.enable_priority_scheduling,
            server_args.schedule_low_priority_values_first,
        )
        self.enable_priority_scheduling = server_args.enable_priority_scheduling
        self.try_preemption = server_args.enable_priority_scheduling
        self.priority_scheduling_preemption_threshold = (
            server_args.priority_scheduling_preemption_threshold
        )
        self.schedule_low_priority_values_first = (
            server_args.schedule_low_priority_values_first
        )
        from sglang.srt.managers.scheduler_components.new_token_ratio_tracker import (
            NewTokenRatioTracker,
        )

        self.new_token_ratio_tracker = NewTokenRatioTracker.from_config()
        self.prefill_delayer = None
        self.lora_drainer = None

        # Feature flags (all disabled)
        self.enable_lora = False
        self.enable_metrics = server_args.enable_metrics
        self.enable_trace = False
        self.enable_hierarchical_cache = False
        self.enable_hicache_storage = False
        self.enable_lmcache = False
        self.enable_unified_cache_external_linker = False
        self.enable_kv_cache_events = False
        self.is_generation = True
        self.skip_tokenizer_init = True
        self.stream_interval = 1
        self.max_recv_per_poll = 64
        self.enable_lora_overlap_loading = False
        self.enable_metrics_for_all_schedulers = (
            server_args.enable_metrics_for_all_schedulers
        )
        self.current_scheduler_metrics_enabled = False

        self.draft_worker = tp_worker.speculative_worker
        if self.draft_worker is None:
            self.spec_algorithm = SpeculativeAlgorithm.NONE
        elif server_args.enable_mixed_chunk:
            raise ValueError(
                "speculative decoding verifies whole blocks; disable enable_mixed_chunk"
            )
        elif mixed_prefill_decode:
            raise ValueError(
                "speculative decoding verifies whole blocks; disable mixed_prefill_decode"
            )
        else:
            self.spec_algorithm = SpeculativeAlgorithm.from_string(
                get_spec().speculative_algorithm
            )
        if self.draft_worker is None or self.session_adapter is None:
            self.session_draft_kv: DraftSessionKV | None = None
        else:
            self.session_draft_kv = self.speculative_session_draft_kv(
                self.req_to_token_pool, self.token_to_kv_pool_allocator
            )
        self.draft_algorithm = self.spec_algorithm
        self.enable_plain_fallback = enable_plain_fallback
        self.decode_path: Literal["plain", "spec"] = "spec"
        self.decode_batch_states = {}
        if enable_plain_fallback:
            if (
                self.draft_worker is None
                or self.draft_algorithm != SpeculativeAlgorithm.DFLASH
                or not current_platform.is_cuda()
                or server_args.tp_size != 1
                or self.pp_size != 1
                or self.enable_async_decode
                or server_args.enable_mixed_chunk
                or get_prefill_cuda_graph_backend(server_args)
                != CudaGraphBackend.DISABLED
                or get_parallel().attn_dp_enabled
            ):
                raise ValueError(
                    "Plain fallback requires DFLASH, CUDA, TP=1, PP=1, "
                    "synchronous execution, "
                    "and disabled prefill CUDA graphs, mixed chunks, and DP attention"
                )
            else:
                self.decode_batch_states = {
                    "spec": DecodeBatchState(
                        running_batch=self.running_batch,
                        chunked_reqs=self.chunked_reqs,
                    ),
                    "plain": DecodeBatchState(
                        running_batch=ScheduleBatch(reqs=[], batch_is_full=False),
                        chunked_reqs=IndexedReqList(
                            ListKind.CHUNKED,
                            abort=self._abort_chunked,  # noqa: leading-underscore  # upstream scheduler contract
                        ),
                    ),
                }
                if not server_args.disable_cuda_graph:
                    free_bytes_before, _ = torch.cuda.mem_get_info(self.device)
                    tp_worker.model_runner.init_plain_decode_graphs()
                    free_bytes_after, _ = torch.cuda.mem_get_info(self.device)
                    logger.info(
                        f"Plain decode CUDA graph: "
                        f"gpu_memory_delta_bytes={free_bytes_before - free_bytes_after} "
                        f"gpu_free_bytes={free_bytes_after} "
                        f"kv_capacity_tokens={effective_max_total_num_tokens}"
                    )
                else:
                    pass
        else:
            pass
        # note (ratish): the borrowed init_overlap starts this copy thread under confidential compute; shutdown_resources stops it.
        self.async_d2h_worker = None
        if self.enable_overlap:
            if not current_platform.is_cuda():
                raise ValueError("Speculative async decode requires CUDA")
            elif self.pp_size != 1 or get_parallel().attn_dp_enabled:
                raise ValueError(
                    "Speculative async decode requires PP=1 and disabled DP attention"
                )
            elif get_schedule().disable_overlap_schedule:
                raise ValueError(
                    "Speculative async decode must be enabled before worker construction"
                )
            else:
                self.forward_stream = tp_worker.model_runner.forward_stream
                _Upstream.init_overlap(self)
        else:
            self.future_map = self.spec_algorithm.create_future_map(
                torch.device(self.device),
                self.req_to_token_pool,
                needs_cpu_seq_lens=True,
            )
        self.speculative_future_map = self.future_map
        self.plain_future_map = (
            SpeculativeAlgorithm.NONE.create_future_map(
                torch.device(self.device),
                self.req_to_token_pool,
                needs_cpu_seq_lens=True,
            )
            if self.enable_plain_fallback
            else self.future_map
        )
        self.dllm_config = None
        self.execution_bridge = None
        if model_runner is not None:
            self.bind_model_runner(model_runner)
        else:
            pass

        # Subsystem stubs
        self.watchdog = None
        self.soft_watchdog = None
        self.recv_skipper = None
        self.idle_sleeper = None
        self.idle_wait_message: IncomingMessage | None = None
        self.init_upstream_compat_flags(server_args)
        self.grammar_manager = NoOpGrammarManager()
        self.grammar_queue = []
        self.grammar_backend = None
        self.require_mlp_sync = False
        self.abort_on_priority_when_disabled = False

        # Upstream processing mode; explicit Prefill remains NULL, Decode overrides.
        self.disagg_prefill_bootstrap_queue = None
        self.disagg_prefill_transfer_queue = IndexedReqList(
            ListKind.PD_SENDING,
            abort=self._abort_prefill_transfer,  # noqa: leading-underscore  # upstream scheduler contract
        )
        self.disagg_decode_prealloc_queue = None
        self.disagg_decode_transfer_queue = None
        self.disaggregation_mode = self.initial_disaggregation_mode()
        self.is_hybrid_ssm = isinstance(req_to_token_pool, HybridReqToTokenPool)
        self.offload_tags: set = set()
        self.is_initializing = False
        self.truncation_align_size = None

        # Attention parallelism / TP ownership
        self.attn_tp_rank = self.tp_rank
        self.attn_tp_size = self.tp_size
        self.attn_dp_rank = 0
        self.tp_group = None
        self.tp_cpu_group = None
        self.attn_tp_group = None
        self.attn_tp_cpu_group = None
        self.cpu_group = None
        self.entry_rank = 0
        self.is_entry_rank = self.tp_rank == 0

        # Misc
        self.pad_input_ids_func = None
        self.decode_mem_cache_buf_multiplier = 0
        self.decode_offload_manager = None
        self.send_to_detokenizer = NoOpSender()

        self.init_parallel_state(tp_worker)
        self.ipc_channels: OmniIpcChannels[RequestDataT] = OmniIpcChannels(self)
        self.init_metrics_collector()
        self.init_metrics_reporter()
        if skip_prefill_batch_log:
            metrics_reporter = self.metrics_reporter
            report_prefill_stats = metrics_reporter.report_prefill_stats

            def report_prefill_stats_without_log(
                batch: ScheduleBatch | None,
                prefill_stats: PrefillStats,
                can_run_cuda_graph: bool,
                dp_cooperation_info: DPCooperationInfo | None = None,
            ) -> None:
                # note (zhaochenyang20): SGLang formats and logs a line for every prefill batch on the scheduler thread; off the logging rank it still records the metrics.
                is_stats_logging_rank = metrics_reporter.is_stats_logging_rank
                metrics_reporter.is_stats_logging_rank = False
                try:
                    report_prefill_stats(
                        batch, prefill_stats, can_run_cuda_graph, dp_cooperation_info
                    )
                finally:
                    metrics_reporter.is_stats_logging_rank = is_stats_logging_rank

            metrics_reporter.report_prefill_stats = report_prefill_stats_without_log
            logger.info("OmniScheduler skips the per-batch prefill stats log")
        else:
            pass
        self.scheduler_stage_metrics = self.metrics_reporter.scheduler_stage_metrics
        self.init_upstream_scheduler_components()

        self.running = False
        self.aborted_request_ids: set[str] = set()
        self.aborted_request_id_order: deque[str] = deque()
        # Normal completion closes stream ingress for the request. Keep a
        # bounded tombstone window so chunks already in transport cannot turn
        # back into pre-admission state after Req ownership is released.
        self.completed_request_ids: dict[str, None] = {}
        # Keyed by first-touch arrival: dict order lets the overload eviction
        # drop oldest-first.
        self.pending_stream_ingress: dict[str, PendingStreamIngress] = {}
        self.pending_stream_budget = StreamIngressByteBudget(
            max_host_bytes=max_pending_stream_host_bytes,
            max_device_bytes=max_pending_stream_device_bytes,
        )
        self.deferred_request_payloads: dict[str, StagePayload] = {}
        self.dirty_deferred_request_ids: set[str] = set()
        self.first_emit_done: set[str] = set()
        self.prefill_start_done: set[str] = set()
        self.prefill_end_done: set[str] = set()

    def initial_disaggregation_mode(self) -> DisaggregationMode:
        return DisaggregationMode.NULL

    def bind_model_runner(self, model_runner: ModelRunner[RequestDataT]) -> None:
        """Attach a custom runner and its SGLang execution-contract bridge.

        Some pipelines need the scheduler-owned outbox before they can build
        their model runner. They must use this method instead of assigning
        model_runner so late-bound runners receive the same execution
        bridge and FutureMap contract as runners supplied to __init__.
        """
        if model_runner is None:
            raise ValueError("model_runner must not be None")
        else:
            pass
        if self.model_runner is model_runner and self.execution_bridge is not None:
            return
        else:
            pass
        if self.model_runner is not None:
            raise RuntimeError("OmniScheduler model runner is already bound")
        elif self.enable_overlap and not model_runner.supports_speculative_async_decode:
            raise ValueError(
                f"{type(model_runner).__name__} does not support speculative async decode"
            )
        else:
            pass

        from sglang_omni.model_runner.sglang_execution import SGLangExecutionBridge

        # note (wilsonzheng0327): under speculative decoding the draft worker owns
        # decode and the runner only serves target prefill, so its bridge stays
        # on the non-speculative contract.
        bridge = SGLangExecutionBridge(
            device=torch.device(self.device),
            worker=self.tp_worker,
            future_map=self.plain_future_map,
            blocking_completion=model_runner.blocking_completion,
        )
        model_runner.async_enabled = (
            self.enable_async_decode and self.draft_worker is None
        )
        model_runner.bind_execution_bridge(bridge)
        model_runner.beam_coordinator = self.beam_coordinator
        if self.draft_worker is not None:
            self.tp_worker.speculative_target_worker.attach_runner(model_runner)
        else:
            pass
        # Keep the upstream attribute available to delegated scheduler methods,
        # but make the custom ModelRunner the sole owner of relay.
        self.model_runner = model_runner
        self.execution_bridge = bridge

    def speculative_session_draft_kv(
        self,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
    ) -> DraftSessionKV:
        """Return the draft KV that session history cuts move with the target's; raise for a draft sessions cannot keep."""
        if self.spec_algorithm not in (
            SpeculativeAlgorithm.DFLASH,
            SpeculativeAlgorithm.EAGLE3,
        ):
            raise ValueError(
                "speculative sessions support DFLASH and EAGLE3 drafts, "
                f"not {self.spec_algorithm.name}"
            )
        elif self.enable_overlap:
            raise ValueError(
                "speculative sessions require synchronous decoding; disable enable_async_decode"
            )
        elif self.spec_algorithm == SpeculativeAlgorithm.DFLASH:
            draft_runner = self.draft_worker.draft_model_runner
            draft_layers = self.draft_worker.draft_model.layers
        elif get_spec().enable_multi_layer_eagle:
            raise ValueError(
                "speculative sessions require a single-runner EAGLE3 draft; "
                "disable enable_multi_layer_eagle"
            )
        else:
            draft_runner = self.draft_worker.draft_worker.draft_runner
            draft_layers = draft_runner.model.model.layers
        target_pool = token_to_kv_pool_allocator.get_kvcache()
        draft_pool = draft_runner.token_to_kv_pool
        if (
            get_spec().speculative_draft_window_size is not None
            or draft_runner.req_to_token_pool is not req_to_token_pool
            or any(
                type(pool) is not MHATokenToKVPool
                or pool.page_size != 1
                or pool.is_quantized_kv_cache
                or pool.kv_cache_layout != "nhd"
                for pool in (target_pool, draft_pool)
            )
        ):
            raise ValueError(
                "speculative sessions require static NHD token pools without draft windowing"
            )
        else:
            pass
        rotary_embeddings = [layer.self_attn.rotary_emb for layer in draft_layers]
        rotary_embedding = rotary_embeddings[0]
        if any(
            type(rotary) is not RotaryEmbedding
            or rotary is not rotary_embedding
            or rotary.rotary_dim != rotary.head_size
            or not rotary.is_neox_style
            or rotary.position_start != 0
            for rotary in rotary_embeddings
        ):
            raise ValueError(
                "speculative sessions require a draft with shared full Neox RoPE"
            )
        else:
            return DraftSessionKV(
                cache=draft_pool,
                cos_sin_cache=rotary_embedding.cos_sin_cache,
            )

    def init_upstream_compat_flags(self, server_args: ServerArgs) -> None:
        self.enable_hisparse = bool(server_args.enable_hisparse)
        self.hisparse_coordinator = None
        self.enable_priority_preemption = bool(
            server_args.enable_priority_scheduling
            and not server_args.disable_priority_preemption
        )
        # High-water mark, not a cap. Mirrors upstream Scheduler.__init__ (sglang/srt/managers/scheduler.py).
        self.max_prefill_bs = 0
        self.use_ngram_embedding = False
        self.return_health_check_ipcs = []
        self.rust_server = None
        self.enable_overlap_mlx = False
        # note (ratish): requests arrive through the inbox only.
        self.request_receiver = types.SimpleNamespace(has_pending=lambda: False)

        # Instance state upstream's Scheduler.__init__ sets. We
        # borrow upstream methods rather than inheriting, so anything they read
        # off self has to be mirrored here or __getattr__ raises.
        # init_req_max_new_tokens() clamps against this one.
        self.max_new_tokens_limit = envs.SGLANG_MAX_NEW_TOKENS_LIMIT.get()
        self.cur_batch_for_debug = None
        # get_next_batch_to_run() calls prepare_for_forward() on this
        # unconditionally, so it must be a real manager, not None. Upstream
        # takes it from the model runner; no Omni model uses ngram embedding
        # (see use_ngram_embedding above), so a disabled passthrough is correct.
        from sglang.srt.model_executor.model_runner_components.ngram_embedding_manager import (  # noqa: E501
            NgramEmbeddingManager,
        )

        self.ngram_embedding_manager = NgramEmbeddingManager(
            enabled=False, table=None, n=0
        )
        from types import SimpleNamespace

        self.session_controller = SessionController(self.tree_cache)
        if self.session_adapter is None:
            pass
        elif self.draft_worker is None:
            self.session_bridge = ARSessionBridge(self, self.session_adapter)
        else:
            self.session_bridge = ARSessionBridge(
                self,
                self.session_adapter,
                speculative_reserve_tokens=get_decode_reserve(),
                draft_kv=self.session_draft_kv,
            )
        self.load_snapshot_writer = None
        self.kv_events_publisher = SimpleNamespace(
            emit_kv_metrics=lambda: None,
            publish_kv_events=lambda: None,
        )
        self.device_module = torch.get_device_module(self.device)

    def init_metrics_reporter(self) -> None:
        self.metrics_reporter: OmniSchedulerMetricsReporter = (
            OmniSchedulerMetricsReporter(
                scheduler=self,
                metrics_collector_context=self.metrics_collector_context,
                metrics_collector=self.metrics_collector,
            )
        )

    def init_upstream_scheduler_components(self) -> None:
        """Install the scheduler components required by upstream hot paths."""
        from sglang.srt.managers.scheduler_components.batch_result_processor import (
            SchedulerBatchResultProcessor,
        )
        from sglang.srt.managers.scheduler_components.dp_attn import (
            SchedulerDPAttnAdapter,
        )
        from sglang.srt.managers.scheduler_components.load_inquirer import (
            SchedulerLoadInquirer,
        )
        from sglang.srt.managers.scheduler_components.logprob_result_processor import (
            SchedulerLogprobResultProcessor,
        )
        from sglang.srt.managers.scheduler_components.pool_stats_observer import (
            SchedulerPoolStatsObserver,
        )

        self.profiler_manager = SchedulerProfilerManager(
            get_forward_ct=lambda: self.forward_ct,
        )
        self.scripted_scheduler_hook = None
        self.dp_attn_adapter = SchedulerDPAttnAdapter(
            model_runner=self.tp_worker.model_runner,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            offload_tags=self.offload_tags,
            model_config=self.model_config,
            enable_overlap=self.enable_overlap,
            spec_algorithm=self.spec_algorithm,
            get_require_mlp_sync=lambda: self.require_mlp_sync,
        )
        self.pool_stats_observer = SchedulerPoolStatsObserver(
            tree_cache=self.tree_cache,
            storage=self._observed_storage(),  # noqa: leading-underscore  # upstream scheduler contract
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            session_controller=self.session_controller,
            hisparse_coordinator=self.hisparse_coordinator,
            enable_hisparse=self.enable_hisparse,
        )
        # note (ratish): omni holds decode rows outside running_batch, so the launch check reads those batches too.
        self.invariant_checker = SchedulerInvariantChecker(
            disaggregation_mode=self.disaggregation_mode,
            page_size=self.logical_page_size,
            tree_cache=self.tree_cache,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            req_to_token_pool=self.req_to_token_pool,
            pool_stats_observer=self.pool_stats_observer,
            get_request_lists=self.request_lists,
            get_chunked_req=lambda: self.chunked_req,
            get_running_batches=lambda: (
                self.running_batch,
                *self.held_decode_batches(),
            ),
            get_pp_mbs=lambda: (),
            get_skip_idle_pool_checks=lambda: (
                self.enable_hisparse
                or (
                    self.disaggregation_mode == DisaggregationMode.DECODE
                    and self.disagg_decode_transfer_queue.has_pending_deferred_releases()
                )
            ),
            scheduler_stage_metrics=self.scheduler_stage_metrics,
        )
        self.gc_freezer = GCFreezer(
            freeze_on_idle_secs=get_device().gc_freeze_on_idle_secs
        )
        self.total_prefill_uncached_tokens = 0
        self.total_prefill_busy_us = 0
        self.decode_moment_totals: list[float] = [0.0] * 6
        self._prev_step = None  # noqa: leading-underscore
        self._prev_prefill_end_ts = None  # noqa: leading-underscore
        self._sched_idled = False  # noqa: leading-underscore
        self.init_load_publisher()
        global_tokens = self.max_total_num_tokens * self.kv_shard_widening
        if is_cp_sharded_padded():
            global_tokens = from_cp_sharded(global_tokens)
        else:
            pass
        self.load_inquirer = SchedulerLoadInquirer(
            disaggregation_mode=self.disaggregation_mode,
            server_args=self.server_args,
            max_total_num_tokens=global_tokens,
            max_running_requests=self.max_running_requests,
            pool_stats_observer=self.pool_stats_observer,
            tp_worker=self.tp_worker,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            spec_algorithm=self.spec_algorithm,
            get_running_batch=lambda: self.running_batch,
            get_waiting_queue=lambda: self.waiting_queue,
            waiting_queue_prefix_matched=lambda: self.policy.waiting_queue_prefix_matched(
                self.waiting_queue
            ),
            get_recent_cache_hit_rate=lambda: self.metrics_reporter.recent_cache_hit_rate,
            get_stats=lambda: self.metrics_reporter.stats,
            get_chunked_req=lambda: self.chunked_req,
            get_request_lists=self.request_lists,
            get_disagg_decode_prealloc_queue=lambda: self.disagg_decode_prealloc_queue,
            get_spec_total_num_accept_tokens=lambda: (
                self.metrics_reporter.spec_total_num_accept_tokens
            ),
            get_spec_total_num_forward_ct=lambda: (
                self.metrics_reporter.spec_total_num_forward_ct
            ),
            get_total_prefill_uncached_tokens=lambda: (
                self.total_prefill_uncached_tokens
            ),
            get_total_prefill_busy_us=lambda: self.total_prefill_busy_us,
            get_decode_moment_totals=lambda: self.decode_moment_totals,
            get_waiting_storage_span=self.tree_cache.waiting_storage_span,
        )
        self.kv_weight_version_tracker = KvWeightVersionTracker.maybe_create(
            server_args=self.server_args,
            model_config=self.model_config,
            allocator=self.token_to_kv_pool_allocator,
            req_to_token_pool=self.req_to_token_pool,
        )
        self.output_streamer = types.SimpleNamespace(
            stream_output=self.stream_output,
            _stream_output_generation=lambda reqs, return_logprob, **_kwargs: self.stream_output(
                reqs, return_logprob
            ),
            release_detokenize_state=lambda req: None,
        )
        self.init_beam_coordinator()
        self.request_retirer = RequestRetirer(
            tree_cache=self.tree_cache,
            beam_coordinator=self.beam_coordinator,
            hisparse_coordinator=self.hisparse_coordinator,
            uocr_runtime=self.uocr_runtime,
            send_abort_output=self.send_abort_output,
            stream_output=self.output_streamer.stream_output,
        )
        self.deferred_responses = DeferredResponses(
            disaggregation_mode=self.disaggregation_mode,
            output_streamer=self.output_streamer,
            request_retirer=self.request_retirer,
            send_abort=lambda req, finished_reason: self.send_abort_output(
                make_abort_req(req, finished_reason=finished_reason), req
            ),
        )
        self.batch_result_processor = SchedulerBatchResultProcessor(
            is_generation=self.is_generation,
            disaggregation_mode=self.disaggregation_mode,
            model_config=self.model_config,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            hisparse_coordinator=self.hisparse_coordinator,
            req_to_token_pool=self.req_to_token_pool,
            kv_weight_version_tracker=self.kv_weight_version_tracker,
            decode_offload_manager=self.decode_offload_manager,
            metrics_collector=self.metrics_collector,
            metrics_reporter=self.metrics_reporter,
            draft_worker=self.draft_worker,
            model_worker=(
                self.model_worker if self.draft_worker is None else self.draft_worker
            ),
            logprob_result_processor=SchedulerLogprobResultProcessor(
                model_config=self.model_config
            ),
            output_streamer=self.output_streamer,
            beam_coordinator=self.beam_coordinator,
            request_retirer=self.request_retirer,
            abort_request=lambda request: self.abort(request.rid),
            uocr_runtime=self.uocr_runtime,
            prefill_launched_reqs=self.prefill_launched_reqs,
            still_in_batch=self.still_in_batch,
        )

    def init_beam_coordinator(self) -> None:
        """Install the beam coordinator that the result processor and the runner share."""
        self.beam_coordinator = OmniBeamCoordinator(
            model_config=self.model_config,
            spec_algorithm=self.draft_algorithm,
            dllm_enabled=self.dllm_config is not None,
            max_req_len=self.max_req_len,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            future_map=self.plain_future_map,
        )
        install_encoder_beam_tail()
        if self.model_runner is not None:
            self.model_runner.beam_coordinator = self.beam_coordinator
        else:
            pass

    def self_check_during_idle(self) -> None:
        self.new_token_ratio_tracker.reset()
        metrics_reporter = self.metrics_reporter
        scheduler_stats = metrics_reporter.stats
        if (
            metrics_reporter.current_scheduler_metrics_enabled
            and (
                scheduler_stats.num_running_reqs.total > 0
                or scheduler_stats.num_queue_reqs.total > 0
                or scheduler_stats.gen_throughput > 0.0
                or scheduler_stats.decode_sum_seq_lens > 0
            )
            and self.running_batch.is_empty()
            and self.chunked_req is None
            and not self.active_request_ids()
            and self.is_fully_idle()
        ):
            metrics_reporter.last_gen_throughput = 0.0
            scheduler_stats.decode_sum_seq_lens = 0
            metrics_reporter.metrics_collector.last_log_time = float("-inf")
            metrics_reporter._maybe_log_idle_metrics()  # noqa: leading-underscore  # native reporter contract
        else:
            pass

        idle_sleeper = self.idle_sleeper
        if idle_sleeper is not None:
            idle_sleeper.maybe_sleep()
        else:
            pass

    def self_check_during_busy(self) -> None:
        return None

    # ------------------------------------------------------------------
    # Composition: delegate missing attributes to the upstream class
    # ------------------------------------------------------------------

    def __getattr__(self, name: str):
        """Look up methods on the upstream SGLang Scheduler class.

        This gives us access to the full scheduling MRO (batch selection,
        result processing, memory checks, etc.) without inheriting.
        """
        if name == "grammar_queue":
            value = []
            self.__dict__[name] = value
            return value
        else:
            pass
        if name == "grammar_backend":
            self.__dict__[name] = None
            return None
        else:
            pass

        try:
            attr = getattr(_Upstream, name)
        except AttributeError:
            raise AttributeError(
                f"'{type(self).__name__}' has no attribute {name!r}"
            ) from None

        # Bind unbound methods to this instance so they use our state
        if callable(attr):
            return types.MethodType(attr, self)
        else:
            pass
        return attr

    def init_parallel_state(self, tp_worker: ModelWorker) -> None:
        self.attn_tp_rank = get_parallel().attn_tp_rank
        self.attn_tp_size = get_parallel().attn_tp_size
        self.attn_dp_rank = get_parallel().attn_dp_rank
        self.attn_dp_size = get_parallel().attn_dp_size

        self.tp_group = tp_worker.get_tp_group()
        self.tp_cpu_group = self.tp_group.cpu_group
        self.attn_tp_group = tp_worker.get_attention_tp_group()
        self.attn_tp_cpu_group = tp_worker.get_attention_tp_cpu_group()

        # note (ratish): the request-plane group is the attention-TP group under
        # attention DP and the TP group otherwise; its first rank takes requests.
        dp_tp_group = get_dp_tp_group()
        self.cpu_group = dp_tp_group.cpu_group
        self.entry_rank = dp_tp_group.first_rank
        self.is_entry_rank = dp_tp_group.rank_in_group == 0

        self.pad_input_ids_func = tp_worker.get_pad_input_ids_func()

        self.current_scheduler_metrics_enabled = (
            self.attn_tp_rank == 0 or self.enable_metrics_for_all_schedulers
        )

    def request_id_for_row(self, row_id: str) -> str:
        """Resolve a scheduler row id to its externally visible request id."""
        return row_id

    def poll_request_timeout_aborts(self) -> tuple[RequestTimeoutAbort, ...]:
        now = time.perf_counter()
        # note (shichangs): TP defers aborts until broadcast, so companion rows must share one error here.
        timeout_aborts: dict[str, RequestTimeoutAbort] = {}
        waiting_timeout_s = envs.SGLANG_REQ_WAITING_TIMEOUT.get()
        if waiting_timeout_s > 0:
            waiting_deadline = now - waiting_timeout_s
            for queued_request in self.waiting_queue:
                entry_time = queued_request.time_stats.wait_queue_entry_time
                if 0 < entry_time < waiting_deadline:
                    request_id = self.request_id_for_row(queued_request.rid)
                    timeout_aborts.setdefault(
                        request_id,
                        RequestTimeoutAbort(
                            rid=request_id,
                            abort_message="Request waiting timeout reached.",
                        ),
                    )
                else:
                    pass
        else:
            pass
        running_timeout_s = envs.SGLANG_REQ_RUNNING_TIMEOUT.get()
        if running_timeout_s > 0:
            running_deadline = now - running_timeout_s
            running_batch = self.running_batch
            if running_batch is not None:
                for running_request in running_batch.reqs:
                    entry_time = running_request.time_stats.forward_entry_time
                    if (
                        0 < entry_time < running_deadline
                        and not running_request.finished()
                    ):
                        request_id = self.request_id_for_row(running_request.rid)
                        timeout_aborts.setdefault(
                            request_id,
                            RequestTimeoutAbort(
                                rid=request_id,
                                abort_message="Request running timeout reached.",
                            ),
                        )
                    else:
                        pass
            else:
                pass
        else:
            pass
        return tuple(timeout_aborts.values())

    def enqueue(self, msg: IncomingMessage) -> None:
        """Queue a stage message; with early request builds, start a new request's build first."""
        if self.early_request_builds and msg.type == "new_request":
            self.start_early_request_build(msg.data)
        else:
            pass
        self.inbox.put(msg)

    def start_early_request_build(self, payload: StagePayload) -> None:
        """Submit a request's build from the stage thread, ahead of the loop's next pass.

        The loop later takes the running build instead of submitting its own. A request
        that cannot start early is left to the loop, and so is every request after it
        until the loop has taken them, so builds still start in arrival order.
        """
        if self.session_bridge is not None:
            return
        else:
            pass
        request_id = payload.request_id
        with self.request_admission_lock:
            if (
                request_id in self.aborted_request_ids
                or request_id in self.pending_request_builds
                or request_id in self.pending_request_admissions
                or request_id in self.early_request_build_futures
            ):
                return
            # note (wilsonzheng0327): builds the loop has selected but not yet submitted go first, and a paused engine may be swapping weights, so both leave the request to the loop.
            elif (
                not self.early_request_build_stage_known
                or self.early_request_build_declined_ids
                or self.backlogged_request_build_payloads
                or self.reserved_request_build_ids
                or self.pause_state.paused
                or request_id in self.pending_stream_ingress
                or self.pending_build_count() >= self.request_build_max_pending
                or self.waiting_queue_is_full()
            ):
                self.early_request_build_declined_ids.add(request_id)
                return
            else:
                pass
            request_build_executor = self.request_build_executor
            if request_build_executor is None:
                return
            else:
                pass
            try:
                early_future = request_build_executor.submit(
                    self.run_request_builder,
                    payload,
                    self.early_request_build_stage,
                )
            except RuntimeError:
                # note (wilsonzheng0327): the build pool shut down after the check above; the stopping loop drops the request.
                return
            self.early_request_build_futures[request_id] = early_future
            self.request_build_max_pending_observed = max(
                self.request_build_max_pending_observed, self.pending_build_count()
            )

    def recv_requests(self) -> list[StagePayload]:
        """Drain inbox on rank 0 and broadcast scheduler inputs to TP followers."""
        if self.is_entry_rank:
            # note (ratish): only this rank reads the clock.
            # note (Richard Wang): TP above 1 broadcasts the abort in this pass.
            # TP1 applies it immediately on the scheduler thread.
            for timeout_abort in self.poll_request_timeout_aborts():
                if timeout_abort.rid in self.aborted_request_ids:
                    continue
                else:
                    pass
                self.emit_request_error(
                    timeout_abort.rid, RuntimeError(timeout_abort.abort_message)
                )
                if self.tp_size > 1:
                    self.inbox.put(
                        IncomingMessage(request_id=timeout_abort.rid, type="abort")
                    )
                else:
                    self.abort(timeout_abort.rid)
        else:
            pass
        recv_msgs = self.recv_scheduler_messages()
        new_reqs: list[StagePayload] = []
        for msg in recv_msgs:
            if msg.type == "stop":
                self.running = False
                continue
            elif msg.type == "abort":
                self.abort(msg.request_id)
                continue
            elif msg.type == "admin":
                self.tp_admin_results.append(self.run_admin_action_safely(*msg.data))
                self.answer_tp_admin_waiters()
                continue
            else:
                pass
            is_cleanup = (
                self.session_bridge is not None
                and msg.type == "new_request"
                and is_close_request(msg.data)
            )
            if msg.request_id in self.aborted_request_ids and not is_cleanup:
                continue
            else:
                pass

            if msg.type == "new_request":
                self.completed_request_ids.pop(msg.request_id, None)
                new_reqs.append(msg.data)
            elif msg.type == "stream_chunk":
                self.on_stream_chunk(msg.request_id, msg.data)
            elif msg.type == "stream_done":
                self.on_stream_done(msg.request_id)
            else:
                pass

        return new_reqs

    def recv_scheduler_messages(self) -> list[IncomingMessage]:
        if self.tp_size == 1:
            return self.drain_local_inbox()
        else:
            pass

        recv_msgs = self.drain_local_inbox() if self.is_entry_rank else []
        return broadcast_pyobj(
            recv_msgs,
            self.tp_group.rank,
            self.tp_cpu_group,
            src=self.tp_group.ranks[0],
        )

    def drain_local_inbox(self) -> list[IncomingMessage]:
        recv_msgs: list[IncomingMessage] = []
        if self.idle_wait_message is not None:
            recv_msgs.append(self.idle_wait_message)
            self.idle_wait_message = None
        else:
            pass
        while True:
            try:
                recv_msgs.append(self.inbox.get_nowait())
            except _queue_mod.Empty:
                break
        return recv_msgs

    def active_session_unit(self, request_id: str) -> SessionUnit | None:
        bridge = self.session_bridge
        if bridge is None:
            return None
        else:
            return bridge.units_by_request_id.get(request_id)

    def route_session_input(self, payload: StagePayload) -> bool:
        """Return whether the payload should be built and enqueued."""
        operation = find_session_operation(payload.request.metadata)
        bridge = self.session_bridge
        if operation is None:
            return True
        elif bridge is None:
            raise ValueError("AR streaming sessions are not enabled for this stage")
        elif operation.operation != "append":
            for session_payload in bridge.apply_operation(payload, operation):
                if session_payload.request_id in self.aborted_request_ids:
                    pass
                else:
                    self.outbox.put(
                        OutgoingMessage(
                            request_id=session_payload.request_id,
                            type="result",
                            data=session_payload,
                        )
                    )
            return (
                operation.operation == "open"
                and payload.request_id in bridge.units_by_request_id
            )
        else:
            continuation = bridge.continuation_for_append(operation.session_identity)
            if continuation is not None:
                if self.waiting_queue_is_full():
                    self.reject_queue_full(payload)
                else:
                    bridge.defer_append(continuation, payload)
                return False
            else:
                pass
            unit = bridge.accept(payload, operation)
            chunk = unit.chunk
            is_empty_eos = (
                chunk.eos
                and chunk.duration_ms == 0
                and isinstance(chunk.payload, bytes)
                and not chunk.payload
            )
            try:
                bypass_generation = bridge.prepare_unit(unit, payload)
                result = (
                    bridge.adapter.finish_input(unit.session_identity, payload)
                    if is_empty_eos
                    else None
                )
                if result is not None:
                    reason = "finish_input"
                elif bypass_generation:
                    reason = "generation_bypassed"
                    result = bridge.adapter.complete_without_generation(
                        unit.session_identity, chunk, payload
                    )
                else:
                    return True
            except Exception:
                bridge.complete(payload.request_id)
                raise
            emit_session_stage_bypassed(
                request_id=payload.request_id,
                session_identity=unit.session_identity,
                input_chunk=chunk,
                reason=reason,
                stage=_get_active_stage(),
            )
            bridge.complete(payload.request_id)
            self.outbox.put(
                OutgoingMessage(
                    request_id=payload.request_id, type="result", data=result
                )
            )
            return False

    def process_input_requests(self, recv_reqs: list[StagePayload]) -> None:
        """Convert incoming payloads to SGLang Reqs and enqueue."""
        if self.early_request_builds and not self.early_request_build_stage_known:
            self.early_request_build_stage = _get_active_stage()
            self.early_request_build_stage_known = True
        else:
            pass
        received_request_ids = [payload.request_id for payload in recv_reqs]
        ordinary_payloads: list[StagePayload] = []
        submitted_build = False
        for payload in recv_reqs:
            try:
                should_schedule = self.route_session_input(payload)
            except (ValueError, QueueFullError) as exc:
                self.emit_request_error(payload.request_id, exc)
            else:
                if should_schedule:
                    ordinary_payloads.append(payload)
                else:
                    pass
        recv_reqs = ordinary_payloads
        self.drain_request_admission_results()
        self.drain_request_build_results()
        recv_reqs, rejected = self.stage_request_build_payloads(recv_reqs)
        for payload in rejected:
            self.reject_queue_full(payload)
        for payload in recv_reqs:
            req_id = payload.request_id
            with self.request_admission_lock:
                if (
                    req_id in self.aborted_request_ids
                    or req_id in self.pending_request_builds
                    or req_id in self.pending_request_admissions
                ):
                    continue
                else:
                    pass
            if self.waiting_queue_is_full() and not (
                self.early_request_builds and req_id in self.early_request_build_futures
            ):
                self.reject_queue_full(payload)
                continue
            else:
                pass
            ingress = self.pending_stream_ingress.get(req_id)
            buffered_chunks: list[StreamItem] = []
            if ingress is not None and ingress.chunks:
                # Move chunks onto the payload; the entry (and its done flag)
                # stays until the built request consumes it, so a deferred
                # recheck re-derives prefetched_stream_done from the same spot.
                buffered_chunks = self.drain_pending_stream_chunks(req_id, ingress)
            else:
                pass
            existing_chunks = list(payload.prefetched_chunks)
            if existing_chunks:
                existing_chunks.extend(buffered_chunks)
                payload.prefetched_chunks = existing_chunks
            else:
                payload.prefetched_chunks = buffered_chunks
            pending_stream_done = ingress.done if ingress is not None else False
            payload.prefetched_stream_done = pending_stream_done
            session_unit = self.active_session_unit(req_id)
            if not self.is_request_build_ready(
                payload,
                pending_stream_done=pending_stream_done,
            ):
                self.deferred_request_payloads[req_id] = payload
                continue
            else:
                pass
            result = self.complete_without_generation(payload, session_unit)
            if result is not None:
                self.pop_pending_stream_ingress(req_id)
                if session_unit is not None:
                    self.session_bridge.complete(req_id)
                else:
                    pass
                self.outbox.put(
                    OutgoingMessage(request_id=req_id, type="result", data=result)
                )
                continue
            else:
                pass
            active_stage = _get_active_stage()
            if session_unit is None:
                request_build_executor = self.request_build_executor
            else:
                request_build_executor = None
            if request_build_executor is not None:
                with self.request_admission_lock:
                    if (
                        req_id in self.aborted_request_ids
                        or req_id in self.pending_request_builds
                        or req_id in self.pending_request_admissions
                    ):
                        continue
                    else:
                        pass
                    early_future = (
                        self.early_request_build_futures.pop(req_id, None)
                        if self.early_request_builds
                        else None
                    )
                    future = (
                        request_build_executor.submit(
                            self.run_request_builder, payload, active_stage
                        )
                        if early_future is None
                        else early_future
                    )
                    submitted_build = True
                    self.pending_request_builds[req_id] = (
                        payload,
                        pending_stream_done,
                        future,
                    )
                    self.request_build_max_pending_observed = max(
                        self.request_build_max_pending_observed,
                        self.pending_build_count(),
                    )
                continue
            else:
                pass
            try:
                req_data = self.run_request_builder(payload, active_stage)
            except Exception as exc:
                self.log_request_builder_failure(req_id, exc)
                self.emit_request_error(req_id, exc)
                self.abort(req_id)
                continue
            self.admit_or_defer_built_request(payload, pending_stream_done, req_data)
        if self.early_request_builds:
            with self.request_admission_lock:
                self.reserved_request_build_ids.clear()
        else:
            pass
        if self.session_bridge is not None:
            # note (bianyutong): Drafts start after this pass's inputs, so a session whose next input already arrived runs none.
            for draft_payload, draft_request_data in self.session_bridge.start_drafts():
                self.enqueue_built_request(draft_payload, False, draft_request_data)
        else:
            pass
        if (
            submitted_build
            and not self.async_prefill
            and self.request_build_admission_wait_s > 0
        ):
            # note (luojiaxuan): the drain admits from the head of the pending
            # builds and stops at the first unfinished one, so only the head
            # decides whether waiting admits anything.
            with self.request_admission_lock:
                head = next(iter(self.pending_request_builds.values()), None)
            if head is not None:
                wait_futures([head[2]], timeout=self.request_build_admission_wait_s)
            else:
                pass
        else:
            pass
        self.drain_request_build_results()
        self.drain_request_admission_results()
        if self.early_request_builds:
            with self.request_admission_lock:
                self.early_request_build_declined_ids.difference_update(
                    received_request_ids
                )
        else:
            pass

    def log_request_builder_failure(self, request_id: str, error: Exception) -> None:
        if is_bad_request_error(error):
            # note (ruiling): the caller already gets this message with a 400, so the traceback is noise.
            logger.warning(
                f"OmniScheduler: request builder rejected {request_id}: {error}"
            )
        else:
            logger.exception(f"OmniScheduler: request builder failed for {request_id}")

    def request_build_queue_fits_workers(self) -> bool:
        """True when pending+backlog still fits in the request-build pool.

        Without a build executor the scheduler loop must stay free, so this
        is False and admission stays deferred.
        """
        if self.request_build_executor is None:
            return False
        else:
            pass
        with self.request_admission_lock:
            queued = self.pending_build_count() + len(
                self.backlogged_request_build_payloads
            )
        return queued <= self.request_build_max_workers

    def run_request_builder(
        self, payload: StagePayload, active_stage: str | None
    ) -> RequestDataT | SGLangARRequestData | DeferredAdmission[RequestDataT]:
        req_id = payload.request_id
        _emit_event(
            request_id=req_id,
            stage=active_stage,
            event_name="scheduler_request_build_start",
        )
        session_unit = self.active_session_unit(req_id)
        if session_unit is None:
            req_data = self.request_builder(payload)
        else:
            bridge = self.session_bridge
            assert bridge is not None
            req_data = bridge.adapter.build(
                session_unit.session_identity, session_unit.chunk, payload
            )
        _emit_event(
            request_id=req_id,
            stage=active_stage,
            event_name="scheduler_request_build_end",
        )
        return req_data

    def sleep_during_idle(self) -> None:
        # Schedulers built without __init__ (test doubles) carry no wake state and poll.
        wake_event = getattr(self, "admission_wake_event", None)
        pending_futures: list[object] = []
        with self.request_admission_lock:
            request_admission_pending = bool(
                self.pending_request_builds or self.pending_request_admissions
            )
            if request_admission_pending and wake_event is not None:
                pending_futures.extend(
                    build[2] for build in self.pending_request_builds.values()
                )
                pending_futures.extend(
                    admission[2].ready
                    for admission in self.pending_request_admissions.values()
                )
            else:
                pass
        if request_admission_pending:
            if wake_event is None:
                time.sleep(0.0001)
            else:
                self.wait_for_admission_wakeup(wake_event, pending_futures)
            return
        else:
            pass
        if wake_event is not None and self.admission_wake_watched:
            # Drop watched futures (and the encoder states they hold) once nothing waits.
            self.admission_wake_watched.clear()
        else:
            pass
        if self.tp_size > 1 and not self.is_entry_rank:
            # Note (jzheng17): TP followers receive through broadcast_pyobj, not their inbox.
            # Keep polling so they can join the entry rank's broadcast promptly.
            time.sleep(0.001)
            return
        else:
            pass
        try:
            self.idle_wait_message = self.inbox.get(timeout=_IDLE_WAIT_S)
        except _queue_mod.Empty:
            self.idle_wait_message = None

    def wait_for_admission_wakeup(
        self, wake_event: threading.Event, pending_futures: list[object]
    ) -> None:
        """Park until a pending future completes, the inbox gets a message, or the timeout.

        A set that lands after the loop's last drain leaves the event set, so
        the wait returns at once; clearing after the wait can only drop a set
        whose state the loop's next pass reads anyway.
        """
        watched = self.admission_wake_watched
        current = {id(future): future for future in pending_futures}
        for key in [key for key in watched if key not in current]:
            del watched[key]
        for key, future in current.items():
            if key in watched:
                continue
            else:
                pass
            # Holding the future keeps its id from being reused while watched.
            watched[key] = future
            add_done_callback = getattr(future, "add_done_callback", None)
            if add_done_callback is not None:
                # A future already done runs the callback here, so the wait returns at once.
                add_done_callback(lambda _future: wake_event.set())
            else:
                pass
        wake_event.wait(_ADMISSION_WAKE_TIMEOUT_S)
        wake_event.clear()
        # A done future has already fired its callback. Dropping it here keeps a
        # busy stretch from holding finished builds and their encoder states; if
        # it still waits for admission at the next idle pass it is watched again
        # and its callback runs at once.
        for key, future in list(watched.items()):
            done = getattr(future, "done", None)
            if done is not None and done():
                del watched[key]
            else:
                pass

    def pending_build_count(self) -> int:
        return len(self.pending_request_builds) + (
            len(self.early_request_build_futures) if self.early_request_builds else 0
        )

    def queued_admission_count(self) -> int:
        return (
            len(self.waiting_queue)
            + self.pending_build_count()
            + len(self.pending_request_admissions)
            + len(self.backlogged_request_build_payloads)
            + len(self.deferred_request_payloads)
        )

    def waiting_queue_is_full(self) -> bool:
        if self.max_queued_requests is None:
            return False
        else:
            pass
        return self.queued_admission_count() >= int(self.max_queued_requests)

    def reject_queue_full(self, payload: StagePayload) -> None:
        req_id = payload.request_id
        logger.warning(
            "Rejecting request %s before build: %s", req_id, QueueFullError.MESSAGE
        )
        self.emit_request_error(req_id, QueueFullError())
        self.abort(req_id)

    def stage_request_build_payloads(
        self, recv_reqs: list[StagePayload]
    ) -> tuple[list[StagePayload], list[StagePayload]]:
        if self.request_build_executor is None:
            return list(recv_reqs), []
        else:
            pass

        with self.request_admission_lock:
            backlog = self.backlogged_request_build_payloads
            pending_builds = self.pending_request_builds
            pending_admissions = self.pending_request_admissions
            rejected: list[StagePayload] = []
            # At the limit the backlog already owns its slots. Only new arrivals
            # need a free slot, and the admission check below enforces that.
            if (
                self.max_queued_requests is not None
                and self.queued_admission_count() > self.max_queued_requests
            ):
                while backlog:
                    payload = backlog.popleft()
                    if payload.request_id not in self.aborted_request_ids:
                        rejected.append(payload)
                    else:
                        pass
                rejected.extend(
                    payload
                    for payload in recv_reqs
                    if payload.request_id not in self.aborted_request_ids
                    and payload.request_id not in pending_builds
                )
                return [], rejected
            else:
                pass

            backlog_ids = {payload.request_id for payload in backlog}
            # note (wilsonzheng0327): a build started on arrival holds its slot before the loop takes its request, and that request takes no second slot.
            early_build_ids = (
                set(self.early_request_build_futures)
                if self.early_request_builds
                else set()
            )
            capacity = max(
                0,
                self.request_build_max_pending
                - len(pending_builds)
                - len(early_build_ids),
            )
            selected: list[StagePayload] = []
            selected_ids: set[str] = set()
            while capacity > 0 and backlog:
                payload = backlog.popleft()
                req_id = payload.request_id
                backlog_ids.discard(req_id)
                if (
                    req_id in self.aborted_request_ids
                    or req_id in pending_builds
                    or req_id in pending_admissions
                ):
                    continue
                else:
                    pass
                selected.append(payload)
                selected_ids.add(req_id)
                capacity -= 1

            used = self.queued_admission_count() + len(selected)
            queued_limit = self.max_queued_requests
            for payload in recv_reqs:
                req_id = payload.request_id
                if (
                    req_id in self.aborted_request_ids
                    or req_id in pending_builds
                    or req_id in pending_admissions
                    or req_id in backlog_ids
                    or req_id in selected_ids
                ):
                    continue
                else:
                    pass
                if req_id in early_build_ids:
                    selected.append(payload)
                    selected_ids.add(req_id)
                    continue
                elif queued_limit is not None and used >= int(queued_limit):
                    rejected.append(payload)
                    continue
                elif capacity > 0:
                    selected.append(payload)
                    selected_ids.add(req_id)
                    capacity -= 1
                    used += 1
                    continue
                else:
                    pass
                if (
                    self.request_build_backlog_limit is not None
                    and len(backlog) >= self.request_build_backlog_limit
                ):
                    rejected.append(payload)
                    continue
                else:
                    pass
                backlog.append(payload)
                backlog_ids.add(req_id)
                used += 1
            if self.early_request_builds:
                # note (wilsonzheng0327): these builds have left the backlog and inbox but are not submitted yet, so until process_input_requests submits them an arrival is left to the loop and can neither take their slots nor start first.
                self.reserved_request_build_ids.update(selected_ids - early_build_ids)
            else:
                pass
            return selected, rejected

    def drain_request_build_results(self) -> None:
        while True:
            with self.request_admission_lock:
                if not self.pending_request_builds:
                    return
                else:
                    pass
                if self.async_prefill:
                    finished_build = next(
                        (
                            (request_id, request_build)
                            for request_id, request_build in self.pending_request_builds.items()
                            if request_build[2].done()
                        ),
                        None,
                    )
                    if finished_build is None:
                        return
                    else:
                        req_id, (payload, pending_stream_done, future) = finished_build
                else:
                    req_id, (payload, pending_stream_done, future) = next(
                        iter(self.pending_request_builds.items())
                    )
                if not future.done():
                    return
                else:
                    pass
                self.pending_request_builds.pop(req_id, None)
                if req_id in self.aborted_request_ids:
                    continue
                else:
                    pass
            try:
                req_data = future.result()
            except Exception as exc:
                with self.request_admission_lock:
                    if req_id in self.aborted_request_ids:
                        continue
                    else:
                        pass
                self.log_request_builder_failure(req_id, exc)
                self.emit_request_error(req_id, exc)
                self.abort(req_id)
                continue
            aborted_callbacks: list[Future[Any]] = []
            with self.request_admission_lock:
                if req_id in self.aborted_request_ids:
                    if isinstance(req_data, DeferredAdmission):
                        self.track_aborted_future(
                            req_data.ready, aborted_callbacks, cancel_first=False
                        )
                    else:
                        pass
                else:
                    self.admit_or_defer_built_request(
                        payload,
                        pending_stream_done,
                        req_data,
                        request_admission_lock_held=True,
                    )
            if aborted_callbacks:
                self.attach_aborted_future_callbacks(aborted_callbacks)
            else:
                pass

    def admit_or_defer_built_request(
        self,
        payload: StagePayload,
        pending_stream_done: bool,
        result: RequestDataT | SGLangARRequestData | DeferredAdmission[RequestDataT],
        *,
        request_admission_lock_held: bool = False,
    ) -> None:
        if not isinstance(result, DeferredAdmission):
            self.enqueue_built_request(
                payload,
                pending_stream_done,
                result,
                request_admission_lock_held=request_admission_lock_held,
            )
            return
        else:
            pass

        req_id = payload.request_id

        aborted_callbacks: list[Future[Any]] = []

        def admit_or_hold() -> None:
            if req_id in self.aborted_request_ids:
                self.track_aborted_future(
                    result.ready, aborted_callbacks, cancel_first=False
                )
                return
            else:
                pass
            if not result.ready.done():
                self.pending_request_admissions[req_id] = (
                    payload,
                    pending_stream_done,
                    result,
                )
                return
            else:
                pass
            try:
                result.ready.result()
            except Exception as exc:
                logger.exception(
                    "OmniScheduler: deferred request admission failed for %s",
                    req_id,
                )
                self.emit_request_error(req_id, exc)
                self.abort(req_id)
                return
            self.enqueue_built_request(
                payload,
                pending_stream_done,
                result.value,
                request_admission_lock_held=True,
            )

        if request_admission_lock_held:
            admit_or_hold()
        else:
            with self.request_admission_lock:
                admit_or_hold()
            if aborted_callbacks:
                self.attach_aborted_future_callbacks(aborted_callbacks)
            else:
                pass

    def drain_request_admission_results(self) -> None:
        with self.request_admission_lock:
            ready_request_ids = [
                req_id
                for req_id, (_, _, deferred) in self.pending_request_admissions.items()
                if deferred.ready.done()
            ]
            for req_id in ready_request_ids:
                pending = self.pending_request_admissions.pop(req_id, None)
                if pending is None or req_id in self.aborted_request_ids:
                    continue
                else:
                    pass
                payload, pending_stream_done, deferred = pending
                self.admit_or_defer_built_request(
                    payload,
                    pending_stream_done,
                    deferred,
                    request_admission_lock_held=True,
                )

    def enqueue_built_request(
        self,
        payload: StagePayload,
        pending_stream_done: bool,
        req_data: RequestDataT | SGLangARRequestData,
        *,
        request_admission_lock_held: bool = False,
    ) -> None:
        req_id = payload.request_id
        self.deferred_request_payloads.pop(req_id, None)
        session_unit = self.active_session_unit(req_id)
        if session_unit is not None:
            bridge = self.session_bridge
            assert bridge is not None
            try:
                bridge.create_session_request(payload, req_data)
            except ValueError as exc:
                # note (bianyutong): The error goes out while the unit still exists, so a draft's error is kept inside.
                self.emit_request_error(req_id, exc)
                bridge.release_append_unit(req_id)
                self.abort(req_id)
                return
            except Exception:
                bridge.release_append_unit(req_id)
                self.abort(req_id)
                raise
        else:
            pass
        req = req_data.req
        self.normalize_req_token_arrays(req)
        req_id = req.rid
        # Session appends are checked after history restore, as SGLang does.
        if not req.origin_input_ids:
            self.emit_request_error(
                req_id,
                ValueError(
                    "Request has no prompt tokens after preprocessing. "
                    "Send input that tokenizes to at least one token."
                ),
            )
            self.abort(req_id)
            return
        else:
            pass
        if req_data.enforce_request_limits:
            if session_unit is not None and self.session_bridge is not None:
                speculative_reserve_tokens = (
                    self.session_bridge.speculative_reserve_tokens
                )
            elif self.draft_worker is not None and not self.enable_plain_fallback:
                # note (jiaxuan030331): request_kv_capacity_error() adds this reserve to a drafted request, and on a small KV pool max_req_len sits below the context.
                speculative_reserve_tokens = get_decode_reserve()
            else:
                speculative_reserve_tokens = 0
            error_msg = self.prepare_request_limits(
                req_data,
                speculative_reserve_tokens=speculative_reserve_tokens,
            )
            if error_msg:
                if session_unit is not None:
                    max_input_tokens = max(
                        0, self.max_req_input_len - speculative_reserve_tokens
                    )
                    error = ContextExhaustedError(
                        f"{ContextExhaustedError.CODE}: the session reached the "
                        f"thinker context length of {self.model_config.context_len} "
                        f"tokens (the next unit needs {len(req.origin_input_ids)} "
                        f"tokens, limit {max_input_tokens}). "
                        "Start a new session."
                    )
                else:
                    error = ValueError(error_msg)
                self.emit_request_error(req_id, error)
                self.abort(req_id)
                return
            else:
                pass
        else:
            pass
        session_unit = self.active_session_unit(req_id)
        if session_unit is not None:
            bridge = self.session_bridge
            assert bridge is not None
            capacity_message = bridge.check_session_capacity(req_id, req_data)
            if capacity_message is not None:
                self.emit_request_error(
                    req_id,
                    SessionCapacityExhaustedError(
                        f"{SessionCapacityExhaustedError.CODE}: {capacity_message}"
                    ),
                )
                bridge.release_append_unit(req_id)
                self.abort(req_id)
                return
            else:
                pass
        else:
            pass
        admission_error = self.select_decode_path(req, req_data)
        admission_error = admission_error or self.request_kv_capacity_error(
            req,
            session_capacity_checked=session_unit is not None,
            decode_path=req_data.decode_path,
        )
        if admission_error is not None:
            logger.warning(
                f"Rejecting request {req_id} before scheduling: {admission_error}"
            )
            self.emit_request_error(req_id, ValueError(admission_error))
            self.abort(req_id)
            return
        else:
            pass
        beam_search = req_data.beam_search
        beam_error = (
            None
            if beam_search is None
            else self.beam_coordinator.beam_request_error(req, beam_search)
        )
        if beam_error is not None:
            self.emit_request_error(req_id, ValueError(beam_error))
            self.abort(req_id)
            return
        else:
            pass
        self.initialize_request_stream_state(req_data, payload)
        ingress = self.pop_pending_stream_ingress(req_id)
        if ingress is not None:
            for chunk in ingress.chunks:
                self.append_stream_chunk(req_data, chunk)
            if ingress.done and not pending_stream_done:
                self.mark_stream_done(req_data)
            else:
                pass
        else:
            pass

        def enqueue_if_live() -> None:
            if req_id in self.aborted_request_ids:
                return
            else:
                pass
            # note (guozhihao): Priority defaulting must run before the queued-limit abort.
            if not self._set_or_validate_priority(req):  # noqa: leading-underscore
                return
            else:
                pass
            request_rows = self.built_request_rows(req_data)
            if len(request_rows) == 1:
                if self._abort_on_queued_limit(req):  # noqa: leading-underscore
                    logger.warning(
                        "Rejecting request %s: waiting queue is full "
                        "(max_queued_requests=%s, waiting=%s)",
                        req_id,
                        self.max_queued_requests,
                        len(self.waiting_queue),
                    )
                    return
                else:
                    pass
            elif (
                self.max_queued_requests is not None
                and len(self.waiting_queue) + len(request_rows)
                > self.max_queued_requests
            ):
                self.reject_queue_full(payload)
                return
            else:
                pass
            self.apply_prompt_cache_epoch(req)
            _emit_event(
                request_id=req_id,
                stage=None,
                event_name="scheduler_queue_enter",
            )
            enqueue_seconds = time.perf_counter()
            metrics_collector = self.metrics_collector
            if metrics_collector is not None:
                req.time_stats.set_metrics_collector(metrics_collector)
            else:
                pass
            for row_data in request_rows:
                row = row_data.req
                if row is not req:
                    self.normalize_req_token_arrays(row)
                    row.priority = req.priority
                else:
                    pass
                row.time_stats.set_wait_queue_entry_time(enqueue_seconds)
                row._coalesce_enqueue_t = (
                    enqueue_seconds  # noqa: leading-underscore  # upstream spelling
                )
                row._omni_terminal_claimed = (
                    False  # noqa: leading-underscore  # upstream spelling
                )
                row.omni_data = (
                    row_data  # noqa: leading-underscore  # upstream spelling
                )
            if beam_search is not None:
                # Attached here, after the last early return, so a dropped request never holds a live group.
                self.beam_coordinator.attach_group(req, beam_search)
            else:
                pass
            move([row_data.req for row_data in request_rows], self.waiting_queue)
            enqueued_unit = self.active_session_unit(req_id)
            if enqueued_unit is not None:
                enqueued_unit.is_enqueued = True
            else:
                pass

        if request_admission_lock_held:
            enqueue_if_live()
        else:
            with self.request_admission_lock:
                enqueue_if_live()

    def built_request_rows(
        self, request_data: RequestDataT | SGLangARRequestData
    ) -> tuple[RequestDataT | SGLangARRequestData, ...]:
        """Return the rows that must enter the waiting queue together."""
        return (request_data, *getattr(request_data, "companion_rows", ()))

    def apply_prompt_cache_epoch(self, req: Req) -> None:
        cache_key = getattr(
            req, "_omni_prompt_cache_key", None
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        if cache_key is not None:
            req.extra_key = f"{cache_key}:weights:{self.prompt_cache_epoch}"
        else:
            pass

    def advance_prompt_cache_epoch(self) -> None:
        with self.request_admission_lock:
            self.prompt_cache_epoch += 1
            for req in self.waiting_queue:
                self.apply_prompt_cache_epoch(req)

    @staticmethod
    def normalize_req_token_arrays(req: Req) -> None:
        """Normalize builder-produced token containers to the upstream Req shape."""
        origin_input_ids = req.origin_input_ids
        if not isinstance(origin_input_ids, array):
            req.origin_input_ids = array("q", origin_input_ids)
        else:
            pass

        unpadded = req.origin_input_ids_unpadded
        if unpadded is origin_input_ids:
            req.origin_input_ids_unpadded = req.origin_input_ids
        elif not isinstance(unpadded, array):
            req.origin_input_ids_unpadded = array("q", unpadded)
        else:
            pass

    def prepare_request_limits(
        self,
        req_data: RequestDataT | SGLangARRequestData,
        *,
        speculative_reserve_tokens: int = 0,
    ) -> str | None:
        req = req_data.req
        self.init_req_max_new_tokens(req)
        if speculative_reserve_tokens > 0:
            available_new_tokens = max(
                0,
                self.max_req_len
                - len(req.origin_input_ids)
                + 1
                - speculative_reserve_tokens,
            )
            if int(req.sampling_params.max_new_tokens) > available_new_tokens:
                req.sampling_params.max_new_tokens = available_new_tokens
                if req.sampling_params.min_new_tokens > available_new_tokens:
                    req.sampling_params.min_new_tokens = available_new_tokens
                else:
                    pass
            else:
                pass
            max_input_tokens = max(
                0, self.max_req_input_len - speculative_reserve_tokens
            )
        else:
            max_input_tokens = self.max_req_input_len
        error_msg = validate_input_length(
            req,
            max_input_tokens,
            allow_auto_truncate=False,
        )
        if error_msg:
            return error_msg
        else:
            pass
        req_data.max_new_tokens = int(req.sampling_params.max_new_tokens)
        return None

    def process_ready_requests(self, new_requests: list[StagePayload]) -> None:
        deferred = self.take_deferred_request_payloads()
        if deferred and self.max_queued_requests is not None:
            # note (shichangs): Deferred streams already own queue slots, so new arrivals must not claim them during recheck.
            new_requests[:0] = deferred
        else:
            new_requests.extend(deferred)
        self.process_input_requests(new_requests)

    def take_deferred_request_payloads(self) -> list[StagePayload]:
        if not self.dirty_deferred_request_ids:
            return []
        else:
            pass
        deferred: list[StagePayload] = []
        ready_ids = list(self.dirty_deferred_request_ids)
        if len(ready_ids) > 1 and self.tp_size > 1:
            # note (shichangs): Set iteration can differ across TP processes even after the same broadcast.
            ready_ids.sort()
        else:
            pass
        for req_id in ready_ids:
            payload = self.deferred_request_payloads.pop(req_id, None)
            if payload is not None:
                deferred.append(payload)
            else:
                pass
        self.dirty_deferred_request_ids.clear()
        return deferred

    def should_recheck_deferred_request_on_stream_chunk(
        self, request_id: str, chunk: StreamItem
    ) -> bool:
        del request_id, chunk
        return True

    def complete_without_generation(
        self, payload: StagePayload, session_unit: SessionUnit | None
    ) -> StagePayload | None:
        """The result of a build-ready request its model cannot generate for, or None to build it."""
        return None

    def is_request_build_ready(
        self,
        payload: StagePayload,
        *,
        pending_stream_done: bool,
    ) -> bool:
        del payload, pending_stream_done
        return True

    def initialize_request_stream_state(
        self, req_data: RequestDataT | SGLangARRequestData, payload: StagePayload
    ) -> None:
        for chunk in payload.prefetched_chunks:
            self.append_stream_chunk(req_data, chunk)
        if payload.prefetched_stream_done:
            self.mark_stream_done(req_data)
        else:
            pass

    def request_kv_capacity_error(
        self,
        req: Req,
        *,
        session_capacity_checked: bool = False,
        decode_path: Literal["plain", "spec"] | None = None,
    ) -> str | None:
        input_len = len(req.origin_input_ids)
        max_new_tokens = int(req.sampling_params.max_new_tokens or 0)
        # note (wilsonzheng0327): each speculative step reserves token slots past
        # the committed tokens in the request's token row.
        speculative_reserve_tokens = (
            0
            if self.draft_worker is None
            or (self.enable_plain_fallback and decode_path == "plain")
            else get_decode_reserve()
        )
        # note (ratish): the last sampled token is never forwarded, so it takes no row slot.
        required_tokens = input_len + max_new_tokens - 1 + speculative_reserve_tokens
        # note (ZaneZhang-67): the bridge prices physical PureSWA growth but does not include speculative draft reserves.
        use_logical_context_limit = (
            self.draft_worker is None
            and session_capacity_checked
            and isinstance(
                self.token_to_kv_pool_allocator, PureSWATokenToKVPoolAllocator
            )
            and req.session is not None
            and req.session.streaming
        )
        request_capacity = (
            int(self.model_config.context_len) - 1
            if use_logical_context_limit
            else int(self.max_req_len)
        )
        if required_tokens <= request_capacity:
            return None
        elif required_tokens - speculative_reserve_tokens <= request_capacity:
            return (
                f"Request needs {required_tokens} tokens, including the "
                f"{speculative_reserve_tokens}-token speculative decoding reserve, above the "
                f"{request_capacity}-token limit (input_tokens={input_len}, "
                f"max_new_tokens={max_new_tokens}). Lower max_tokens."
            )
        else:
            pass

        if use_logical_context_limit:
            return (
                f"{ContextExhaustedError.CODE}: request requires more tokens "
                "than the thinker context can hold "
                f"(input_tokens={input_len}, max_new_tokens={max_new_tokens}, "
                f"required_tokens={required_tokens}, "
                f"context_capacity={request_capacity}). Start a new session."
            )
        else:
            pass

        stage = _get_active_stage() or "stage"
        kv_cache_bytes = getattr(
            getattr(self, "tp_worker", None), "kv_cache_bytes", None
        )
        schedule = runtime_context.get_schedule()
        context_len = int(self.model_config.context_len)
        if request_capacity == context_len - 1 and self.draft_worker is not None:
            capacity_hint = (
                f" The {context_len}-token context sets this limit, not the KV "
                "pool; a speculative draft keeps it within the draft's own "
                "context. Lower max_tokens or shorten the input."
            )
        elif request_capacity == context_len - 1:
            capacity_hint = (
                f" The {context_len}-token model context sets this limit, not the "
                "KV pool; lower max_tokens or shorten the input."
            )
        elif kv_cache_bytes is not None:
            capacity_hint = f" Try raising {stage}.engine.kv_cache_bytes."
        # note (evanderfan): SGLang caps the pool at max_total_tokens only when memory allows more, then aligns it down to a page.
        elif (
            schedule.max_total_tokens is not None
            and schedule.max_total_tokens < self.max_total_num_tokens + self.page_size
        ):
            capacity_hint = (
                f" {stage}.engine.max_total_tokens={schedule.max_total_tokens} caps "
                "the KV pool; try raising it."
            )
        elif schedule.mem_fraction_static is not None:
            capacity_hint = (
                f" Current {stage}.engine.mem_fraction_static is "
                f"{schedule.mem_fraction_static:.3f}; try raising it."
            )
        else:
            capacity_hint = f" Try raising {stage}.engine.mem_fraction_static."

        return (
            f"Request requires more tokens than the {stage} KV cache can hold "
            f"(input_tokens={input_len}, max_new_tokens={max_new_tokens}, "
            f"required_tokens={required_tokens}, kv_capacity={request_capacity})."
            f"{capacity_hint}"
        )

    def select_decode_path(
        self, request: Req, request_data: RequestDataT | SGLangARRequestData
    ) -> str | None:
        """Fix the request's execution path before its first prefill."""
        fallback_reason = self.speculative_request_error(request, request_data)
        if (
            self.enable_plain_fallback
            and self.draft_worker is not None
            and fallback_reason is None
        ):
            required_tokens = (
                len(request.origin_input_ids)
                + int(request.sampling_params.max_new_tokens or 0)
                - 1
            )
            if (
                required_tokens
                <= self.max_req_len
                < required_tokens + get_decode_reserve()
            ):
                fallback_reason = "speculative_kv_reserve"
            else:
                pass
        else:
            pass
        if self.draft_worker is None:
            request_data.decode_path = "plain"
        elif fallback_reason is None:
            request_data.decode_path = "spec"
        elif self.enable_plain_fallback:
            request_data.decode_path = "plain"
        else:
            return fallback_reason
        request_data.fallback_reason = fallback_reason
        # note (zheyuan-lin): SGLang's presence penalizer would subtract a relaxed presence from the verify rows on top of the exact one apply_speculative_output_penalties subtracts, and its spec-path history records one token a step at most, so the spec path takes the value over instead of correcting it afterwards. Taking over only a penalty that is still set keeps a second call from overwriting it with zero.
        if (
            request_data.decode_path == "spec"
            and request.sampling_params.presence_penalty != 0.0
            and self.model_runner.speculative_repetition_penalty_owner
            == "verify_logits"
        ):
            request.speculative_presence_penalty = (
                request.sampling_params.presence_penalty
            )
            request.sampling_params.presence_penalty = 0.0
        else:
            pass
        if self.enable_plain_fallback:
            request.cache_salt = (
                f"omni:{request_data.decode_path}:{request.cache_salt!r}"
            )
            logger.info(
                f"Request {request.rid}: decode_path={request_data.decode_path} "
                f"fallback_reason={fallback_reason}"
            )
        else:
            pass
        return None

    def speculative_request_error(
        self, request: Req, request_data: RequestDataT | SGLangARRequestData
    ) -> str | None:
        """Name the sampling options the draft worker would not reproduce exactly."""
        if self.draft_worker is None:
            return None
        else:
            pass
        sampling_params = request.sampling_params
        # note (0xtoward): the runner's own sampler draws a one-token request's token
        # on the target prefill, which never reaches a verify.
        if sampling_params.max_new_tokens == 1:
            return None
        else:
            pass
        is_sampled_under_xpu_greedy_verify = (
            current_platform.is_xpu()
            and sampling_params.top_k != 1
            and (
                (
                    self.draft_algorithm == SpeculativeAlgorithm.DFLASH
                    and not is_dflash_sampling_verify_available()
                    and self.draft_worker.selector is None
                )
                or self.draft_algorithm
                in (
                    SpeculativeAlgorithm.EAGLE,
                    SpeculativeAlgorithm.EAGLE3,
                    SpeculativeAlgorithm.FROZEN_KV_MTP,
                    SpeculativeAlgorithm.STANDALONE,
                    SpeculativeAlgorithm.NGRAM,
                )
            )
        )
        # note (wilsonzheng0327): SGLang's draft workers drop min_p and apply each
        # penalty once per verify block, and hidden-state results need the per-request
        # extend lengths run_speculative_batch leaves unset. A greedy request keeps
        # min_p, since min_p never drops the most likely token, and so does a sampled
        # one when the runner's verify filters the target distribution by it. DFlash
        # and EAGLE3 verify rows give each accepted token's logprob as the sampler
        # would; other drafts sample their own way, so they keep refusing logprobs.
        unsupported_options = [
            option_name
            for option_name, is_set in (
                (
                    "logprobs",
                    request_data.return_logprob
                    and self.draft_algorithm
                    not in (SpeculativeAlgorithm.DFLASH, SpeculativeAlgorithm.EAGLE3),
                ),
                ("return_hidden_states", request.return_hidden_states),
                (
                    "min_p",
                    sampling_params.min_p > 0.0
                    and sampling_params.top_k != 1
                    and not self.model_runner.speculative_verify_applies_min_p
                    # note (wilsonzheng0327): the mask writes -inf into the verify logits the
                    # spec logprobs read, so masked rows would report logprobs renormalized
                    # over the tokens min_p keeps instead of the full softmax.
                    and not (
                        self.model_runner.speculative_verify_masks_min_p
                        and sampling_params.top_p >= 1.0
                        and not request_data.return_logprob
                    ),
                ),
                (
                    "seed",
                    sampling_params.sampling_seed is not None
                    and sampling_params.top_k != 1
                    and self.draft_algorithm
                    in (SpeculativeAlgorithm.DFLASH, SpeculativeAlgorithm.DSPARK)
                    and self.model_runner.speculative_ignores_request_seed,
                ),
                ("temperature", is_sampled_under_xpu_greedy_verify),
                ("frequency_penalty", sampling_params.frequency_penalty != 0.0),
                (
                    "presence_penalty",
                    sampling_params.presence_penalty != 0.0
                    and self.model_runner.speculative_repetition_penalty_owner
                    != "verify_logits",
                ),
                (
                    "repetition_penalty",
                    sampling_params.repetition_penalty != 1.0
                    and self.model_runner.speculative_repetition_penalty_owner is None,
                ),
            )
            if is_set
        ]
        if unsupported_options and is_sampled_under_xpu_greedy_verify:
            return (
                f"Speculative decoding does not support "
                f"{', '.join(unsupported_options)}. Unset them for this request. On "
                "Intel XPU this draft verifies greedily, so to sample, serve the stage "
                "without its draft: --<stage>.engine.disable_speculative_decoding true."
            )
        elif unsupported_options:
            return (
                f"Speculative decoding does not support "
                f"{', '.join(unsupported_options)}. Unset them for this request."
            )
        elif (
            self.draft_algorithm == SpeculativeAlgorithm.DSPARK
            and ragged_verify_compact_enabled()
            and (
                sampling_params.repetition_penalty != 1.0
                or sampling_params.presence_penalty != 0.0
                or self.model_runner.verify_rows_take_logits_hooks(
                    [SchedulerRequest(request_id=request.rid, data=request_data)]
                )
            )
        ):
            # note (wilsonzheng0327): the graph epilogue copies a compact verify's logits
            # before the shared verify hooks would scale them.
            return (
                "Speculative decoding does not support repetition_penalty, "
                "presence_penalty, length_penalty or codec suppression under a compact "
                "verify. Unset them for this request, or serve with "
                "SGLANG_RAGGED_VERIFY_MODE=static."
            )
        else:
            return None

    def emit_request_error(self, request_id: str, error: Exception) -> None:
        unit = self.active_session_unit(request_id)
        if unit is not None and unit.is_continuation:
            assert self.session_bridge is not None
            waiting_request_id = self.session_bridge.fail_continuation(unit, error)
            if waiting_request_id is None:
                return
            else:
                request_id = waiting_request_id
        else:
            pass
        if not self.is_entry_rank or (unit is not None and unit.is_draft):
            return
        else:
            pass
        self.outbox.put(
            OutgoingMessage(
                request_id=request_id,
                type="error",
                data=error,
            )
        )

    def get_next_batch_to_run(self) -> ScheduleBatch | None:
        """Keep batch ownership in Omni while borrowing native batch selection."""
        for attempt in range(2 if self.enable_plain_fallback else 1):
            if self.enable_plain_fallback:
                with self.request_admission_lock:
                    self.select_next_decode_path(force_other_path=attempt == 1)
            else:
                pass
            running_batch = self.running_batch
            # note (Junnan Li): An empty mixed-chunk batch can retain a stale full flag.
            if (
                running_batch.is_empty()
                and running_batch.batch_is_full
                and self.waiting_queue
                and self.chunked_req is None
                and self.get_num_allocatable_reqs(0, running_batch=running_batch) > 0
            ):
                running_batch.batch_is_full = False
            else:
                pass
            batch_plan = _Upstream.get_next_batch_to_run(
                self, running_batch, self.last_batch
            )
            self.running_batch = batch_plan.running_batch
            if batch_plan.batch_to_run is None and self.session_bridge is not None:
                # Note (Junnan Li): The bridge's capacity check passes units that SGLang's prefill budget, which keeps headroom past a request's own slots, still refuses.
                for request in [
                    queued_request
                    for queued_request in self.waiting_queue
                    if queued_request.omni_data.kv_admission_refused
                ]:
                    self.emit_request_error(
                        request.rid,
                        SessionCapacityExhaustedError(
                            f"{SessionCapacityExhaustedError.CODE}: "
                            "session KV capacity exhausted"
                        ),
                    )
                    self.abort(request.rid)
            else:
                pass
            if batch_plan.batch_to_run is not None or not self.enable_plain_fallback:
                return batch_plan.batch_to_run
            else:
                self.last_batch = None
        return None

    def update_running_batch(self, batch: ScheduleBatch) -> ScheduleBatch | None:
        if not self.enable_plain_fallback:
            return _Upstream.update_running_batch(self, batch)
        else:
            pass

        parked_requests = {
            id(request): request
            for pending_batch in self.pending_batches()
            for request in pending_batch.reqs
            if not request.finished()
        }
        if (
            not any(request.kv.holds_kv for request in parked_requests.values())
            or batch.check_decode_mem()
        ):
            return _Upstream.update_running_batch(self, batch)
        else:
            pass

        with self.request_admission_lock:
            # Note (Akazaakane): Native retraction aborts the last row if its
            # next step cannot fit. Give it access to the parked KV first.
            remaining_indices = batch._get_decode_retraction_order(  # noqa: leading-underscore  # native retraction order
                batch.reqs
            )
            retracted_requests: list[Req] = []
            while len(remaining_indices) > 1:
                request_index = remaining_indices.pop()
                batch.release_req(
                    request_index,
                    len(remaining_indices),
                    self.request_retirer,
                    offload_kv=False,
                )
                retracted_requests.append(batch.reqs[request_index])
                if batch.check_decode_mem(selected_indices=remaining_indices):
                    break
                else:
                    pass
            batch.filter_batch(keep_indices=remaining_indices)
            reqs_to_abort: list[Req] = []
            if len(remaining_indices) == 1 and not batch.check_decode_mem():
                parked_rows = list(parked_requests.values())
                reqs_to_abort = self.retract_parked_decode_requests(parked_rows)
                retracted_requests.extend(parked_rows)
            else:
                pass

            for request in retracted_requests:
                if request in reqs_to_abort:
                    self.request_retirer.abort_retracted(
                        request, reason=request.to_finish
                    )
                else:
                    self._add_request_to_queue(request, is_retracted=True)
            updated_batch = _Upstream.update_running_batch(self, batch)
            if retracted_requests:
                batch.batch_is_full = False
                self.new_token_ratio_tracker.current = (
                    self.new_token_ratio_tracker.estimate_new_token_ratio_after_retract(
                        batch.reqs
                    )
                )
                self.metrics_reporter.num_retracted_reqs = len(retracted_requests)
                if self.metrics_reporter.enable_metrics:
                    self.metrics_reporter.metrics_collector.increment_retracted_reqs(
                        num_retracted_reqs=len(retracted_requests),
                        num_retracted_input_tokens=sum(
                            len(request.origin_input_ids)
                            for request in retracted_requests
                        ),
                        num_retracted_output_tokens=sum(
                            len(request.output_ids) for request in retracted_requests
                        ),
                    )
                else:
                    pass
            else:
                pass
            return updated_batch

    def retract_parked_decode_requests(self, requests: list[Req]) -> list[Req]:
        """Retract the parked path's requests; return the ones to abort."""
        reqs_to_abort = retract_all(
            reqs=requests,
            tree_cache=self.tree_cache,
            request_retirer=self.request_retirer,
            offload_kv=False,
        )
        parked_path = "plain" if self.decode_path == "spec" else "spec"
        self.decode_batch_states[parked_path] = DecodeBatchState(
            running_batch=ScheduleBatch(reqs=[], batch_is_full=False),
            chunked_reqs=self.decode_batch_states[parked_path].chunked_reqs,
        )
        return reqs_to_abort

    def select_next_decode_path(self, *, force_other_path: bool = False) -> None:
        """Weight speculative turns by live rows, with at most two before plain."""
        decode_batch_states = self.decode_batch_states
        assert decode_batch_states is not None
        decode_batch_states[self.decode_path] = DecodeBatchState(
            running_batch=self.running_batch,
            chunked_reqs=self.chunked_reqs,
            last_batch=self.last_batch,
            pending_chunked_abort_request=self._pending_chunked_abort_req,  # noqa: leading-underscore  # upstream scheduler contract
        )
        path_requests: dict[str, set[int]] = {"plain": set(), "spec": set()}
        for path, state in decode_batch_states.items():
            for batch in (state.running_batch, state.last_batch):
                if batch is not None:
                    path_requests[path].update(
                        id(request) for request in batch.reqs if not request.finished()
                    )
                else:
                    pass
            path_requests[path].update(id(request) for request in state.chunked_reqs)
        for request in self.waiting_queue:
            if not request.finished():
                path_requests[request.omni_data.decode_path].add(id(request))
            else:
                pass
        plain_rows = len(path_requests["plain"])
        speculative_rows = len(path_requests["spec"])
        if force_other_path:
            self.decode_path = "plain" if self.decode_path == "spec" else "spec"
            self.speculative_steps_since_plain = 0
        elif plain_rows and speculative_rows:
            speculative_turns = min(2, max(1, speculative_rows // plain_rows))
            if self.speculative_steps_since_plain >= speculative_turns:
                self.decode_path = "plain"
                self.speculative_steps_since_plain = 0
            else:
                self.decode_path = "spec"
                self.speculative_steps_since_plain += 1
        elif plain_rows:
            self.decode_path = "plain"
            self.speculative_steps_since_plain = 0
        elif speculative_rows:
            self.decode_path = "spec"
            self.speculative_steps_since_plain = 0
        else:
            self.speculative_steps_since_plain = 0
        selected_batch_state = decode_batch_states[self.decode_path]
        self.running_batch = selected_batch_state.running_batch
        self.last_batch = selected_batch_state.last_batch
        self.chunked_reqs = selected_batch_state.chunked_reqs
        self._pending_chunked_abort_req = (
            selected_batch_state.pending_chunked_abort_request
        )  # noqa: leading-underscore  # upstream scheduler contract
        self.spec_algorithm = (
            SpeculativeAlgorithm.NONE
            if self.decode_path == "plain"
            else self.draft_algorithm
        )
        self.future_map = (
            self.plain_future_map
            if self.decode_path == "plain"
            else self.speculative_future_map
        )

    def get_num_allocatable_reqs(
        self,
        running_bs: int,
        beam_width: int | None = None,
        running_batch: ScheduleBatch | None = None,
        num_held_rows: int = 0,
        admitted_reqs: Sequence[Req] = (),
    ) -> int:
        if self.enable_plain_fallback:
            other_request_identities = {
                id(request)
                for batch in self.pending_batches()
                for request in batch.reqs
                if not request.finished()
            }
            running_bs += len(other_request_identities)
        else:
            pass
        bridge = self.session_bridge
        if (
            bridge is None
            or beam_width is not None
            or not self.continuation_aware_admission
        ):
            return _Upstream.get_num_allocatable_reqs(
                self,
                running_bs,
                beam_width=beam_width,
                running_batch=running_batch,
                num_held_rows=num_held_rows,
                admitted_reqs=admitted_reqs,
            )
        else:
            # note (ratish): the bridge counts every queued borrower below, so the rows admitted borrowers already hold stay out of the free count.
            free_request_rows = _Upstream.get_num_allocatable_reqs(
                self,
                running_bs,
                beam_width=beam_width,
                running_batch=running_batch,
                admitted_reqs=admitted_reqs,
            )
            # note (Junnan Li): A unit whose session slot holds a request row reuses that row, so it does not count against the free rows.
            per_batch_limit = get_parallel().pp_max_micro_batch_size - running_bs
            return min(
                per_batch_limit,
                free_request_rows
                + bridge.count_row_reusing_requests(
                    self.waiting_queue, free_request_rows
                ),
            )

    def running_batch_admits_prefill(self) -> bool:
        """Whether the batch builder can admit a prefill beside the running batch.

        Upstream's builder drops finished requests from the running batch on
        every pass and clears its full flag when the batch shrank, so a full
        batch that still holds a finished request admits a prefill this pass.
        """
        running_batch = self.running_batch
        if not running_batch.batch_is_full:
            return True
        else:
            return any(req.finished() for req in running_batch.reqs)

    def is_prefill_expected(self) -> bool:
        running_batch = self.running_batch
        if self.is_mixed_chunk or self.dllm_config is not None:
            return False
        elif self._prefill_decode_interval_remaining > 0:  # noqa: leading-underscore
            return False
        elif self.chunked_req is not None:
            return True
        elif not self.waiting_queue:
            return False
        else:
            pass
        running_request_count = len(running_batch.reqs)
        allocatable_request_count = self.get_num_allocatable_reqs(
            running_request_count, running_batch=running_batch
        )
        is_batch_full = not self.running_batch_admits_prefill() and not (
            self.enable_priority_preemption
            or self.is_hybrid_swa
            or self.enable_hisparse
            or (
                running_batch.is_empty()
                and self.get_num_allocatable_reqs(0, running_batch=running_batch) > 0
            )
        )
        if is_batch_full:
            return False
        elif allocatable_request_count <= 0 and not self.enable_priority_preemption:
            return False
        elif (
            self.min_free_slots_delayer is not None
            and self.min_free_slots_delayer.should_delay(
                running_bs=running_request_count,
                num_allocatable_reqs=allocatable_request_count,
            )
        ):
            return False
        elif TEST_RETRACT and running_request_count > TEST_RETRACT_NO_PREFILL_BS:
            return False
        else:
            now_s = time.perf_counter()
            waiting = self.prefill_coalesce_waiting_requests(running_batch)
            return waiting is None or not self.prefill_coalesce_holds(waiting, now_s)

    def prefill_coalesce_waiting_requests(
        self, running_batch: ScheduleBatch | None
    ) -> list[Req] | None:
        if self.prefill_coalesce_requests <= 1 or self.chunked_req is not None:
            return None
        else:
            pass
        # note (ratish): admission drops finished rows before this check, so the step that emptied the batch still counts as decode: its requests return within a round trip and join the prefill.
        decode_just_ran = self.last_batch is not None and self.batch_is_decode(
            self.last_batch
        )
        decode_is_idle = not decode_just_ran and (
            running_batch is None or running_batch.is_empty()
        )
        if not self.prefill_coalesce_when_idle and decode_is_idle:
            return None
        else:
            pass
        if self.prefill_coalesce_requires_pending_builds:
            with self.request_admission_lock:
                build_work_pending = bool(
                    self.pending_request_builds
                    or self.pending_request_admissions
                    or self.backlogged_request_build_payloads
                )
            if not build_work_pending and not (
                self.prefill_coalesce_after_builds_during_decode and not decode_is_idle
            ):
                return None
            else:
                pass
        else:
            pass
        waiting = self.waiting_queue
        if not waiting or len(waiting) >= self.prefill_coalesce_requests:
            return None
        else:
            return waiting

    def prefill_coalesce_holds(self, waiting: list[Req], now_s: float) -> bool:
        enqueue_times_s = [
            getattr(
                req, "_coalesce_enqueue_t", None
            )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            for req in waiting
        ]
        oldest_enqueue_s = min(
            (enqueue_s for enqueue_s in enqueue_times_s if enqueue_s is not None),
            default=now_s,
        )
        return now_s - oldest_enqueue_s < self.prefill_coalesce_wait_s

    def get_prefill_adder_class(self) -> type[PrefillAdder]:
        if self.session_bridge is not None:
            return StateSlotSessionPrefillAdder
        else:
            base = _Upstream.get_prefill_adder_class(self)
            if base is PrefillAdder:
                return StateSlotPrefillAdder
            else:
                return base

    def state_slot_prefill_plan(self, running_batch: ScheduleBatch) -> NextBatchPlan:
        return run_state_slot_prefill_plan(self, running_batch)

    def recover_from_state_slot_prefill_failure(
        self,
        error: Exception,
        *,
        launched_before: set[int],
        chunked_before: set[int],
        waiting_order: dict[int, int],
    ) -> None:
        recover_state_slot_prefill_failure(
            self,
            error,
            launched_before=launched_before,
            chunked_before=chunked_before,
            waiting_order=waiting_order,
        )

    def get_new_batch_prefill(self, running_batch: ScheduleBatch) -> NextBatchPlan:
        if not self.enable_plain_fallback:
            return self.get_coalesced_batch_prefill(running_batch)
        else:
            with self.request_admission_lock:
                path_queue = IndexedReqList(
                    ListKind.WAITING,
                    abort=self._abort_waiting,  # noqa: leading-underscore  # upstream scheduler contract
                )
                move(
                    [
                        request
                        for request in self.waiting_queue
                        if request.omni_data.decode_path == self.decode_path
                    ],
                    path_queue,
                )
                waiting_queue, self.waiting_queue = self.waiting_queue, path_queue
                try:
                    return self.get_coalesced_batch_prefill(running_batch)
                finally:
                    self.waiting_queue = waiting_queue
                    move(list(path_queue), waiting_queue)

    def get_coalesced_batch_prefill(
        self, running_batch: ScheduleBatch
    ) -> NextBatchPlan:
        # Note: (maydomine) batch prefill admissions to amortize the fixed step
        # cost; the oldest-request deadline survives partial admission and aborts.
        #
        # Upstream passes running_batch in and expects a NextBatchPlan back,
        # so the coalesce hold-off returns an empty plan rather than None.
        waiting = self.prefill_coalesce_waiting_requests(running_batch)
        if waiting is None:
            return self.align_mixed_prefill_plan(
                run_state_slot_prefill_plan(self, running_batch)
            )
        else:
            pass
        now = time.perf_counter()
        for req in waiting:
            enqueue_s = getattr(
                req, "_coalesce_enqueue_t", None
            )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            if enqueue_s is None:
                req._coalesce_enqueue_t = now  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            else:
                pass
        if self.prefill_coalesce_holds(waiting, now):
            return NextBatchPlan(batch_to_run=None, running_batch=running_batch)
        else:
            if self.async_prefill and self.is_prefill_expected():
                self.admit_imminent_request_builds()
            else:
                pass
            return self.align_mixed_prefill_plan(
                run_state_slot_prefill_plan(self, running_batch)
            )

    def align_mixed_prefill_plan(self, plan: NextBatchPlan) -> NextBatchPlan:
        """Mark the decode rows a whole-prompt prefill took in as encoder-cached, and count their step."""
        batch = plan.batch_to_run
        if self.mixed_prefill_decode and batch is not None and batch.decoding_reqs:
            align_mixed_encoder_cached(batch)
            # note (XXXXRT666): upstream lowers the running requests' KV reservation once per decode-only step; uncounted, a steady arrival of prefills keeps it high and holds requests in the queue of a small pool.
            self.new_token_ratio_tracker.decay_step()
            if not self.mixed_prefill_decode_logged:
                self.mixed_prefill_decode_logged = True
                logger.info("OmniScheduler ran a mixed prefill and decode batch")
            else:
                pass
        else:
            pass
        return plan

    def admit_imminent_request_builds(self) -> None:
        """Give a releasing prefill the builds that finish within the wait bound.

        Waiting here, once per released prefill, replaces a wait on every loop
        iteration that submitted a build, which kept the scheduler asleep while
        decode had GPU work queued.
        """
        if not self.waiting_queue:
            return
        else:
            pass
        with self.request_admission_lock:
            build_futures = [
                pending[2]
                for pending in self.pending_request_builds.values()
                if not pending[2].done()
            ]
        if build_futures and self.request_build_admission_wait_s > 0:
            wait_futures(
                build_futures,
                timeout=self.request_build_admission_wait_s,
                return_when=FIRST_COMPLETED,
            )
        else:
            pass
        self.drain_request_build_results()
        self.drain_request_admission_results()

    def run_batch(self, batch, pp_proxy_tensors=None):
        try:
            return self._run_batch(batch, pp_proxy_tensors)
        except Exception as exc:
            if self.enable_overlap:
                # note (YzXiao): a partial launch can leave pending rounds using this batch's KV slots.
                raise
            else:
                self.handle_batch_failure(batch, exc)
                return _FAILED_BATCH_RESULT

    def process_batch_result(self, batch, result) -> None:
        if self.enable_overlap and batch.forward_mode.is_extend():
            result.copy_done.synchronize()
            self.emit_prefill_end_for_batch(batch)
        else:
            pass
        if (
            self.draft_worker is not None
            and batch.return_logprob
            and batch.forward_mode.is_decode()
        ):
            self.hold_verify_token_logprobs(batch, result)
        else:
            pass
        _Upstream.process_batch_result(self, batch, result)
        # note (Richard Wang): cache prompt before blocking tail inserts
        for req in batch.reqs:
            if req.output_ids and getattr(
                req, "_omni_prompt_only_radix", False
            ):  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
                req.skip_radix_cache_insert = True
            else:
                pass

    def _run_batch(self, batch, pp_proxy_tensors=None):
        """Run a batch through the model runner.

        The custom model runner (for example ThinkerModelRunner or a
        model-specific talker runner)
        accepts a SchedulerOutput wrapper and returns a
        ModelRunnerOutput.  The upstream process_batch_result expects
        a GenerationBatchResult.  We bridge the two formats here.
        """
        del pp_proxy_tensors
        self.emit_prefill_start_for_batch(batch)
        launch = self._on_step_launch(
            batch
        )  # noqa: leading-underscore  # upstream scheduler contract
        try:
            if not batch.spec_algorithm.is_none():
                result = self.run_speculative_batch(batch)
                if not self.enable_overlap:
                    self.emit_prefill_end_for_batch(batch)
                else:
                    pass
            else:
                sched_output = self.build_sched_output(batch)
                mr_output = self.model_runner.execute(sched_output)
                self.emit_prefill_end_for_batch(batch)
                self.emit_stream_output(sched_output, mr_output)
                result = self.make_batch_result(mr_output)
        except Exception:
            # note (ratish): a failed step never reaches result processing, where its launch is counted off.
            batch.drop_inflight_step()
            raise
        result.forward_launch = launch
        return result

    def hold_verify_token_logprobs(
        self, batch: ScheduleBatch, result: GenerationBatchResult
    ) -> None:
        """Give each logprob request its verify row before upstream commits, streams and may finish it."""
        result.copy_done.synchronize()
        verify_rows = result.logits_output.next_token_logprobs.tolist()
        for request, verify_row in zip(batch.reqs, verify_rows, strict=True):
            request_data = request.omni_data
            # note (wilsonzheng0327): upstream skips a finished or retracted row under
            # overlap, so a held row would land on the request's next emission.
            if (
                request_data is not None
                and request_data.return_logprob
                and not request.finished()
                and not request.is_retracted
            ):
                request_data.verify_token_logprobs = verify_row
            else:
                pass

    def run_speculative_batch(self, batch: ScheduleBatch) -> GenerationBatchResult:
        """Submit a draft/verify round; stream_output emits the committed tokens."""
        is_prefill = batch.forward_mode.is_extend()
        if is_prefill:
            # note (wilsonzheng0327): a re-prefilled request samples its next token
            # here, and speculative decode never cumulates penalty history.
            self.model_runner.restore_output_penalty_history(batch)
        else:
            # note (wilsonzheng0327): requests keep Req.return_logprob off, which would
            # rescore the prompt and skip the prefix cache, so the batch asks the draft
            # worker for the verified tokens' logprobs itself. The runner's sampler
            # still records each prefill token's.
            batch.return_logprob = any(
                request.omni_data is not None and request.omni_data.return_logprob
                for request in batch.reqs
            )
            if batch.return_logprob:
                batch.top_logprobs_nums = [0] * len(batch.reqs)
                batch.token_ids_logprobs = [None] * len(batch.reqs)
            else:
                pass
        if self.enable_overlap:
            self.future_map.resolve_seq_lens_cpu(batch)
            if (
                self._confidence_budget_prepare is not None
            ):  # noqa: leading-underscore  # native scheduler contract
                self._confidence_budget_prepare(
                    batch, self.future_map
                )  # noqa: leading-underscore  # native scheduler contract
            else:
                pass
            with self.forward_stream_ctx:
                self.forward_stream.wait_stream(self.schedule_stream)
                resolve_forward_inputs(batch, self.future_map)
                self.publish_verify_requests(batch)
                with _Upstream._forward_isolation(
                    self, batch, overlap=True
                ):  # noqa: leading-underscore  # native scheduler contract
                    future_indices = batch.req_pool_indices
                    result = self.draft_worker.forward_batch_generation(
                        batch,
                        on_publish=partial(self.future_map.publish, future_indices),
                    )
                    if result.extra_keep_alive_refs:
                        self.batch_record_buf[self.batch_record_ct].extend(
                            result.extra_keep_alive_refs
                        )
                    else:
                        pass
                self.model_runner.after_speculative_step(
                    batch,
                    is_prefill=is_prefill,
                    num_draft_tokens=self.draft_worker.speculative_num_draft_tokens,
                    verify_layout=(
                        batch.spec_info.ragged_verify_layout
                        if isinstance(batch.spec_info, DFlashVerifyInput)
                        else None
                    ),
                )
                self.model_runner.record_speculative_output(
                    batch, result, is_prefill=is_prefill
                )
                result.copy_done = self.device_module.Event()
                _Upstream._relay_forward_payload(
                    self, batch, future_indices, result
                )  # noqa: leading-underscore  # native scheduler contract
                _Upstream._copy_result_to_cpu(
                    self, result, batch
                )  # noqa: leading-underscore  # native scheduler contract
            batch.input_ids = None
            batch.spec_info = result.next_draft_input
            batch.spec_info.future_dsa_topk_indices_available = (
                batch.spec_info.dsa_topk_indices is not None
            )
            batch.spec_info.future_indices = future_indices
            return result
        else:
            pass
        resolve_forward_inputs(batch, self.future_map)
        self.publish_verify_requests(batch)
        with _Upstream._forward_isolation(  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            self, batch, overlap=False
        ):
            result = self.draft_worker.forward_batch_generation(batch)
        self.model_runner.after_speculative_step(
            batch,
            is_prefill=is_prefill,
            num_draft_tokens=self.draft_worker.speculative_num_draft_tokens,
            # note (0xtoward): the worker leaves its verify input on the batch; a compact verify's layout rides on it.
            verify_layout=(
                batch.spec_info.ragged_verify_layout
                if isinstance(batch.spec_info, DFlashVerifyInput)
                else None
            ),
        )
        self.model_runner.record_speculative_output(
            batch, result, is_prefill=is_prefill
        )
        batch.spec_info = result.next_draft_input
        new_sequence_lengths = result.new_seq_lens
        if (
            new_sequence_lengths is not None
            and new_sequence_lengths is not batch.seq_lens
        ):
            # note (0xtoward): the worker may hand out a view of a buffer that its
            # next verify rewrites mid-step (sglang#42465), so the batch keeps a copy.
            batch.seq_lens = new_sequence_lengths.clone()
            if batch.seq_lens_cpu is not None:
                batch.seq_lens_cpu = batch.seq_lens.to("cpu")
                batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            else:
                pass
        else:
            pass
        batch.input_ids = None
        self.update_cache_from_scheduler(batch, result)
        result.copy_done = torch.get_device_module(self.device).Event()
        result.copy_to_cpu(
            return_logprob=batch.return_logprob,
            return_hidden_states=batch.return_hidden_states,
        )
        return result

    def publish_verify_requests(self, batch: ScheduleBatch) -> None:
        """Hand this step's verify its requests in row order, when the runner hooks, penalizes or masks verify rows; an earlier step's list would otherwise penalize or mask this step's rows."""
        self.tp_worker.speculative_target_worker.verify_requests = (
            self.build_sched_output(batch).requests
            if self.model_runner.speculative_verify_takes_logits_hooks
            or self.model_runner.speculative_penalized_rows(batch.reqs)
            or self.model_runner.speculative_masks_min_p_of(batch.reqs)
            else []
        )

    def build_sched_output(self, batch):
        """Wrap a ScheduleBatch into the SchedulerOutput the model runner
        expects. Shared by the sync and async (launch) paths."""
        sched_reqs = [
            SchedulerRequest(
                request_id=req.rid, data=req.omni_data
            )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            for req in batch.reqs
        ]
        return SchedulerOutput(requests=sched_reqs, batch_data=batch)

    def emit_stream_output(
        self,
        sched_output: SchedulerOutput,
        mr_output: ModelRunnerOutput,
        skip_rids: Iterable[str] = (),
    ) -> None:
        """Emit per-request stream chunks from a ModelRunnerOutput. Shared by
        the sync and async (resolve) paths. skip_rids suppresses emission
        for requests already finished in an earlier step (the lookahead
        overrun) — emitting their extra chunk would corrupt the downstream
        vocoder's delayed-code stream. Aborted requests are suppressed for the
        same reason: an abort landing mid-step must not ship one more chunk."""
        bridge = self.session_bridge
        if self.stream_output_builder is None and bridge is None:
            return
        else:
            pass
        step_messages: list[OutgoingMessage] = []
        # note (ratish): a prompt chunk before the last one samples a token the request discards.
        chunked_request = sched_output.chunked_request
        for sched_req in sched_output.requests:
            rid = sched_req.request_id
            if (
                rid in skip_rids
                or rid in self.aborted_request_ids
                or sched_req.data.req is chunked_request
                or getattr(sched_req.data, "is_companion_row", False)
            ):
                continue
            else:
                pass
            req_output = mr_output.outputs[rid]
            session_unit = self.active_session_unit(rid)
            try:
                if (
                    session_unit is not None
                    and _get_active_stage() == session_unit.stages[-1]
                ):
                    assert bridge is not None
                    messages = bridge.stream_messages(rid, sched_req.data, req_output)
                elif self.stream_output_builder is not None:
                    messages = self.stream_output_builder(
                        rid, sched_req.data, req_output
                    )
                elif (
                    session_unit is not None
                    and len(session_unit.stages) > 1
                    and not session_unit.is_continuation
                ):
                    assert bridge is not None
                    early_result = bridge.adapter.early_result(
                        session_unit.session_identity, sched_req.data
                    )
                    if early_result is not None:
                        session_unit.is_continuation = True
                        step_messages.append(
                            OutgoingMessage(
                                request_id=rid, type="result", data=early_result
                            )
                        )
                    else:
                        pass
                    continue
                else:
                    continue
                messages = list(messages)
            except Exception as error:
                logger.exception(
                    f"OmniScheduler stream output failed for request {rid}"
                )
                self.emit_request_error(rid, error)
                self.emit_model_path_end_once(rid, status="error")
                self.abort(rid)
            else:
                self.stage_stream_messages(rid, messages, step_messages)
        put_messages(self.outbox, step_messages)

    def stage_stream_messages(
        self,
        request_id: str,
        messages: Iterable[OutgoingMessage],
        staged: list[OutgoingMessage],
    ) -> None:
        staged_count = len(staged)
        staged.extend(messages)
        if len(staged) > staged_count and request_id not in self.first_emit_done:
            self.first_emit_done.add(request_id)
            _emit_event(
                request_id=request_id,
                stage=None,
                event_name="scheduler_first_emit",
            )
        else:
            pass

    def put_stream_messages(
        self, request_id: str, messages: Iterable[OutgoingMessage]
    ) -> None:
        staged: list[OutgoingMessage] = []
        self.stage_stream_messages(request_id, messages, staged)
        put_messages(self.outbox, staged)

    def flush_stream_output(self, request_id: str, req_data: ARRequestData) -> None:
        session_unit = self.active_session_unit(request_id)
        if session_unit is not None and _get_active_stage() == session_unit.stages[-1]:
            bridge = self.session_bridge
            assert bridge is not None
            self.put_stream_messages(
                request_id,
                bridge.stream_messages(request_id, req_data, should_flush=True),
            )
        elif self.stream_output_builder is None:
            return
        else:
            flush = getattr(self.stream_output_builder, "flush", None)
            if flush is None:
                return
            else:
                self.put_stream_messages(request_id, flush(request_id, req_data))

    @staticmethod
    def make_batch_result(mr_output: ModelRunnerOutput) -> GenerationBatchResult:
        # process_batch_result reads reporting tokens. The next-forward GPU
        # token rail is independently published through FutureMap.
        # Note (wenyao): reuse the runner-staged pinned host copy so the mixin's
        # .tolist() is host-only. The GPU FutureMap relay independently drives
        # the next-forward input chain under the upstream execution contract.
        next_token_ids = mr_output.next_token_ids
        if mr_output.host_token_ids is not None:
            next_token_ids = mr_output.host_token_ids
        else:
            pass
        return GenerationBatchResult(
            # note (Junnan Li): Result processing expects a logits container.
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=next_token_ids,
            can_run_cuda_graph=mr_output.can_run_cuda_graph,
        )

    def run_batch_launch(self, batch):
        """Async: build SchedulerOutput and launch the decode step on the GPU
        (forward + sample, then post_decode_launch publishes the resolve
        payload), without waiting. Returns (sched_output, pending_step); the
        caller holds the pending step (launch-first keeps two steps in flight)."""
        self.emit_prefill_start_for_batch(batch)
        # note (ratish): a static pool's launch record is None, so the lookahead
        # result carries none.
        self._on_step_launch(
            batch
        )  # noqa: leading-underscore  # upstream scheduler contract
        try:
            sched_output = self.build_sched_output(batch)
            pending_step = self.model_runner.execute_launch(sched_output)
        except Exception:
            batch.drop_inflight_step()
            raise
        if batch.forward_mode.is_extend():
            self.emit_launched_stream_output(sched_output)
        else:
            pass
        return sched_output, pending_step

    def emit_launched_stream_output(self, sched_output: SchedulerOutput) -> None:
        requests = self.model_runner.requests_streaming_at_launch(sched_output)
        if requests:
            self.emit_stream_output(
                SchedulerOutput(requests=requests, batch_data=sched_output.batch_data),
                ModelRunnerOutput(
                    outputs={
                        request.request_id: RequestOutput(request_id=request.request_id)
                        for request in requests
                    }
                ),
            )
        else:
            pass

    def run_batch_resolve(self, batch, sched_output, pending_step, skip_rids=()):
        """Async: resolve the given launched step (wait event, host collect),
        emit its stream chunks (except overrun reqs in skip_rids), and
        return its GenerationBatchResult.

        next_token_ids comes from the resolved step's own batch_result; the
        live batch carries no token side channel under the upstream FutureMap
        contract.
        """
        mr_output = self.model_runner.execute_resolve(pending_step)
        if mr_output is None:
            return _FAILED_BATCH_RESULT
        else:
            pass
        self.emit_stream_output(sched_output, mr_output, skip_rids=skip_rids)
        return self.make_batch_result(mr_output)

    def handle_batch_failure(self, batch: ScheduleBatch, error: Exception) -> None:
        reqs = list(batch.reqs)
        request_ids = [req.rid for req in reqs]
        logger.exception("OmniScheduler batch failed for requests=%s", request_ids)
        # note (Richard Wang): free possibly unwritten KV uncached, never on a listener thread
        for req in reqs:
            req.skip_radix_cache_insert = True
            req._omni_terminal_claimed = True  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            # note (Richard Wang): session cancel needs this, and abort skips it once claimed
            if req.to_finish is None and not req.finished():
                req.to_finish = FINISH_ABORT()
            else:
                pass
        for req in reqs:
            self.emit_request_error(req.rid, error)
            self.emit_model_path_end_once(req.rid, status="error")
            self.abort(req.rid, defer_running_cleanup=False)

    def emit_prefill_start_for_batch(self, batch: ScheduleBatch) -> None:
        """Emit once when a request's first executable batch is selected."""
        metadata = {
            "is_prefill_only": bool(batch.is_prefill_only),
            "is_extend_in_batch": bool(batch.is_extend_in_batch),
        }
        for req in batch.reqs:
            rid = req.rid
            if rid in self.prefill_start_done:
                continue
            else:
                pass
            self.prefill_start_done.add(rid)
            _emit_model_path_start(rid)
            _emit_event(
                request_id=rid,
                stage=None,
                event_name="scheduler_prefill_start",
                metadata=metadata,
            )

    def emit_prefill_end_for_batch(self, batch: ScheduleBatch) -> None:
        """Emit once after a request's first executed batch returns.

        Paired with scheduler_prefill_start this frames the request's
        first model forward — for multimodal models that is encoder plus
        prefill — for streaming and non-streaming requests alike. The
        metadata carries the realized batch size (issue #1324 Q-PR2).
        """
        # note (luojiaxuan): steady-state decode reaches here after every
        # step. _prefill_end_done only ever holds rids present in
        # _prefill_start_done and both are discarded together, so equal sizes
        # mean every started request already emitted -- skip before building
        # metadata or scanning the batch.
        if len(self.prefill_end_done) == len(self.prefill_start_done):
            return
        else:
            pass
        metadata = {
            "batch_size": len(batch.reqs),
            "is_extend_in_batch": bool(batch.is_extend_in_batch),
        }
        for req in batch.reqs:
            rid = req.rid
            if rid in self.prefill_end_done or rid not in self.prefill_start_done:
                continue
            else:
                pass
            self.prefill_end_done.add(rid)
            _emit_event(
                request_id=rid,
                stage=None,
                event_name="scheduler_prefill_end",
                metadata=metadata,
            )

    def emit_model_path_end_once(self, request_id: str, *, status: str) -> None:
        if request_id not in self.prefill_start_done:
            return
        else:
            pass
        self.prefill_start_done.discard(request_id)
        _emit_model_path_end(request_id, status=status)

    def emit_remaining_model_path_ends(self, *, status: str) -> None:
        for request_id in tuple(self.prefill_start_done):
            self.emit_model_path_end_once(request_id, status=status)

    def stream_output(self, reqs, return_logprob=False, skip_req=None):
        """Intercept finished requests and emit to outbox.

        Upstream calls this after process_batch_result to send results
        to the detokenizer via ZMQ.  We capture finished requests here
        and put them in the outbox so Stage can route them downstream.
        Under speculative decoding each request's newly committed tokens are
        emitted here, ahead of its flush and terminal result.
        """
        for req in reqs:
            if skip_req is not None and req is skip_req:
                continue
            else:
                pass
            if not req.finished():
                if self.draft_worker is not None:
                    # note (wilsonzheng0327): emission holds the lock abort takes, so an
                    # abort from the listener thread lands before or after these tokens.
                    with self.request_admission_lock:
                        request_data = (
                            None
                            if isinstance(req.finished_reason, FINISH_ABORT)
                            or req.rid in self.aborted_request_ids
                            or req._omni_terminal_claimed  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
                            else req.omni_data
                        )
                        if request_data is not None and (
                            not self.enable_plain_fallback
                            or request_data.decode_path == "spec"
                        ):
                            try:
                                self.emit_speculative_tokens(req, request_data)
                            except Exception as exc:
                                # note (wilsonzheng0327): fail only this request; it
                                # finishes next step and is cleaned up as an abort.
                                logger.exception(
                                    f"OmniScheduler speculative token emission failed "
                                    f"for request {req.rid}"
                                )
                                req.to_finish = FINISH_ABORT()
                                self.emit_request_error(req.rid, exc)
                        else:
                            pass
                else:
                    pass
                continue
            else:
                pass

            rid = req.rid
            data = None
            with self.request_admission_lock:
                is_aborted = isinstance(req.finished_reason, FINISH_ABORT) or (
                    rid in self.aborted_request_ids
                )
                if not is_aborted:
                    if (
                        req._omni_terminal_claimed
                    ):  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
                        continue
                    else:
                        pass
                    data = (
                        req.omni_data
                    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
                    if data is None:
                        logger.error(
                            f"OmniScheduler: terminal request {rid!r} has no "
                            "request data; dropping a stale terminal alias"
                        )
                        self.close_completed_request(req)
                        continue
                    else:
                        pass
                    # Abort may run from the stage listener thread. Claiming the
                    # terminal request under the shared lock makes normal
                    # terminalization its sole cleanup owner without hiding
                    # request data from stream ingress before cleanup finishes.
                    req._omni_terminal_claimed = True  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
                else:
                    pass

            if not is_aborted and getattr(data, "is_companion_row", False):
                # The request this row served carries the result.
                self.close_completed_request(req)
                continue
            else:
                pass

            if is_aborted:
                # note (Gaokai): an abort landing mid-step finishes here via
                # FINISH_ABORT; run the cleanup abort() deferred (callbacks are
                # idempotent) and drop the stale terminal result so it cannot
                # resurrect the request downstream.
                abort_error = getattr(req, "omni_abort_error", None)
                self.run_abort_callback(rid)
                self.first_emit_done.discard(rid)
                if abort_error is not None:
                    # note (MayDomine): a beam spawn aborted for missing state
                    # slots records its error here; report it so the caller
                    # does not wait forever for a terminal result.
                    self.emit_model_path_end_once(rid, status="error")
                    self.emit_request_error(rid, abort_error)
                else:
                    self.emit_model_path_end_once(rid, status="aborted")
                detach_request_data(req)
                continue
            else:
                pass

            result = None
            terminal_error = None
            # note (bianyutong): Read before the close below drops the unit, so a draft's terminal error stays inside like its other errors.
            session_unit = self.active_session_unit(rid)
            try:
                if self.draft_worker is not None and (
                    not self.enable_plain_fallback or data.decode_path == "spec"
                ):
                    self.emit_speculative_tokens(req, data)
                else:
                    pass
                # Drain runner stream buffers before the terminal payload; both
                # use this outbox, so remaining chunks stay ahead of stream done.
                finished_reason = req.finished_reason
                data.finish_reason = (
                    finished_reason.to_json().get("type")
                    if finished_reason is not None
                    else None
                )
                model_runner = self.model_runner
                if model_runner is not None:
                    model_runner.on_request_finished(rid, data)
                else:
                    pass
                if req.beam_group is not None:
                    # A beam leader's own output ids are length placeholders; its group holds the N-best.
                    data.beam_hypotheses = beam_hypotheses(req.beam_group)
                    data.output_ids = list(data.beam_hypotheses[0].token_ids)
                else:
                    data.output_ids = list(
                        req.output_ids
                        if self.draft_worker is None
                        or (self.enable_plain_fallback and data.decode_path == "plain")
                        else req.output_ids_through_stop
                    )
                data.weight_version = get_serving().weight_version
                if self.draft_worker is not None and req.spec_verify_ct > 0:
                    # note (detemmienation): every verify commits the bonus token, so the accept length counts it while the accept rate does not.
                    spec_tokens_details = SpecTokensDetailsDict(
                        spec_accept_length=len(req.output_ids_through_stop)
                        / req.spec_verify_ct,
                        spec_num_correct_drafts=req.spec_num_correct_drafts,
                        spec_verify_ct=req.spec_verify_ct,
                        spec_correct_drafts_histogram=list(
                            req.spec_correct_drafts_histogram
                        ),
                    )
                    num_proposed_drafts = req.spec_verify_ct * (
                        self.draft_worker.speculative_num_draft_tokens - 1
                    )
                    if get_spec().speculative_adaptive:
                        # note (detemmienation): adaptive widths change between verifies, so the final width cannot count the proposals and the rate is omitted.
                        pass
                    elif num_proposed_drafts > 0:
                        spec_tokens_details["spec_accept_rate"] = (
                            req.spec_num_correct_drafts / num_proposed_drafts
                        )
                        spec_tokens_details["spec_num_proposed_drafts"] = (
                            num_proposed_drafts
                        )
                    else:
                        pass
                    data.spec_tokens_details = spec_tokens_details
                else:
                    pass
                self.flush_stream_output(rid, data)
                if session_unit is None:
                    result = self.result_adapter(data)
                else:
                    bridge = self.session_bridge
                    assert bridge is not None
                    if session_unit.is_continuation:
                        bridge.adapter.finish_continuation(data)
                    else:
                        result = bridge.result(session_unit, data)
            except Exception as exc:
                terminal_error = exc
                logger.exception(
                    "OmniScheduler terminal output handling failed for request %s",
                    rid,
                )
            finally:
                callback_error = self.run_request_finished_callback(rid)
                if terminal_error is None:
                    terminal_error = callback_error
                else:
                    pass
                # note (zhumengzhiren): Transfer the open trace before decode cleanup drops the prefill bookkeeping.
                if terminal_error is None and isinstance(result, DeferredResult):
                    try:
                        if not self.is_entry_rank or not self.reserve_request_result(
                            rid, result.buffer_bytes
                        ):
                            result = None
                        else:
                            pass
                    except QueueFullError as exc:
                        terminal_error = exc
                else:
                    pass
                if terminal_error is not None:
                    self.emit_model_path_end_once(rid, status="error")
                    self.emit_request_error(rid, terminal_error)
                elif not isinstance(result, DeferredResult):
                    self.emit_model_path_end_once(rid, status="success")
                else:
                    pass
                abort_cleanup_needed = self.close_completed_request(req)
                data.prefill_input_embeds = None
                data.decode_input_embeds = None

            if abort_cleanup_needed:
                self.run_abort_callback(rid)
            else:
                pass

            if terminal_error is not None:
                self.first_emit_done.discard(rid)
                continue
            else:
                pass

            self.first_emit_done.discard(rid)
            if isinstance(result, DeferredResult):
                self.defer_request_result(rid, result)
            elif result is not None:
                self.emit_request_result(rid, result)
            else:
                pass

    def reserve_request_result(self, request_id: str, buffer_bytes: int) -> bool:
        """Claim the trace and a bounded share of host memory before replay."""
        with self.request_admission_lock:
            if (
                not self.running
                or request_id in self.aborted_request_ids
                or (
                    self.queued_result_aborts
                    and request_id in self.queued_result_aborts
                )
            ):
                self.emit_model_path_end_once(request_id, status="aborted")
                return False
            elif self.pending_results is None:
                self.pending_results = {}
            else:
                pass
            pending = self.pending_results
            reserved = sum(job.buffer_bytes for job in pending.values())
            if (
                len(pending) >= self.max_running_requests
                or request_id in pending
                or reserved + buffer_bytes > self.max_pending_result_bytes
            ):
                raise QueueFullError()
            else:
                pending[request_id] = PendingResult(
                    request_id,
                    buffer_bytes,
                    traced=request_id in self.prefill_start_done,
                    stage=_get_active_stage(),
                )
                self.prefill_start_done.discard(request_id)
                return True

    def defer_request_result(self, request_id: str, result: DeferredResult) -> None:
        try:
            with self.shutdown_lock:
                if self.result_executor is None:
                    self.result_executor = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="omni-result"
                    )
                else:
                    pass
                executor = self.result_executor
            with self.request_admission_lock:
                assert self.pending_results is not None
                cancelled = (
                    not self.running or self.pending_results[request_id].cancelled
                )
            if cancelled:
                self.complete_request_result(request_id, None)
                return
            else:
                prepared = result.prepare()
            try:
                executor.submit(self.finish_request_result, request_id, prepared)
            except Exception:
                prepared.wait_for_copy()
                raise
        except Exception as error:
            logger.exception(f"Deferred preparation failed for request {request_id}")
            self.complete_request_result(
                request_id,
                OutgoingMessage(
                    request_id=request_id, type="error", data=error.with_traceback(None)
                ),
            )

    def finish_request_result(self, request_id: str, prepared: PreparedResult) -> None:
        try:
            # note (zhumengzhiren): An abort can arrive during the copy. Keep the reservation until the buffer is safe to release.
            prepared.wait_for_copy()
            with self.request_admission_lock:
                assert self.pending_results is not None
                cancelled = (
                    not self.running or self.pending_results[request_id].cancelled
                )
            if cancelled:
                message = None
            else:
                message = OutgoingMessage(
                    request_id=request_id, type="result", data=prepared.finish()
                )
        except Exception as error:
            logger.exception(f"Deferred result failed for request {request_id}")
            message = OutgoingMessage(
                request_id=request_id, type="error", data=error.with_traceback(None)
            )
        self.complete_request_result(request_id, message)

    def complete_request_result(
        self, request_id: str, message: OutgoingMessage | None
    ) -> None:
        with self.request_admission_lock:
            assert self.pending_results is not None
            job = self.pending_results.pop(request_id)
            if job.cancelled or not self.running or message is None:
                job.cancel()
            else:
                job.end_trace("error" if message.type == "error" else "success")
                self.outbox.put(message)

    def emit_request_result(self, request_id: str, result: StagePayload) -> None:
        self.outbox.put(
            OutgoingMessage(request_id=request_id, type="result", data=result)
        )

    def emit_speculative_tokens(
        self, request: Req, request_data: SGLangARRequestData
    ) -> None:
        """Hand a request's newly committed tokens to the runner and stream builder."""
        request_id = request.rid
        committed_ids = request.output_ids_through_stop
        new_token_ids = [
            int(token_id)
            for token_id in committed_ids[request_data.emitted_token_count :]
        ]
        if not new_token_ids:
            return
        else:
            pass
        request_data.emitted_token_count = len(committed_ids)
        request_data.generation_steps += len(new_token_ids)
        verify_logprobs = request_data.verify_token_logprobs
        request_data.verify_token_logprobs = []
        # A prefill's token has no verify row: the runner's sampler logged its logprob.
        if verify_logprobs:
            assert len(new_token_ids) <= len(verify_logprobs), (
                f"{len(new_token_ids)} committed tokens but "
                f"{len(verify_logprobs)} verify logprobs"
            )
            request_data.output_token_logprobs.extend(
                [logprob, token_id]
                for logprob, token_id in zip(verify_logprobs, new_token_ids)
            )
        else:
            pass
        scheduler_request = SchedulerRequest(request_id=request_id, data=request_data)
        self.model_runner.on_speculative_tokens(scheduler_request, new_token_ids)
        stream_output_builder = self.stream_output_builder
        bridge = self.session_bridge
        session_unit = self.active_session_unit(request_id)
        is_session_output = (
            session_unit is not None and _get_active_stage() == session_unit.stages[-1]
        )
        if stream_output_builder is None and not is_session_output:
            return
        else:
            pass
        messages: list[OutgoingMessage] = []
        for token_id in new_token_ids:
            output = RequestOutput(request_id=request_id, data=token_id)
            if is_session_output:
                assert bridge is not None
                messages.extend(
                    bridge.stream_messages(request_id, request_data, output)
                )
            else:
                messages.extend(
                    stream_output_builder(
                        request_id,
                        request_data,
                        output,
                    )
                )
        self.put_stream_messages(request_id, messages)

    def on_stream_chunk(self, request_id: str, chunk: StreamItem) -> None:
        if request_id in self.completed_request_ids:
            return
        else:
            pass
        req_data = self.find_request_data(request_id)
        if req_data is not None:
            self.append_stream_chunk(req_data, chunk)
            return
        else:
            pass
        self.reserve_pending_stream_request(request_id)
        ingress = self.pending_stream_ingress.setdefault(
            request_id, PendingStreamIngress()
        )
        chunk_bytes = measure_stream_item_bytes(chunk)
        ingress.chunks.append(chunk)
        ingress.host_bytes += chunk_bytes.host_bytes
        ingress.device_bytes += chunk_bytes.device_bytes
        self.get_pending_stream_budget().record(request_id, chunk_bytes)
        if not self.enforce_pending_stream_byte_budget(request_id):
            return
        else:
            pass
        if (
            request_id in self.deferred_request_payloads
            and self.should_recheck_deferred_request_on_stream_chunk(request_id, chunk)
        ):
            self.dirty_deferred_request_ids.add(request_id)
        else:
            pass

    def on_stream_done(self, request_id: str) -> None:
        if request_id in self.completed_request_ids:
            return
        else:
            pass
        req_data = self.find_request_data(request_id)
        if req_data is not None:
            self.mark_stream_done(req_data)
            return
        else:
            pass
        self.reserve_pending_stream_request(request_id)
        self.pending_stream_ingress.setdefault(
            request_id, PendingStreamIngress()
        ).done = True
        if request_id in self.deferred_request_payloads:
            self.dirty_deferred_request_ids.add(request_id)
        else:
            pass

    def warm_up_serving_thread(self) -> None:
        pass

    def start(self) -> None:
        with self.shutdown_lock:
            if self.stop_requested:
                return
            else:
                self.scheduler_thread_id = threading.get_ident()
                self.running = True
        model_path_status = "error"
        try:
            if self.enable_overlap:
                if self.model_runner is None:
                    raise RuntimeError(
                        "Bind the model runner before starting the scheduler"
                    )
                else:
                    pass
                self.device_module.set_device(self.gpu_id)
                self.device_module.synchronize(self.gpu_id)
                if self.copy_stream.cuda_stream == self.forward_stream.cuda_stream:
                    self.copy_stream = allocate_distinct_stream(
                        self.device_module, (self.forward_stream,)
                    )
                    self.copy_stream_ctx = self.device_module.stream(self.copy_stream)
                else:
                    pass
                stream_priority = (
                    self.device_module.Stream.priority_range()[1]
                    if self.should_run_top_priority_stream
                    else 0
                )
                for _ in range(MAX_STREAM_ALLOCATION_ATTEMPTS):
                    self.schedule_stream = self.device_module.Stream(
                        priority=stream_priority
                    )
                    if self.schedule_stream.cuda_stream not in (
                        self.forward_stream.cuda_stream,
                        self.copy_stream.cuda_stream,
                    ):
                        break
                    else:
                        pass
                else:
                    raise RuntimeError("Unable to allocate a distinct schedule stream")
                loop_stream_context = self.device_module.stream(self.schedule_stream)
            elif self.should_run_top_priority_stream:
                loop_stream = self.device_module.Stream(
                    priority=self.device_module.Stream.priority_range()[1]
                )
                # note (ratish): a new stream does not wait for the default stream, so
                # the loop's stream waits once for the work it holds.
                loop_stream.wait_stream(self.device_module.current_stream())
                loop_stream_context: contextlib.AbstractContextManager[None] = (
                    self.device_module.stream(loop_stream)
                )
            else:
                loop_stream_context = contextlib.nullcontext()
            with loop_stream_context, keep_flag_values():
                if self.enable_async_decode or self.enable_overlap:
                    self.event_loop_async_decode()
                else:
                    self.event_loop_normal()
                if self.enable_overlap:
                    self.resolve_pending_async()
                    self.device_module.synchronize(self.gpu_id)
                else:
                    pass
            model_path_status = "aborted"
        except Exception:
            if self.enable_overlap:
                logger.exception("Speculative scheduler execution failed")
                terminate_gpu_worker()
            else:
                raise
        finally:
            try:
                if self.session_bridge is not None:
                    self.resolve_pending_async()
                    self.session_bridge.close_open_sessions()
                else:
                    pass
            finally:
                self.emit_remaining_model_path_ends(status=model_path_status)
                with self.request_admission_lock:
                    # note (zhumengzhiren): A worker observing shutdown would otherwise mark a failed result as aborted.
                    self.running = False
                    if model_path_status == "error":
                        for job in (self.pending_results or {}).values():
                            job.cancel(status="error")
                    else:
                        pass
                try:
                    try:
                        self.shutdown_request_build_executor()
                    finally:
                        self.discard_pending_request_admissions()
                        self.shutdown_resources(
                            scheduler_failed=model_path_status == "error"
                        )
                finally:
                    self.scheduler_thread_id = None

    def event_loop(self) -> None:
        self.start()

    def stop(self) -> None:
        with self.shutdown_lock:
            self.stop_requested = True
            has_scheduler_thread = self.scheduler_thread_id is not None
        if self.enable_overlap:
            if has_scheduler_thread:
                if self.is_entry_rank:
                    self.inbox.put(IncomingMessage(request_id="", type="stop"))
                else:
                    pass
                return
            else:
                pass
            try:
                self.device_module.synchronize(self.gpu_id)
            except Exception:
                logger.exception("Speculative worker cleanup could not synchronize")
                terminate_gpu_worker()
        else:
            pass
        self.running = False
        retains_scheduler_thread = self.scheduler_thread_id is not None and (
            self.session_bridge is not None or self.pending_results is not None
        )
        if retains_scheduler_thread:
            # note (zhumengzhiren): The stage calls stop on its event loop, then joins the scheduler thread with a timeout.
            return
        else:
            if self.session_bridge is not None:
                self.session_bridge.close_open_sessions()
            else:
                pass
            self.discard_pending_request_admissions()
            self.shutdown_resources()

    def discard_pending_request_admissions(self) -> None:
        with self.request_admission_lock:
            self.pending_request_admissions.clear()

    def shutdown_resources(self, *, scheduler_failed: bool = False) -> None:
        with self.shutdown_lock:
            callback = self.shutdown_callback
            self.shutdown_callback = None
            worker = self.async_d2h_worker
            self.async_d2h_worker = None
            executor = self.result_executor
            self.result_executor = None
        if executor is not None:
            # note (zhumengzhiren): Let the stage report a crash immediately. Queued tasks still own their buffers and must wait for the copies before discarding them.
            executor.shutdown(wait=not scheduler_failed)
        else:
            pass
        if worker is not None:
            worker.shutdown()
        else:
            pass
        if callback is not None:
            callback()
        else:
            pass

    def shutdown_request_build_executor(self) -> None:
        executor = self.request_build_executor
        if executor is None:
            return
        else:
            pass
        executor.shutdown(wait=False, cancel_futures=True)
        self.request_build_executor = None

    def handle_abort_before_row_cleanup(self, request_id: str) -> bool:
        """Return True when local request-row cancellation must be skipped."""
        with self.request_admission_lock:
            if self.pending_results and request_id in self.pending_results:
                self.pending_results[request_id].cancel()
                return True
            elif self.scheduler_thread_id != threading.get_ident() and (
                self.enable_overlap or self.scheduler_thread_id is not None
            ):
                # note (Richard Wang): every TP rank must drop a request in the same pass.
                # note (Shuo_O): TP1 can hold requests outside every queue during selection.
                if self.is_entry_rank:
                    # note (zhumengzhiren): Block replay now, but leave decode cleanup to the same broadcast step on every rank.
                    if self.queued_result_aborts is None:
                        self.queued_result_aborts = set()
                    else:
                        pass
                    self.queued_result_aborts.add(request_id)
                    self.inbox.put(IncomingMessage(request_id=request_id, type="abort"))
                else:
                    pass
                return True
            elif self.queued_result_aborts:
                self.queued_result_aborts.discard(request_id)
            else:
                pass
            return False

    def abort(
        self,
        request_id: str,
        *,
        defer_running_cleanup: bool = True,
        batch_to_abort: ScheduleBatch | None = None,
    ) -> None:
        if self.handle_abort_before_row_cleanup(request_id):
            return
        else:
            pass
        bridge = self.session_bridge
        if bridge is not None:
            if (
                request_id != bridge.cancelling_request_id
                and self.active_session_unit(request_id) is not None
            ):
                bridge.cancel(request_id)
                return
            else:
                pass
        else:
            pass
        with self.request_admission_lock:
            if self.pending_results and request_id in self.pending_results:
                self.pending_results[request_id].cancel()
                return
            else:
                pass
            if request_id not in self.aborted_request_ids:
                if len(self.aborted_request_ids) >= _ABORTED_REQUEST_ID_LIMIT:
                    # note (Gaokai): evict oldest-first so a still-quiescing
                    # abort survives.
                    while len(self.aborted_request_ids) >= _ABORTED_REQUEST_ID_RETAINED:
                        self.aborted_request_ids.discard(
                            self.aborted_request_id_order.popleft()
                        )
                else:
                    pass
                self.aborted_request_ids.add(request_id)
                self.aborted_request_id_order.append(request_id)
            else:
                pass
            running_abort = (
                self.mark_running_request_aborted(request_id)
                if defer_running_cleanup
                else False
            )
            # note (Junnan Li): Cancelled units must hand retained rows and KV back to their session.
            should_keep_session_rows = (
                bridge is not None and bridge.cancelling_request_id == request_id
            )
            immediate_reqs = (
                []
                if running_abort or should_keep_session_rows
                else self.mark_request_finished_immediately(request_id, batch_to_abort)
            )
            running_aborted_builds: list[Future[Any]] = []
            pending = self.pending_request_builds.pop(request_id, None)
            if pending is not None:
                self.track_aborted_future(
                    pending[2], running_aborted_builds, cancel_first=True
                )
            else:
                pass
            if self.early_request_builds:
                early_future = self.early_request_build_futures.pop(request_id, None)
                if early_future is not None:
                    self.track_aborted_future(
                        early_future, running_aborted_builds, cancel_first=True
                    )
                else:
                    pass
                self.early_request_build_declined_ids.discard(request_id)
            else:
                pass
            deferred_admission = self.pending_request_admissions.pop(request_id, None)
            if deferred_admission is not None:
                self.track_aborted_future(
                    deferred_admission[2].ready,
                    running_aborted_builds,
                    cancel_first=False,
                )
            else:
                pass
            if self.backlogged_request_build_payloads:
                retained = [
                    payload
                    for payload in self.backlogged_request_build_payloads
                    if payload.request_id != request_id
                ]
                self.backlogged_request_build_payloads.clear()
                self.backlogged_request_build_payloads.extend(retained)
            else:
                pass
            for req in [r for r in self.waiting_queue if r.rid == request_id]:
                # note (ratish): omni reports its own aborts, so the queued request
                # is released without the retirer's abort output.
                if req.finished_reason is None:
                    req.finish_outside_step(FINISH_ABORT())
                else:
                    pass
                self.release_aborted_waiting_request(req)
                detach_request_data(req)
        self.attach_aborted_future_callbacks(running_aborted_builds)
        if not running_abort:
            self.run_abort_callback(request_id)
        else:
            pass
        self.pop_pending_stream_ingress(request_id)
        self.deferred_request_payloads.pop(request_id, None)
        self.dirty_deferred_request_ids.discard(request_id)
        self.first_emit_done.discard(request_id)
        # Note: (Jiaxin Deng) emit before discarding, and discard whether or
        # not the request is still in a running batch. A running abort that
        # never reaches stream_output used to leave its rid here forever,
        # which grew unbounded on a long-lived server and then swallowed a
        # later prefill_start for the same id.
        self.emit_model_path_end_once(request_id, status="aborted")
        self.prefill_start_done.discard(request_id)
        self.prefill_end_done.discard(request_id)
        if not running_abort:
            for req in immediate_reqs:
                if req.beam_group is not None:
                    self.beam_coordinator.abort_group(req)
                else:
                    pass
                self.release_request_kv_cache(req)
                detach_request_data(req)
        else:
            pass
        # note (zhumengzhiren): An off-thread abort can arrive again during cleanup. Drop its marker together with the message.
        with self.request_admission_lock:
            self.drain_inbox_for_request(request_id)
            if self.queued_result_aborts:
                self.queued_result_aborts.discard(request_id)
            else:
                pass

    @staticmethod
    def extract_deferred_ready(future: Future[Any]) -> CompletionFuture | None:
        if not future.cancelled() and future.exception() is None:
            outcome = future.result()
            if isinstance(outcome, DeferredAdmission) and not outcome.ready.done():
                return outcome.ready
            else:
                pass
        else:
            pass
        return None

    def track_aborted_future(
        self,
        future: CompletionFuture,
        callback_targets: list[Future[Any]],
        *,
        cancel_first: bool,
    ) -> None:
        if isinstance(future, Future):
            if cancel_first and future.cancel():
                return
            elif future.done():
                nested = self.extract_deferred_ready(future)
                if nested is not None:
                    self.track_aborted_future(
                        nested, callback_targets, cancel_first=False
                    )
                else:
                    pass
            else:
                self.aborted_build_futures[id(future)] = future
                callback_targets.append(future)
        elif not future.done():
            self.aborted_completion_futures[id(future)] = future
        else:
            pass

    def attach_aborted_future_callbacks(self, futures: list[Future[Any]]) -> None:
        for aborted_future in futures:
            aborted_future.add_done_callback(self.discard_aborted_request_build)

    def discard_aborted_request_build(self, future: Future[Any]) -> None:
        nested = self.extract_deferred_ready(future)
        callback_targets: list[Future[Any]] = []
        with self.request_admission_lock:
            self.aborted_build_futures.pop(id(future), None)
            if nested is not None:
                self.track_aborted_future(nested, callback_targets, cancel_first=False)
            else:
                pass
        self.attach_aborted_future_callbacks(callback_targets)

    def has_pending_cache_writes(self) -> bool:
        """Report in-flight request builds and deferred admissions that can still write a cache."""
        with self.request_admission_lock:
            done_completions = [
                fut_id
                for fut_id, fut in self.aborted_completion_futures.items()
                if fut.done()
            ]
            for fut_id in done_completions:
                self.aborted_completion_futures.pop(fut_id, None)
            return bool(
                self.pending_request_builds
                or self.pending_request_admissions
                or (self.early_request_builds and self.early_request_build_futures)
                or self.aborted_completion_futures
                or any(
                    (not fut.done()) or self.extract_deferred_ready(fut) is not None
                    for fut in self.aborted_build_futures.values()
                )
            )

    def admin(
        self, action: str, payload: dict[str, object] | None = None
    ) -> AdminActionResult:
        payload = dict(payload or {})
        if action in (ADMIN_FLUSH_CACHE, ADMIN_CACHE_STATS):
            scheduler_thread_id = self.scheduler_thread_id
            if not self.running or scheduler_thread_id is None:
                return {
                    "success": False,
                    "message": "scheduler thread is not running",
                    "error": "scheduler thread is not running",
                }
            elif threading.get_ident() != scheduler_thread_id:
                deadline = payload.get("_deadline")
                if isinstance(deadline, (int, float)):
                    remaining = max(0.0, float(deadline) - time.monotonic())
                    if remaining <= 0.0 and self.tp_size == 1:
                        return self.expired_cache_admin_result(action)
                    else:
                        payload = {**payload, "_admin_timeout_s": remaining}
                else:
                    pass
                return self.enqueue_admin(action, payload)
            else:
                pass
        elif self.should_enqueue_admin():
            return self.enqueue_admin(action, payload)
        else:
            pass
        return self.run_admin_action(action, payload)

    def wait_until_scheduler_thread_ready(self, timeout_s: float) -> bool:
        """Wait until admin actions would reach the scheduler thread instead of running inline on the caller."""

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.running and self.scheduler_thread_id is not None:
                return True
            else:
                time.sleep(SCHEDULER_THREAD_READY_POLL_S)
        return self.running and self.scheduler_thread_id is not None

    def run_profiler_admin(
        self, action: str, payload: dict[str, str | None]
    ) -> AdminActionResult:
        """Run a profiler action on the scheduler thread, or fail; never inline on the caller's thread."""

        scheduler_thread_id = self.scheduler_thread_id
        if not self.running or scheduler_thread_id is None:
            return {
                "success": False,
                "error": "scheduler thread is not running",
                "message": "scheduler thread is not running",
            }
        elif threading.get_ident() == scheduler_thread_id:
            return self.run_admin_action(action, payload)
        else:
            # note (Estella Liu): the deadline travels with the request, so a scheduler that drains a start after the caller timed out drops it instead of leaving an orphan profiler running.
            return self.enqueue_admin(
                action,
                {
                    **payload,
                    "_admin_timeout_s": PROFILER_ADMIN_TIMEOUT_S,
                    "_deadline": time.monotonic() + PROFILER_ADMIN_TIMEOUT_S,
                },
            )

    def start_torch_profiler(
        self, trace_path_template: str, run_id: str | None
    ) -> AdminActionResult:
        return self.run_profiler_admin(
            ADMIN_TORCH_PROFILER_START,
            {"trace_path_template": trace_path_template, "run_id": run_id},
        )

    def stop_torch_profiler(self, run_id: str | None) -> AdminActionResult:
        return self.run_profiler_admin(ADMIN_TORCH_PROFILER_STOP, {"run_id": run_id})

    def run_torch_profiler_admin(
        self, action: str, payload: Mapping[str, object]
    ) -> AdminActionResult:
        deadline = payload.get("_deadline")
        run_id = payload.get("run_id")
        assert run_id is None or isinstance(run_id, str)
        # note (Estella Liu): only a start expires; a late stop still runs, because dropping it would leave the profiler recording.
        if (
            action == ADMIN_TORCH_PROFILER_START
            and isinstance(deadline, float)
            and time.monotonic() > deadline
        ):
            logger.warning(
                f"Skipping expired profiler admin action {action} (run_id={run_id}): the caller timed out before the scheduler thread reached it"
            )
            message = "profiler request expired before the scheduler thread ran it"
            return {"success": False, "error": message, "message": message}
        elif action == ADMIN_TORCH_PROFILER_START:
            trace_path_template = payload["trace_path_template"]
            assert isinstance(trace_path_template, str)
            trace = TorchProfiler.start(trace_path_template, run_id=run_id)
            return {"success": True, "message": trace, "data": {"trace": trace}}
        else:
            TorchProfiler.stop(run_id=run_id)
            return {"success": True, "message": "", "data": {}}

    def should_enqueue_admin(self) -> bool:
        scheduler_thread_id = self.scheduler_thread_id
        return (
            self.running
            and scheduler_thread_id is not None
            and threading.get_ident() != scheduler_thread_id
        )

    def set_stage_busy_check(
        self, check: Callable[[Mapping[str, object] | None], bool] | None
    ) -> None:
        self.stage_busy_check = check

    def tp_all_gather_objects(self, local_value: object) -> list[object]:
        if self.tp_size <= 1:
            return [local_value]
        elif self.tp_cpu_group is None:
            raise RuntimeError(
                "TP CPU process group unavailable for coordinated cache admin"
            )
        else:
            gathered: list[object] = [None] * self.tp_size
            dist.all_gather_object(gathered, local_value, group=self.tp_cpu_group)
            return gathered

    def enqueue_admin(
        self, action: str, payload: Mapping[str, object]
    ) -> AdminActionResult:
        timeout_s = max(0.0, float(payload.get("_admin_timeout_s", 300.0)))
        queued_payload = dict(payload)
        queued_payload.pop("_admin_timeout_s", None)
        response_queue: _queue_mod.Queue[AdminActionResult] = _queue_mod.Queue(
            maxsize=1
        )
        self.admin_queue.put((action, queued_payload, response_queue))
        try:
            return response_queue.get(timeout=timeout_s)
        except _queue_mod.Empty:
            return {
                "success": False,
                "message": f"admin operation timed out after {timeout_s:.1f}s",
                "error": "admin operation timed out",
                "data": {"timed_out": True},
            }

    def process_admin_requests(self) -> int:
        processed = 0
        while True:
            try:
                action, payload, response_queue = self.admin_queue.get_nowait()
            except _queue_mod.Empty:
                break
            if self.tp_size > 1:
                # note (Richard Wang): every TP rank must apply an admin action in
                # the same pass, or one rank waits on a step the other never runs.
                # The entry rank broadcast carries it, and each rank answers its
                # own caller in order once applied.
                self.tp_admin_waiters.append(response_queue)
                if self.is_entry_rank:
                    self.inbox.put(
                        IncomingMessage(
                            request_id="", type="admin", data=(action, payload)
                        )
                    )
                else:
                    pass
                self.answer_tp_admin_waiters()
            else:
                response_queue.put(self.run_admin_action_safely(action, payload))
            processed += 1
        return processed

    def run_admin_action_safely(
        self, action: str, payload: dict[str, object]
    ) -> AdminActionResult:
        try:
            return self.run_admin_action(action, payload)
        except Exception as exc:
            logger.exception(f"OmniScheduler admin operation failed: {action}")
            if self.enable_overlap and action in (
                ADMIN_PAUSE_GENERATION,
                ADMIN_CONTINUE_GENERATION,
            ):
                terminate_gpu_worker()
            else:
                pass
            return {
                "success": False,
                "message": str(exc),
                "error": str(exc),
            }

    def is_cache_admin_expired(self, payload: Mapping[str, object]) -> bool:
        deadline = payload.get("_deadline")
        return isinstance(deadline, (int, float)) and time.monotonic() > float(deadline)

    def expired_cache_admin_result(self, action: str) -> AdminActionResult:
        message = f"{action} request expired before the scheduler thread ran it"
        logger.warning(f"Skipping expired cache admin action {action}")
        return {
            "success": False,
            "message": message,
            "error": message,
            "data": {"prefix_cache": "expired", "expired": True},
        }

    def can_flush_prefix_cache(self) -> bool:
        """Read-only check mirroring flush_cache without mutating pools or trees."""
        has_retained_sessions = bool(
            self.session_bridge is not None and self.session_bridge.sessions
        )
        if (
            self.active_request_ids()
            or self.has_pending_cache_writes()
            or self.async_pending is not None
            or self.previous_pending_decode is not None
            or has_retained_sessions
        ):
            return False
        else:
            return bool(self.is_fully_idle())

    def answer_tp_admin_waiters(self) -> None:
        while self.tp_admin_waiters and self.tp_admin_results:
            self.tp_admin_waiters.popleft().put(self.tp_admin_results.popleft())

    def run_admin_action(
        self, action: str, payload: dict[str, object] | None = None
    ) -> AdminActionResult:
        payload = dict(payload or {})
        if action in (ADMIN_TORCH_PROFILER_START, ADMIN_TORCH_PROFILER_STOP):
            return self.run_torch_profiler_admin(action, payload)
        elif action == ADMIN_CACHE_STATS:
            if self.is_cache_admin_expired(payload):
                return self.expired_cache_admin_result(action)
            else:
                return {
                    "success": True,
                    "message": "ok",
                    "data": {
                        "prefix_cache": self.metrics_reporter.prefix_cache_stats()
                    },
                }
        elif action == ADMIN_FLUSH_CACHE:
            local_expired = (
                self.is_cache_admin_expired(payload)
                if (self.tp_size == 1 or self.is_entry_rank)
                else False
            )
            local_ready = False
            local_ready_error: str | None = None
            if not local_expired:
                try:
                    stage_busy = (
                        self.stage_busy_check(payload)
                        if self.stage_busy_check is not None
                        else False
                    )
                    local_ready = self.can_flush_prefix_cache() and not stage_busy
                except Exception as exc:
                    local_ready_error = f"{type(exc).__name__}: {exc}"
            else:
                pass
            gathered = self.tp_all_gather_objects(
                (local_expired, local_ready, local_ready_error)
            )
            ready_errors = [str(err) for _, _, err in gathered if err is not None]
            if any(expired for expired, _, _ in gathered):
                return self.expired_cache_admin_result(action)
            elif ready_errors:
                message = "; ".join(ready_errors)
                return {
                    "success": False,
                    "message": message,
                    "error": message,
                    "data": {"prefix_cache": "failed"},
                }
            elif not all(ready for _, ready, _ in gathered):
                message = "prefix cache busy with active requests or retained sessions"
                return {
                    "success": False,
                    "message": message,
                    "error": message,
                    "data": {"prefix_cache": "busy"},
                }
            else:
                local_error: str | None = None
                try:
                    local_reset = bool(self.flush_cache(empty_cache=False))
                except Exception as exc:
                    local_reset = False
                    local_error = f"{type(exc).__name__}: {exc}"
                try:
                    gathered_resets = self.tp_all_gather_objects(
                        (local_reset, local_error)
                    )
                except Exception as collective_exc:
                    if self.tp_size > 1:
                        logger.critical(
                            f"TP prefix cache outcome collective failed ({type(collective_exc).__name__}: {collective_exc}); terminating worker"
                        )
                        terminate_gpu_worker()
                    else:
                        pass
                    message = f"TP prefix cache reset outcome unavailable: {type(collective_exc).__name__}: {collective_exc}"
                    return {
                        "success": False,
                        "message": message,
                        "error": message,
                        "data": {"prefix_cache": "partial_failure"},
                    }
                reset_flags = [bool(flag) for flag, _ in gathered_resets]
                reset_errors = [
                    str(err) for _, err in gathered_resets if err is not None
                ]
                reset_error_types = [err.partition(":")[0] for err in reset_errors]
                if all(reset_flags) and not reset_errors:
                    return {
                        "success": True,
                        "message": "ok",
                        "data": {"prefix_cache": "flushed"},
                    }
                elif not any(reset_flags) and not reset_errors:
                    message = (
                        "prefix cache busy with active requests or retained sessions"
                    )
                    return {
                        "success": False,
                        "message": message,
                        "error": message,
                        "data": {"prefix_cache": "busy"},
                    }
                elif (
                    not any(reset_flags)
                    and len(reset_errors) == len(gathered_resets)
                    and len(set(reset_error_types)) == 1
                ):
                    message = reset_errors[0]
                    return {
                        "success": False,
                        "message": message,
                        "error": message,
                        "data": {"prefix_cache": "failed"},
                    }
                else:
                    logger.critical(
                        f"Diverged TP prefix cache flush across ranks flags={reset_flags} errors={reset_errors}; terminating worker"
                    )
                    terminate_gpu_worker()
                    message = "diverged TP prefix cache flush across ranks"
                    if reset_errors:
                        message = f"{message}: {'; '.join(reset_errors)}"
                    else:
                        pass
                    return {
                        "success": False,
                        "message": message,
                        "error": message,
                        "data": {"prefix_cache": "partial_failure"},
                    }
        elif action == ADMIN_MODEL_INFO:
            return self.admin_model_info()
        else:
            pass
        if action == ADMIN_PAUSE_GENERATION:
            return self.admin_pause_generation(payload)
        else:
            pass
        if action == ADMIN_CONTINUE_GENERATION:
            return self.admin_continue_generation(payload)
        else:
            pass
        if action == ADMIN_UPDATE_WEIGHTS_FROM_DISK:
            return self.admin_update_weights_from_disk(payload)
        else:
            pass
        if action == ADMIN_UPDATE_WEIGHTS_FROM_TENSOR:
            return self.admin_update_weights_from_tensor(payload)
        else:
            pass
        if action == ADMIN_UPDATE_WEIGHTS_FROM_DISTRIBUTED:
            return self.admin_update_weights_from_distributed(payload)
        else:
            pass
        if action == ADMIN_INIT_WEIGHTS_UPDATE_GROUP:
            return self.admin_init_weights_update_group(payload)
        else:
            pass
        if action == ADMIN_DESTROY_WEIGHTS_UPDATE_GROUP:
            return self.admin_destroy_weights_update_group(payload)
        else:
            pass
        if action == ADMIN_WEIGHTS_CHECKER:
            return self.admin_weights_checker(payload)
        else:
            pass
        return {
            "success": True,
            "message": f"unsupported admin action: {action}",
            "data": {"skipped": True, "unsupported": True},
        }

    def admin_model_info(self) -> AdminActionResult:
        info = self.model_worker.model_info()
        if self.model_runner is not None:
            info.update(self.model_runner.model_info())
        else:
            pass
        with self.request_admission_lock:
            request_build_pending = self.pending_build_count()
            request_admission_pending = len(self.pending_request_admissions)
            request_build_backlog = len(self.backlogged_request_build_payloads)
            waiting_queue_size = len(self.waiting_queue)
        info.update(
            {
                "stage_tp_rank": self.tp_rank,
                "stage_tp_size": self.tp_size,
                "engine_paused": self.pause_state.paused,
                "waiting_queue_size": waiting_queue_size,
                "request_build_workers": self.request_build_max_workers,
                "request_build_pending": request_build_pending,
                "request_admission_pending": request_admission_pending,
                "request_build_max_pending": self.request_build_max_pending,
                "request_build_backlog": request_build_backlog,
                "request_build_max_pending_observed": (
                    self.request_build_max_pending_observed
                ),
                "running_batch_size": len(self.running_batch.reqs),
                "model_path": get_model().model_path,
                "load_format": get_model().load_format,
                "weight_version": get_serving().weight_version,
            }
        )
        return {"success": True, "message": "ok", "data": info}

    def admin_pause_generation(self, payload: dict[str, object]) -> AdminActionResult:
        mode = str(payload.get("mode") or "abort")
        if mode not in {"abort", "retract", "in_place"}:
            return {
                "success": False,
                "message": f"invalid pause mode: {mode}",
                "error": f"invalid pause mode: {mode}",
            }
        else:
            pass

        with self.admin_lock:
            self.pause_state.pause()
            self.last_pause_mode = mode
            self.resolve_pending_async()
            num_paused = 0
            if mode == "abort":
                num_paused = len(self.abort_all_requests())
            elif mode == "retract":
                num_paused = self.retract_running_requests()
            else:
                pass
            self.pause_state.start_window()
        return {
            "success": True,
            "message": "generation paused",
            "data": {
                "mode": mode,
                "num_paused_requests": num_paused,
                "engine_paused": self.pause_state.paused,
            },
        }

    def admin_continue_generation(
        self, payload: dict[str, object]
    ) -> AdminActionResult:
        with self.admin_lock:
            if bool(payload.get("torch_empty_cache", True)):
                self.empty_torch_cache()
            else:
                pass
            self.pause_state.resume()
            self.last_pause_mode = None
        return {
            "success": True,
            "message": "generation continued",
            "data": {"engine_paused": self.pause_state.paused},
        }

    def admin_update_weights_from_disk(
        self, payload: dict[str, object]
    ) -> AdminActionResult:
        return self.run_weight_update_with_lifecycle(
            payload,
            self.model_worker.update_weights_from_disk,
            {
                "model_path": payload.get("model_path"),
                "weight_version": payload.get("weight_version"),
                "token_step": payload.get("token_step"),
            },
        )

    def run_weight_update_with_lifecycle(
        self,
        payload: dict[str, object],
        update_fn,
        result_data: Mapping[str, object],
        *,
        keep_pause_on_failure: bool = False,
    ) -> AdminActionResult:
        bridge = self.session_bridge
        if bridge is not None and bridge.sessions:
            return {
                "success": False,
                "message": "close retained sessions before updating weights",
            }
        elif self.draft_worker is not None:
            return {
                "success": False,
                "message": "weight updates would leave the speculative draft stale",
            }
        else:
            pass
        # note (emre570): refuse before the pause, because pausing and aborting drop active requests for an update that can not run.
        blocked_reason = self.model_worker.weight_update_blocked_reason()
        if blocked_reason is not None:
            return {
                "success": False,
                "message": blocked_reason,
                "error": blocked_reason,
            }
        else:
            pass
        keep_pause = bool(payload.get("keep_pause", False))
        keep_engine_paused = keep_pause
        with self.admin_lock:
            previous_pause_state = self.pause_state.paused
            self.pause_state.pause()
            try:
                self.resolve_pending_async()
                num_paused = 0
                abort_all_requests = bool(payload.get("abort_all_requests", False))
                if abort_all_requests:
                    num_paused = len(self.abort_all_requests())
                else:
                    active_request_ids = self.weight_update_blockers(
                        previous_pause_state
                    )
                    if active_request_ids:
                        if not keep_pause and not previous_pause_state:
                            self.pause_state.resume()
                        else:
                            pass
                        return {
                            "success": False,
                            "message": (
                                "active requests are present; set "
                                "abort_all_requests=true or wait for pending results "
                                "and pause_generation with mode=retract before updating weights"
                            ),
                            "error": "active requests present during weight update",
                            "data": {
                                "active_request_count": len(active_request_ids),
                                "active_request_ids": active_request_ids[:16],
                                "abort_all_requests": abort_all_requests,
                                "pause_mode": self.last_pause_mode,
                                "engine_paused": self.pause_state.paused,
                            },
                        }
                    else:
                        pass

                try:
                    success, message = update_fn(payload)
                except Exception:
                    if keep_pause_on_failure:
                        keep_engine_paused = True
                    else:
                        pass
                    raise
                if success:
                    self.advance_prompt_cache_epoch()
                else:
                    pass
                flush_success: bool | None = None
                if success and bool(payload.get("flush_cache", True)):
                    flush_success = self.flush_cache_after_update()
                    success = success and bool(flush_success)
                    if not flush_success:
                        message = f"{message}; cache flush failed"
                    else:
                        pass
                else:
                    pass

                if keep_pause_on_failure and not success:
                    keep_engine_paused = True
                else:
                    pass
                if bool(payload.get("torch_empty_cache", False)):
                    self.empty_torch_cache()
                else:
                    pass
            finally:
                if keep_engine_paused or previous_pause_state:
                    self.pause_state.pause()
                else:
                    self.pause_state.resume()

        data: dict[str, object] = {
            "num_paused_requests": num_paused,
            "flush_cache": payload.get("flush_cache", True),
            "flush_success": flush_success,
            "keep_pause": keep_pause,
            "engine_paused": self.pause_state.paused,
        }
        data.update(result_data)
        return {
            "success": bool(success),
            "message": str(message),
            "data": data,
            "error": None if success else str(message),
        }

    def admin_update_weights_from_tensor(
        self, payload: dict[str, object]
    ) -> AdminActionResult:
        return self.run_weight_update_with_lifecycle(
            payload,
            self.model_worker.update_weights_from_tensor,
            {
                "metadata_only": payload.get("serialized_named_tensors") is None,
            },
            keep_pause_on_failure=True,
        )

    def admin_update_weights_from_distributed(
        self, payload: dict[str, object]
    ) -> AdminActionResult:
        return self.run_weight_update_with_lifecycle(
            payload,
            self.model_worker.update_weights_from_distributed,
            {
                "group_name": payload.get("group_name"),
                "names": payload.get("names", []),
            },
            keep_pause_on_failure=True,
        )

    def admin_init_weights_update_group(
        self, payload: dict[str, object]
    ) -> AdminActionResult:
        # Note (Xuesong): init blocks on a NCCL/TCP rendezvous and runs on the
        # scheduler serving thread (admin is drained inline in the event loop), so
        # the serving loop is frozen until the trainer (rank 0) joins. sglang's
        # init_weights_update_group exposes no timeout, so a missing trainer
        # stalls inference up to NCCL's own timeout. Call this only in
        # coordination with the trainer (the router takes the worker out of
        # routing for the duration).
        with self.admin_lock:
            success, message = self.model_worker.init_weights_update_group(payload)
        return {
            "success": bool(success),
            "message": str(message),
            "data": {
                "group_name": payload.get("group_name"),
                "world_size": payload.get("world_size"),
                "rank_offset": payload.get("rank_offset"),
            },
            "error": None if success else str(message),
        }

    def admin_destroy_weights_update_group(
        self, payload: dict[str, object]
    ) -> AdminActionResult:
        with self.admin_lock:
            success, message = self.model_worker.destroy_weights_update_group(payload)
        return {
            "success": bool(success),
            "message": str(message),
            "data": {"group_name": payload.get("group_name")},
            "error": None if success else str(message),
        }

    def admin_weights_checker(self, payload: dict[str, object]) -> AdminActionResult:
        action = str(payload.get("action") or "checksum")
        with self.admin_lock:
            data = self.model_worker.weights_checker(action)
        return {"success": True, "message": "ok", "data": data}

    def abort_all_requests(self) -> list[str]:
        # note (zhumengzhiren): Claim detached results under the same lock as terminal delivery. Their decode rows have already been released.
        with self.request_admission_lock:
            request_ids = self.active_request_ids()
            detached = self.pending_results or {}
            for job in detached.values():
                job.cancel()
            detached_ids = set(detached)
        for request_id in request_ids:
            if request_id not in detached_ids:
                self.abort(request_id, defer_running_cleanup=False)
            else:
                pass
            # note (Richard Wang): nobody else knows this stage dropped the
            # request, so end it through its own output path, which reaches the
            # coordinator however the admin call itself turns out.
            self.emit_request_error(request_id, AdminDroppedRequestError())
        seen: set[int] = set()
        for batch in (
            self.running_batch,
            self.cur_batch,
            self.last_batch,
            *self.pending_batches(),
        ):
            if batch is None or id(batch) in seen:
                continue
            else:
                pass
            seen.add(id(batch))
            batch.filter_batch()
            if not batch.reqs:
                batch.batch_is_full = False
            else:
                pass
        for state in (self.decode_batch_states or {}).values():
            state.pending_chunked_abort_request = None
        return request_ids

    def active_result_ids(self) -> list[str]:
        """Read pending results while holding the request admission lock."""
        return [
            rid
            for rid, job in (self.pending_results or {}).items()
            if not job.cancelled
        ]

    def active_request_ids(self) -> list[str]:
        with self.request_admission_lock:
            request_ids = set(self.active_result_ids())
            if self.pending_request_builds:
                request_ids.update(self.pending_request_builds.keys())
            else:
                pass
            if self.pending_request_admissions:
                request_ids.update(self.pending_request_admissions.keys())
            else:
                pass
            if self.backlogged_request_build_payloads:
                request_ids.update(
                    payload.request_id
                    for payload in self.backlogged_request_build_payloads
                    if payload.request_id not in self.aborted_request_ids
                )
            else:
                pass
            # note (wilsonzheng0327): an early build may finish while its message still waits in the inbox, so a weight update must see it as active.
            if self.early_request_builds and self.early_request_build_futures:
                request_ids.update(self.early_request_build_futures.keys())
            else:
                pass
            for req in self.waiting_queue:
                rid = req.rid
                if rid is not None:
                    request_ids.add(self.request_id_for_row(rid))
                else:
                    pass
        # note (Richard Wang): a request whose build waits for upstream chunks
        # is owned here too, so abort all and the active request check see it.
        request_ids.update(list(self.deferred_request_payloads))
        for batch in (
            self.running_batch,
            self.cur_batch,
            self.last_batch,
            *self.pending_batches(),
        ):
            if batch is None:
                continue
            else:
                pass
            for req in batch.reqs:
                if req.rid is not None and not req.finished():
                    request_ids.add(self.request_id_for_row(req.rid))
                else:
                    pass
        return sorted(request_ids)

    def weight_update_blockers(self, previously_paused: bool) -> list[str]:
        """All TP ranks must agree before any rank starts updating weights."""
        if self.can_update_active_requests(previously_paused):
            # note (zhumengzhiren): Retracted rows can restart, but pending results still contain the previous model's output.
            with self.request_admission_lock:
                local = sorted(self.active_result_ids())
        else:
            local = self.active_request_ids()
        if self.tp_size == 1:
            return local
        else:
            # note (zhumengzhiren): Only the entry rank owns deferred results. Even an idle follower participates.
            gathered_ids: set[str] = set()
            for rank_requests in self.tp_all_gather_objects(local):
                assert isinstance(rank_requests, list)
                for request_id in rank_requests:
                    assert isinstance(request_id, str)
                    gathered_ids.add(request_id)
            return sorted(gathered_ids)

    def can_update_active_requests(self, previously_paused: bool | None = None) -> bool:
        engine_paused = (
            self.pause_state.paused if previously_paused is None else previously_paused
        )
        return bool(engine_paused and self.last_pause_mode == "retract")

    def _add_request_to_queue(self, req: Req, is_retracted: bool = False) -> None:
        if req.is_retracted:
            compact_decode_input_history(
                req.omni_data
            )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            if self.model_runner is not None:
                self.model_runner.on_request_retracted(req.rid)
            else:
                pass
        else:
            pass
        _Upstream._add_request_to_queue(self, req, is_retracted=is_retracted)

    def retract_running_requests(self) -> int:
        """Retract and requeue each unfinished request holding KV, including one cut
        between chunked extends, which sits only in last_batch and chunked_req.
        Beam search requests end with an admin-dropped error instead."""
        candidate_requests = list(self.running_batch.reqs)
        for batch in self.pending_batches():
            candidate_requests.extend(batch.reqs)
        last_batch = self.last_batch
        if last_batch is not None and last_batch.forward_mode.is_extend():
            candidate_requests.extend(last_batch.reqs)
        else:
            pass
        if self.chunked_req is not None:
            candidate_requests.append(self.chunked_req)
        else:
            pass
        requests_by_identity = {id(request): request for request in candidate_requests}
        unfinished_requests = [
            request
            for request in requests_by_identity.values()
            if not request.finished()
        ]
        # note (zhumengzhiren): a beam group cannot be requeued: its members alias the leader's prompt KV and its beams live in the group, not in output_ids. The pause ends it, as newer SGLang's retract_all does.
        beam_request_ids = [
            request.rid
            for request in unfinished_requests
            if request.beam_group is not None
        ]
        for request_id in beam_request_ids:
            self.abort(request_id, defer_running_cleanup=False)
            self.emit_request_error(request_id, AdminDroppedRequestError())
        if beam_request_ids:
            logger.warning(
                f"pause_generation(mode='retract') ended {len(beam_request_ids)} beam search "
                f"requests, which cannot be requeued: {beam_request_ids}"
            )
        else:
            pass
        retracted_requests = [
            request for request in unfinished_requests if request.beam_group is None
        ]
        # Clearing reqs under an attached beam tail would fail the tail's row check at the next batch mutation.
        strip_encoder_beam_tail(self.running_batch)
        reqs_to_abort = retract_all(
            reqs=retracted_requests,
            tree_cache=self.tree_cache,
            request_retirer=self.request_retirer,
            offload_kv=False,
        )
        self.running_batch.reqs = []
        self.running_batch.batch_is_full = False
        self.last_batch = None
        for state in (self.decode_batch_states or {}).values():
            state.running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
            state.last_batch = None
            state.pending_chunked_abort_request = None
        for request in retracted_requests:
            if request in reqs_to_abort:
                self.request_retirer.abort_retracted(request, reason=request.to_finish)
            else:
                self._add_request_to_queue(request)
        return len(retracted_requests)

    def flush_cache(self, empty_cache: bool = True) -> bool:
        if self.session_bridge is not None and self.session_bridge.sessions:
            return False
        elif self.enable_plain_fallback and self.active_request_ids():
            return False
        else:
            return _Upstream.flush_cache(self, empty_cache=empty_cache)

    def flush_cache_after_update(self) -> bool:
        try:
            return bool(self.flush_cache())
        except Exception:
            logger.exception("flush_cache after weight update failed")
            return False

    @staticmethod
    def empty_torch_cache() -> None:
        current_platform.empty_cache()

    def mark_running_request_aborted(self, request_id: str) -> bool:
        marked = False
        seen: set[int] = set()
        for batch in (
            self.running_batch,
            self.cur_batch,
            self.last_batch,
            *self.pending_batches(),
        ):
            if batch is None or id(batch) in seen:
                continue
            else:
                pass
            seen.add(id(batch))
            for req in batch.reqs:
                if req.rid != request_id:
                    continue
                else:
                    pass
                if (
                    req._omni_terminal_claimed
                ):  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
                    # stream_output already owns final cleanup for this request.
                    if (
                        req.omni_data is not None
                    ):  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
                        marked = True
                    else:
                        pass
                    continue
                else:
                    pass
                if req.finished() or req.is_retracted:
                    continue
                else:
                    pass
                req.to_finish = FINISH_ABORT()
                marked = True
        return marked

    def mark_request_finished_immediately(
        self, request_id: str, batch_to_abort: ScheduleBatch | None = None
    ) -> list[Req]:
        """Include a failed batch even when it has not been published to the loop."""
        matches = []
        seen: set[int] = set()
        for batch in (
            self.running_batch,
            self.cur_batch,
            self.last_batch,
            *self.pending_batches(),
            batch_to_abort,
        ):
            if batch is None:
                continue
            else:
                pass
            for req in batch.reqs:
                if req.rid != request_id or id(req) in seen:
                    continue
                else:
                    pass
                seen.add(id(req))
                matches.append(req)
                if not req.finished():
                    if req.to_finish is None:
                        req.to_finish = FINISH_ABORT()
                    else:
                        pass
                    req.update_finish_state()
                else:
                    pass
        return matches

    def run_abort_callback(self, request_id: str) -> None:
        callback = self.abort_callback
        if callback is None:
            return
        else:
            pass
        try:
            callback(request_id)
        except Exception:
            logger.exception("OmniScheduler: abort cleanup failed for %s", request_id)

    def run_request_finished_callback(self, request_id: str) -> Exception | None:
        callback = self.request_finished_callback
        if callback is None:
            return None
        else:
            pass
        try:
            callback(request_id)
        except Exception as exc:
            logger.exception(
                "OmniScheduler: terminal cleanup failed for %s", request_id
            )
            return exc
        return None

    def release_request_kv_cache(self, req: Req) -> None:
        if not req.kv.holds_kv and not req.kv.holds_mamba:
            return
        else:
            pass
        self.request_retirer.release(req, checkpoint=True)

    def release_aborted_waiting_request(self, req: Req) -> None:
        self.request_retirer.release(
            req,
            checkpoint=self.disaggregation_mode == DisaggregationMode.DECODE,
        )

    def drain_ready_requests(self) -> None:
        received_requests = self.recv_requests()
        # note (wangzihao): A local stop must not leave peers alone in this step's collectives.
        if self.running or self.tp_size > 1:
            self.process_ready_requests(received_requests)
        else:
            pass

    # note (0xtoward): with autograd on, writes to reused buffers leak every step.
    @DynamicGradMode()
    def event_loop_normal(self) -> None:
        # Note (Chenyang): yield the GIL when idle so co-located non-AR stages
        # (encoders, preprocessor) running in sibling threads aren't starved
        # of Python execution. Without this, in single-process mode the busy
        # AR scheduler loop pins the GIL and the audio_encoder forward pass
        # (which is mostly Python-side dispatch into many small CUDA kernels)
        # slows ~600x, dropping audio QPS from >10 to <0.5.
        while self.running:
            self.increment_scheduler_iterations()
            self.process_admin_requests()
            self.recheck_inbox_before_prefill: bool = False
            self.drain_ready_requests()
            # note (wangzihao): A second receive on TP ranks would require another coordinated broadcast.
            if (
                self.recheck_inbox_before_prefill
                and self.tp_size == 1
                and self.running
                and not self.pause_state.paused
                and not self.inbox.empty()
            ):
                self.drain_ready_requests()
            else:
                pass
            if not self.running and self.tp_size == 1:
                break
            elif self.pause_state.paused:
                self.process_admin_requests()
                time.sleep(0.001)
                continue
            else:
                pass

            batch = self.get_next_batch_to_run()
            self.cur_batch = batch

            if batch:
                result = self.run_batch(batch)
                if result is not _FAILED_BATCH_RESULT:
                    self.process_batch_result(batch, result)
                    del result
                else:
                    pass
            else:
                self._sched_idled = True  # noqa: leading-underscore
                self.self_check_during_idle()
                self.sleep_during_idle()

            self.last_batch = batch
            if envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.get():
                self.self_check_during_busy()
            else:
                pass

    def event_loop_overlap(self) -> None:
        # note (YzXiao): deleting this guard would let __getattr__ expose a loop without Omni's chunk boundary handling.
        raise NotImplementedError(
            "Use event_loop_spec_overlap for speculative async decode"
        )

    @DynamicGradMode()
    def event_loop_spec_overlap(self) -> None:
        """Submit the next speculative round before consuming the previous result.

        A decode batch under async_decode_min_batch_size is consumed right after its launch. A prefill is consumed before the next batch is chosen while fewer than prefill_drain_below_batch_size requests are decoding.
        """
        self.enable_skip_finishing_decode = True
        while self.running:
            self.increment_scheduler_iterations()
            self.process_admin_requests()
            received_requests = self.recv_requests()
            if not self.running:
                break
            else:
                pass
            self.process_ready_requests(received_requests)
            if self.pause_state.paused:
                self.resolve_pending_async()
                time.sleep(0.001)
                continue
            else:
                pass

            process_last_batch_early = self.should_process_last_batch_early(
                self.last_batch
            )
            if process_last_batch_early:
                self.process_batch_result(*self.result_queue.popleft())
            else:
                pass
            # note (Haoling Pu): when the decode set stays under the minimum, the pending prefill is processed before choosing, so its first tokens stream without waiting on a launch.
            # note (Zhenning Guo): the minimum for this drain is prefill_drain_below_batch_size, which defaults to async_decode_min_batch_size if not explicitly set.
            if (
                self.prefill_drain_below_batch_size > 1
                and self.result_queue
                and self.last_batch is not None
                and self.last_batch.forward_mode.is_extend()
                and sum(not request.finished() for request in self.running_batch.reqs)
                + len(self.last_batch.reqs)
                < self.prefill_drain_below_batch_size
            ):
                self.process_batch_result(*self.result_queue.popleft())
            else:
                pass
            batch = self.get_next_batch_to_run()
            self.cur_batch = batch
            has_pending_result = bool(self.result_queue)
            # note (Haoling Pu): after an overlapped round a small batch still launches first, since processing that round can finish and detach a request the batch holds.
            is_synchronous_decode = (
                batch is not None
                and self.batch_is_decode(batch)
                and len(batch.reqs) < self.async_decode_min_batch_size
            )

            if batch is not None:
                result = self.run_batch(batch)
                shared_read_runner = self.draft_worker.last_shared_read_runner
                shared_read_done_event = shared_read_runner.shared_read_done_event
                shared_read_runner.shared_read_done_event = None
                if (
                    shared_read_done_event is not None
                    and not envs.SGLANG_FORCE_COARSE_WAR_BARRIER.get()
                ):
                    self.schedule_stream.wait_event(shared_read_done_event)
                else:
                    self.schedule_stream.wait_stream(self.forward_stream)
                self.result_queue.append((batch.copy(), result))
                del result
            else:
                self._sched_idled = (
                    True  # noqa: leading-underscore  # native scheduler contract
                )

            if has_pending_result:
                self.process_batch_result(*self.result_queue.popleft())
            else:
                pass
            if is_synchronous_decode:
                self.process_batch_result(*self.result_queue.popleft())
            else:
                pass
            self.last_batch = batch
            if batch is None:
                self.self_check_during_idle()
                self.sleep_during_idle()
            else:
                pass
            if envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.get():
                self.self_check_during_busy()
            else:
                pass

    @staticmethod
    def batch_is_decode(batch: ScheduleBatch) -> bool:
        mode = batch.forward_mode
        if mode is None:
            return False
        else:
            pass
        if mode.is_decode():
            return True
        else:
            pass
        return not bool(mode.is_extend())

    def is_async_prefill_batch(self, batch: ScheduleBatch) -> bool:
        """Whether a prefill may launch without waiting for its sampled tokens.

        Only whole-prompt extends qualify, never a chunked batch. Such a prefill may carry running rows, which can overrun by a step as in a decode batch.
        """
        if not self.async_prefill or self.session_bridge is not None:
            return False
        else:
            pass
        mode = batch.forward_mode
        return (
            mode is not None
            and mode.is_extend()
            and self.chunked_req is None
            and batch.chunked_req is None
            and (self.mixed_prefill_decode or not batch.decoding_reqs)
            and not batch.is_prefill_only
            and not batch.return_logprob
            # A beam leader's first selection must land before the next forward resolves its inputs.
            and all(req.beam_group is None for req in batch.reqs)
        )

    def held_decode_batches(self) -> Iterable[ScheduleBatch]:
        """Decode batches kept outside running_batch, whose live requests are in the decoding list."""
        # note (ratish): a parked path's prefill batch and chunked requests sit in other lists and stay out.
        for decode_path, state in (self.decode_batch_states or {}).items():
            if decode_path != self.decode_path:
                yield state.running_batch
            else:
                pass

    def pending_batches(self) -> Iterable[ScheduleBatch]:
        """Expose submitted batches to request lookup and cancellation."""
        for decode_path, state in (self.decode_batch_states or {}).items():
            if decode_path != self.decode_path:
                yield state.running_batch
                if state.last_batch is not None:
                    yield state.last_batch
                else:
                    pass
                if state.chunked_reqs:
                    yield ScheduleBatch(
                        reqs=list(state.chunked_reqs), batch_is_full=False
                    )
                else:
                    pass
            else:
                pass
        for pending_decode in (self.previous_pending_decode, self.async_pending):
            if pending_decode is not None:
                yield pending_decode.batch
            else:
                pass
        for batch, _ in tuple(self.result_queue):
            yield batch

    def synchronize_launched_decode(self) -> None:
        pending_decode = self.async_pending
        if pending_decode is not None:
            pending_decode.device_step.event.synchronize()
        else:
            pass

    def wait_async_device(self, batch: ScheduleBatch, device_step: PendingStep) -> None:
        device_steps = [device_step]
        pending_decode = self.async_pending
        if (
            pending_decode is not None
            and pending_decode.device_step is not device_step
            and any(
                request.session is not None and request.session.streaming
                for request in batch.reqs
            )
        ):
            # note (Junnan Li): Prior-result collection may trim KV still used by the current step.
            device_steps.append(pending_decode.device_step)
        else:
            pass
        for launched_step in device_steps:
            launched_step.event.synchronize()

    def resolve_and_process(
        self, batch, sched_output, pending_step, *, is_device_ready: bool = False
    ) -> None:
        """Resolve a launched step and process it with the requests it was launched with.

        A request that finished or was retracted one step earlier is still in this
        lagged batch and emits nothing; one that finishes during this step's collect emits.
        """
        if self.session_bridge is not None and not is_device_ready:
            self.wait_async_device(batch, pending_step)
        else:
            pass
        # note (ratish): read before the resolve, which can finish a request of this step.
        skip_rids = {
            request.rid
            for request in batch.reqs
            if request.finished() or request.is_retracted
        }
        try:
            result = self.run_batch_resolve(
                batch, sched_output, pending_step, skip_rids=skip_rids
            )
        except Exception:
            batch.drop_inflight_step()
            raise
        if result is _FAILED_BATCH_RESULT:
            return
        elif self.async_prefill and batch.forward_mode.is_extend():
            self.emit_prefill_end_for_batch(batch)
        else:
            pass
        self.process_batch_result(batch, result)

    def process_owned_async(self, pending_decode: PendingDecode) -> None:
        try:
            self.resolve_and_process(
                pending_decode.batch,
                pending_decode.scheduler_output,
                pending_decode.device_step,
                is_device_ready=True,
            )
        except Exception as exc:
            self.handle_batch_failure(pending_decode.batch, exc)

    def resolve_pending_async(self) -> None:
        """Drain submitted steps in order."""
        if self.enable_overlap:
            while self.result_queue:
                batch, result = self.result_queue.popleft()
                self.process_batch_result(batch, result)
        elif self.session_bridge is not None:
            # note (Junnan Li): Wait before clearing ownership; clear before reentrant callbacks.
            if self.previous_pending_decode is not None:
                self.wait_async_device(
                    self.previous_pending_decode.batch,
                    self.previous_pending_decode.device_step,
                )
                pending_decode, self.previous_pending_decode = (
                    self.previous_pending_decode,
                    None,
                )
                self.process_owned_async(pending_decode)
            else:
                pass
            if self.async_pending is not None:
                self.wait_async_device(
                    self.async_pending.batch, self.async_pending.device_step
                )
                pending_decode, self.async_pending = self.async_pending, None
                self.process_owned_async(pending_decode)
            else:
                pass
        elif self.async_pending is None:
            return
        else:
            pending_decode = self.async_pending
            self.async_pending = None
            try:
                self.resolve_and_process(
                    pending_decode.batch,
                    pending_decode.scheduler_output,
                    pending_decode.device_step,
                )
            except Exception as exc:
                self.handle_batch_failure(pending_decode.batch, exc)

    def drop_stale_overrun(self, batch):
        """Drop reqs finished OR retracted by the just-completed drain from the
        stale fast-path batch, so run_batch does not forward/finalize them again
        (double-free of already-freed KV). Returns the filtered batch, or None if
        it empties.

        The dropped rows' step slots need no compensating free: the batch's
        prepare already advanced req.kv.kv_committed_len over them, and the
        drain's release_kv_cache frees or caches every committed slot, so
        a second free here would put a slot on the free list that the radix
        tree (or another request) still owns.
        """
        if batch is None or not batch.reqs:
            return batch
        else:
            pass
        drop = [r.finished() or r.is_retracted for r in batch.reqs]
        if not any(drop):
            return batch
        elif batch.beam_tail is not None:
            # note (zhumengzhiren): the event loop launches a beam batch behind a pending step instead of draining first; filtering here would strip the member rows this step was prepared with.
            raise RuntimeError(
                "a stale decode batch with beam member rows cannot drop finished requests"
            )
        else:
            pass
        keep = [i for i, d in enumerate(drop) if not d]
        out_cache_loc = batch.out_cache_loc
        forward_mode = batch.forward_mode
        if forward_mode is not None and forward_mode.is_extend():
            if batch.mix_running_indices is not None:
                raise RuntimeError(
                    "Omni does not support stale-row filtering for SGLang mixed "
                    "chunked-prefill batches"
                )
            else:
                pass
            # Note:(Wenyao Gao) extend/mixed batches carry per-token fields
            # (req i owns extend_lens[i] slots) that filter_batch leaves
            # stale; reslice them here. The asserted fields are never
            # populated on omni extend batches; trip instead of misslicing.
            assert (
                batch.input_embeds is None and batch.replace_embeds is None
            ), "unhandled per-token field on drop-stale extend batch"
            lens = batch.extend_lens
            starts = [0] * len(lens)
            for i in range(1, len(lens)):
                starts[i] = starts[i - 1] + lens[i - 1]
            keep_tokens = [
                t for i in keep for t in range(starts[i], starts[i] + lens[i])
            ]
            input_ids = batch.input_ids
            prefill_input_ids_cpu = batch.prefill_input_ids_cpu
            if input_ids is None and prefill_input_ids_cpu is None:
                raise RuntimeError(
                    "extend batch carries neither input_ids nor prefill_input_ids_cpu"
                )
            else:
                pass
            prefix_lens = batch.prefix_lens
            extend_logprob_start_lens = batch.extend_logprob_start_lens
            lp_token_ids = batch.extend_input_logprob_token_ids
            batch.filter_batch(keep_indices=keep)
            if input_ids is not None:
                batch.input_ids = input_ids[keep_tokens]
            else:
                batch.prefill_input_ids_cpu = prefill_input_ids_cpu[keep_tokens]
            if out_cache_loc is not None:
                batch.out_cache_loc = out_cache_loc[keep_tokens]
            else:
                pass
            batch.extend_lens = [lens[i] for i in keep]
            batch.extend_num_tokens = sum(batch.extend_lens)
            batch.prefix_lens = [prefix_lens[i] for i in keep]
            batch.extend_logprob_start_lens = [
                extend_logprob_start_lens[i] for i in keep
            ]
            if lp_token_ids is not None:
                # Note:(Wenyao Gao) every req contributes a segment of
                # lens[i] - start_lens[i] ids; not aligned with the token
                # slices above.
                if not batch.return_logprob:
                    batch.extend_input_logprob_token_ids = None
                else:
                    lp_lens = [
                        lens[i] - extend_logprob_start_lens[i] for i in range(len(lens))
                    ]
                    lp_starts = [0] * len(lp_lens)
                    for i in range(1, len(lp_lens)):
                        lp_starts[i] = lp_starts[i - 1] + lp_lens[i - 1]
                    keep_lp_tokens = [
                        t
                        for i in keep
                        for t in range(lp_starts[i], lp_starts[i] + lp_lens[i])
                    ]
                    batch.extend_input_logprob_token_ids = lp_token_ids[keep_lp_tokens]
            else:
                pass
        else:
            batch.filter_batch(keep_indices=keep)
            if out_cache_loc is not None:
                batch.out_cache_loc = out_cache_loc[keep]
            else:
                pass
        if batch.decoding_reqs:
            kept_ids = {id(r) for r in batch.reqs}
            batch.decoding_reqs = [r for r in batch.decoding_reqs if id(r) in kept_ids]
        else:
            pass
        return batch if batch.reqs else None

    @DynamicGradMode()
    def event_loop_async_decode(self) -> None:
        """Dispatch speculative execution or run ordinary launch/resolve lookahead."""
        if self.enable_overlap:
            self.event_loop_spec_overlap()
            return
        else:
            pass
        while self.running:
            self.increment_scheduler_iterations()
            self.process_admin_requests()
            self.drain_ready_requests()
            if not self.running and self.tp_size == 1:
                break
            elif self.pause_state.paused:
                self.process_admin_requests()
                self.resolve_pending_async()
                time.sleep(0.001)
                continue
            else:
                pass

            if (
                self.async_pending is not None
                and self.is_mixed_chunk
                and not (self.mixed_prefill_decode and self.async_prefill)
                and (
                    self.chunked_req is not None
                    or (self.waiting_queue and self.running_batch_admits_prefill())
                )
            ):
                # note (ratish): a mixed prefill built here would carry the running rows the pending step is about to finish, and drop_stale_overrun cannot reslice a mixed batch, so drain first. A mixed prefill that joins the lookahead launches with them instead, and their extra step is dropped as a decode step's is.
                self.resolve_pending_async()
            elif (
                self.async_decode_resolve_before_prefill
                and self.async_pending is not None
                and self.is_prefill_expected()
            ):
                self.resolve_pending_async()
                continue
            else:
                pass

            batch = self.get_next_batch_to_run()
            self.cur_batch = batch

            # Route through sync when the runner's collect has a sync-only
            # fallback (default True for runners not overriding lookahead_eligible).
            runner = self.model_runner
            # note (zhumengzhiren): draining first could finish a row of the prepared batch, and a batch with beam member rows cannot drop one, so it launches behind a pending step whatever its size.
            use_lookahead = (
                batch is not None
                and (
                    (
                        self.batch_is_decode(batch)
                        and (
                            len(batch.reqs) >= self.async_decode_min_batch_size
                            or (
                                self.async_pending is not None
                                and batch.beam_tail is not None
                            )
                        )
                    )
                    or self.is_async_prefill_batch(batch)
                )
                and (runner is None or runner.lookahead_eligible(batch))
            )

            if use_lookahead:
                try:
                    sched_output, pending_step = self.run_batch_launch(batch)
                except Exception as exc:
                    self.handle_batch_failure(batch, exc)
                else:
                    prev_pending = self.async_pending
                    self.async_pending = PendingDecode(
                        batch=batch.copy(),
                        scheduler_output=sched_output,
                        device_step=pending_step,
                    )
                    if prev_pending is not None:
                        if self.session_bridge is not None:
                            self.previous_pending_decode = prev_pending
                            self.wait_async_device(
                                prev_pending.batch, prev_pending.device_step
                            )
                            self.previous_pending_decode = None
                            self.process_owned_async(prev_pending)
                        else:
                            try:
                                self.resolve_and_process(
                                    prev_pending.batch,
                                    prev_pending.scheduler_output,
                                    prev_pending.device_step,
                                )
                            except Exception as exc:
                                self.handle_batch_failure(prev_pending.batch, exc)
                    else:
                        pass
                    # note (shichangs): Loop locals otherwise retain both steps and their model outputs after a drain.
                    del prev_pending, sched_output, pending_step
            else:
                # Prefill, empty batches, decode batches below the configured
                # threshold and batches the runner marks ineligible for the
                # lookahead all land here. Flush any in-flight lookahead step
                # first to keep ordering, which is also the drain when a batch
                # leaves the lookahead, then run this batch synchronously. Skip
                # the drain call when nothing is pending, since it would no-op.
                if self.async_pending is not None:
                    self.resolve_pending_async()
                    # Stale-batch overrun: batch was built (get_next_batch_to_run,
                    # top of loop) BEFORE this drain, which can finish OR retract reqs
                    # still present in it. Drop them before run_batch so they are not
                    # forwarded/finalized a second time (double-free of already-freed
                    # KV). Fast-path analogue of the _resolve_and_process drop.
                    batch = self.drop_stale_overrun(batch)
                    self.cur_batch = batch
                else:
                    pass
                if batch:
                    result = self.run_batch(batch)
                    if result is not _FAILED_BATCH_RESULT:
                        self.process_batch_result(batch, result)
                        del result
                    else:
                        pass
                else:
                    self._sched_idled = True  # noqa: leading-underscore
                    self.self_check_during_idle()
                    self.sleep_during_idle()

            self.last_batch = batch
            if envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.get():
                self.self_check_during_busy()
            else:
                pass

    def drain_inbox_for_request(self, request_id: str) -> None:
        retained: list[IncomingMessage] = []
        while True:
            try:
                msg = self.inbox.get_nowait()
            except _queue_mod.Empty:
                break
            if msg.request_id != request_id or (
                self.session_bridge is not None
                and msg.type == "new_request"
                and is_close_request(msg.data)
            ):
                retained.append(msg)
            else:
                pass
        for msg in retained:
            self.inbox.put(msg)

    def remember_completed_request(self, request_id: str) -> None:
        if request_id in self.completed_request_ids:
            return
        else:
            pass
        if len(self.completed_request_ids) >= _COMPLETED_REQUEST_ID_LIMIT:
            del self.completed_request_ids[next(iter(self.completed_request_ids))]
        else:
            pass
        self.completed_request_ids[request_id] = None
        self.pop_pending_stream_ingress(request_id)

    def get_pending_stream_budget(self) -> StreamIngressByteBudget:
        budget = getattr(self, "pending_stream_budget", None)
        if budget is None:
            budget = StreamIngressByteBudget()
            self.pending_stream_budget = budget
        else:
            pass
        return budget

    def set_pending_stream_byte_budget(
        self,
        *,
        max_host_bytes: int | None = None,
        max_device_bytes: int | None = None,
    ) -> None:
        budget = StreamIngressByteBudget(
            max_host_bytes=max_host_bytes,
            max_device_bytes=max_device_bytes,
        )
        for request_id, ingress in self.pending_stream_ingress.items():
            for chunk in ingress.chunks:
                budget.record(request_id, measure_stream_item_bytes(chunk))
        self.pending_stream_budget = budget

    def pending_stream_ingress_stats(self) -> StreamIngressStats:
        return self.get_pending_stream_budget().snapshot()

    def drain_pending_stream_chunks(
        self, request_id: str, ingress: PendingStreamIngress
    ) -> list[StreamItem]:
        buffered_chunks = ingress.chunks
        released = StreamPayloadBytes(
            host_bytes=ingress.host_bytes,
            device_bytes=ingress.device_bytes,
        )
        ingress.chunks = []
        ingress.host_bytes = 0
        ingress.device_bytes = 0
        self.get_pending_stream_budget().release_chunks(
            request_id, released, chunk_count=len(buffered_chunks)
        )
        return buffered_chunks

    def pop_pending_stream_ingress(
        self, request_id: str, *, evicted: bool = False
    ) -> PendingStreamIngress | None:
        ingress = self.pending_stream_ingress.pop(request_id, None)
        self.get_pending_stream_budget().release_request(request_id, evicted=evicted)
        return ingress

    def evict_pending_stream_request(self, request_id: str, reason: str) -> None:
        self.pop_pending_stream_ingress(request_id, evicted=True)
        deferred_payload = self.deferred_request_payloads.pop(request_id, None)
        self.dirty_deferred_request_ids.discard(request_id)
        if deferred_payload is not None:
            deferred_payload.prefetched_chunks = []
        else:
            pass
        self.remember_completed_request(request_id)
        if hasattr(self, "outbox"):
            self.outbox.put(
                OutgoingMessage(
                    request_id=request_id,
                    type="error",
                    data=RuntimeError(reason),
                )
            )
        else:
            pass

    def enforce_pending_stream_byte_budget(self, incoming_request_id: str) -> bool:
        """Enforce host/device byte limits on pending pre-admission stream chunks.

        Evicts oldest other pending requests first. If the incoming request
        alone exceeds the configured budget, evicts and fails it so a single
        stalled request cannot exhaust host or GPU memory. Returns False if
        incoming_request_id was itself evicted.
        """
        budget = self.get_pending_stream_budget()
        if not budget.is_over_budget():
            return True
        else:
            pass

        evicted_ids: list[str] = []
        while budget.is_over_budget():
            victim_id = next(
                (
                    rid
                    for rid in self.pending_stream_ingress
                    if rid != incoming_request_id
                ),
                None,
            )
            if victim_id is None:
                break
            else:
                pass
            evicted_ids.append(victim_id)
            self.evict_pending_stream_request(
                victim_id,
                "Pending stream ingress exceeded byte budget; oldest buffered request evicted",
            )

        if evicted_ids:
            logger.warning(
                f"OmniScheduler evicted {len(evicted_ids)} pending stream request(s) "
                "to enforce byte budget "
                f"(host_bytes={budget.host_bytes}/{budget.max_host_bytes} "
                f"device_bytes={budget.device_bytes}/{budget.max_device_bytes})"
            )
        else:
            pass

        if (
            budget.is_over_budget()
            and incoming_request_id in self.pending_stream_ingress
        ):
            reason = (
                f"Pending stream ingress for {incoming_request_id} exceeded byte budget "
                f"(host_bytes={budget.host_bytes}/{budget.max_host_bytes}, "
                f"device_bytes={budget.device_bytes}/{budget.max_device_bytes})"
            )
            logger.warning(reason)
            self.evict_pending_stream_request(incoming_request_id, reason)
            return False
        else:
            return True

    def reserve_pending_stream_request(self, request_id: str) -> None:
        pending = self.pending_stream_ingress
        if request_id in pending:
            return
        else:
            pass
        if len(pending) < _PENDING_STREAM_REQUEST_LIMIT:
            return
        else:
            pass

        # Oldest-first: stale entries go before a request that is about to be
        # admitted.
        evict_count = len(pending) - _PENDING_STREAM_REQUEST_RETAINED + 1
        for stale_request_id in list(islice(pending, evict_count)):
            self.pop_pending_stream_ingress(stale_request_id, evicted=True)
        logger.warning(
            "OmniScheduler evicted %d pending stream request(s) after reaching "
            "the %d-request limit",
            evict_count,
            _PENDING_STREAM_REQUEST_LIMIT,
        )

    def close_completed_request(self, req: Req) -> bool:
        request_id = req.rid
        bridge = self.session_bridge
        if bridge is not None:
            bridge.complete(request_id, req.omni_data)
        else:
            pass
        with self.request_admission_lock:
            detach_request_data(req)
            self.remember_completed_request(request_id)
            abort_cleanup_needed = request_id in self.aborted_request_ids
        self.first_emit_done.discard(request_id)
        self.prefill_start_done.discard(request_id)
        self.prefill_end_done.discard(request_id)
        return abort_cleanup_needed

    def find_request_data(
        self, request_id: str
    ) -> RequestDataT | SGLangARRequestData | None:
        # Scan all batches a live req can sit in during prefill→decode handoff.
        for batch in (
            self.running_batch,
            self.cur_batch,
            self.last_batch,
            *self.pending_batches(),
        ):
            if batch is None:
                continue
            else:
                pass
            for req in batch.reqs:
                if req.rid == request_id:
                    return (
                        req.omni_data
                    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
                else:
                    pass
        for req in self.waiting_queue:
            if req.rid == request_id:
                return (
                    req.omni_data
                )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            else:
                pass
        return None

    @staticmethod
    def append_stream_chunk_default(
        req_data: RequestDataT | SGLangARRequestData,
        chunk: StreamItem,
    ) -> None:
        stream_chunks = getattr(req_data, "stream_chunks", None)
        if stream_chunks is None:
            stream_chunks = deque()
            req_data.stream_chunks = stream_chunks
        else:
            pass
        stream_chunks.append(chunk)

    def append_stream_chunk(
        self, req_data: RequestDataT | SGLangARRequestData, chunk: StreamItem
    ) -> None:
        if self.stream_chunk_handler is None:
            self.append_stream_chunk_default(req_data, chunk)
            return
        else:
            pass
        self.stream_chunk_handler(req_data, chunk)

    def mark_stream_done(
        self,
        req_data: RequestDataT | SGLangARRequestData,
    ) -> None:
        if self.stream_done_handler is None:
            req_data.stream_done = True
            return
        else:
            pass
        self.stream_done_handler(req_data)
