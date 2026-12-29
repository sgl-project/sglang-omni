# SPDX-License-Identifier: Apache-2.0
"""Stage — IO shell for pipeline processing.

Handles: control plane messaging, data plane (relay) IO, input aggregation,
stream chunk routing, abort tracking, profiling.

Dispatches all compute to scheduler (OmniScheduler or SimpleScheduler).
"""

from __future__ import annotations

import asyncio
import gc
import inspect
import logging
import os
import queue as _queue_mod
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import replace
from functools import partial
from typing import (
    TYPE_CHECKING,
    Awaitable,
    Callable,
    Literal,
    Protocol,
    runtime_checkable,
)

import torch

from sglang_omni.comm import stage_io
from sglang_omni.comm.data_ref import DataKind, DataRef
from sglang_omni.comm.engine import CommEngine, KVTransferCancelled, KVTransferRejected
from sglang_omni.comm.kv_transfer import KVPageTransfer
from sglang_omni.comm.router import CommRouter
from sglang_omni.pipeline.control_plane import StageControlPlane
from sglang_omni.pipeline.local_dispatch import LocalStageDispatcher, LocalStreamChunk
from sglang_omni.pipeline.replicas import ReplicaTopology
from sglang_omni.pipeline.stage.input import DirectInput, InputHandler
from sglang_omni.pipeline.stage.stream_queue import StreamItem, StreamQueue
from sglang_omni.pipeline.tp_control import (
    TPFollowerControlPlane,
    TPLeaderFanout,
    TPWorkMessage,
)
from sglang_omni.platforms import current_platform
from sglang_omni.profiler.comm_trace import emit as _comm_trace
from sglang_omni.profiler.event_recorder import emit as _emit_event
from sglang_omni.profiler.event_recorder import get_recorder as _get_recorder
from sglang_omni.profiler.event_recorder import set_active_stage as _set_active_stage
from sglang_omni.proto import (
    AdminMessage,
    AdminOperation,
    AdminResult,
    AdminResultMessage,
    CompleteMessage,
    DataAckMessage,
    DataReadyMessage,
    FreezeGCMessage,
    ProfilerStartMessage,
    ProfilerStopMessage,
    ShutdownMessage,
    StageInfo,
    StagePayload,
    StreamMessage,
    SubmitMessage,
)
from sglang_omni.proto.admin import ADMIN_CACHE_STATS, ADMIN_FLUSH_CACHE
from sglang_omni.proto.messages import StreamChunkBatchMessage, StreamConsumedMessage
from sglang_omni.proto.request import RoutedPayloads
from sglang_omni.proto.session import (
    SessionIdentityDict,
    SessionOperation,
    find_session_operation,
)
from sglang_omni.proto.streams import (
    CONTROL,
    INTERRUPT,
    RESUME_OUTPUT,
    SESSION_CONTROL,
    YIELD_OUTPUT,
)
from sglang_omni.relay.base import Relay
from sglang_omni.scheduling.message import (
    IncomingMessage,
    OutgoingMessage,
    ResultOwningScheduler,
    StageScheduler,
    StreamBacklogLimitedScheduler,
    StreamConsumptionReportingScheduler,
    StreamSentCallback,
)
from sglang_omni.scheduling.stage_cache import (
    PROCESS_STAGE_CACHES,
    StageCacheRegistry,
    stage_cache_scope,
)
from sglang_omni.scheduling.stream_backlog import StreamBacklogLimit
from sglang_omni.serve.stage_routes import StageHttpServer, StageRoutesError
from sglang_omni.utils.process import name_native_thread

if TYPE_CHECKING:
    from sglang_omni.scheduling.omni_scheduler import AdminActionResult
else:
    pass

TorchProfiler = current_platform.get_torch_profiler()

logger = logging.getLogger(__name__)

_SCHEDULER_THREAD_JOIN_TIMEOUT_S = 5.0
_OUTBOX_DRAIN_BATCH_SIZE = 64
BATCHED_STREAM_CHUNK_BYTES_LIMIT = 16 * 1024


GetNextFn = Callable[[str, object], str | list[str] | None]
GetStreamDoneTargetsFn = Callable[[str, object], str | list[str] | None]
SCHEDULER_THREAD_PROFILER_ENV = "SGLANG_TORCH_PROFILER_SCHEDULER_THREAD"
# note (Estella Liu): the scheduler thread publishes its id first, so this only guards startup order.
SCHEDULER_THREAD_READY_TIMEOUT_S = 30.0
# note (Estella Liu): matches the scheduler's profiler admin timeout, so a queued stop can still export its trace.
PROFILER_SHUTDOWN_DRAIN_TIMEOUT_S = 30.0
TorchProfilerMode = Literal["direct", "scheduler_owner", "scheduler_sibling"]


class ProfilerOperation(Protocol):
    def __call__(self) -> None:
        """Run one blocking profiler control step."""


@runtime_checkable
class SchedulerThreadProfilerControl(Protocol):
    """Scheduler that can start and stop the torch profiler on its own thread."""

    def start_torch_profiler(
        self, trace_path_template: str, run_id: str | None
    ) -> AdminActionResult: ...

    def stop_torch_profiler(self, run_id: str | None) -> AdminActionResult: ...

    def wait_until_scheduler_thread_ready(self, timeout_s: float) -> bool: ...


def error_text(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


class ProcessFailureCallback(Protocol):
    def __call__(self) -> None:
        """Notify the owner before process cleanup can block."""


class ReceiveStep(Protocol):
    def __call__(self, predecessor: asyncio.Future[None] | None) -> Awaitable[None]:
        """Start one lane's receive work, which waits on the predecessor before routing."""


class Stage:
    """IO shell for one pipeline stage.

    All stage compute is dispatched through the scheduler inbox/outbox
    contract, independent of scheduler implementation.

    Note on role: role="single" means this stage owns its own ZMQ
    control plane and relay reader (i.e. it is NOT a TP follower). It does
    **not** imply this stage has its OS process to itself — since the
    declarative topology PR, multiple role="single" stages can share
    one OS process (and one asyncio event loop). When they do, they share
    a failure domain: see _run_process in stage_workers.py.
    role="leader" / role="follower" continue to denote TP rank 0
    vs rank > 0 within a multi-rank TP stage; TP stages must own their OS
    process exclusively.
    """

    def __init__(
        self,
        name: str,
        role: Literal["single", "leader", "follower"],
        get_next: GetNextFn,
        gpu_id: int | None,
        endpoints: dict[str, str],
        control_plane: StageControlPlane | TPFollowerControlPlane | None,
        rank_endpoints: dict[str, tuple[str, ...]] | None = None,
        tp_rank: int = 0,
        tp_size: int = 1,
        placement_gpu_id: int | None = None,
        input_handler: InputHandler | None = None,
        relay: Relay | None = None,
        comm_config: Mapping[str, int | float | str | None] | None = None,
        scheduler: StageScheduler | None = None,
        project_payload: (
            dict[str, Callable[[StagePayload], StagePayload]] | None
        ) = None,
        stream_targets: list[str] | None = None,
        max_unconsumed_stream_chunks: dict[str, int] | None = None,
        stream_consumption_sources: set[str] | None = None,
        get_stream_done_targets: GetStreamDoneTargetsFn | None = None,
        gpu_stage_names: set[str] | None = None,
        stage_gpu_ids: dict[str, tuple[int, ...]] | None = None,
        remote_stage_names: set[str] | None = None,
        same_process_targets: set[str] | None = None,
        local_dispatcher: LocalStageDispatcher | None = None,
        can_accept_stream_before_payload: bool = False,
        disable_direct_cuda_ipc_payload: bool = False,
        tp_fanout: TPLeaderFanout | None = None,
        is_terminal: bool = False,
        replica_topology: dict[str, list[str]] | None = None,
        allow_child_processes: bool = False,
        http_socket_path: str | None = None,
        process_failure_callback: ProcessFailureCallback | None = None,
        torch_profiler_owner: bool = False,
        torch_profiler_process_has_owner: bool = False,
        stage_caches: StageCacheRegistry | None = None,
        process_cache_owner: str | None = None,
    ) -> None:
        self.process_failure_callback: ProcessFailureCallback | None = (
            process_failure_callback
        )
        self.name = name
        self.role = role
        self.get_next = get_next
        self.gpu_id = gpu_id
        # The host of a native engine that owns subprocesses never computes on
        # the device itself, so its threads do not pin a CUDA device either.
        self.allow_child_processes = allow_child_processes
        self.endpoints = endpoints
        self.control_plane = control_plane
        self.input_handler = input_handler or DirectInput()
        self.scheduler = scheduler
        self.stage_caches: StageCacheRegistry = stage_caches or StageCacheRegistry()
        self.process_cache_owner: str = process_cache_owner or name
        # Resolved once, so stages whose scheduler owns nothing route as before.
        self.result_owner = (
            scheduler if isinstance(scheduler, ResultOwningScheduler) else None
        )
        self.project_payload = project_payload or {}
        self.stream_targets = stream_targets or []
        self.stream_backlog_limit: StreamBacklogLimit | None
        if not max_unconsumed_stream_chunks:
            self.stream_backlog_limit = None
        elif isinstance(scheduler, StreamBacklogLimitedScheduler):
            self.stream_backlog_limit = StreamBacklogLimit(max_unconsumed_stream_chunks)
            scheduler.limit_stream_backlog(self.stream_backlog_limit)
        else:
            raise TypeError(
                f"Stage {name!r} limits its unconsumed stream chunks, but its scheduler cannot wait for its stream consumers"
            )
        self.stream_consumption_sources = frozenset(stream_consumption_sources or ())
        if not self.stream_consumption_sources:
            pass
        elif isinstance(scheduler, StreamConsumptionReportingScheduler):
            scheduler.stream_consumption_sources = self.stream_consumption_sources
        else:
            raise TypeError(
                f"Stage {name!r} must report the stream chunks it takes from {sorted(stream_consumption_sources)}, but its scheduler does not report them"
            )
        self.get_stream_done_targets = get_stream_done_targets
        self.same_process_targets = same_process_targets or set()
        self.local_dispatcher = local_dispatcher
        self.can_accept_stream_before_payload = can_accept_stream_before_payload
        self.disable_direct_cuda_ipc_payload = disable_direct_cuda_ipc_payload
        self.tp_fanout = tp_fanout
        self.is_terminal = is_terminal
        self.torch_profiler_process_has_owner = (
            torch_profiler_process_has_owner or torch_profiler_owner
        )
        self.profiler_control: SchedulerThreadProfilerControl | None
        if not torch_profiler_owner:
            self.profiler_control = None
        elif isinstance(scheduler, SchedulerThreadProfilerControl):
            self.profiler_control = scheduler
        else:
            raise TypeError(
                f"Stage {name!r} is configured as the Torch profiler owner, but its scheduler does not implement scheduler-thread profiler control"
            )
        self.owns_external_io = role in {"single", "leader"}
        # Only the instance that owns external I/O serves the stage's routes.
        self.http_socket_path = http_socket_path if self.owns_external_io else None
        self.http_server: StageHttpServer | None = None
        self.replica_topology = ReplicaTopology.from_dict(replica_topology)
        self.replica_bindings: dict[str, dict[str, int]] = {}

        self.comm = CommEngine(
            CommRouter(
                stage_name=name,
                gpu_id=self.gpu_id,
                placement_gpu_id=placement_gpu_id,
                same_process_targets=self.same_process_targets,
                gpu_stage_names=gpu_stage_names or set(),
                stage_gpu_ids=stage_gpu_ids,
                remote_stage_names=remote_stage_names or set(),
                comm_config=comm_config or {},
                injected_relay=relay,
            ),
            tp_rank=tp_rank,
            tp_size=tp_size,
            rank_endpoints=rank_endpoints,
            task_done_callback=self.on_background_task_done,
        )
        for pool, receiver in getattr(scheduler, "kv_registrations", ()):
            self.comm.register_kv_pool(pool)
            if receiver is not None:
                self.comm.register_kv_receiver(pool.pool_id, receiver)
            else:
                pass

        self.running = False
        self.aborted: OrderedDict[str, None] = OrderedDict()
        self.completed_requests: dict[str, int] = {}
        self.request_generations: dict[str, int] = {}
        self.active_requests: set[str] = set()
        self.stream_queue: StreamQueue | None = None
        self.stream_chunk_counters: dict[tuple[str, str], int] = {}
        self.first_stream_chunk_seen: set[str] = set()
        self.local_stream_targets: dict[str, set[str]] = {}
        self.nonlocal_stream_targets: dict[str, set[str]] = {}
        self.receive_tasks: set[asyncio.Task[None]] = set()
        self.receive_lane_tails: dict[tuple[str, str], asyncio.Future[None]] = {}
        self.profiler_operation_queue: asyncio.Queue[ProfilerOperation] | None = None
        self.profiler_operation_worker: asyncio.Task[None] | None = None
        # note (Estella Liu): shutdown stops new profiler work from queueing; abandoned tells work already in the executor to skip a scheduler being torn down.
        self.profiler_shutdown = threading.Event()
        self.profiler_lane_abandoned = threading.Event()
        self.scheduler_thread: threading.Thread | None = None
        self.outbox_waiter: ThreadPoolExecutor | None = None
        self.outbox_task: asyncio.Task[None] | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.scheduler_crash_error: BaseException | None = None
        self.background_task_error: BaseException | None = None
        set_stage_busy_check = getattr(scheduler, "set_stage_busy_check", None)
        if callable(set_stage_busy_check):
            set_stage_busy_check(self.is_stage_busy_for_flush)
        else:
            pass

    def record_replica_bindings(
        self, request_id: str, bindings: dict[str, int] | None
    ) -> None:
        if not bindings:
            return
        else:
            pass
        # Note (kaige): aborted requests may still have messages in flight,
        # while successful IDs can be reused after their coordinator owner closes.
        if request_id in self.aborted:
            return
        else:
            pass
        self.replica_bindings.setdefault(request_id, dict(bindings))

    def logical_source(self, from_stage: str) -> str:
        """Convert an incoming physical source name to its logical stage name.

        Note (kaige): senders identify themselves by instance name so transport
        acks and telemetry stay per-replica, but fan-in sources, wait_for_fn,
        and stream routing are all declared against logical names. Names that
        are not registered replica instances pass through unchanged.
        """
        return self.replica_topology.logical_name(from_stage)

    def resolve_target_instance(self, request_id: str, target: str) -> str:
        if not self.replica_topology.is_replicated(target):
            return target
        else:
            pass
        bindings = self.replica_bindings.get(request_id)
        replica_id = None if bindings is None else bindings.get(target)
        if replica_id is None:
            raise RuntimeError(
                f"Stage {self.name}: no replica binding for target {target!r} "
                f"(req={request_id})"
            )
        else:
            pass
        return self.replica_topology.resolve(target, replica_id)

    async def start(self) -> None:
        if self.running:
            return
        else:
            pass
        await self.control_plane.start()
        await self.comm.start()
        self.loop = asyncio.get_running_loop()
        self.running = True

        # Start scheduler in dedicated thread
        if self.scheduler is not None:
            serving_thread_ready = threading.Event()
            warmup_error: Exception | None = None

            def _run_scheduler() -> None:
                nonlocal warmup_error
                name_native_thread()
                try:
                    try:
                        # Active-stage binding so emit(stage=None) from
                        # scheduler-thread descendants resolves to this stage.
                        _set_active_stage(self.name)
                        if self.gpu_id is not None and not self.allow_child_processes:
                            current_platform.set_device(
                                current_platform.get_device(int(self.gpu_id))
                            )
                            logger.info(
                                "Scheduler thread for stage %s set %s device to %s",
                                self.name,
                                current_platform.device_type,
                                self.gpu_id,
                            )
                        else:
                            pass
                        self.scheduler.warm_up_serving_thread()
                    except Exception as exc:
                        warmup_error = exc
                        raise
                    finally:
                        serving_thread_ready.set()
                    self.scheduler.start()
                except Exception as exc:
                    logger.exception("Scheduler thread for stage %s crashed", self.name)
                    if self.process_failure_callback is not None:
                        self.process_failure_callback()
                    else:
                        pass
                    self.running = False
                    loop = self.loop
                    if loop is not None and not loop.is_closed():
                        asyncio.run_coroutine_threadsafe(
                            self.handle_scheduler_crash(exc),
                            loop,
                        )
                    else:
                        pass

            def run_scheduler_with_cache_scope() -> None:
                with stage_cache_scope(self.stage_caches):
                    _run_scheduler()

            self.scheduler_thread = threading.Thread(
                target=run_scheduler_with_cache_scope,
                name=f"scheduler-{self.name}",
                daemon=True,
            )
            self.scheduler_thread.start()
            await asyncio.to_thread(serving_thread_ready.wait)
            if warmup_error is not None:
                raise warmup_error
            else:
                pass
        else:
            pass
        if self.http_socket_path is not None:
            await self.start_http_routes(self.http_socket_path)
        else:
            pass

        logger.info("Stage %s started", self.name)

    async def start_http_routes(self, socket_path: str) -> None:
        """Serve the scheduler's HTTP app before the stage reports ready."""
        app_factory = getattr(self.scheduler, "http_app", None)
        if not callable(app_factory):
            raise StageRoutesError(
                f"Stage {self.name} declares http_routes, but its scheduler "
                f"{type(self.scheduler).__name__} provides no http_app()"
            )
        else:
            pass
        app = await asyncio.to_thread(app_factory)
        server = StageHttpServer(self.name, app, socket_path)
        await asyncio.to_thread(server.start)
        self.http_server = server
        logger.info("Stage %s serves its HTTP routes", self.name)

    async def stop(self) -> None:
        self.running = False
        cleanup_error: Exception | None = None

        def _record_cleanup_error(component: str, exc: Exception) -> None:
            nonlocal cleanup_error
            logger.warning(
                "Stage %s %s cleanup failed: %s",
                self.name,
                component,
                exc,
                exc_info=True,
            )
            if cleanup_error is None:
                cleanup_error = exc
            else:
                pass

        # The routes stop first, so no new request reaches a stopping scheduler.
        http_server = self.http_server
        self.http_server = None
        if http_server is not None:
            try:
                await asyncio.to_thread(
                    http_server.stop, _SCHEDULER_THREAD_JOIN_TIMEOUT_S
                )
            except Exception as exc:
                _record_cleanup_error("HTTP routes", exc)
        else:
            pass
        receive_tasks = list(self.receive_tasks)
        for task in receive_tasks:
            task.cancel()
        await asyncio.gather(*receive_tasks, return_exceptions=True)
        self.receive_tasks.clear()
        self.receive_lane_tails.clear()
        await self.shutdown_profiler_operations()
        if self.scheduler is not None:
            is_speculative_overlap = getattr(self.scheduler, "enable_overlap", False)
            try:
                self.scheduler.stop()
            except Exception as exc:
                _record_cleanup_error("scheduler", exc)
            # Note: (Jiaxin Deng) the scheduler thread emits its terminal
            # model-path events from its own finally, and the MPS validation
            # stage reads those files right after stop() returns, so wait for
            # the thread instead of letting a daemon thread be reclaimed at
            # process exit.
            scheduler_thread = self.scheduler_thread
            if scheduler_thread is not None:
                try:
                    # note (YzXiao): the parent process enforces the shutdown deadline while speculative work drains.
                    await asyncio.to_thread(
                        scheduler_thread.join,
                        (
                            None
                            if is_speculative_overlap
                            else _SCHEDULER_THREAD_JOIN_TIMEOUT_S
                        ),
                    )
                except Exception as exc:
                    _record_cleanup_error("scheduler thread", exc)
                else:
                    if scheduler_thread.is_alive():
                        logger.warning(
                            f"Stage {self.name} scheduler thread did not stop within "
                            f"{_SCHEDULER_THREAD_JOIN_TIMEOUT_S:g}s"
                        )
                    else:
                        self.scheduler_thread = None
            else:
                pass
        else:
            pass
        await self.finish_outbox_drain()
        try:
            self.control_plane.close()
        except Exception as exc:
            _record_cleanup_error("control plane", exc)
        if self.tp_fanout is not None:
            try:
                self.tp_fanout.close()
            except Exception as exc:
                _record_cleanup_error("TP fanout", exc)
        else:
            pass
        try:
            await self.comm.close()
        except Exception as exc:
            _record_cleanup_error("comm", exc)
        recorder = _get_recorder()
        recorder.release_stage(self.name)
        logger.info("Stage %s stopped", self.name)
        if cleanup_error is not None:
            raise RuntimeError(f"Stage {self.name} cleanup failed") from cleanup_error
        else:
            pass

    async def run(self) -> None:
        await self.start()

        abort_task = asyncio.create_task(self.abort_listener())
        outbox_task = asyncio.create_task(self.drain_outbox())
        self.outbox_task = outbox_task
        abort_task.add_done_callback(
            lambda task: self.on_background_task_done(task, "abort listener")
        )
        outbox_task.add_done_callback(
            lambda task: self.on_background_task_done(task, "outbox drain")
        )

        try:
            while self.running:
                msg = await self.control_plane.recv()
                if (
                    self.role == "leader"
                    and self.tp_fanout is not None
                    and isinstance(
                        msg,
                        (
                            ShutdownMessage,
                            FreezeGCMessage,
                            ProfilerStartMessage,
                            ProfilerStopMessage,
                            AdminMessage,
                        ),
                    )
                ):
                    await self.tp_fanout.fanout_control(msg)
                else:
                    pass
                if isinstance(msg, ShutdownMessage):
                    break
                else:
                    pass
                if isinstance(msg, TPWorkMessage):
                    await self.execute(msg.data)
                    continue
                else:
                    pass
                await self.handle_message(msg)
        except asyncio.CancelledError:
            pass
        except Exception:
            if self.scheduler_crash_error is None:
                if self.process_failure_callback is not None:
                    self.process_failure_callback()
                else:
                    pass
                raise
            else:
                pass
        finally:
            await self.stop()
            abort_task.cancel()
            outbox_task.cancel()
            with suppress(asyncio.CancelledError):
                await abort_task
            with suppress(asyncio.CancelledError):
                await outbox_task
            if self.background_task_error is not None:
                raise self.background_task_error
            else:
                pass
            if self.scheduler_crash_error is not None:
                raise RuntimeError(
                    f"Scheduler thread for stage {self.name} crashed"
                ) from self.scheduler_crash_error
            else:
                pass

    async def handle_message(
        self,
        msg: (
            SubmitMessage
            | DataAckMessage
            | DataReadyMessage
            | StreamChunkBatchMessage
            | StreamConsumedMessage
            | FreezeGCMessage
            | ProfilerStartMessage
            | ProfilerStopMessage
            | AdminMessage
        ),
    ) -> None:
        if isinstance(msg, SubmitMessage):
            await self.on_submit(msg)
        elif isinstance(msg, DataAckMessage):
            self.comm.ack_transfer(msg)
        elif isinstance(msg, DataReadyMessage):
            self.schedule_receive_task(msg)
        elif isinstance(msg, StreamChunkBatchMessage):
            self.schedule_stream_chunk_batch(msg)
        elif isinstance(msg, StreamConsumedMessage):
            self.on_stream_consumed(msg.request_id, msg.from_stage, msg.chunk_count)
        elif isinstance(msg, FreezeGCMessage):
            gc.freeze()
        elif isinstance(msg, ProfilerStartMessage):
            self.on_profiler_start(msg)
        elif isinstance(msg, ProfilerStopMessage):
            self.on_profiler_stop(msg)
        elif isinstance(msg, AdminMessage):
            await self.on_admin(msg)
        else:
            pass

    def schedule_receive_task(
        self,
        msg: DataReadyMessage,
    ) -> None:
        is_stream_signal = msg.is_done or msg.error is not None
        is_stream_chunk = not is_stream_signal and msg.chunk_id is not None
        if is_stream_signal:
            if self.is_retired_stream_request(msg.request_id, msg.generation):
                return
            else:
                pass
            self.record_request_generation(msg.request_id, msg.generation)
            handler = self.on_stream_signal
            label = f"stream signal {msg.request_id}:{msg.from_stage}"
        elif is_stream_chunk:
            if self.drops_retired_stream_chunk(
                msg.request_id, msg.from_stage, msg.generation
            ):
                self.schedule_lane_task(
                    (msg.request_id, msg.from_stage),
                    f"discard stream chunk {msg.request_id}:{msg.from_stage}:{msg.chunk_id}",
                    lambda predecessor: self.discard_stream_chunk_data(msg),
                )
                return
            else:
                pass
            self.record_request_generation(msg.request_id, msg.generation)
            handler = self.on_stream_chunk
            label = f"stream chunk {msg.request_id}:{msg.from_stage}:{msg.chunk_id}"
        else:
            if self.is_stale_request_generation(msg.request_id, msg.generation):
                self.schedule_lane_task(
                    (msg.request_id, msg.from_stage),
                    f"discard stale data {msg.request_id}:{msg.from_stage}",
                    lambda predecessor: self.discard_data(msg),
                )
                return
            else:
                pass
            self.record_request_generation(msg.request_id, msg.generation)
            handler = self.on_data_ready
            label = f"data {msg.request_id}:{msg.from_stage}"
        self.record_replica_bindings(msg.request_id, msg.replica_bindings)
        self.schedule_lane_task(
            (msg.request_id, msg.from_stage), label, partial(handler, msg)
        )

    def schedule_lane_task(
        self, lane: tuple[str, str], label: str, step: ReceiveStep
    ) -> None:
        """Run the step as a task behind the lane's earlier receive work."""
        predecessor = self.receive_lane_tails.get(lane)
        completion: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.receive_lane_tails[lane] = completion
        task = asyncio.create_task(
            self.run_receive_task(
                step(predecessor),
                lane,
                predecessor,
                completion,
            )
        )
        self.receive_tasks.add(task)
        task.add_done_callback(self.receive_tasks.discard)
        task.add_done_callback(lambda done: self.on_background_task_done(done, label))

    def schedule_stream_chunk_batch(self, msg: StreamChunkBatchMessage) -> None:
        """Route each chunk now, or behind its own request's unfinished receive work."""
        try:
            chunks = stage_io.unpack_stream_chunk_batch(msg)
        except Exception as exc:
            logger.error(
                f"Stage {self.name}: stream chunk batch from {msg.from_stage} failed to unpack: {exc}"
            )
            generations = (
                msg.generations
                if msg.generations is not None
                and len(msg.generations) == len(msg.request_ids)
                else None
            )
            failed_requests: dict[str, int] = {}
            for index, request_id in enumerate(msg.request_ids):
                raw_chunk_gen = generations[index] if generations is not None else None
                if (
                    isinstance(raw_chunk_gen, int)
                    and not isinstance(raw_chunk_gen, bool)
                    and raw_chunk_gen >= 0
                ):
                    chunk_gen = raw_chunk_gen
                else:
                    chunk_gen = 0
                if self.is_retired_stream_request(request_id, chunk_gen):
                    self.report_dropped_stream_chunk(request_id, msg.from_stage)
                else:
                    pass
                previous_gen = failed_requests.get(request_id)
                if previous_gen is None or chunk_gen > previous_gen:
                    failed_requests[request_id] = chunk_gen
                else:
                    pass
            for request_id, generation in failed_requests.items():
                self.schedule_lane_task(
                    (request_id, msg.from_stage),
                    f"stream chunk batch {request_id}:{msg.from_stage}",
                    partial(
                        self.fail_stream_chunk_batch,
                        request_id,
                        msg.from_stage,
                        exc,
                        generation=generation,
                    ),
                )
            return
        for chunk in chunks:
            request_id = chunk.request_id
            if self.drops_retired_stream_chunk(
                request_id, msg.from_stage, chunk.generation
            ):
                continue
            else:
                pass
            self.record_request_generation(request_id, chunk.generation)
            self.record_replica_bindings(
                request_id, msg.replica_bindings.get(request_id)
            )
            self.active_requests.add(request_id)
            lane = (request_id, msg.from_stage)
            # note (ratish): a lane with no unfinished receive work holds nothing this chunk must follow, so it goes straight to the scheduler.
            if lane not in self.receive_lane_tails and (
                self.open_pre_payload_stream_if_allowed(
                    request_id, generation=chunk.generation
                )
            ):
                self.route_stream_item(
                    request_id, self.received_stream_item(msg.from_stage, chunk)
                )
            else:
                self.schedule_lane_task(
                    lane,
                    f"stream chunk {request_id}:{msg.from_stage}:{chunk.chunk_id}",
                    partial(self.route_batched_stream_chunk, msg.from_stage, chunk),
                )

    async def route_batched_stream_chunk(
        self,
        from_stage: str,
        chunk: stage_io.BatchedStreamChunk,
        predecessor: asyncio.Future[None] | None,
    ) -> None:
        await self.wait_for_receive_predecessor(predecessor)
        if self.drops_retired_stream_chunk(
            chunk.request_id, from_stage, chunk.generation
        ):
            return
        else:
            pass
        item = self.received_stream_item(from_stage, chunk)
        await self.route_stream_item_or_fail(
            chunk.request_id, item, generation=chunk.generation
        )

    def received_stream_item(
        self, from_stage: str, chunk: stage_io.BatchedStreamChunk
    ) -> StreamItem:
        """Record a batched chunk as received where it is routed, as a per-message chunk is."""
        self.emit_stream_chunk_received(
            request_id=chunk.request_id,
            from_stage=from_stage,
            chunk_id=chunk.chunk_id,
            session_sampling_identity=chunk.session_sampling_identity,
        )
        _comm_trace(
            "comm_stream_read",
            request_id=chunk.request_id,
            from_stage=from_stage,
            to_stage=self.name,
            chunk_id=chunk.chunk_id,
            transport="inline",
            bytes=chunk.data.nbytes,
        )
        return StreamItem(
            chunk_id=chunk.chunk_id,
            data=chunk.data,
            from_stage=self.logical_source(from_stage),
            metadata=chunk.metadata,
        )

    async def fail_stream_chunk_batch(
        self,
        request_id: str,
        from_stage: str,
        error: Exception,
        predecessor: asyncio.Future[None] | None,
        *,
        generation: int = 0,
    ) -> None:
        await self.wait_for_receive_predecessor(predecessor)
        await self.queue_stream_error(
            request_id, from_stage, error, generation=generation
        )

    async def run_receive_task(
        self,
        coro: Awaitable[None],
        lane: tuple[str, str],
        predecessor: asyncio.Future[None] | None,
        completion: asyncio.Future[None],
    ) -> None:
        try:
            await coro
        finally:
            if predecessor is not None:
                await predecessor
            else:
                pass
            if not completion.done():
                completion.set_result(None)
            else:
                pass
            if self.receive_lane_tails.get(lane) is completion:
                self.receive_lane_tails.pop(lane, None)
            else:
                pass

    @staticmethod
    async def wait_for_receive_predecessor(
        predecessor: asyncio.Future[None] | None,
    ) -> None:
        if predecessor is not None:
            await predecessor
        else:
            pass

    async def on_submit(self, msg: SubmitMessage) -> None:
        request_id = msg.request_id
        if request_id in self.aborted:
            # A new coordinator admission needs an explicit answer. Late
            # downstream data still follows the silent stale-result path. The
            # message keeps the duplicate ID form so both map to one status.
            await self.send_failure(
                request_id,
                f"Request {request_id} (retired after abort or failure, use a "
                "fresh request ID) already exists",
            )
            return
        else:
            pass
        completed_gen = self.completed_requests.get(request_id)
        generation = msg.generation
        if generation == 0 and completed_gen is not None:
            generation = completed_gen + 1
        else:
            pass
        self.record_request_generation(request_id, generation)
        if generation == 0:
            self.completed_requests.pop(request_id, None)
        else:
            pass
        self.record_replica_bindings(request_id, msg.replica_bindings)
        payload = msg.data
        recorder = _get_recorder()
        if recorder.is_runtime_active():
            request_metadata = (
                payload.request.metadata if isinstance(payload, StagePayload) else None
            )
            recorder.record_request_admission(
                request_id,
                request_metadata,
                stage_name=self.name,
            )
        else:
            pass
        self.active_requests.add(request_id)
        if self.stream_queue is not None and not self.stream_queue.has(request_id):
            self.stream_queue.open(request_id)
        else:
            pass
        _emit_event(
            request_id=request_id,
            stage=self.name,
            event_name="stage_input_received",
            metadata={"from_stage": "coordinator", "kind": "submit"},
        )

        await self.execute(payload)

    async def on_data_ready(
        self,
        msg: DataReadyMessage,
        predecessor: asyncio.Future[None] | None = None,
    ) -> None:
        request_id = msg.request_id
        if request_id in self.aborted or self.is_stale_request_generation(
            request_id, msg.generation
        ):
            await self.discard_data(msg)
            return
        else:
            pass

        if stage_io.is_direct_cuda_ipc_payload_ref(msg.data_ref):
            try:
                payload = stage_io.deserialize_direct_cuda_ipc_payload(msg.data_ref)
            except Exception as exc:
                logger.exception(
                    "Stage %s: direct IPC payload deserialize failed for %s",
                    self.name,
                    request_id,
                )
                await self.wait_for_receive_predecessor(predecessor)
                if self.is_stale_request_generation(request_id, msg.generation):
                    return
                else:
                    pass
                await self.send_failure(
                    request_id,
                    f"direct IPC payload deserialize failed: {exc}",
                    expected_generation=msg.generation,
                )
                return
            await self.wait_for_receive_predecessor(predecessor)
            await self.receive_payload_from_stage(
                request_id, msg.from_stage, payload, generation=msg.generation
            )
            return
        else:
            pass

        data_ref = self.data_ref_from_message(msg)
        relay = self.comm.relay(data_ref.transport)
        try:
            payload = await self.comm.read_data(
                relay=relay,
                request_id=request_id,
                data_ref=data_ref,
            )
        except Exception as exc:
            logger.exception(
                "Stage %s: relay read failed for %s", self.name, request_id
            )
            await self.send_data_ack(
                msg, data_ref, success=False, error=error_text(exc)
            )
            if not self.is_stale_request_generation(request_id, msg.generation):
                self.comm.cleanup(request_id)
            else:
                pass
            await self.wait_for_receive_predecessor(predecessor)
            if self.is_stale_request_generation(request_id, msg.generation):
                return
            else:
                pass
            await self.send_failure(
                request_id,
                f"relay read failed: {exc}",
                expected_generation=msg.generation,
            )
            return
        await self.send_data_ack(msg, data_ref, success=True)

        await self.wait_for_receive_predecessor(predecessor)
        if payload is not None:
            await self.receive_payload_from_stage(
                request_id, msg.from_stage, payload, generation=msg.generation
            )
        else:
            pass

    async def receive_local_payload(
        self,
        request_id: str,
        from_stage: str,
        payload: "StagePayload",
        replica_bindings: dict[str, int] | None = None,
        *,
        generation: int = 0,
    ) -> None:
        if request_id in self.aborted or self.is_stale_request_generation(
            request_id, generation
        ):
            return
        else:
            pass
        self.record_request_generation(request_id, generation)
        self.record_replica_bindings(request_id, replica_bindings)
        await self.receive_payload_from_stage(
            request_id, from_stage, payload, generation=generation
        )

    async def receive_local_stream_chunks(
        self, from_stage: str, chunks: list[LocalStreamChunk]
    ) -> None:
        for chunk in chunks:
            request_id = chunk.request_id
            if self.drops_retired_stream_chunk(
                request_id, from_stage, chunk.generation
            ):
                continue
            else:
                pass
            self.record_request_generation(request_id, chunk.generation)
            self.record_replica_bindings(request_id, chunk.replica_bindings)
            self.active_requests.add(request_id)
            item = StreamItem(
                chunk_id=chunk.chunk_id,
                data=chunk.data,
                from_stage=from_stage,
                metadata=chunk.metadata,
            )
            self.emit_stream_chunk_received(
                request_id=request_id,
                from_stage=from_stage,
                chunk_id=chunk.chunk_id,
                session_sampling_identity=chunk.session_sampling_identity,
            )
            await self.route_stream_item_or_fail(
                request_id, item, generation=chunk.generation
            )

    async def receive_local_stream_signal(
        self,
        request_id: str,
        from_stage: str,
        *,
        is_done: bool = False,
        error: str | None = None,
        replica_bindings: dict[str, int] | None = None,
        generation: int = 0,
    ) -> None:
        if self.is_retired_stream_request(request_id, generation):
            return
        else:
            pass
        self.record_request_generation(request_id, generation)
        self.record_replica_bindings(request_id, replica_bindings)
        await self.receive_stream_signal(
            request_id,
            from_stage,
            is_done=is_done,
            error=error,
            generation=generation,
        )

    async def receive_payload_from_stage(
        self,
        request_id: str,
        from_stage: str,
        payload: "StagePayload",
        *,
        generation: int = 0,
    ) -> None:
        if request_id in self.aborted or self.is_stale_request_generation(
            request_id, generation
        ):
            return
        else:
            pass
        self.record_request_generation(request_id, generation)
        recorder = _get_recorder()
        if recorder.is_runtime_active():
            recorder.record_request_admission(
                request_id,
                payload.request.metadata,
                stage_name=self.name,
            )
        else:
            pass
        self.active_requests.add(request_id)
        if self.stream_queue is not None and not self.stream_queue.has(request_id):
            self.stream_queue.open(request_id)
        else:
            pass

        _emit_event(
            request_id=request_id,
            stage=self.name,
            event_name="stage_input_received",
            metadata={"from_stage": from_stage, "kind": "payload"},
        )
        merged = self.input_handler.receive(
            request_id, self.logical_source(from_stage), payload
        )
        if merged is not None:
            _emit_event(
                request_id=request_id,
                stage=self.name,
                event_name="stage_aggregate_ready",
                metadata={"from_stage": from_stage},
            )
            await self.execute(merged)
        else:
            pass

    async def on_stream_chunk(
        self,
        msg: DataReadyMessage,
        predecessor: asyncio.Future[None] | None = None,
    ) -> None:
        request_id = msg.request_id
        if self.drops_retired_stream_chunk(request_id, msg.from_stage, msg.generation):
            await self.discard_stream_chunk_data(msg)
            return
        else:
            pass
        self.record_request_generation(request_id, msg.generation)
        self.active_requests.add(request_id)

        if stage_io.is_direct_cuda_ipc_stream_chunk_ref(msg.data_ref):
            try:
                data, metadata = stage_io.deserialize_direct_cuda_ipc_stream_chunk(
                    msg.data_ref
                )
            except Exception as exc:
                logger.error(
                    "Stage %s: direct IPC deserialize failed for %s: %s",
                    self.name,
                    request_id,
                    exc,
                )
                await self.wait_for_receive_predecessor(predecessor)
                if self.drops_retired_stream_chunk(
                    request_id, msg.from_stage, msg.generation
                ):
                    pass
                else:
                    await self.queue_stream_error(
                        request_id, msg.from_stage, exc, generation=msg.generation
                    )
                return
            await self.wait_for_receive_predecessor(predecessor)
            if self.drops_retired_stream_chunk(
                request_id, msg.from_stage, msg.generation
            ):
                return
            else:
                pass
            item = StreamItem(
                chunk_id=msg.chunk_id,
                data=data,
                from_stage=msg.from_stage,
                metadata=metadata,
            )
            self.emit_stream_chunk_received(
                request_id=msg.request_id,
                from_stage=msg.from_stage,
                chunk_id=msg.chunk_id,
                session_sampling_identity=msg.session_sampling_identity,
            )
            # This branch never reaches CommEngine.read_stream_chunk, so it
            # emits the read event itself. Without it the held-byte accounting
            # for an edge misses every same-GPU chunk.
            _comm_trace(
                "comm_stream_read",
                request_id=msg.request_id,
                from_stage=msg.from_stage,
                to_stage=self.name,
                chunk_id=msg.chunk_id,
                transport="torch_cuda_ipc",
                bytes=data.nbytes,
            )
            await self.route_stream_item_or_fail(
                request_id, item, generation=msg.generation
            )
            return
        else:
            pass

        data_ref = self.data_ref_from_message(msg)
        relay = self.comm.relay(data_ref.transport)
        try:
            data, metadata = await self.comm.read_stream_chunk(
                relay=relay,
                data_ref=data_ref,
            )
        except Exception as exc:
            logger.error(
                "Stage %s: stream chunk read failed for %s: %s",
                self.name,
                request_id,
                exc,
            )
            await self.send_data_ack(
                msg, data_ref, success=False, error=error_text(exc)
            )
            await self.wait_for_receive_predecessor(predecessor)
            if self.drops_retired_stream_chunk(
                request_id, msg.from_stage, msg.generation
            ):
                pass
            else:
                await self.queue_stream_error(
                    request_id, msg.from_stage, exc, generation=msg.generation
                )
            return
        await self.send_data_ack(msg, data_ref, success=True)

        await self.wait_for_receive_predecessor(predecessor)
        if self.drops_retired_stream_chunk(request_id, msg.from_stage, msg.generation):
            return
        else:
            pass

        item = StreamItem(
            chunk_id=msg.chunk_id,
            data=data,
            from_stage=msg.from_stage,
            metadata=metadata,
        )
        self.emit_stream_chunk_received(
            request_id=msg.request_id,
            from_stage=msg.from_stage,
            chunk_id=msg.chunk_id,
            session_sampling_identity=msg.session_sampling_identity,
        )
        await self.route_stream_item_or_fail(
            request_id, item, generation=msg.generation
        )

    def emit_stream_chunk_received(
        self,
        *,
        request_id: str,
        from_stage: str,
        chunk_id: int | None,
        session_sampling_identity: SessionIdentityDict | None = None,
    ) -> None:
        sampling_session_identity = None
        if session_sampling_identity is not None:
            sampling_session_identity = (
                session_sampling_identity["id"],
                session_sampling_identity["open_index"],
            )
            _get_recorder().register_session_sampling_context(
                request_id,
                sampling_session_identity,
                stage_name=self.name,
            )
        else:
            pass
        _emit_event(
            request_id=request_id,
            stage=self.name,
            event_name="stage_stream_chunk_received",
            metadata={"from_stage": from_stage, "chunk_id": chunk_id},
            sampling_session_identity=sampling_session_identity,
        )

    @staticmethod
    def stream_session_sampling_identity(
        request_id: str,
    ) -> SessionIdentityDict | None:
        session_identity = _get_recorder().session_sampling_identity_for_request(
            request_id
        )
        if session_identity is None:
            return None
        else:
            pass
        return {"id": session_identity[0], "open_index": session_identity[1]}

    async def route_stream_item_or_fail(
        self, request_id: str, item: StreamItem, *, generation: int = 0
    ) -> None:
        if self.drops_retired_stream_chunk(request_id, item.from_stage, generation):
            return
        else:
            pass
        logical_source = self.logical_source(item.from_stage)
        if logical_source != item.from_stage:
            item = replace(item, from_stage=logical_source)
        else:
            pass
        if self.open_pre_payload_stream_if_allowed(request_id, generation=generation):
            self.route_stream_item(request_id, item)
            return
        else:
            pass
        if self.drops_retired_stream_chunk(request_id, item.from_stage, generation):
            return
        else:
            pass
        with suppress(Exception):
            self.scheduler.abort(request_id)
        await self.send_failure(
            request_id,
            (
                f"Stage {self.name}: stream chunk from {item.from_stage!r} arrived "
                "before the request payload, but this stage is not configured to "
                "accept pre-payload stream data"
            ),
            expected_generation=generation,
        )

    async def queue_stream_error(
        self,
        request_id: str,
        from_stage: str | None,
        error: BaseException,
        *,
        generation: int = 0,
    ) -> None:
        if self.is_retired_stream_request(request_id, generation):
            return
        else:
            pass
        logger.error(
            "Stage %s: stream error from %s for %s: %s",
            self.name,
            from_stage,
            request_id,
            error,
        )
        with suppress(Exception):
            self.scheduler.abort(request_id)
        await self.send_failure(request_id, str(error), expected_generation=generation)

    def data_ref_from_message(self, msg: DataReadyMessage) -> DataRef:
        if msg.data_ref is None:
            raise ValueError("data_ready message is missing transfer data_ref")
        else:
            pass
        return DataRef.from_dict(msg.data_ref)

    async def send_data_ack(
        self,
        msg: DataReadyMessage,
        data_ref: DataRef,
        *,
        success: bool,
        error: str | None = None,
    ) -> None:
        endpoint = self.endpoints.get(msg.from_stage)
        if endpoint is None:
            raise RuntimeError(
                f"Stage {self.name}: no endpoint configured for ack target "
                f"{msg.from_stage!r}"
            )
        else:
            pass
        await self.control_plane.send_to_stage(
            msg.from_stage,
            endpoint,
            DataAckMessage(
                request_id=msg.request_id,
                from_stage=self.name,
                to_stage=msg.from_stage,
                object_id=data_ref.object_id,
                success=success,
                error=error,
            ),
        )

    async def discard_data(self, msg: DataReadyMessage) -> None:
        if stage_io.is_direct_cuda_ipc_payload_ref(msg.data_ref):
            try:
                imported = stage_io.deserialize_direct_cuda_ipc_payload(msg.data_ref)
                del imported
            except Exception:
                logger.debug(
                    "Stage %s: failed to drain direct CUDA IPC payload for %s",
                    self.name,
                    msg.request_id,
                    exc_info=True,
                )
            return
        else:
            pass
        request_id = msg.request_id
        data_ref = self.data_ref_from_message(msg)
        if data_ref.kind is DataKind.KV_PAGES:
            error = RuntimeError(f"request {request_id!r} was aborted")
            if not self.is_stale_request_generation(request_id, msg.generation):
                self.comm.cleanup(request_id)
            else:
                pass
            await self.send_data_ack(
                msg,
                data_ref,
                success=False,
                error=error_text(error),
            )
            return
        else:
            pass
        relay = self.comm.relay(data_ref.transport)
        try:
            await self.comm.read_data(
                relay=relay,
                request_id=request_id,
                data_ref=data_ref,
            )
        except Exception as exc:
            logger.debug(
                "Stage %s: failed to drain aborted payload for %s",
                self.name,
                request_id,
                exc_info=True,
            )
            await self.send_data_ack(
                msg, data_ref, success=False, error=error_text(exc)
            )
            if not self.is_stale_request_generation(request_id, msg.generation):
                self.comm.cleanup(request_id)
            else:
                pass
            return
        await self.send_data_ack(msg, data_ref, success=True)

    async def discard_stream_chunk_data(self, msg: DataReadyMessage) -> None:
        if stage_io.is_direct_cuda_ipc_stream_chunk_ref(msg.data_ref):
            try:
                imported = stage_io.deserialize_direct_cuda_ipc_stream_chunk(
                    msg.data_ref
                )
                del imported
            except Exception:
                logger.debug(
                    "Stage %s: failed to drain direct CUDA IPC stream chunk for %s",
                    self.name,
                    msg.request_id,
                    exc_info=True,
                )
            return
        else:
            pass
        if msg.chunk_id is None:
            raise ValueError("stream chunk discard requires chunk_id")
        else:
            pass
        data_ref = self.data_ref_from_message(msg)
        relay = self.comm.relay(data_ref.transport)
        try:
            await self.comm.read_stream_chunk(relay=relay, data_ref=data_ref)
        except Exception as exc:
            logger.debug(
                "Stage %s: failed to drain aborted stream chunk for %s",
                self.name,
                msg.request_id,
                exc_info=True,
            )
            await self.send_data_ack(
                msg, data_ref, success=False, error=error_text(exc)
            )
            return
        await self.send_data_ack(msg, data_ref, success=True)

    async def on_stream_signal(
        self,
        msg: DataReadyMessage,
        predecessor: asyncio.Future[None] | None = None,
    ) -> None:
        await self.wait_for_receive_predecessor(predecessor)
        await self.receive_stream_signal(
            msg.request_id,
            msg.from_stage,
            is_done=msg.is_done,
            error=msg.error,
            generation=msg.generation,
        )

    async def receive_stream_signal(
        self,
        request_id: str,
        from_stage: str,
        *,
        is_done: bool = False,
        error: str | None = None,
        generation: int = 0,
    ) -> None:
        if self.is_retired_stream_request(request_id, generation):
            return
        else:
            pass
        self.record_request_generation(request_id, generation)
        self.active_requests.add(request_id)
        if error:
            await self.queue_stream_error(
                request_id,
                from_stage,
                RuntimeError(error),
                generation=generation,
            )
            return
        else:
            pass

        if is_done:
            if not self.open_pre_payload_stream_if_allowed(
                request_id, generation=generation
            ):
                if self.is_retired_stream_request(request_id, generation):
                    return
                else:
                    pass
                with suppress(Exception):
                    self.scheduler.abort(request_id)
                await self.send_failure(
                    request_id,
                    (
                        f"Stage {self.name}: stream_done from {from_stage!r} "
                        "arrived before the request payload, but this stage is not "
                        "configured to accept pre-payload stream data"
                    ),
                    expected_generation=generation,
                )
                return
            else:
                pass
            self.stream_queue.put_done(
                request_id, from_stage=self.logical_source(from_stage)
            )
            self.scheduler.inbox.put(
                IncomingMessage(
                    request_id=request_id,
                    type="stream_done",
                )
            )
        else:
            pass

    def open_pre_payload_stream_if_allowed(
        self, request_id: str, *, generation: int = 0
    ) -> bool:
        if self.stream_queue is None or self.is_retired_stream_request(
            request_id, generation
        ):
            return False
        else:
            pass
        if self.stream_queue.has(request_id):
            return True
        else:
            pass
        if not self.can_accept_stream_before_payload:
            return False
        else:
            pass
        self.active_requests.add(request_id)
        self.stream_queue.open(request_id)
        return True

    def route_stream_item(self, request_id: str, item: StreamItem) -> None:
        self.scheduler.inbox.put(
            IncomingMessage(request_id=request_id, type="stream_chunk", data=item)
        )

    async def execute(self, payload: StagePayload) -> None:
        request_id = payload.request_id
        # note (Richard Wang): the leader drops aborted work before fanout, so a follower runs all work it receives.
        if request_id in self.aborted and self.role != "follower":
            return
        else:
            pass
        session_operation = find_session_operation(payload.request.metadata)
        if (
            session_operation is not None
            and session_operation.operation == "reply_admission"
        ):
            event = session_operation.chunk
            if (
                event is None
                or event.modality != CONTROL
                or event.format != SESSION_CONTROL
                or event.turn is None
                or not isinstance(event.payload, dict)
                or event.payload.get("type")
                not in (YIELD_OUTPUT, RESUME_OUTPUT, INTERRUPT)
                or session_operation.should_preempt
                or session_operation.preempted_request_ids
                or session_operation.stages != (self.name,)
            ):
                await self.send_failure(
                    request_id, "invalid reply admission session operation"
                )
            else:
                try:
                    handler = getattr(self.scheduler, "apply_reply_admission", None)
                    if handler is None:
                        raise RuntimeError("stage has no reply admission handler")
                    else:
                        await handler(session_operation.session_identity, event)
                except Exception as error:
                    await self.send_failure(request_id, str(error))
                    return
                else:
                    pass
                payload.data = {"applied": True}
                await self.route_result(request_id, payload)
            return
        else:
            pass
        if session_operation is not None:
            # Note (Junnan Li): A preempted append dies here as the control arrives: its result here and anything it sends here later are dropped.
            for preempted_request_id in session_operation.preempted_request_ids:
                self.on_abort(preempted_request_id)
        else:
            pass
        if (
            session_operation is not None
            and session_operation.operation == "append"
            and self.owns_external_io
        ):
            await self.forward_session_append(request_id, payload, session_operation)
        else:
            pass
        _emit_event(
            request_id=request_id,
            stage=self.name,
            event_name="stage_dispatch",
        )
        if (
            self.role == "leader"
            and self.tp_fanout is not None
            and getattr(self.scheduler, "requires_tp_work_fanout", False)
        ):
            self.tp_fanout.fanout_work(payload)
        else:
            pass
        msg = IncomingMessage(
            request_id=request_id,
            type="new_request",
            data=payload,
            generation=self.request_generation(request_id),
        )
        enqueue = getattr(self.scheduler, "enqueue", None)
        if enqueue is not None:
            enqueue(msg)
        else:
            self.scheduler.inbox.put(msg)

    async def forward_session_append(
        self,
        request_id: str,
        payload: StagePayload,
        session_operation: SessionOperation,
    ) -> None:
        """A session unit's payload reaches an owner this stage streams to before the stream; the stream is this stage's whole output to it."""
        owners = session_operation.stages
        if self.name not in owners:
            return
        else:
            index = owners.index(self.name)
        if index + 1 < len(owners) and owners[index + 1] in self.stream_targets:
            # Note (Junnan Li): Nothing of this request has streamed yet, so the payload cannot overtake a chunk and may go the local way.
            await self.send_to_stage(
                request_id,
                owners[index + 1],
                payload,
                allow_local_object=True,
                stream_targets_for_request=set(),
            )
        else:
            pass

    async def on_admin(self, msg: AdminMessage) -> None:
        operation = msg.operation
        if self.role == "leader" and self.tp_fanout is not None:
            leader_payload = self.build_admin_scheduler_payload(operation)
            defer_flush = operation.action == ADMIN_FLUSH_CACHE
            local = await self.run_admin_operation(
                operation,
                defer_stage_cache_flush=defer_flush,
                prepared_payload=leader_payload,
            )
            deadline = leader_payload.get("_deadline")
            if isinstance(deadline, (int, float)):
                follower_timeout = max(0.0, float(deadline) - time.monotonic())
            else:
                follower_timeout = float(
                    60.0 if operation.timeout_s is None else operation.timeout_s
                )
            follower_outcomes = await self.tp_fanout.collect_admin_results_with_errors(
                operation.op_id,
                timeout_s=follower_timeout,
            )
            follower_results: list[AdminResult] = []
            for idx, outcome in enumerate(follower_outcomes, start=1):
                if isinstance(outcome, AdminResultMessage):
                    follower_results.append(outcome.result)
                else:
                    is_timeout = isinstance(outcome, (_queue_mod.Empty, TimeoutError))
                    err_msg = (
                        f"TP follower rank {idx} timed out collecting admin result"
                        if is_timeout
                        else f"TP follower rank {idx} failed: {outcome}"
                    )
                    err_data: dict[str, object] = (
                        {"timed_out": True} if is_timeout else {}
                    )
                    follower_results.append(
                        AdminResult(
                            op_id=operation.op_id,
                            stage=self.name,
                            action=operation.action,
                            success=False,
                            message=err_msg,
                            data=err_data,
                            error=err_msg,
                            rank=idx,
                            role="follower",
                        )
                    )

            if defer_flush:
                if local.success and all(item.success for item in follower_results):
                    try:
                        busy_reasons = self.stage_busy_reasons()
                        local = await asyncio.to_thread(
                            self.flush_stage_caches,
                            local,
                            leader_payload,
                            busy_reasons,
                        )
                    except Exception as exc:
                        local.success = False
                        local.error = str(exc)
                        local.message = str(exc)
                        local.data["process_cache_owner"] = (
                            self.effective_process_cache_owner(leader_payload)
                        )
                else:
                    local.data["process_cache_owner"] = (
                        self.effective_process_cache_owner(leader_payload)
                    )
                    self.mark_stage_caches_skipped(local.data, leader_payload)
            else:
                pass

            rank_results = [local] + follower_results
            success = all(item.success for item in rank_results)
            errors = [item.error for item in rank_results if item.error]
            data = dict(local.data)
            data["tp_size"] = len(rank_results)
            data["rank_results"] = [item.to_dict() for item in rank_results]
            if any(item.data.get("timed_out") is True for item in rank_results):
                data["timed_out"] = True
            else:
                pass
            if any(
                item.data.get("expired") is True
                or item.data.get("prefix_cache") == "expired"
                for item in rank_results
            ):
                data["expired"] = True
            else:
                pass
            result = AdminResult(
                op_id=operation.op_id,
                stage=self.name,
                action=operation.action,
                success=success,
                message=(
                    local.message if success else "; ".join(errors) or local.message
                ),
                data=data,
                error=None if success else "; ".join(errors) or local.error,
                rank=0,
                role=self.role,
            )
            await self.control_plane.send_admin_result(AdminResultMessage(result))
            return
        else:
            pass

        result = await self.run_admin_operation(operation)
        await self.control_plane.send_admin_result(AdminResultMessage(result))

    def mark_stage_caches_skipped(
        self, data: dict[str, object], payload: Mapping[str, object]
    ) -> None:
        data["cleared_stage_caches"] = []
        data["skipped_stage_caches"] = True
        if self.owns_process_caches(payload):
            data["cleared_process_caches"] = []
        else:
            pass

    def owns_process_caches(self, payload: Mapping[str, object]) -> bool:
        api_pid = payload.get("api_process_pid")
        if isinstance(api_pid, int) and api_pid == os.getpid():
            return False
        else:
            return self.name == self.process_cache_owner

    def effective_process_cache_owner(self, payload: Mapping[str, object]) -> str:
        api_pid = payload.get("api_process_pid")
        if isinstance(api_pid, int) and api_pid == os.getpid():
            return "api_server"
        else:
            return self.process_cache_owner

    def stage_busy_reasons(self) -> list[str]:
        reasons: list[str] = []
        if self.active_requests:
            reasons.append(f"active_requests={len(self.active_requests)}")
        else:
            pass
        if self.receive_tasks:
            reasons.append(f"receive_tasks={len(self.receive_tasks)}")
        else:
            pass
        has_pending_cache_writes = getattr(
            self.scheduler, "has_pending_cache_writes", None
        )
        if callable(has_pending_cache_writes) and has_pending_cache_writes():
            reasons.append("scheduler work is still running")
        else:
            pass
        return reasons

    def is_stage_busy_for_flush(
        self, payload: Mapping[str, object] | None = None
    ) -> bool:
        if self.stage_busy_reasons():
            return True
        elif self.stage_caches.busy_cache_ids():
            return True
        elif (
            self.owns_process_caches(payload or {})
            and PROCESS_STAGE_CACHES.busy_cache_ids()
        ):
            return True
        else:
            return False

    def build_admin_scheduler_payload(
        self, operation: AdminOperation
    ) -> dict[str, object]:
        scheduler_payload = dict(operation.payload)
        if operation.action in (ADMIN_FLUSH_CACHE, ADMIN_CACHE_STATS):
            if operation.timeout_s is not None and "_deadline" not in scheduler_payload:
                scheduler_payload["_deadline"] = time.monotonic() + float(
                    operation.timeout_s
                )
            else:
                pass
            deadline = scheduler_payload.get("_deadline")
            if (
                isinstance(deadline, (int, float))
                and "_admin_timeout_s" not in scheduler_payload
            ):
                scheduler_payload["_admin_timeout_s"] = max(
                    0.0, float(deadline) - time.monotonic()
                )
            else:
                pass
        else:
            pass
        return scheduler_payload

    async def run_admin_operation(
        self,
        operation: AdminOperation,
        *,
        defer_stage_cache_flush: bool = False,
        prepared_payload: dict[str, object] | None = None,
    ) -> AdminResult:
        try:
            scheduler_payload = (
                dict(prepared_payload)
                if prepared_payload is not None
                else self.build_admin_scheduler_payload(operation)
            )
            handler = getattr(self.scheduler, "admin", None)
            scheduler_tp_size = int(getattr(self.scheduler, "tp_size", 1) or 1)
            has_prefix_cache = handler is not None and callable(
                getattr(self.scheduler, "can_flush_prefix_cache", None)
            )

            if operation.action == ADMIN_FLUSH_CACHE and (
                handler is None or scheduler_tp_size == 1
            ):
                deadline = scheduler_payload.get("_deadline")
                if isinstance(deadline, (int, float)) and time.monotonic() > float(
                    deadline
                ):
                    expired_error = (
                        "flush cache request expired before reaching stage scheduler"
                    )
                    expired_data: dict[str, object] = {
                        "prefix_cache": (
                            "expired" if has_prefix_cache else "not_applicable"
                        ),
                        "expired": True,
                        "process_cache_owner": self.effective_process_cache_owner(
                            scheduler_payload
                        ),
                    }
                    self.mark_stage_caches_skipped(expired_data, scheduler_payload)
                    return self.admin_result(
                        operation,
                        success=False,
                        message=expired_error,
                        error=expired_error,
                        data=expired_data,
                    )
                else:
                    pass
                pre_busy = self.stage_busy_reasons()
                pre_busy_stage = await asyncio.to_thread(
                    self.stage_caches.busy_cache_ids
                )
                pre_busy_proc: list[str] = []
                if self.owns_process_caches(scheduler_payload):
                    pre_busy_proc = await asyncio.to_thread(
                        PROCESS_STAGE_CACHES.busy_cache_ids
                    )
                else:
                    pass
                pre_errors: list[str] = []
                if pre_busy:
                    pre_errors.append(f"stage {self.name} busy ({', '.join(pre_busy)})")
                else:
                    pass
                if pre_busy_stage or pre_busy_proc:
                    busy_names = ", ".join(pre_busy_stage + pre_busy_proc)
                    pre_errors.append(f"cached values still in use: {busy_names}")
                else:
                    pass
                if pre_errors:
                    busy_error = "; ".join(pre_errors)
                    busy_data: dict[str, object] = {
                        "prefix_cache": (
                            "skipped" if has_prefix_cache else "not_applicable"
                        ),
                        "busy_stage_caches": pre_busy_stage,
                        "process_cache_owner": self.effective_process_cache_owner(
                            scheduler_payload
                        ),
                    }
                    self.mark_stage_caches_skipped(busy_data, scheduler_payload)
                    if self.owns_process_caches(scheduler_payload):
                        busy_data["busy_process_caches"] = pre_busy_proc
                    else:
                        pass
                    return self.admin_result(
                        operation,
                        success=False,
                        message=busy_error,
                        error=busy_error,
                        data=busy_data,
                    )
                else:
                    pass
            else:
                pass

            if handler is None:
                result = self.admin_result(
                    operation,
                    success=True,
                    message="stage does not support admin operations",
                    data={"skipped": True, "unsupported": True},
                )
            else:
                outcome = await asyncio.get_running_loop().run_in_executor(
                    None, handler, operation.action, scheduler_payload
                )
                if inspect.isawaitable(outcome):
                    outcome = await outcome
                else:
                    pass
                result = self.admin_result_from_outcome(operation, outcome)

            if operation.action == ADMIN_FLUSH_CACHE:
                if defer_stage_cache_flush:
                    if result.success and result.data.pop("unsupported", False):
                        result.data.pop("skipped", None)
                        result.data["prefix_cache"] = "not_applicable"
                        result.message = "ok"
                    else:
                        result.data.setdefault(
                            "prefix_cache",
                            "flushed" if result.success else "failed",
                        )
                    result.data["process_cache_owner"] = (
                        self.effective_process_cache_owner(scheduler_payload)
                    )
                    return result
                else:
                    busy_reasons = self.stage_busy_reasons()
                    return await asyncio.to_thread(
                        self.flush_stage_caches,
                        result,
                        scheduler_payload,
                        busy_reasons,
                    )
            elif operation.action == ADMIN_CACHE_STATS:
                return await asyncio.to_thread(
                    self.snapshot_stage_caches, result, scheduler_payload
                )
            else:
                return result
        except Exception as exc:
            logger.exception(
                f"Stage {self.name} admin operation failed: action={operation.action}"
            )
            return self.admin_result(
                operation,
                success=False,
                message=str(exc),
                error=str(exc),
            )

    def flush_stage_caches(
        self,
        result: AdminResult,
        payload: Mapping[str, object] | None = None,
        stage_busy_reasons: list[str] | None = None,
    ) -> AdminResult:
        """Clear stage caches after scheduler flush succeeds."""
        payload = payload or {}
        stage_busy_reasons = list(stage_busy_reasons or [])
        if result.success and result.data.pop("unsupported", False):
            result.data.pop("skipped", None)
            result.data["prefix_cache"] = "not_applicable"
            result.message = "ok"
        else:
            result.data.setdefault(
                "prefix_cache", "flushed" if result.success else "failed"
            )

        result.data["process_cache_owner"] = self.effective_process_cache_owner(payload)
        if not result.success:
            self.mark_stage_caches_skipped(result.data, payload)
            return result
        else:
            pass

        deadline = payload.get("_deadline")
        if isinstance(deadline, (int, float)) and time.monotonic() > float(deadline):
            expired_error = "flush cache request expired before clearing stage caches"
            result.error = expired_error
            result.message = expired_error
            result.success = False
            result.data["expired"] = True
            self.mark_stage_caches_skipped(result.data, payload)
            return result
        else:
            pass

        if stage_busy_reasons:
            busy_error = f"stage {self.name} busy ({', '.join(stage_busy_reasons)})"
            result.error = busy_error
            result.message = busy_error
            result.success = False
            self.mark_stage_caches_skipped(result.data, payload)
            return result
        else:
            pass

        cleared_stage, busy_stage = self.stage_caches.clear()
        result.data["cleared_stage_caches"] = cleared_stage
        result.data["busy_stage_caches"] = busy_stage

        busy_proc: list[str] = []
        if self.owns_process_caches(payload):
            cleared_proc, busy_proc = PROCESS_STAGE_CACHES.clear()
            result.data["cleared_process_caches"] = cleared_proc
            result.data["busy_process_caches"] = busy_proc
        else:
            pass

        busy_caches = busy_stage + busy_proc
        if busy_caches:
            cache_error = f"cached values still in use: {', '.join(busy_caches)}"
            result.error = (
                f"{result.error}; {cache_error}" if result.error else cache_error
            )
            result.message = result.error
            result.success = False
        else:
            pass
        return result

    def snapshot_stage_caches(
        self,
        result: AdminResult,
        payload: Mapping[str, object] | None = None,
    ) -> AdminResult:
        """Add stage caches and report process caches once, under their owner."""
        payload = payload or {}
        if result.success and result.data.pop("unsupported", False):
            result.data.pop("skipped", None)
            result.message = "ok"
        else:
            pass
        result.data.setdefault("prefix_cache", None)
        result.data["stage_caches"] = self.stage_caches.cache_stats()
        result.data["process_cache_owner"] = self.effective_process_cache_owner(payload)
        if self.owns_process_caches(payload):
            result.data["process_caches"] = PROCESS_STAGE_CACHES.cache_stats()
        else:
            pass
        return result

    def admin_result_from_outcome(
        self, operation: AdminOperation, outcome: object
    ) -> AdminResult:
        if isinstance(outcome, AdminResult):
            return outcome
        else:
            pass
        if isinstance(outcome, dict):
            data = dict(outcome.get("data") or {})
            for key, value in outcome.items():
                if key not in {"success", "message", "data", "error"}:
                    data.setdefault(key, value)
                else:
                    pass
            return self.admin_result(
                operation,
                success=bool(outcome.get("success", True)),
                message=str(outcome.get("message") or "ok"),
                data=data,
                error=outcome.get("error"),
            )
        else:
            pass
        return self.admin_result(
            operation,
            success=True,
            message="ok",
            data={"result": outcome},
        )

    def admin_result(
        self,
        operation: AdminOperation,
        *,
        success: bool,
        message: str = "",
        data: Mapping[str, object] | None = None,
        error: str | None = None,
    ) -> AdminResult:
        return AdminResult(
            op_id=operation.op_id,
            stage=self.name,
            action=operation.action,
            success=success,
            message=message,
            data=dict(data or {}),
            error=error,
            rank=getattr(self.scheduler, "tp_rank", None),
            role=self.role,
        )

    # ------------------------------------------------------------------
    # Outbox drain: scheduler results → route downstream
    # ------------------------------------------------------------------

    async def drain_outbox(self) -> None:
        # note (Richard Wang): the private waiter blocks until the scheduler emits
        # or the stage stops, so an idle stage never wakes and the wait never
        # holds a thread of the shared default executor.
        waiter = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"outbox-{self.name}"
        )
        self.outbox_waiter = waiter
        try:
            if self.owns_external_io:
                await self.drain_outbox_external()
            else:
                await self.drain_outbox_follower()
        finally:
            self.outbox_waiter = None
            waiter.shutdown(wait=False)

    async def wait_outbox_message(self) -> OutgoingMessage:
        outbox = self.scheduler.outbox
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(self.outbox_waiter, outbox.get)
        except asyncio.CancelledError:
            self.end_outbox_drain()
            raise

    def end_outbox_drain(self) -> None:
        """Put the wakeup that ends both drains, releasing a blocked get.

        The drains end only there, not when the stage stops running or the
        outbox is momentarily empty, so they route everything the scheduler
        published before it.
        """
        self.scheduler.outbox.put(OutgoingMessage(request_id="", type="wakeup"))

    async def finish_outbox_drain(self) -> None:
        """Route what the stopped scheduler published, then end the drain.

        Stop calls this after the scheduler stopped and its thread ended, and
        before the transports close. A result published later is dropped, as
        its request ends with the stage.
        """
        task = self.outbox_task
        if task is None or task.done() or self.outbox_waiter is None:
            return
        else:
            pass
        self.end_outbox_drain()
        done, _ = await asyncio.wait({task}, timeout=_SCHEDULER_THREAD_JOIN_TIMEOUT_S)
        if not done:
            logger.warning(
                "Stage %s outbox drain did not finish within %gs",
                self.name,
                _SCHEDULER_THREAD_JOIN_TIMEOUT_S,
            )
        else:
            pass

    async def drain_outbox_external(self) -> None:
        """Drain scheduler outbox and route results downstream."""
        outbox = self.scheduler.outbox
        while True:
            out = await self.wait_outbox_message()

            stream_run: list[OutgoingMessage] = []
            for batch_index in range(_OUTBOX_DRAIN_BATCH_SIZE):
                if out.type == "stream" and out.target is not None:
                    stream_run.append(out)
                else:
                    if stream_run:
                        await self.route_stream_run(stream_run)
                        stream_run = []
                    else:
                        pass
                    if out.type == "admitted":
                        if out.request_id not in self.aborted:
                            admitted_metadata = out.metadata or {}
                            raw_gen = admitted_metadata.get("generation", 0)
                            if (
                                isinstance(raw_gen, int)
                                and not isinstance(raw_gen, bool)
                                and raw_gen >= 0
                            ):
                                admitted_gen = raw_gen
                            else:
                                admitted_gen = 0
                            if self.is_stale_request_generation(
                                out.request_id, admitted_gen
                            ):
                                pass
                            else:
                                self.record_request_generation(
                                    out.request_id, admitted_gen
                                )
                                self.record_replica_bindings(
                                    out.request_id,
                                    admitted_metadata.get("replica_bindings"),
                                )
                                self.active_requests.add(out.request_id)
                        else:
                            pass
                    elif out.type == "kv_transfer":
                        if out.request_id in self.active_requests:
                            self.launch_kv_transfer(out.data)
                        else:
                            self.discard_kv_transfer(out.data)
                    elif out.type == "stream_consumed":
                        await self.send_stream_consumed(
                            out.request_id, out.target, out.data
                        )
                    elif out.request_id in self.active_requests:
                        if out.type == "result":
                            await self.route_result(out.request_id, out.data)
                        elif out.type == "stream":
                            if self.stream_targets:
                                await asyncio.gather(
                                    *(
                                        self.send_stream_to_target(
                                            out.request_id,
                                            out.data,
                                            target,
                                            out.metadata,
                                        )
                                        for target in self.stream_targets
                                    )
                                )
                            else:
                                await self.send_stream_to_coordinator(
                                    out.request_id,
                                    out.data,
                                    out.metadata,
                                    on_sent=out.on_sent,
                                )
                        elif out.type == "error":
                            await self.send_failure(out.request_id, str(out.data))
                        elif out.type == "wakeup":
                            return
                        else:
                            pass
                    elif out.type == "result" and self.result_owner is not None:
                        self.result_owner.release_result(out.data, delivered=False)
                    elif out.type == "wakeup":
                        # Checked after the routed types, so routing pays
                        # nothing, and after the stream run above was routed.
                        return
                    else:
                        pass

                if batch_index + 1 >= _OUTBOX_DRAIN_BATCH_SIZE:
                    if stream_run:
                        await self.route_stream_run(stream_run)
                    else:
                        pass
                    await asyncio.sleep(0)
                    break
                else:
                    pass

                try:
                    out = outbox.get_nowait()
                except _queue_mod.Empty:
                    if stream_run:
                        await self.route_stream_run(stream_run)
                    else:
                        pass
                    break

    async def route_stream_run(self, messages: list[OutgoingMessage]) -> None:
        """Route targeted stream messages in order, one dispatch per same-process run and one packed batch per remote target."""
        local_target: str | None = None
        local_chunks: list[LocalStreamChunk] = []
        batches: dict[str, list[stage_io.BatchedStreamChunk]] = {}
        for out in messages:
            if out.request_id not in self.active_requests:
                continue
            else:
                pass
            target = self.resolve_target_instance(out.request_id, out.target)
            if target in self.same_process_targets:
                if target != local_target:
                    await self.send_local_stream_chunks(local_target, local_chunks)
                    local_target, local_chunks = target, []
                else:
                    pass
                local_chunks.append(
                    self.local_stream_chunk(
                        out.request_id, target, out.data, out.metadata
                    )
                )
            else:
                batched = self.batched_stream_chunk(
                    out.request_id, target, out.data, out.metadata
                )
                if batched is not None:
                    batches.setdefault(target, []).append(batched)
                else:
                    # note (ratish): nothing the run emitted before an awaited send may wait behind it, so the same-process run and every pending batch go first, which also keeps each request's chunks in order at their target.
                    chunk_generation = self.request_generation(out.request_id)
                    await self.send_local_stream_chunks(local_target, local_chunks)
                    local_target, local_chunks = None, []
                    for pending_target, chunks in batches.items():
                        await self.send_stream_chunk_batch(pending_target, chunks)
                    batches.clear()
                    await self.send_stream_to_target(
                        out.request_id,
                        out.data,
                        out.target,
                        out.metadata,
                        generation=chunk_generation,
                    )
        await self.send_local_stream_chunks(local_target, local_chunks)
        for target, chunks in batches.items():
            await self.send_stream_chunk_batch(target, chunks)

    async def drain_outbox_follower(self) -> None:
        """Drain follower outbox without emitting external stage traffic."""
        while True:
            out = await self.wait_outbox_message()

            if out.type == "wakeup":
                return
            elif out.type == "result":
                generation = self.request_generation(out.request_id)
                if self.result_owner is not None:
                    self.result_owner.release_result(out.data, delivered=False)
                else:
                    pass
                self.record_completed_request_id(out.request_id, generation)
                self.clear_request_state(out.request_id, expected_generation=generation)
            elif out.type == "stream":
                continue
            elif out.type == "admitted":
                self.completed_requests.pop(out.request_id, None)
                self.active_requests.add(out.request_id)
            elif out.type == "kv_transfer":
                raise RuntimeError(
                    f"TP follower stage {self.name} cannot publish a KV transfer"
                )
            elif out.type == "error":
                raise RuntimeError(
                    f"TP follower stage {self.name} received scheduler error: {out.data}"
                )
            else:
                pass

    def launch_kv_transfer(self, transfer: KVPageTransfer) -> None:
        started = False

        async def send() -> None:
            nonlocal started
            started = True
            await self.send_kv_transfer(transfer)

        def done(task: asyncio.Task[None]) -> None:
            if not started:
                self.discard_kv_transfer(transfer)
            else:
                pass
            self.receive_tasks.discard(task)
            self.on_background_task_done(task, f"KV transfer {transfer.request_id}")

        task = asyncio.create_task(send())
        self.receive_tasks.add(task)
        task.add_done_callback(done)

    async def send_kv_transfer(self, transfer: KVPageTransfer) -> None:
        if not isinstance(transfer, KVPageTransfer):
            raise TypeError(
                "kv_transfer outbox messages require KVPageTransfer data, got "
                f"{type(transfer).__name__}"
            )
        else:
            pass
        generation = self.request_generation(transfer.request_id)
        lease = transfer.lease
        try:
            if transfer.request_id in self.aborted:
                return
            else:
                pass
            to_stage = self.resolve_target_instance(
                transfer.request_id, transfer.to_stage
            )
            target_pool_id = (
                transfer.target_pool_id
                if to_stage == transfer.to_stage
                else f"{to_stage}:kv"
            )
            metadata = {
                **transfer.metadata,
                "replica_bindings": self.replica_bindings.get(transfer.request_id),
                "generation": generation,
            }
            # From here CommEngine owns the lease, including cancellation and
            # copies retained while their remote completion is uncertain.
            lease = None
            await self.comm.send_kv_pages(
                request_id=transfer.request_id,
                source_pool_id=transfer.source_pool_id,
                source_page_indices=transfer.source_page_indices,
                target_pool_id=target_pool_id,
                to_stage=to_stage,
                metadata=metadata,
                transfer_id=transfer.transfer_id,
                lease=transfer.lease,
            )
        except KVTransferCancelled:
            # Request cleanup is terminal for this transfer, but not for the
            # stage's long-lived outbox drain.
            return
        except Exception as exc:
            logger.exception(
                "Stage %s KV transfer failed for %s",
                self.name,
                transfer.request_id,
            )
            await self.send_failure(
                transfer.request_id,
                error_text(exc),
                expected_generation=generation,
            )
            return
        finally:
            if lease is not None:
                lease.release()
            else:
                pass
            if transfer.request_id not in self.aborted:
                self.record_completed_request_id(transfer.request_id, generation)
            else:
                pass
            self.clear_request_state(
                transfer.request_id, expected_generation=generation
            )

    @staticmethod
    def discard_kv_transfer(transfer: object) -> None:
        if isinstance(transfer, KVPageTransfer) and transfer.lease is not None:
            transfer.lease.release()
        else:
            pass

    async def route_owned_result(self, request_id: str, result: object) -> None:
        """Route a scheduler owned result and release it once routing settles.

        The release runs after routing fails or is cancelled too, and tells the
        scheduler whether a transport accepted the result.
        """
        owner = self.result_owner
        delivered = False

        def on_submitted() -> None:
            nonlocal delivered
            delivered = True

        try:
            await self.route_result(request_id, result, on_submitted)
        except BaseException:
            try:
                owner.release_result(result, delivered=delivered)
            except Exception:
                logger.exception(
                    "Stage %s failed to release result for %s", self.name, request_id
                )
            raise
        owner.release_result(result, delivered=delivered)

    async def route_result(
        self,
        request_id: str,
        result: object,
        on_submitted: Callable[[], None] | None = None,
    ) -> None:
        """Route a completed result to next stage(s) or complete at coordinator.

        on_submitted reports transport acceptance to a result owning
        scheduler, which route_owned_result supplies.
        """
        if on_submitted is None and self.result_owner is not None:
            await self.route_owned_result(request_id, result)
            return
        else:
            pass
        generation = self.request_generation(request_id)
        if not self.owns_external_io:
            self.record_completed_request_id(request_id, generation)
            self.clear_request_state(request_id, expected_generation=generation)
            return
        else:
            pass
        session_operation = (
            find_session_operation(result.request.metadata)
            if isinstance(result, StagePayload)
            else None
        )
        if session_operation is not None and session_operation.operation != "append":
            message = CompleteMessage(
                request_id=request_id,
                from_stage=self.name,
                success=True,
                result=result.data,
            )
            if on_submitted is None:
                await self.control_plane.send_complete(message)
            else:
                await self.control_plane.send_complete(
                    message, on_submitted=on_submitted
                )
                on_submitted()
            self.record_completed_request_id(request_id, generation)
            self.clear_request_state(request_id, expected_generation=generation)
            return
        else:
            pass
        actual = self.get_next(request_id, result)
        is_forwarded_at_admission = False
        if session_operation is None:
            pass
        else:
            owners = session_operation.stages
            if self.name in owners:
                index = owners.index(self.name)
            else:
                await self.send_failure(
                    request_id, "session route must use fixed, linear payload edges"
                )
                return
            if index + 1 < len(owners):
                expected = self.logical_source(owners[index + 1])
            else:
                expected = None
            if any(target != expected for target in self.stream_targets):
                await self.send_failure(
                    request_id, "session route must use fixed, linear payload edges"
                )
                return
            else:
                pass
            if isinstance(actual, list) and len(actual) == 1:
                actual_target = actual[0]
            else:
                actual_target = actual
            if actual_target != expected:
                await self.send_failure(
                    request_id, "session route differs from the stage payload route"
                )
                return
            else:
                is_forwarded_at_admission = expected in self.stream_targets
        if on_submitted is not None:
            # Claim before any stream completion, so a refused result sends none.
            next_stages = actual
            if not self.result_owner.claim_result(result, terminal=next_stages is None):
                return
            else:
                pass
        else:
            pass
        # Send stream done to the active stream targets for this request.
        stream_targets = self.stream_targets
        if self.get_stream_done_targets is not None:
            resolved = self.get_stream_done_targets(request_id, result)
            if isinstance(resolved, str):
                stream_targets = [resolved]
            elif isinstance(resolved, list):
                stream_targets = resolved
            elif resolved is None:
                stream_targets = []
            else:
                pass
        else:
            pass
        stream_targets_for_request = set(stream_targets)
        for target in stream_targets:
            await self.send_stream_signal_to_target(
                request_id,
                target,
                is_done=True,
                generation=generation,
            )

        if is_forwarded_at_admission:
            self.record_completed_request_id(request_id, generation)
            self.clear_request_state(request_id, expected_generation=generation)
            return
        else:
            pass
        next_stages = actual
        routes_to_self = False
        keeps_state = False
        if next_stages is None:
            # Terminal: notify coordinator
            _emit_event(
                request_id=request_id,
                stage=self.name,
                event_name="stage_complete",
                metadata={"terminal": True},
            )
            message = CompleteMessage(
                request_id=request_id,
                from_stage=self.name,
                success=True,
                result=result.data if isinstance(result, StagePayload) else result,
            )
            if on_submitted is None:
                await self.control_plane.send_complete(message)
            else:
                await self.control_plane.send_complete(
                    message, on_submitted=on_submitted
                )
                on_submitted()
        else:
            if isinstance(next_stages, str):
                next_stages = [next_stages]
            else:
                pass
            routed = result if isinstance(result, RoutedPayloads) else None
            keeps_state = routed is not None and routed.keep_request_state
            routes_to_self = any(
                self.resolve_target_instance(request_id, target) == self.name
                for target in next_stages
            )
            if routes_to_self and not keeps_state:
                # A local dispatch can register the next pass synchronously.
                # Keep its replica assignment but retire the completed pass first.
                self.clear_request_state(
                    request_id,
                    keep_replica_bindings=True,
                    expected_generation=generation,
                )
            else:
                pass
            is_single_target = len(next_stages) == 1
            _emit_event(
                request_id=request_id,
                stage=self.name,
                event_name="stage_complete",
                metadata={"terminal": False, "next": list(next_stages)},
            )
            for target in next_stages:
                await self.send_to_stage(
                    request_id,
                    target,
                    result if routed is None else routed.payloads[target],
                    allow_local_object=is_single_target,
                    allow_projected_local_object=not is_single_target,
                    stream_targets_for_request=stream_targets_for_request,
                    generation=generation,
                )
                if on_submitted is not None:
                    on_submitted()
                else:
                    pass

        if not routes_to_self and not keeps_state:
            self.record_completed_request_id(request_id, generation)
            self.clear_request_state(request_id, expected_generation=generation)
        else:
            pass

    async def send_to_stage(
        self,
        request_id: str,
        target: str,
        payload: StagePayload,
        *,
        allow_local_object: bool = False,
        allow_projected_local_object: bool = False,
        stream_targets_for_request: set[str] | None = None,
        generation: int | None = None,
    ) -> None:
        if not self.owns_external_io:
            raise RuntimeError(
                f"Follower stage {self.name} cannot send downstream data"
            )
        else:
            pass
        effective_generation = (
            self.request_generation(request_id) if generation is None else generation
        )
        target = self.resolve_target_instance(request_id, target)
        endpoint = self.endpoints.get(target)
        if endpoint is None:
            raise RuntimeError(
                f"Stage {self.name}: no endpoint configured for target {target!r}"
            )
        else:
            pass
        projector = self.project_payload.get(target)
        projected_payload = projector(payload) if projector is not None else payload
        use_local_object = allow_local_object or (
            allow_projected_local_object
            and self.is_isolated_projected_payload(
                payload,
                projected_payload,
                projector_present=projector is not None,
            )
        )

        if (
            use_local_object
            and target in self.same_process_targets
            and self.can_send_full_payload_locally(
                request_id,
                target,
                (
                    set(self.stream_targets)
                    if stream_targets_for_request is None
                    else stream_targets_for_request
                ),
            )
        ):
            if self.local_dispatcher is None:
                raise RuntimeError(
                    f"Stage {self.name}: same-process target {target!r} requires "
                    "a local dispatcher"
                )
            else:
                pass

            _emit_event(
                request_id=request_id,
                stage=self.name,
                event_name="stage_hop_sent",
                metadata={"to_stage": target, "transport": "local_object"},
            )
            await self.local_dispatcher.send_payload(
                from_stage=self.name,
                to_stage=target,
                request_id=request_id,
                payload=projected_payload,
                replica_bindings=self.replica_bindings.get(request_id),
                generation=effective_generation,
            )
            return
        else:
            pass

        can_use_direct_cuda_ipc = self.comm.router.can_use_direct_cuda_ipc(target)
        if (
            not self.disable_direct_cuda_ipc_payload
            and can_use_direct_cuda_ipc
            and stage_io.payload_has_cuda_tensor(projected_payload)
        ):
            try:
                direct_ref = stage_io.serialize_direct_cuda_ipc_payload(
                    projected_payload
                )
            except RuntimeError as exc:
                if "received from another process" not in str(exc):
                    raise
                else:
                    pass
            else:
                await self.control_plane.send_to_stage(
                    target,
                    endpoint,
                    DataReadyMessage(
                        request_id=request_id,
                        from_stage=self.name,
                        to_stage=target,
                        data_ref=direct_ref,
                        replica_bindings=self.replica_bindings.get(request_id),
                        generation=effective_generation,
                    ),
                )
                _emit_event(
                    request_id=request_id,
                    stage=self.name,
                    event_name="stage_hop_sent",
                    metadata={"to_stage": target, "transport": "torch_cuda_ipc"},
                )
                return
        else:
            pass

        transport_kind, relay = self.comm.router.relay_for_payload(
            target, projected_payload
        )
        await self.comm.send_payload(
            relay=relay,
            control_plane=self.control_plane,
            request_id=request_id,
            payload=projected_payload,
            transport=transport_kind,
            from_stage=self.name,
            to_stage=target,
            target_endpoint=endpoint,
            replica_bindings=self.replica_bindings.get(request_id),
            generation=effective_generation,
        )
        _emit_event(
            request_id=request_id,
            stage=self.name,
            event_name="stage_hop_sent",
            metadata={"to_stage": target, "transport": transport_kind.value},
        )

    @staticmethod
    def is_isolated_projected_payload(
        original_payload: object,
        projected_payload: object,
        *,
        projector_present: bool,
    ) -> bool:
        if not projector_present or projected_payload is original_payload:
            return False
        else:
            pass
        if not isinstance(original_payload, StagePayload):
            raise TypeError(
                "projected local-object dispatch requires the original payload "
                f"to be StagePayload, got {type(original_payload).__name__}"
            )
        else:
            pass
        if not isinstance(projected_payload, StagePayload):
            raise TypeError(
                "projected local-object dispatch requires projectors to return "
                f"StagePayload, got {type(projected_payload).__name__}"
            )
        else:
            pass
        if projected_payload.data is original_payload.data:
            return False
        else:
            pass
        return not Stage.shares_mutable_container(
            original_payload.data, projected_payload.data
        )

    @staticmethod
    def shares_mutable_container(original: object, projected: object) -> bool:
        original_ids = Stage.collect_mutable_container_ids(original)
        if not original_ids:
            return False
        else:
            pass
        return Stage.contains_mutable_container_id(projected, original_ids)

    @staticmethod
    def collect_mutable_container_ids(
        obj: object, seen: set[int] | None = None
    ) -> set[int]:
        seen = set() if seen is None else seen
        obj_id = id(obj)
        if obj_id in seen:
            return set()
        else:
            pass
        seen.add(obj_id)

        ids: set[int] = set()
        if isinstance(obj, (dict, list, set, bytearray)):
            ids.add(obj_id)
        else:
            pass

        for child in Stage.iter_container_children(obj):
            ids.update(Stage.collect_mutable_container_ids(child, seen))
        return ids

    @staticmethod
    def contains_mutable_container_id(
        obj: object, original_ids: set[int], seen: set[int] | None = None
    ) -> bool:
        seen = set() if seen is None else seen
        obj_id = id(obj)
        if obj_id in seen:
            return False
        else:
            pass
        seen.add(obj_id)

        if isinstance(obj, (dict, list, set, bytearray)) and obj_id in original_ids:
            return True
        else:
            pass
        return any(
            Stage.contains_mutable_container_id(child, original_ids, seen)
            for child in Stage.iter_container_children(obj)
        )

    @staticmethod
    def iter_container_children(obj: object) -> Iterable[object]:
        if isinstance(obj, dict):
            return obj.values()
        else:
            pass
        if isinstance(obj, (list, tuple, set, frozenset)):
            return obj
        else:
            pass
        return ()

    def can_send_full_payload_locally(
        self,
        request_id: str,
        target: str,
        stream_targets_for_request: set[str],
    ) -> bool:
        if target in self.nonlocal_stream_targets.get(request_id, set()):
            return False
        else:
            pass
        if target not in stream_targets_for_request:
            return True
        else:
            pass
        return target in self.local_stream_targets.get(request_id, set())

    def record_local_stream_target(self, request_id: str, target: str) -> None:
        self.local_stream_targets.setdefault(request_id, set()).add(target)

    def record_nonlocal_stream_target(self, request_id: str, target: str) -> None:
        self.nonlocal_stream_targets.setdefault(request_id, set()).add(target)

    def number_stream_chunk(
        self, request_id: str, target: str, metadata: dict[str, object] | None
    ) -> int:
        """Next chunk id of the request's stream to the target instance."""
        if self.endpoints.get(target) is None:
            raise RuntimeError(
                f"Stage {self.name}: no endpoint configured for stream target "
                f"{target!r}"
            )
        else:
            pass
        key = (request_id, target)
        chunk_id = self.stream_chunk_counters.get(key, 0)
        self.stream_chunk_counters[key] = chunk_id + 1
        if self.stream_backlog_limit is not None and request_id not in self.aborted:
            # An abort uncounts the request, and a send already scheduled can still reach here after it; counted, that chunk would never be uncounted.
            self.stream_backlog_limit.chunk_sent(
                self.replica_topology.logical_name(target), request_id
            )
        else:
            pass
        if request_id not in self.first_stream_chunk_seen:
            self.first_stream_chunk_seen.add(request_id)
            _emit_event(
                request_id=request_id,
                stage=self.name,
                event_name="stage_first_stream_chunk_sent",
                metadata={
                    "to_stage": target,
                    "modality": (
                        metadata.get("modality") if isinstance(metadata, dict) else None
                    ),
                },
            )
        else:
            pass
        return chunk_id

    def local_stream_chunk(
        self,
        request_id: str,
        target: str,
        data: object,
        metadata: dict[str, object] | None,
        *,
        generation: int | None = None,
    ) -> LocalStreamChunk:
        chunk_id = self.number_stream_chunk(request_id, target, metadata)
        _emit_event(
            request_id=request_id,
            stage=self.name,
            event_name="stage_stream_chunk_sent",
            metadata={
                "to_stage": target,
                "chunk_id": chunk_id,
                "modality": (
                    metadata.get("modality") if isinstance(metadata, dict) else None
                ),
                "transport": "local_object",
            },
        )
        self.record_local_stream_target(request_id, target)
        return LocalStreamChunk(
            request_id=request_id,
            chunk_id=chunk_id,
            data=data,
            metadata=metadata,
            replica_bindings=self.replica_bindings.get(request_id),
            generation=(
                self.request_generation(request_id)
                if generation is None
                else generation
            ),
            session_sampling_identity=self.stream_session_sampling_identity(request_id),
        )

    async def send_local_stream_chunks(
        self, target: str | None, chunks: list[LocalStreamChunk]
    ) -> None:
        if not chunks:
            return
        else:
            pass
        if self.local_dispatcher is None:
            raise RuntimeError(
                f"Stage {self.name}: same-process stream target {target!r} "
                "requires a local dispatcher"
            )
        else:
            pass
        assert target is not None
        await self.local_dispatcher.send_stream_chunks(
            from_stage=self.name, to_stage=target, chunks=chunks
        )

    def batched_stream_chunk(
        self,
        request_id: str,
        target: str,
        data: object,
        metadata: dict[str, object] | None,
        *,
        generation: int | None = None,
    ) -> stage_io.BatchedStreamChunk | None:
        """Number a small CPU chunk for its target's packed batch, or None when it needs IPC or the relay."""
        metadata = stage_io.strip_process_local_metadata(metadata)
        if (
            not isinstance(data, torch.Tensor)
            or data.device.type != "cpu"
            or data.nbytes > BATCHED_STREAM_CHUNK_BYTES_LIMIT
            or stage_io.contains_cuda_tensor(metadata)
            or stage_io.contains_cpu_tensor(metadata)
        ):
            return None
        else:
            pass
        chunk_id = self.number_stream_chunk(request_id, target, metadata)
        self.record_nonlocal_stream_target(request_id, target)
        _emit_event(
            request_id=request_id,
            stage=self.name,
            event_name="stage_stream_chunk_sent",
            metadata={
                "to_stage": target,
                "chunk_id": chunk_id,
                "modality": (
                    metadata.get("modality") if isinstance(metadata, dict) else None
                ),
                "transport": "inline",
            },
        )
        self.comm.router.note_transport_choice("stream", target, "inline")
        _comm_trace(
            "comm_stream_send",
            request_id=request_id,
            from_stage=self.name,
            to_stage=target,
            chunk_id=chunk_id,
            transport="inline",
            bytes=data.nbytes,
        )
        return stage_io.BatchedStreamChunk(
            request_id=request_id,
            chunk_id=chunk_id,
            data=data,
            metadata=metadata,
            generation=(
                self.request_generation(request_id)
                if generation is None
                else generation
            ),
            session_sampling_identity=self.stream_session_sampling_identity(request_id),
        )

    async def send_stream_chunk_batch(
        self, target: str, chunks: list[stage_io.BatchedStreamChunk]
    ) -> None:
        await self.control_plane.send_to_stage(
            target,
            self.endpoints[target],
            stage_io.pack_stream_chunk_batch(
                chunks,
                from_stage=self.name,
                to_stage=target,
                replica_bindings={
                    chunk.request_id: self.replica_bindings[chunk.request_id]
                    for chunk in chunks
                    if self.replica_bindings.get(chunk.request_id)
                },
            ),
        )

    async def send_stream_to_target(
        self,
        request_id: str,
        data: object,
        target: str,
        metadata: dict[str, object] | None = None,
        *,
        generation: int | None = None,
    ) -> None:
        if not self.owns_external_io:
            return
        else:
            pass
        effective_generation = (
            self.request_generation(request_id) if generation is None else generation
        )
        target = self.resolve_target_instance(request_id, target)
        if target in self.same_process_targets:
            await self.send_local_stream_chunks(
                target,
                [
                    self.local_stream_chunk(
                        request_id,
                        target,
                        data,
                        metadata,
                        generation=effective_generation,
                    )
                ],
            )
            return
        else:
            pass
        batched = self.batched_stream_chunk(
            request_id,
            target,
            data,
            metadata,
            generation=effective_generation,
        )
        if batched is not None:
            await self.send_stream_chunk_batch(target, [batched])
            return
        else:
            pass
        chunk_id = self.number_stream_chunk(request_id, target, metadata)
        session_sampling_identity = self.stream_session_sampling_identity(request_id)
        endpoint = self.endpoints[target]
        chunk_modality = (
            metadata.get("modality") if isinstance(metadata, dict) else None
        )
        self.record_nonlocal_stream_target(request_id, target)
        metadata = stage_io.strip_process_local_metadata(metadata)
        if not isinstance(data, torch.Tensor):
            raise TypeError(
                "relay-backed stream chunks must be torch.Tensor, got "
                f"{type(data).__name__}"
            )
        else:
            pass
        if data.is_cuda and self.comm.router.can_use_direct_cuda_ipc(target):
            direct_ref = stage_io.serialize_direct_cuda_ipc_stream_chunk(data, metadata)
            _emit_event(
                request_id=request_id,
                stage=self.name,
                event_name="stage_stream_chunk_sent",
                metadata={
                    "to_stage": target,
                    "chunk_id": chunk_id,
                    "modality": chunk_modality,
                    "transport": "torch_cuda_ipc",
                },
            )
            # This branch skips the stream send worker and router.outbound_stream,
            # so it records both the transport it chose and the bytes it sent.
            self.comm.router.note_transport_choice("stream", target, "torch_cuda_ipc")
            _comm_trace(
                "comm_stream_send",
                request_id=request_id,
                from_stage=self.name,
                to_stage=target,
                chunk_id=chunk_id,
                transport="torch_cuda_ipc",
                bytes=data.nbytes,
            )
            await self.control_plane.send_to_stage(
                target,
                endpoint,
                DataReadyMessage(
                    request_id=request_id,
                    from_stage=self.name,
                    to_stage=target,
                    data_ref=direct_ref,
                    chunk_id=chunk_id,
                    replica_bindings=self.replica_bindings.get(request_id),
                    generation=effective_generation,
                    session_sampling_identity=session_sampling_identity,
                ),
            )
            return
        else:
            pass
        transport_kind, relay = self.comm.router.relay_for_stream(target, data)
        _emit_event(
            request_id=request_id,
            stage=self.name,
            event_name="stage_stream_chunk_sent",
            metadata={
                "to_stage": target,
                "chunk_id": chunk_id,
                "modality": chunk_modality,
                "transport": transport_kind.value,
            },
        )
        await self.comm.send_stream_chunk(
            relay=relay,
            control_plane=self.control_plane,
            request_id=request_id,
            data=data,
            target_stage=target,
            target_endpoint=endpoint,
            from_stage=self.name,
            chunk_id=chunk_id,
            metadata=metadata,
            transport=transport_kind,
            replica_bindings=self.replica_bindings.get(request_id),
            generation=effective_generation,
            session_sampling_identity=session_sampling_identity,
        )

    async def send_stream_consumed(
        self, request_id: str, source_stage: str, chunk_count: int
    ) -> None:
        """Tell the source stage that this stage's scheduler took chunks of the request."""
        if not self.owns_external_io:
            return
        elif (
            self.local_dispatcher is not None
            and source_stage in self.local_dispatcher.stages
        ):
            self.local_dispatcher.send_stream_consumed(
                from_stage=self.name,
                to_stage=source_stage,
                request_id=request_id,
                chunk_count=chunk_count,
            )
        else:
            await self.control_plane.send_to_stage(
                source_stage,
                self.endpoints[source_stage],
                StreamConsumedMessage(
                    request_id=request_id,
                    from_stage=self.name,
                    to_stage=source_stage,
                    chunk_count=chunk_count,
                ),
            )

    def on_stream_consumed(
        self, request_id: str, from_stage: str, chunk_count: int
    ) -> None:
        """Uncount chunks a stream target took. The request may have finished here already."""
        if self.stream_backlog_limit is not None:
            self.stream_backlog_limit.chunks_consumed(
                self.logical_source(from_stage), request_id, chunk_count
            )
        else:
            pass

    async def send_stream_signal_to_target(
        self,
        request_id: str,
        target: str,
        *,
        is_done: bool = False,
        error: str | None = None,
        generation: int | None = None,
    ) -> None:
        if not self.owns_external_io:
            return
        else:
            pass
        effective_generation = (
            self.request_generation(request_id) if generation is None else generation
        )
        target = self.resolve_target_instance(request_id, target)
        endpoint = self.endpoints.get(target)
        if endpoint is None:
            raise RuntimeError(
                f"Stage {self.name}: no endpoint configured for stream target "
                f"{target!r}"
            )
        else:
            pass
        if target in self.same_process_targets:
            if self.local_dispatcher is None:
                raise RuntimeError(
                    f"Stage {self.name}: same-process stream target {target!r} "
                    "requires a local dispatcher"
                )
            else:
                pass
            self.record_local_stream_target(request_id, target)
            await self.local_dispatcher.send_stream_signal(
                from_stage=self.name,
                to_stage=target,
                request_id=request_id,
                is_done=is_done,
                error=error,
                replica_bindings=self.replica_bindings.get(request_id),
                generation=effective_generation,
            )
            return
        else:
            pass
        self.record_nonlocal_stream_target(request_id, target)
        await stage_io.send_stream_signal(
            self.control_plane,
            request_id=request_id,
            target_stage=target,
            target_endpoint=endpoint,
            from_stage=self.name,
            is_done=is_done,
            error=error,
            replica_bindings=self.replica_bindings.get(request_id),
            generation=effective_generation,
        )

    async def send_stream_to_coordinator(
        self,
        request_id: str,
        data: object,
        metadata: dict[str, object] | None = None,
        on_sent: StreamSentCallback | None = None,
    ) -> None:
        """Forward a terminal stage's stream chunk to the Coordinator."""
        if not self.is_terminal:
            raise RuntimeError(
                f"Stage {self.name!r} emitted untargeted stream chunk but isn't "
                "terminal. Set ``terminal=True``, or use ``target=...`` / "
                "``stream_to=[...]``."
            )
        else:
            pass
        if not self.owns_external_io:
            return
        else:
            pass
        if request_id in self.aborted:
            return
        else:
            pass
        modality = metadata.get("modality") if isinstance(metadata, dict) else None
        if modality is None and isinstance(data, dict):
            modality = data.get("modality")
        else:
            pass
        key = (request_id, "coordinator")
        chunk_id = self.stream_chunk_counters.get(key, 0)
        self.stream_chunk_counters[key] = chunk_id + 1
        msg = StreamMessage(
            request_id=request_id,
            from_stage=self.name,
            chunk=data,
            stage_name=self.name,
            modality=modality,
            chunk_id=chunk_id,
        )
        if request_id not in self.first_stream_chunk_seen:
            self.first_stream_chunk_seen.add(request_id)
            _emit_event(
                request_id=request_id,
                stage=self.name,
                event_name="stage_first_stream_chunk_sent",
                metadata={
                    "to_stage": "coordinator",
                    "chunk_id": chunk_id,
                    "modality": modality,
                },
            )
        else:
            pass
        _emit_event(
            request_id=request_id,
            stage=self.name,
            event_name="stage_stream_chunk_sent",
            metadata={
                "to_stage": "coordinator",
                "chunk_id": chunk_id,
                "modality": modality,
            },
        )
        await self.control_plane.send_stream(msg)
        if on_sent is not None:
            on_sent()
        else:
            pass

    async def send_failure(
        self,
        request_id: str,
        error: str,
        *,
        expected_generation: int | None = None,
    ) -> None:
        if expected_generation is not None and (
            self.request_generations.get(request_id, 0) > expected_generation
            or self.completed_requests.get(request_id, -1) > expected_generation
        ):
            return
        else:
            pass
        self.record_aborted_request_id(request_id)
        self.forget_unconsumed_stream_chunks(request_id)
        if not self.owns_external_io:
            self.clear_request_state(
                request_id, expected_generation=expected_generation
            )
            raise RuntimeError(f"Follower stage {self.name} failed: {error}")
        else:
            pass
        try:
            await self.control_plane.send_complete(
                CompleteMessage(
                    request_id=request_id,
                    from_stage=self.name,
                    success=False,
                    error=error,
                )
            )
        finally:
            self.clear_request_state(
                request_id, expected_generation=expected_generation
            )

    def clear_request_state(
        self,
        request_id: str,
        *,
        keep_replica_bindings: bool = False,
        expected_generation: int | None = None,
    ) -> None:
        if (
            expected_generation is not None
            and self.request_generations.get(request_id, 0) > expected_generation
        ):
            return
        else:
            pass
        self.active_requests.discard(request_id)
        self.input_handler.cancel(request_id)
        if self.stream_queue is not None:
            self.stream_queue.close(request_id)
        else:
            pass
        stale_keys = [key for key in self.stream_chunk_counters if key[0] == request_id]
        for key in stale_keys:
            self.stream_chunk_counters.pop(key, None)
        self.first_stream_chunk_seen.discard(request_id)
        self.local_stream_targets.pop(request_id, None)
        self.nonlocal_stream_targets.pop(request_id, None)
        if not keep_replica_bindings:
            self.replica_bindings.pop(request_id, None)
            self.request_generations.pop(request_id, None)
            recorder = _get_recorder()
            if recorder.is_runtime_active():
                recorder.clear_request_sampling(request_id, stage_name=self.name)
            else:
                pass
        else:
            pass

    async def handle_scheduler_crash(self, exc: BaseException) -> None:
        if self.scheduler_crash_error is not None:
            return
        else:
            pass
        self.scheduler_crash_error = exc
        if not self.owns_external_io:
            self.control_plane.close()
            return
        else:
            pass
        error = f"scheduler crashed: {exc}"
        active_request_ids = [
            request_id
            for request_id in list(self.active_requests)
            if request_id not in self.aborted
        ]
        for request_id in active_request_ids:
            with suppress(Exception):
                self.scheduler.abort(request_id)
            await self.send_failure(request_id, error)
            with suppress(Exception):
                self.comm.cleanup(request_id)
        self.control_plane.close()

    async def abort_listener(self) -> None:
        try:
            while self.running:
                abort_msg = await self.control_plane.recv_abort()
                if self.role == "leader" and self.tp_fanout is not None:
                    await self.tp_fanout.fanout_abort(abort_msg)
                else:
                    pass
                self.on_abort(abort_msg.request_id)
        except asyncio.CancelledError:
            pass
        except Exception:
            if self.scheduler_crash_error is None and self.running:
                logger.exception("Stage %s abort listener crashed", self.name)
            else:
                pass

    def record_aborted_request_id(self, request_id: str) -> None:
        self.record_bounded_request_id(self.aborted, request_id)

    def request_generation(self, request_id: str) -> int:
        return self.request_generations.get(request_id, 0)

    def record_request_generation(self, request_id: str, generation: int) -> None:
        if request_id in self.aborted:
            return
        else:
            pass
        completed_gen = self.completed_requests.get(request_id)
        if completed_gen is not None and generation > completed_gen:
            self.completed_requests.pop(request_id, None)
        else:
            pass
        if generation > self.request_generations.get(request_id, -1):
            if request_id in self.request_generations:
                self.replica_bindings.pop(request_id, None)
            else:
                pass
            self.request_generations[request_id] = generation
        else:
            pass

    def is_stale_request_generation(self, request_id: str, generation: int) -> bool:
        active_gen = self.request_generations.get(request_id)
        if active_gen is not None and generation < active_gen:
            return True
        else:
            pass
        completed_gen = self.completed_requests.get(request_id)
        if completed_gen is not None and generation < completed_gen:
            if generation == 0:
                logger.warning(
                    "Stage %s: dropping untagged payload (generation=0) for %s "
                    "after generation %d completed",
                    self.name,
                    request_id,
                    completed_gen,
                )
            else:
                pass
            return True
        else:
            pass
        return False

    def record_completed_request_id(self, request_id: str, generation: int = 0) -> None:
        previous = self.completed_requests.pop(request_id, None)
        recorded = generation if previous is None else max(previous, generation)
        self.completed_requests[request_id] = recorded
        if len(self.completed_requests) > 10000:
            excess = len(self.completed_requests) - 5000
            it = iter(self.completed_requests)
            for old_id in [next(it) for _ in range(excess)]:
                self.completed_requests.pop(old_id, None)
        else:
            pass

    def is_retired_stream_request(self, request_id: str, generation: int = 0) -> bool:
        if request_id in self.aborted:
            return True
        else:
            pass
        completed_gen = self.completed_requests.get(request_id)
        if completed_gen is not None and generation <= completed_gen:
            return True
        else:
            pass
        active_gen = self.request_generations.get(request_id)
        if active_gen is not None and generation < active_gen:
            return True
        else:
            pass
        return False

    @staticmethod
    def record_bounded_request_id(ids: OrderedDict[str, None], request_id: str) -> None:
        ids[request_id] = None
        ids.move_to_end(request_id)
        if len(ids) > 10000:
            for _ in range(len(ids) - 5000):
                ids.popitem(last=False)
        else:
            pass

    def drops_retired_stream_chunk(
        self, request_id: str, from_stage: str, generation: int = 0
    ) -> bool:
        """Whether a stream chunk is for a request this stage retired, which makes the stage drop it and report the drop."""
        if self.is_retired_stream_request(request_id, generation):
            self.report_dropped_stream_chunk(request_id, from_stage)
            return True
        else:
            return False

    def report_dropped_stream_chunk(self, request_id: str, from_stage: str) -> None:
        """Report a chunk this stage drops as taken, since its scheduler never takes it.

        A source that limits its unconsumed chunks would count the chunk for good otherwise. It forgot an aborted request, so that drop needs no report.
        """
        source_stage = self.logical_source(from_stage)
        if (
            request_id in self.aborted
            or source_stage not in self.stream_consumption_sources
        ):
            pass
        else:
            self.scheduler.outbox.put(
                OutgoingMessage(
                    request_id=request_id,
                    type="stream_consumed",
                    data=1,
                    target=source_stage,
                )
            )

    def forget_unconsumed_stream_chunks(self, request_id: str) -> None:
        """No target takes the chunks of a request that ended early, so they stop counting."""
        if self.stream_backlog_limit is not None:
            self.stream_backlog_limit.forget_request(request_id)
        else:
            pass

    def on_abort(self, request_id: str) -> None:
        self.record_aborted_request_id(request_id)
        self.forget_unconsumed_stream_chunks(request_id)
        self.comm.cleanup(request_id)
        self.clear_request_state(request_id)
        # note (Richard Wang): TP ranks run fanned-out work to completion, since a skip on one rank pairs different requests in one collective.
        if self.role == "single" or not getattr(
            self.scheduler, "requires_tp_work_fanout", False
        ):
            self.scheduler.abort(request_id)
        else:
            pass

    def torch_profiler_mode(self) -> TorchProfilerMode:
        """Decide per process which stage drives the process-wide profiler singleton.

        Colocated siblings of an owner leave the singleton alone, and a process without an owner keeps direct start and stop so it still exports a trace.
        """

        if os.environ.get(SCHEDULER_THREAD_PROFILER_ENV) != "1":
            return "direct"
        elif self.profiler_control is not None:
            return "scheduler_owner"
        elif self.torch_profiler_process_has_owner:
            return "scheduler_sibling"
        else:
            return "direct"

    def profiler_control_failed(self, operation: str, detail: str | None) -> None:
        """Log a profiler control failure; profiler control has no reply channel, and raising would tear down the process."""

        logger.error(f"Stage {self.name} Torch profiler {operation} failed: {detail}")

    async def shutdown_profiler_operations(self) -> None:
        """Drain queued profiler work within a bound, so a stop sent just before shutdown still exports its trace."""

        self.profiler_shutdown.set()
        worker = self.profiler_operation_worker
        queue = self.profiler_operation_queue
        if worker is None or queue is None:
            return
        else:
            pass
        try:
            await asyncio.wait_for(queue.join(), PROFILER_SHUTDOWN_DRAIN_TIMEOUT_S)
        except asyncio.TimeoutError:
            logger.warning(
                f"Stage {self.name} stopped with profiler operations still pending"
            )
        # note (Estella Liu): cancel cannot interrupt a call already in the executor, so the flag makes that call skip the scheduler.
        self.profiler_lane_abandoned.set()
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker
        self.profiler_operation_worker = None

    def submit_profiler_operation(self, operation: ProfilerOperation) -> None:
        """Queue a blocking profiler operation on one ordered worker, so control messages keep flowing and a stop never overtakes its start."""

        if self.profiler_shutdown.is_set():
            logger.warning(
                f"Stage {self.name} is shutting down, dropping profiler operation"
            )
            return
        else:
            pass
        if self.profiler_operation_queue is None:
            self.profiler_operation_queue = asyncio.Queue()
        else:
            pass
        if (
            self.profiler_operation_worker is None
            or self.profiler_operation_worker.done()
        ):
            self.profiler_operation_worker = asyncio.create_task(
                self.run_profiler_operations(self.profiler_operation_queue),
                name=f"profiler-ops-{self.name}",
            )
            self.profiler_operation_worker.add_done_callback(
                lambda task: self.on_background_task_done(task, "profiler ops")
            )
        else:
            pass
        self.profiler_operation_queue.put_nowait(operation)

    async def run_profiler_operations(
        self, queue: asyncio.Queue[ProfilerOperation]
    ) -> None:
        loop = asyncio.get_running_loop()
        while True:
            operation = await queue.get()
            try:
                await loop.run_in_executor(None, operation)
            except Exception:
                logger.warning(
                    f"Stage {self.name} profiler control operation failed",
                    exc_info=True,
                )
            finally:
                queue.task_done()

    def on_profiler_start(self, msg: ProfilerStartMessage) -> None:
        run_id = msg.run_id
        mode = self.torch_profiler_mode()
        route_to_scheduler = mode == "scheduler_owner"
        skip_torch = mode == "scheduler_sibling"
        if msg.enable_torch and msg.mode != "runtime" and not skip_torch:
            base_tpl = msg.trace_path_template.format(run_id=run_id, stage=self.name)
            template = f"{base_tpl}_pid{os.getpid()}"
            prof_dir = os.environ.get("SGLANG_TORCH_PROFILER_DIR")
            if prof_dir and not os.path.isabs(template):
                template = os.path.join(prof_dir, template)
            else:
                pass
            if route_to_scheduler:
                self.submit_profiler_operation(
                    partial(self.start_torch_profiler_on_scheduler, template, run_id)
                )
            else:
                TorchProfiler.start(template, run_id=run_id)
        else:
            pass
        if msg.event_dir is not None:
            try:
                _get_recorder().start(
                    run_id=run_id,
                    event_dir=msg.event_dir,
                    stage=self.name,
                    event_buffer_capacity=msg.event_buffer_capacity,
                    mode=msg.mode,
                    sampling_unit=msg.sampling_unit,
                    sample_rate=msg.sample_rate,
                    max_event_file_bytes=msg.max_event_file_bytes,
                )
            except Exception:
                logger.warning(
                    "Stage %s failed to start request event recorder",
                    self.name,
                    exc_info=True,
                )
        else:
            pass

    def scheduler_thread_ready_for_profiler(
        self,
        profiler_control: SchedulerThreadProfilerControl,
        operation: str,
        timeout_s: float,
    ) -> bool:
        """Refuse rather than fall back: an inline run on the control thread would export a trace without the scheduler's CPU operators."""

        is_ready = profiler_control.wait_until_scheduler_thread_ready(timeout_s)
        if self.profiler_lane_abandoned.is_set():
            self.profiler_control_failed(
                operation, "stage shut down before the scheduler thread answered"
            )
            return False
        elif is_ready:
            return True
        else:
            self.profiler_control_failed(
                operation,
                "scheduler thread is not ready, refusing to run on the control thread",
            )
            return False

    def start_torch_profiler_on_scheduler(
        self, template: str, run_id: str | None
    ) -> None:
        profiler_control = self.profiler_control
        assert profiler_control is not None
        # note (Estella Liu): Stage.start does not wait for the scheduler thread, so an early start waits out that startup race.
        if not self.scheduler_thread_ready_for_profiler(
            profiler_control, "start", SCHEDULER_THREAD_READY_TIMEOUT_S
        ):
            return
        else:
            pass
        response = profiler_control.start_torch_profiler(template, run_id)
        if not response["success"]:
            self.profiler_control_failed(
                "start", response.get("error") or response.get("message")
            )
        else:
            pass

    def stop_torch_profiler_on_scheduler(self, run_id: str | None) -> None:
        profiler_control = self.profiler_control
        assert profiler_control is not None
        # note (Estella Liu): by stop time the thread is long up, so not ready means it is shutting down; do not wait on it.
        if not self.scheduler_thread_ready_for_profiler(profiler_control, "stop", 0.0):
            return
        else:
            pass
        response = profiler_control.stop_torch_profiler(run_id)
        if not response["success"]:
            self.profiler_control_failed(
                "stop", response.get("error") or response.get("message")
            )
        else:
            pass

    def on_profiler_stop(self, msg: ProfilerStopMessage) -> None:
        # run_id=None is a wildcard (stop whatever's active).
        mode = self.torch_profiler_mode()
        if mode == "scheduler_sibling":
            pass
        elif mode == "scheduler_owner":
            self.submit_profiler_operation(
                partial(self.stop_torch_profiler_on_scheduler, msg.run_id)
            )
        elif TorchProfiler.is_active() and (
            msg.run_id is None or TorchProfiler.get_active_run_id() == msg.run_id
        ):
            TorchProfiler.stop(run_id=msg.run_id)
        else:
            pass
        recorder = _get_recorder()
        if recorder.is_active() and (
            msg.run_id is None or recorder.active_run_id() == msg.run_id
        ):
            recorder.release_stage(self.name)
        else:
            pass

    def on_background_task_done(
        self, task: asyncio.Task[bool | None], label: str
    ) -> None:
        if task.cancelled():
            return
        else:
            pass
        exc = task.exception()
        if exc is None:
            return
        else:
            pass
        if isinstance(exc, KVTransferRejected):
            # The ACK watcher also propagates this to _send_kv_transfer(), which
            # reports the request failure even if the local abort arrives later.
            return
        else:
            pass
        logger.exception(
            "Stage %s %s task crashed",
            self.name,
            label,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        if self.background_task_error is None:
            self.background_task_error = exc
        else:
            pass
        if self.process_failure_callback is not None:
            self.process_failure_callback()
        else:
            pass
        self.running = False
        self.control_plane.close()

    def info(self) -> StageInfo:
        return StageInfo(
            name=self.name,
            control_endpoint=self.control_plane.recv_endpoint,
        )
