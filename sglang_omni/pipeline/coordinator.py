# SPDX-License-Identifier: Apache-2.0
"""Coordinator for managing the multi-stage pipeline."""

import asyncio
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import AsyncIterator, TypedDict, TypeVar

from sglang_omni.admission import AdminDroppedRequestError, QueueFullError
from sglang_omni.config.schema import ReplicaBinding
from sglang_omni.config.topology import LogicalProcessPlan
from sglang_omni.pipeline.control_plane import CoordinatorControlPlane
from sglang_omni.pipeline.replicas import (
    BindingPolicy,
    LeastInFlightBindingPolicy,
    ReplicaTopology,
    RoundRobinBindingPolicy,
    assign_replica_bindings,
)
from sglang_omni.pipeline.session_graph import SessionGraphRunner
from sglang_omni.profiler.event_recorder import emit as _emit_event
from sglang_omni.profiler.event_recorder import get_recorder as _get_event_recorder
from sglang_omni.proto import (
    AbortMessage,
    AdminMessage,
    AdminOperation,
    AdminResult,
    AdminResultMessage,
    CompleteMessage,
    FreezeGCMessage,
    OmniRequest,
    RequestInfo,
    RequestState,
    StageInfo,
    StagePayload,
    StreamMessage,
    SubmitMessage,
    is_update_action,
)
from sglang_omni.proto.admin import (
    ADMIN_CACHE_STATS,
    ADMIN_FLUSH_CACHE,
    AdminResponse,
    AdminTimeoutError,
)
from sglang_omni.proto.session import (
    DEFAULT_MAX_OUTPUT_LEAD_MS,
    SessionGraph,
    TentativeBargeInSourcesResolver,
)
from sglang_omni.scheduling.stage_cache import PROCESS_STAGE_CACHES

logger = logging.getLogger(__name__)
AdminStepResultT = TypeVar("AdminStepResultT")


def discard_saved_media(result: object) -> None:
    """Remove the saved media of a completion that no caller receives.

    Saved media files belong to whoever receives the completion naming them
    (CompletionResult.media), so a completion the coordinator drops leaves
    them with the coordinator. Results without saved media are untouched.
    """
    media = result.get("media") if isinstance(result, dict) else None
    if not isinstance(media, list):
        return
    else:
        pass
    for item in media:
        path = item.get("path") if isinstance(item, dict) else None
        if not isinstance(path, str):
            continue
        else:
            pass
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("Could not remove dropped media %s", path, exc_info=True)


class StreamDeliveryHealth(TypedDict):
    stream_backlog_bytes: int
    open_stream_count: int
    generation_finished_stream_count: int
    longest_reader_idle_s: float
    failed_stream_count: int


class CoordinatorHealth(TypedDict):
    running: bool
    stages: list[str]
    entry_stage: str
    total_requests: int
    pending_completions: int
    request_states: dict[str, int]
    stream_delivery: StreamDeliveryHealth


def stream_message_payload_bytes(msg: CompleteMessage | StreamMessage) -> int:
    """Binary payload bytes a stream reader gets with msg, such as an audio waveform."""
    if isinstance(msg, CompleteMessage):
        payload = msg.result
    else:
        payload = msg.chunk
    if isinstance(payload, dict):
        return sum(len(value) for value in payload.values() if isinstance(value, bytes))
    else:
        return 0


@dataclass(kw_only=True)
class StreamBacklog:
    """Payload bytes queued for one stream reader that it has not taken yet."""

    undelivered_bytes: int
    # note (Haoling Pu): time of the last read, or when the backlog became non-empty.
    reader_idle_since_s: float


@dataclass
class AdminPendingOperation:
    expected_stages: set[str]
    action: str
    results: dict[str, AdminResult] = field(default_factory=dict)
    future: asyncio.Future[dict[str, AdminResult]] | None = None


class Coordinator(SessionGraphRunner):
    """Central coordinator for the multi-stage pipeline.

    Responsibilities:
    - Register stages
    - Submit requests to entry stage
    - Track request state
    - Handle completions
    - Broadcast abort signals
    """

    def __init__(
        self,
        completion_endpoint: str,
        abort_endpoint: str,
        entry_stage: str,
        terminal_stages: list[str] | None = None,
        terminal_stages_resolver: (
            Callable[[OmniRequest], list[str] | None] | None
        ) = None,
        replica_topology: ReplicaTopology | None = None,
        logical_process_plan: LogicalProcessPlan | None = None,
        binding_policy: BindingPolicy | None = None,
        max_in_flight: int | None = None,
        max_total_backlog_bytes: int | None = None,
        session_route: Callable[[], list[str]] | None = None,
        session_graph: SessionGraph | None = None,
        max_output_lead_ms: float = DEFAULT_MAX_OUTPUT_LEAD_MS,
        tentative_barge_in_sources_resolver: (
            TentativeBargeInSourcesResolver | None
        ) = None,
        replica_binding: ReplicaBinding = "round_robin",
    ) -> None:
        """Initialize coordinator.

        Args:
            completion_endpoint: ZMQ endpoint to receive completions
            abort_endpoint: ZMQ endpoint for abort broadcasts
            entry_stage: Logical name of the entry stage for new requests
            terminal_stages: Terminal stage names. When multiple are given,
                the coordinator waits for all to complete before resolving.
            replica_topology: Logical stage to expanded instance mapping.
            logical_process_plan: Compiled Process topology; the coordinator
                selects one replica per replicated Process from it.
            max_in_flight: If set, reject new submits once this many requests
                are already tracked. Intended as generation capacity
                (max_running_requests + max_queued_requests).
            max_total_backlog_bytes: If set, once all streams together hold
                more undelivered bytes than this, fail the streams whose
                readers have been idle longest until the total fits.
            session_route: Gives the stage chain a Session follows when the
                caller names none; session_graph the node graph it is
                instead. A pipeline declares one of them.
            max_output_lead_ms: How far ahead of real time, counted from
                the release of a reply's first audio, a Session delivers the
                reply's audio.
            replica_binding: Replica choice for a new request when no binding_policy is given. least_in_flight picks the replica with the fewest admission-counted requests this coordinator still tracks; a new Session's replicas stay round robin.
        """
        super().__init__(
            max_output_lead_ms,
            tentative_barge_in_sources_resolver,
        )
        if session_route is not None and session_graph is not None:
            raise ValueError(
                "pass session_route or session_graph, not both: a pipeline's "
                "Session is one route or one graph"
            )
        else:
            pass
        self.session_route = session_route
        self.session_graph = session_graph
        self.entry_stage = entry_stage
        self.terminal_stages: set[str] = (
            set(terminal_stages) if terminal_stages else set()
        )
        self.terminal_stages_resolver = terminal_stages_resolver
        self.partial_results: dict[str, dict[str, object]] = {}
        self.replica_topology = replica_topology or ReplicaTopology()
        self.logical_process_plan = logical_process_plan or LogicalProcessPlan(
            processes=(), stage_to_process={}
        )
        if binding_policy is not None and replica_binding != "round_robin":
            raise ValueError(
                f"replica_binding={replica_binding!r} conflicts with an explicit "
                "binding_policy"
            )
        elif binding_policy is not None:
            self.binding_policy = binding_policy
            self.session_binding_policy = binding_policy
            self.should_count_replica_load = False
        elif replica_binding == "least_in_flight":
            self.binding_policy = LeastInFlightBindingPolicy(
                self.count_in_flight_by_replica
            )
            # note (Xuanfei): a Session outlives its requests, so its replica choice cannot follow request counts.
            self.session_binding_policy = RoundRobinBindingPolicy()
            self.should_count_replica_load = True
        elif replica_binding == "round_robin":
            self.binding_policy = RoundRobinBindingPolicy()
            self.session_binding_policy = self.binding_policy
            self.should_count_replica_load = False
        else:
            raise ValueError(f"unknown replica_binding {replica_binding!r}")
        if max_in_flight is None:
            self.max_in_flight = None
        else:
            value = int(max_in_flight)
            if value < 0:
                raise ValueError("max_in_flight must be >= 0")
            else:
                pass
            self.max_in_flight = value

        # Control plane
        self.control_plane = CoordinatorControlPlane(
            completion_endpoint=completion_endpoint,
            abort_endpoint=abort_endpoint,
        )

        # Stage registry
        self.stages: dict[str, StageInfo] = {}

        # Request tracking
        self.requests: dict[str, RequestInfo] = {}
        self.completion_futures: dict[str, asyncio.Future] = {}
        self.stream_queues: dict[
            str, asyncio.Queue[CompleteMessage | StreamMessage]
        ] = {}
        self.max_total_backlog_bytes = max_total_backlog_bytes
        # note (Haoling Pu): removed on reader close, failed submit, or cap failure.
        self.stream_backlogs: dict[str, StreamBacklog] = {}
        self.stream_backlog_bytes = 0
        self.failed_stream_count = 0
        # Abort messages carry only the request ID. A strongly held task keeps
        # local admission closed and lets the broadcast survive caller cancellation.
        self.abort_tasks: dict[str, asyncio.Task[bool]] = {}
        self.admin_ops: dict[str, AdminPendingOperation] = {}
        self.admin_lock = asyncio.Lock()
        self.next_request_generation = 0

        # State
        self.running = False
        self.fatal_error: str | None = None

    def register_stage(self, name: str, endpoint: str) -> None:
        """Register a stage.

        Args:
            name: Stage name
            endpoint: ZMQ endpoint for the stage
        """
        self.stages[name] = StageInfo(name=name, control_endpoint=endpoint)
        logger.info("Coordinator registered stage: %s at %s", name, endpoint)

    async def start(self) -> None:
        """Start the coordinator."""
        await self.control_plane.start()
        self.running = True
        logger.info("Coordinator started")

    async def stop(self) -> None:
        """Stop the coordinator and fail every request it still owns."""
        await self.stop_sessions()
        # This also rejects later submissions, which would otherwise be sent on
        # the closed control plane and never answered.
        await self.fail_pending_requests(self.fatal_error or "Coordinator stopped")
        self.control_plane.close()
        logger.info("Coordinator stopped")

    async def fail_pending_requests(self, error: BaseException | str) -> None:
        """Fail all requests currently owned by the coordinator."""
        self.running = False
        message = str(error)
        self.fatal_error = message
        for request_id, info in list(self.requests.items()):
            info.state = RequestState.FAILED
            info.error = message
            self.reject_completion_future(request_id, RuntimeError(message))
            queue = self.stream_queues.get(request_id)
            if queue is not None:
                await queue.put(
                    CompleteMessage(
                        request_id=request_id,
                        from_stage="coordinator",
                        success=False,
                        error=message,
                    )
                )
            else:
                pass
        self.requests.clear()
        self.partial_results.clear()
        # Note (Junnan Li): Session pumps await request futures; wake them before waiting for cleanup.
        await self.fail_sessions(message)

    async def shutdown_stages(self, stage_names: Sequence[str] | None = None) -> None:
        """Send shutdown to registered stages, or only to *stage_names*."""
        selected = None if stage_names is None else set(stage_names)
        await self.shutdown_stage_sessions(selected)
        for name, info in self.stages.items():
            if selected is not None and name not in selected:
                continue
            else:
                pass
            try:
                await self.control_plane.send_shutdown(name, info.control_endpoint)
                logger.info("Sent shutdown to stage: %s", name)
            except Exception as e:
                logger.warning("Failed to send shutdown to stage %s: %s", name, e)

    def busy_flush_reasons(self) -> list[str]:
        reasons: list[str] = []
        if self.requests:
            reasons.append(f"requests={len(self.requests)}")
        else:
            pass
        pending_completions = sum(
            1 for fut in self.completion_futures.values() if not fut.done()
        )
        if pending_completions:
            reasons.append(f"pending_completions={pending_completions}")
        else:
            pass
        if self.abort_tasks:
            reasons.append(f"abort_tasks={len(self.abort_tasks)}")
        else:
            pass
        if self.sessions:
            reasons.append(f"sessions={len(self.sessions)}")
        else:
            pass
        if self.graphs:
            reasons.append(f"graphs={len(self.graphs)}")
        else:
            pass
        return reasons

    @staticmethod
    def admin_result_timed_out_or_expired(item: AdminResult) -> bool:
        return bool(
            item.data.get("timed_out") is True
            or item.data.get("expired") is True
            or item.data.get("prefix_cache") == "expired"
        )

    @staticmethod
    def build_api_skipped_result(
        *,
        op_id: str,
        action: str,
        message: str,
        error: str,
        timed_out: bool = False,
        busy_process_caches: list[str] | None = None,
    ) -> AdminResult:
        data: dict[str, object] = {
            "prefix_cache": "not_applicable",
            "skipped": True,
            "process_cache_owner": "api_server",
        }
        if timed_out:
            data["timed_out"] = True
        else:
            pass
        if action == ADMIN_FLUSH_CACHE:
            data["cleared_process_caches"] = []
        else:
            pass
        if busy_process_caches is not None:
            data["busy_stage_caches"] = []
            data["busy_process_caches"] = list(busy_process_caches)
        else:
            pass
        return AdminResult(
            op_id=op_id,
            stage="api_server",
            action=action,
            success=False,
            message=message,
            data=data,
            error=error,
            role="api_server",
        )

    async def dispatch_cache_admin_round(
        self,
        *,
        op_id: str,
        action: str,
        payload: dict[str, object],
        target_stages: list[str],
        deadline: float,
        include_api_process_caches: bool,
    ) -> list[AdminResult]:
        """Dispatch one cache admin round under a single monotonic deadline."""
        loop = asyncio.get_running_loop()
        pending = AdminPendingOperation(
            expected_stages=set(target_stages),
            action=action,
            future=loop.create_future(),
        )
        initial_remaining = max(0.0, deadline - time.monotonic())
        operation = AdminOperation(
            op_id=op_id,
            action=action,
            payload=dict(payload),
            target_stages=list(target_stages),
            timeout_s=initial_remaining,
        )
        self.admin_ops[op_id] = pending

        async def send_and_wait() -> dict[str, AdminResult]:
            for stage_name in target_stages:
                if time.monotonic() > deadline:
                    raise TimeoutError()
                else:
                    pass
                info = self.stages[stage_name]
                await self.control_plane.send_admin(
                    stage_name,
                    info.control_endpoint,
                    AdminMessage(operation=operation),
                )
            assert pending.future is not None
            return await pending.future

        try:
            remaining = max(0.0, deadline - time.monotonic())
            if remaining <= 0.0:
                raise TimeoutError()
            else:
                pass
            raw_results = await asyncio.wait_for(send_and_wait(), timeout=remaining)
        except TimeoutError as exc:
            completed = dict(pending.results)
            partial: list[AdminResult] = []
            for stage_name in target_stages:
                existing = completed.get(stage_name)
                if existing is not None:
                    partial.append(existing)
                else:
                    timeout_msg = (
                        f"stage {stage_name} timed out after {initial_remaining:.1f}s"
                    )
                    partial.append(
                        AdminResult(
                            op_id=op_id,
                            stage=stage_name,
                            action=action,
                            success=False,
                            message=timeout_msg,
                            data={"timed_out": True},
                            error=timeout_msg,
                        )
                    )
            if include_api_process_caches:
                partial.append(
                    self.build_api_skipped_result(
                        op_id=op_id,
                        action=action,
                        message="skipped API process caches after stage timeout",
                        error="stage operation timed out",
                        timed_out=True,
                    )
                )
            else:
                pass
            response = self.aggregate_admin_results(
                op_id=op_id,
                action=action,
                results=partial,
            )
            raise AdminTimeoutError(response) from exc
        finally:
            self.admin_ops.pop(op_id, None)

        return [raw_results[stage_name] for stage_name in target_stages]

    async def run_api_cache_step(
        self,
        fn: Callable[[], AdminStepResultT],
        *,
        deadline: float,
        op_id: str,
        action: str,
        results: list[AdminResult],
        skipped_if_started: bool = False,
    ) -> AdminStepResultT:
        gate = threading.Lock()
        cancelled = False
        started = False

        def run_if_unexpired() -> AdminStepResultT:
            nonlocal started
            with gate:
                if cancelled or time.monotonic() > deadline:
                    raise TimeoutError
                else:
                    started = True
            return fn()

        remaining = max(0.0, deadline - time.monotonic())
        if remaining > 0.0:
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(run_if_unexpired), timeout=remaining
                )
            except TimeoutError:
                with gate:
                    cancelled = True
                    was_started = started
        else:
            was_started = False

        timeout_results = list(results)
        if was_started and not skipped_if_started:
            timeout_results.append(
                AdminResult(
                    op_id=op_id,
                    stage="api_server",
                    role="api_server",
                    action=action,
                    success=False,
                    message=f"{action} timed out while running API process cache step",
                    data={
                        "prefix_cache": "not_applicable",
                        "timed_out": True,
                        "process_cache_owner": "api_server",
                    },
                    error="API process cache operation timed out in flight",
                )
            )
        else:
            timeout_msg = (
                f"{action} timed out during API process cache pre-check"
                if was_started
                else f"{action} expired before starting API process cache step"
            )
            timeout_error = (
                "API process cache pre-check timed out"
                if was_started
                else "API process cache operation expired"
            )
            timeout_results.append(
                self.build_api_skipped_result(
                    op_id=op_id,
                    action=action,
                    message=timeout_msg,
                    error=timeout_error,
                    timed_out=True,
                )
            )
        raise AdminTimeoutError(
            self.aggregate_admin_results(
                op_id=op_id, action=action, results=timeout_results
            )
        )

    async def run_cache_admin(
        self,
        *,
        action: str,
        payload: dict[str, object],
        target_stages: list[str],
        deadline: float,
        include_api_process_caches: bool,
    ) -> AdminResponse:
        op_id = str(uuid.uuid4())
        if action == ADMIN_FLUSH_CACHE:
            busy_reasons = self.busy_flush_reasons()
            if busy_reasons:
                message = f"coordinator busy ({', '.join(busy_reasons)})"
                refused = [
                    AdminResult(
                        op_id=op_id,
                        stage="coordinator",
                        action=action,
                        success=False,
                        message=message,
                        data={"busy_reasons": busy_reasons},
                        error=message,
                        role="coordinator",
                    )
                ]
                if include_api_process_caches:
                    refused.append(
                        self.build_api_skipped_result(
                            op_id=op_id,
                            action=action,
                            message="skipped API process cache clear while coordinator is busy",
                            error=message,
                        )
                    )
                else:
                    pass
                return self.aggregate_admin_results(
                    op_id=op_id, action=action, results=refused
                )
            else:
                pass
            if include_api_process_caches:
                api_busy = await self.run_api_cache_step(
                    PROCESS_STAGE_CACHES.busy_cache_ids,
                    deadline=deadline,
                    op_id=op_id,
                    action=action,
                    results=[],
                    skipped_if_started=True,
                )
                if api_busy:
                    message = f"cached values still in use: {', '.join(api_busy)}"
                    return self.aggregate_admin_results(
                        op_id=op_id,
                        action=action,
                        results=[
                            self.build_api_skipped_result(
                                op_id=op_id,
                                action=action,
                                message=message,
                                error=message,
                                busy_process_caches=api_busy,
                            )
                        ],
                    )
                else:
                    pass
            else:
                pass
        else:
            pass

        dispatch_payload = dict(payload)
        dispatch_payload["_deadline"] = deadline
        if include_api_process_caches:
            dispatch_payload["api_process_pid"] = os.getpid()
        else:
            pass

        results = await self.dispatch_cache_admin_round(
            op_id=op_id,
            action=action,
            payload=dispatch_payload,
            target_stages=target_stages,
            deadline=deadline,
            include_api_process_caches=include_api_process_caches,
        )
        if any(self.admin_result_timed_out_or_expired(item) for item in results):
            if include_api_process_caches:
                results.append(
                    self.build_api_skipped_result(
                        op_id=op_id,
                        action=action,
                        message="skipped API process caches after stage timeout or expiration",
                        error="stage operation expired or timed out",
                        timed_out=True,
                    )
                )
            else:
                pass
            raise AdminTimeoutError(
                self.aggregate_admin_results(
                    op_id=op_id, action=action, results=results
                )
            )
        else:
            pass

        if include_api_process_caches:
            if action == ADMIN_CACHE_STATS:
                api_stats = await self.run_api_cache_step(
                    PROCESS_STAGE_CACHES.cache_stats,
                    deadline=deadline,
                    op_id=op_id,
                    action=action,
                    results=results,
                )
                results.append(
                    AdminResult(
                        op_id=op_id,
                        stage="api_server",
                        action=action,
                        success=True,
                        message="ok",
                        data={
                            "prefix_cache": None,
                            "stage_caches": {},
                            "process_caches": api_stats,
                            "process_cache_owner": "api_server",
                        },
                        role="api_server",
                    )
                )
            elif all(item.success for item in results):
                cleared_api, busy_api = await self.run_api_cache_step(
                    PROCESS_STAGE_CACHES.clear,
                    deadline=deadline,
                    op_id=op_id,
                    action=action,
                    results=results,
                )
                api_ok = not busy_api
                api_msg = (
                    "ok"
                    if api_ok
                    else f"cached values still in use: {', '.join(busy_api)}"
                )
                results.append(
                    AdminResult(
                        op_id=op_id,
                        stage="api_server",
                        action=action,
                        success=api_ok,
                        message=api_msg,
                        data={
                            "prefix_cache": "not_applicable",
                            "cleared_process_caches": cleared_api,
                            "busy_stage_caches": [],
                            "busy_process_caches": busy_api,
                            "process_cache_owner": "api_server",
                        },
                        error=None if api_ok else api_msg,
                        role="api_server",
                    )
                )
            else:
                results.append(
                    self.build_api_skipped_result(
                        op_id=op_id,
                        action=action,
                        message="skipped API process cache clear after stage refusal or error",
                        error="stage flush failed",
                    )
                )
        else:
            pass

        return self.aggregate_admin_results(op_id=op_id, action=action, results=results)

    async def admin(
        self,
        action: str,
        payload: dict[str, object] | None = None,
        *,
        stages: Sequence[str] | None = None,
        timeout_s: float = 60.0,
        include_api_process_caches: bool = False,
    ) -> AdminResponse:
        """Run an administrative operation against one or more stages."""
        if not self.running:
            raise RuntimeError("Coordinator is not running")
        else:
            pass

        target_stages = self.resolve_admin_stages(stages)
        if not target_stages:
            raise ValueError("No stages registered for admin operation")
        else:
            pass

        if action in (ADMIN_FLUSH_CACHE, ADMIN_CACHE_STATS):
            deadline = time.monotonic() + float(timeout_s)
            try:
                async with asyncio.timeout(max(0.0, deadline - time.monotonic())):
                    await self.admin_lock.acquire()
            except TimeoutError as exc:
                op_id = str(uuid.uuid4())
                message = "cache operation expired before acquiring the coordinator admin lock"
                timeout_results = [
                    AdminResult(
                        op_id=op_id,
                        stage="coordinator",
                        action=action,
                        success=False,
                        message=message,
                        data={"timed_out": True},
                        error=message,
                        role="coordinator",
                    )
                ]
                if include_api_process_caches:
                    timeout_results.append(
                        self.build_api_skipped_result(
                            op_id=op_id,
                            action=action,
                            message=message,
                            error=message,
                            timed_out=True,
                        )
                    )
                else:
                    pass
                raise AdminTimeoutError(
                    self.aggregate_admin_results(
                        op_id=op_id, action=action, results=timeout_results
                    )
                ) from exc
            try:
                return await self.run_cache_admin(
                    action=action,
                    payload=dict(payload or {}),
                    target_stages=target_stages,
                    deadline=deadline,
                    include_api_process_caches=include_api_process_caches,
                )
            finally:
                self.admin_lock.release()
        else:
            pass

        op_id = str(uuid.uuid4())
        loop = asyncio.get_running_loop()
        pending = AdminPendingOperation(
            expected_stages=set(target_stages),
            action=action,
            future=loop.create_future(),
        )
        operation = AdminOperation(
            op_id=op_id,
            action=action,
            payload=dict(payload or {}),
            target_stages=list(target_stages),
            timeout_s=timeout_s,
        )

        async with self.admin_lock:
            self.admin_ops[op_id] = pending
            try:
                for stage_name in target_stages:
                    info = self.stages[stage_name]
                    await self.control_plane.send_admin(
                        stage_name,
                        info.control_endpoint,
                        AdminMessage(operation=operation),
                    )

                assert pending.future is not None
                results = await asyncio.wait_for(pending.future, timeout=timeout_s)
            finally:
                self.admin_ops.pop(op_id, None)

        return self.aggregate_admin_results(
            op_id=op_id,
            action=action,
            results=list(results.values()),
        )

    async def model_info(
        self,
        *,
        stages: Sequence[str] | None = None,
        timeout_s: float = 30.0,
    ) -> AdminResponse:
        return await self.admin(
            "model_info",
            stages=stages,
            timeout_s=timeout_s,
        )

    async def freeze_gc(self) -> None:
        """Ask every stage process to freeze its heap; nothing waits for them."""
        for stage_name, stage_info in self.stages.items():
            await self.control_plane.submit_to_stage(
                stage_name, stage_info.control_endpoint, FreezeGCMessage()
            )

    async def pause_generation(
        self,
        payload: dict[str, object] | None = None,
        *,
        stages: Sequence[str] | None = None,
        timeout_s: float = 60.0,
    ) -> AdminResponse:
        # note (Richard Wang): a pause of every stage in abort mode ends every
        # request in flight, as SGLang does, even when a stage fails or the call
        # times out. Requests a stage drops end through their own output path.
        mode = str((payload or {}).get("mode") or "abort")
        in_flight = list(self.requests) if mode == "abort" and stages is None else []
        try:
            return await self.admin(
                "pause_generation",
                payload,
                stages=stages,
                timeout_s=timeout_s,
            )
        finally:
            await asyncio.gather(
                *(self.abort(request_id) for request_id in in_flight),
                return_exceptions=True,
            )

    async def continue_generation(
        self,
        payload: dict[str, object] | None = None,
        *,
        stages: Sequence[str] | None = None,
        timeout_s: float = 60.0,
    ) -> AdminResponse:
        return await self.admin(
            "continue_generation",
            payload,
            stages=stages,
            timeout_s=timeout_s,
        )

    async def update_weights_from_disk(
        self,
        payload: dict[str, object],
        *,
        stages: Sequence[str] | None = None,
        timeout_s: float = 120.0,
    ) -> AdminResponse:
        return await self.admin(
            "update_weights_from_disk",
            payload,
            stages=stages,
            timeout_s=timeout_s,
        )

    async def init_weights_update_group(
        self,
        payload: dict[str, object],
        *,
        stages: Sequence[str] | None = None,
        timeout_s: float = 300.0,
    ) -> AdminResponse:
        return await self.admin(
            "init_weights_update_group",
            payload,
            stages=stages,
            timeout_s=timeout_s,
        )

    async def destroy_weights_update_group(
        self,
        payload: dict[str, object],
        *,
        stages: Sequence[str] | None = None,
        timeout_s: float = 300.0,
    ) -> AdminResponse:
        return await self.admin(
            "destroy_weights_update_group",
            payload,
            stages=stages,
            timeout_s=timeout_s,
        )

    async def update_weights_from_distributed(
        self,
        payload: dict[str, object],
        *,
        stages: Sequence[str] | None = None,
        timeout_s: float = 300.0,
    ) -> AdminResponse:
        return await self.admin(
            "update_weights_from_distributed",
            payload,
            stages=stages,
            timeout_s=timeout_s,
        )

    async def weights_checker(
        self,
        payload: dict[str, object] | None = None,
        *,
        stages: Sequence[str] | None = None,
        timeout_s: float = 120.0,
    ) -> AdminResponse:
        return await self.admin(
            "weights_checker",
            payload,
            stages=stages,
            timeout_s=timeout_s,
        )

    async def submit(self, request_id: str, request: object) -> object:
        """Submit a request to the pipeline and wait for completion."""
        self.reject_session_metadata(request)
        await self.submit_request(request_id, request)

        future = self.completion_futures[request_id]
        try:
            result = await future
            return result
        finally:
            await self.release_submission(request_id, future)

    async def stream(
        self, request_id: str, request: object
    ) -> AsyncIterator[CompleteMessage | StreamMessage]:
        """Submit a request and yield stream events until completion."""
        queue: asyncio.Queue[CompleteMessage | StreamMessage] = asyncio.Queue()

        self.reject_session_metadata(request)
        try:
            await self.submit_request(request_id, request, stream_queue=queue)
            expected_terminal_stages = self.expected_terminal_stages(request_id)

            completed_stages: set[str] = set()
            while True:
                msg = await queue.get()
                if isinstance(msg, CompleteMessage) and not msg.success:
                    raise QueueFullError.from_message(msg.error)
                else:
                    pass
                backlog = self.stream_backlogs[request_id]
                payload_bytes = stream_message_payload_bytes(msg)
                backlog.undelivered_bytes -= payload_bytes
                backlog.reader_idle_since_s = time.monotonic()
                self.stream_backlog_bytes -= payload_bytes
                yield msg
                if isinstance(msg, CompleteMessage):
                    completed_stages.add(
                        self.replica_topology.logical_name(msg.from_stage)
                    )
                    if (
                        not expected_terminal_stages
                        or completed_stages >= expected_terminal_stages
                    ):
                        return
                    else:
                        pass
                else:
                    pass
        finally:
            if self.stream_queues.get(request_id) is queue:
                try:
                    if request_id in self.requests:
                        try:
                            await self.abort(request_id)
                        except Exception:  # noqa: S110  # abort logs failure
                            # The coordinator-owned abort task logs its own failure.
                            # Do not replace the exception already leaving the stream.
                            pass
                    else:
                        pass
                finally:
                    if self.stream_queues.get(request_id) is queue:
                        self.stream_queues.pop(request_id, None)
                        self.completion_futures.pop(request_id, None)
                        backlog = self.stream_backlogs.pop(request_id, None)
                        if backlog is not None:
                            self.stream_backlog_bytes -= backlog.undelivered_bytes
                        else:
                            pass
                    else:
                        pass
            else:
                pass

    def count_in_flight_by_replica(
        self, process_name: str, num_replicas: int
    ) -> list[int]:
        """Admission-counted requests in self.requests per replica of one Process.

        A request leaves self.requests when its computation completes, its abort is delivered after a failure or cancel, or its submit send fails. Only least_in_flight records the replicas counted here; a request whose bindings leave this Process unbound is not counted on it.
        """
        in_flight_counts = [0] * num_replicas
        for request_info in self.requests.values():
            replica_index = request_info.replica_by_process.get(process_name)
            if request_info.counts_toward_admission and replica_index is not None:
                in_flight_counts[replica_index] += 1
            else:
                pass
        return in_flight_counts

    async def submit_request(
        self,
        request_id: str,
        request: object,
        *,
        stream_queue: asyncio.Queue[CompleteMessage | StreamMessage] | None = None,
        target_stage: str | None = None,
        terminal_stages: set[str] | None = None,
        replica_bindings: dict[str, int] | None = None,
        should_bypass_admission: bool = False,
    ) -> None:
        """Submit a request without waiting for completion."""
        if self.fatal_error is not None:
            raise RuntimeError(self.fatal_error)
        else:
            pass
        if self.request_id_is_reserved(request_id):
            raise ValueError(f"Request {request_id} already exists")
        else:
            pass
        if stream_queue is not None and stream_queue.maxsize > 0:
            raise ValueError(
                "stream_queue must be unbounded because one completion loop "
                "delivers events for every request and a full queue would stall "
                f"them all, got maxsize={stream_queue.maxsize}"
            )
        else:
            pass

        if (
            not should_bypass_admission
            and self.max_in_flight is not None
            and sum(info.counts_toward_admission for info in self.requests.values())
            >= self.max_in_flight
        ):
            logger.warning(
                "Rejecting request %s before pipeline submit: in-flight cap "
                "(max_in_flight=%s)",
                request_id,
                self.max_in_flight,
            )
            raise QueueFullError()
        else:
            pass

        if not isinstance(request, OmniRequest):
            request = OmniRequest(inputs=request)
        else:
            pass

        if replica_bindings is None:
            replica_bindings = request.replica_bindings or assign_replica_bindings(
                self.logical_process_plan, self.binding_policy, request_id
            )
        else:
            pass
        bindings = replica_bindings or {}
        replica_by_process: dict[str, int] = {}
        if self.should_count_replica_load:
            # note (Xuanfei): only least_in_flight counts requests per replica, so only it records each request's replica per Process and needs a caller's bindings to name one replica a Process has.
            for process in self.logical_process_plan.processes:
                replica_indexes = [
                    bindings[stage_name]
                    for stage_name in process.stage_names
                    if stage_name in bindings
                ]
                if not process.is_replicated or not replica_indexes:
                    # note (Xuanfei): a caller's bindings may leave a Process unbound, as for a route that skips it.
                    pass
                elif (
                    not all(
                        type(index) is int and 0 <= index < process.num_replicas
                        for index in replica_indexes
                    )
                    or len(set(replica_indexes)) > 1
                ):
                    raise ValueError(
                        f"Replica bindings {bindings} must put the stages of process "
                        f"{process.name!r} on one of its {process.num_replicas} replica(s)"
                    )
                else:
                    replica_by_process[process.name] = replica_indexes[0]
        else:
            pass
        entry_instance = target_stage or (
            self.replica_topology.resolve(self.entry_stage, bindings[self.entry_stage])
            if self.replica_topology.is_replicated(self.entry_stage)
            else self.entry_stage
        )
        if entry_instance not in self.stages:
            raise ValueError(f"Entry stage {entry_instance} not registered")
        else:
            pass
        entry_info = self.stages[entry_instance]

        # Track request
        self.requests[request_id] = RequestInfo(
            request_id=request_id,
            state=RequestState.PENDING,
            current_stage=self.entry_stage,
            terminal_stages=(
                self.resolve_terminal_stages(request)
                if terminal_stages is None
                else terminal_stages
            ),
            counts_toward_admission=not should_bypass_admission,
            replica_by_process=replica_by_process,
        )

        # Create future for completion
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        self.completion_futures[request_id] = future
        if stream_queue is not None:
            self.stream_queues[request_id] = stream_queue
            self.stream_backlogs[request_id] = StreamBacklog(
                undelivered_bytes=0, reader_idle_since_s=time.monotonic()
            )
        else:
            pass

        payload = StagePayload(
            request_id=request_id,
            request=request,
            data={"raw_inputs": request.inputs},
        )

        event_recorder = _get_event_recorder()
        if event_recorder.is_runtime_active():
            event_recorder.record_request_admission(
                request_id,
                request.metadata,
                stage_name="coordinator",
            )
        else:
            pass
        _emit_event(
            request_id=request_id,
            stage="coordinator",
            event_name="request_admission",
            metadata={"entry_stage": self.entry_stage},
        )

        self.next_request_generation += 1
        generation = self.next_request_generation
        try:
            await self.control_plane.submit_to_stage(
                entry_instance,
                entry_info.control_endpoint,
                SubmitMessage(
                    request_id=request_id,
                    data=payload,
                    replica_bindings=replica_bindings,
                    generation=generation,
                ),
            )
        except Exception:
            # Serialization runs before the socket send, and a ZMQ send either
            # queues the whole message or raises. No stage holds this request,
            # so it is dropped without an abort that would retire its ID there.
            self.requests.pop(request_id, None)
            self.clear_request_sampling(request_id)
            await self.release_submission(request_id, future)
            raise
        except BaseException:
            # A cancelled send may already be queued for the entry stage.
            self.clear_request_sampling(request_id)
            await self.release_submission(request_id, future)
            raise

        # Update state
        info = self.requests.get(request_id)
        if info is not None:
            info.state = RequestState.RUNNING
        else:
            pass

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                f"Coordinator submitted req={request_id} to {entry_instance} "
                f"at {entry_info.control_endpoint} bindings={replica_bindings}"
            )
        else:
            pass

    async def release_submission(self, request_id: str, future: asyncio.Future) -> None:
        """Release a submission whose caller no longer awaits its completion."""
        if self.completion_futures.get(request_id) is not future:
            return
        else:
            pass
        # Nobody awaits this future any more, so settle it before abort can
        # attach an exception that would never be retrieved.
        if not future.cancel() and not future.cancelled():
            future.exception()
        else:
            pass
        try:
            await self.abort(request_id)
        except Exception:  # noqa: S110  # abort task logs its own failure
            # The coordinator-owned abort task logs its own failure and the
            # request stays owned until a later abort or stop releases it.
            pass
        finally:
            if self.completion_futures.get(request_id) is future:
                self.completion_futures.pop(request_id, None)
                self.stream_queues.pop(request_id, None)
                backlog = self.stream_backlogs.pop(request_id, None)
                if backlog is not None:
                    self.stream_backlog_bytes -= backlog.undelivered_bytes
                else:
                    pass
            else:
                pass

    def request_id_is_reserved(self, request_id: str) -> bool:
        """Return whether any coordinator owner still holds this request ID."""
        return (
            request_id in self.requests
            or request_id in self.completion_futures
            or request_id in self.stream_queues
            or request_id in self.abort_tasks
        )

    def clear_request_sampling(self, request_id: str) -> None:
        event_recorder = _get_event_recorder()
        if event_recorder.is_runtime_active():
            event_recorder.clear_request_sampling(
                request_id,
                stage_name="coordinator",
            )
        else:
            pass

    def reject_completion_future(
        self,
        request_id: str,
        exc: BaseException,
    ) -> None:
        # Note: (Akazaakane) Non-streaming callers await the completion future,
        # so errors must be propagated with set_exception(). Streaming callers
        # receive errors through the stream queue and never await that future;
        # cancel it instead to avoid "Future exception was never retrieved".
        future = self.completion_futures.get(request_id)
        if future is None or future.done():
            return
        else:
            pass
        if request_id in self.stream_queues:
            future.cancel()
        else:
            future.set_exception(exc)

    async def abort(self, request_id: str) -> bool:
        """Abort a request.

        Args:
            request_id: Request to abort

        Returns:
            True if aborted, False if not found
        """
        abort_task = self.abort_tasks.get(request_id)
        if abort_task is not None:
            return await asyncio.shield(abort_task)
        else:
            pass

        info = self.requests.get(request_id)
        if info is None:
            return False
        else:
            pass

        # A FAILED request is still owned only when its abort was not
        # delivered, so aborting it again retries that release.
        if info.state in (
            RequestState.COMPLETED,
            RequestState.ABORTED,
        ):
            return False
        else:
            pass

        abort_task = asyncio.create_task(
            self.run_abort(request_id),
            name=f"coordinator-abort-{request_id}",
        )
        self.abort_tasks[request_id] = abort_task
        abort_task.add_done_callback(
            lambda done, rid=request_id: self.on_abort_task_done(rid, done)
        )
        return await asyncio.shield(abort_task)

    async def run_abort(
        self,
        request_id: str,
    ) -> bool:
        await self.control_plane.broadcast_abort(AbortMessage(request_id=request_id))

        info = self.requests.get(request_id)
        if info is None:
            return False
        else:
            pass

        info.state = RequestState.ABORTED
        self.reject_completion_future(
            request_id, asyncio.CancelledError(f"Request {request_id} aborted")
        )
        stream_queue = self.stream_queues.get(request_id)
        if stream_queue is not None:
            await stream_queue.put(
                CompleteMessage(
                    request_id=request_id,
                    from_stage="coordinator",
                    success=False,
                    error="aborted",
                )
            )
        else:
            pass

        self.requests.pop(request_id, None)
        self.partial_results.pop(request_id, None)
        self.clear_request_sampling(request_id)

        logger.info("Coordinator aborted req=%s", request_id)
        return True

    def on_abort_task_done(
        self,
        request_id: str,
        task: asyncio.Task[bool],
    ) -> None:
        if self.abort_tasks.get(request_id) is task:
            self.abort_tasks.pop(request_id, None)
        else:
            pass
        if task.cancelled():
            logger.warning("Coordinator abort task cancelled for req=%s", request_id)
            return
        else:
            pass
        exc = task.exception()
        if exc is not None:
            logger.warning(
                "Failed to abort request %s",
                request_id,
                exc_info=(type(exc), exc, exc.__traceback__),
            )
        else:
            pass

    async def run_completion_loop(self) -> None:
        """Run the completion receiving loop.

        This should be run as a background task.
        """
        try:
            while self.running:
                msg = await self.control_plane.recv_event()
                if isinstance(msg, StreamMessage):
                    await self.handle_stream(msg)
                elif isinstance(msg, AdminResultMessage):
                    self.handle_admin_result(msg.result)
                else:
                    await self.handle_completion(msg)
        except asyncio.CancelledError:
            logger.info("Coordinator completion loop cancelled")
        except Exception as e:
            logger.error("Coordinator completion loop error: %s", e)
            raise

    async def handle_completion(self, msg: CompleteMessage) -> None:
        """Handle a completion message from a stage."""
        request_id = msg.request_id
        logger.debug(
            "Coordinator received completion: req=%s from %s success=%s",
            request_id,
            msg.from_stage,
            msg.success,
        )
        _emit_event(
            request_id=request_id,
            stage="coordinator",
            event_name="terminal_response",
            metadata={
                "from_stage": msg.from_stage,
                "success": msg.success,
            },
        )

        info = self.requests.get(request_id)
        if info is None or info.state == RequestState.FAILED:
            logger.debug(
                "Coordinator ignored completion for inactive req=%s from %s",
                request_id,
                msg.from_stage,
            )
            discard_saved_media(msg.result)
            return
        else:
            pass

        # Note (wenyao): the client reads from_stage off the completion.
        # Observability emits above keep the instance name.
        from_stage = self.replica_topology.logical_name(msg.from_stage)
        if from_stage != msg.from_stage:
            msg = replace(msg, from_stage=from_stage)
        else:
            pass

        if not msg.success and AdminDroppedRequestError.matches(msg.error):
            # A stage dropped this request in an admin action, so it ends as an
            # abort, the same as a client or pause abort.
            try:
                await self.abort(request_id)
            except Exception:
                # note (Richard Wang): an abort whose broadcast fails falls back
                # to the failure path below, which keeps the request owned for a
                # later abort and still ends it for its caller, so one request
                # never stops this completion loop.
                logger.warning(
                    "Abort of admin-dropped request %s failed, ending it as failed",
                    request_id,
                    exc_info=True,
                )
            else:
                return
        else:
            pass

        # Fail-fast: any terminal failure -> fail entire request
        if not msg.success:
            info.state = RequestState.FAILED
            info.error = msg.error
            try:
                await self.control_plane.broadcast_abort(
                    AbortMessage(request_id=request_id)
                )
            except Exception:
                # Other stages may still hold this request, so keep its ID and
                # admission slot until a later abort or stop releases them.
                logger.warning(
                    "Failed to abort failed request %s, keeping it owned",
                    request_id,
                    exc_info=True,
                )
            else:
                self.requests.pop(request_id, None)
                self.clear_request_sampling(request_id)
            self.partial_results.pop(request_id, None)
            self.reject_completion_future(
                request_id, QueueFullError.from_message(msg.error)
            )
            stream_queue = self.stream_queues.get(request_id)
            if stream_queue is not None:
                await stream_queue.put(msg)
            else:
                pass
            return
        else:
            pass

        expected_terminal_stages = self.expected_terminal_stages(request_id)
        if expected_terminal_stages and from_stage not in expected_terminal_stages:
            logger.debug(
                "Coordinator ignoring completion from inactive terminal: "
                "req=%s stage=%s expected=%s",
                request_id,
                msg.from_stage,
                sorted(expected_terminal_stages),
            )
            return
        else:
            pass

        # Single active terminal (original behavior) or no terminal_stages configured
        if len(expected_terminal_stages) <= 1:
            info.state = RequestState.COMPLETED
            info.result = msg.result
            if request_id in self.completion_futures:
                future = self.completion_futures[request_id]
                if not future.done():
                    future.set_result(msg.result)
                else:
                    pass
            else:
                pass
            self.requests.pop(request_id, None)
            self.clear_request_sampling(request_id)
            if request_id in self.stream_queues:
                await self.queue_stream_message(request_id, msg)
            else:
                pass
            return
        else:
            pass

        # Multi-terminal: collect partial results
        partials = self.partial_results.setdefault(request_id, {})
        partials[from_stage] = msg.result

        if set(partials) >= expected_terminal_stages:
            # All terminal stages done -> merge and resolve
            merged = dict(partials)
            self.partial_results.pop(request_id)
            info.state = RequestState.COMPLETED
            info.result = merged
            if request_id in self.completion_futures:
                future = self.completion_futures[request_id]
                if not future.done():
                    future.set_result(merged)
                else:
                    pass
            else:
                pass
            self.requests.pop(request_id, None)
            self.clear_request_sampling(request_id)
        else:
            pass

        # note (Haoling Pu): queued last; it can trip the cap and fail this request.
        if request_id in self.stream_queues:
            await self.queue_stream_message(request_id, msg)
        else:
            pass

    async def handle_stream(self, msg: StreamMessage) -> None:
        """Handle a stream chunk from a stage."""
        request_id = msg.request_id
        handler = self.session_stream_handlers.get(request_id)
        if handler is not None:
            handler(msg)
            return
        else:
            pass
        if request_id not in self.stream_backlogs:
            return
        else:
            pass
        _emit_event(
            request_id=request_id,
            stage="coordinator",
            event_name="coordinator_stream_received",
            metadata={
                "from_stage": msg.from_stage,
                "chunk_id": msg.chunk_id,
                "modality": msg.modality,
            },
        )
        _emit_event(
            request_id=request_id,
            stage="coordinator",
            event_name="stage_stream_chunk_received",
            metadata={
                "from_stage": msg.from_stage,
                "chunk_id": msg.chunk_id,
                "modality": msg.modality,
            },
        )
        # Note (wenyao): normalize both fields -- the client falls back to
        # stage_name or from_stage. Observability emits above keep the
        # instance name.
        logical = self.replica_topology.logical_name(msg.from_stage)
        stage_name = (
            self.replica_topology.logical_name(msg.stage_name)
            if msg.stage_name is not None
            else msg.stage_name
        )
        if logical != msg.from_stage or stage_name != msg.stage_name:
            msg = replace(msg, from_stage=logical, stage_name=stage_name)
        else:
            pass
        await self.queue_stream_message(request_id, msg)

    async def queue_stream_message(
        self, request_id: str, msg: CompleteMessage | StreamMessage
    ) -> None:
        """Queue msg for its stream reader and enforce max_total_backlog_bytes.

        Over the cap, the streams whose readers have been idle longest fail first.
        """
        backlog = self.stream_backlogs[request_id]
        payload_bytes = stream_message_payload_bytes(msg)
        if backlog.undelivered_bytes == 0:
            backlog.reader_idle_since_s = time.monotonic()
        else:
            pass
        backlog.undelivered_bytes += payload_bytes
        self.stream_backlog_bytes += payload_bytes
        await self.stream_queues[request_id].put(msg)

        # note (Haoling Pu): fail whole streams; dropping chunks corrupts the audio.
        streams_to_fail: list[
            tuple[str, asyncio.Queue[CompleteMessage | StreamMessage]]
        ] = []
        while (
            self.max_total_backlog_bytes is not None
            and self.stream_backlog_bytes > self.max_total_backlog_bytes
        ):
            failed_request_id = min(
                (
                    stream_request_id
                    for stream_request_id, stream_backlog in self.stream_backlogs.items()
                    if stream_backlog.undelivered_bytes > 0
                ),
                key=lambda stream_request_id: self.stream_backlogs[
                    stream_request_id
                ].reader_idle_since_s,
            )
            failed_backlog = self.stream_backlogs.pop(failed_request_id)
            self.stream_backlog_bytes -= failed_backlog.undelivered_bytes
            # note (Haoling Pu): no reader awaits this future; it holds the result.
            self.completion_futures.pop(failed_request_id)
            self.failed_stream_count += 1
            failed_queue = self.stream_queues[failed_request_id]
            while not failed_queue.empty():
                failed_queue.get_nowait()
            reader_idle_s = time.monotonic() - failed_backlog.reader_idle_since_s
            logger.warning(
                f"Failing stream {failed_request_id} over max_total_backlog_bytes: "
                f"undelivered_bytes={failed_backlog.undelivered_bytes} "
                f"reader_idle_s={reader_idle_s:.1f} "
                f"remaining_backlog_bytes={self.stream_backlog_bytes}"
            )
            streams_to_fail.append((failed_request_id, failed_queue))
        for failed_request_id, failed_queue in streams_to_fail:
            failure = CompleteMessage(
                request_id=failed_request_id,
                from_stage="coordinator",
                success=False,
                error=QueueFullError.MESSAGE,
            )
            # note (Haoling Pu): handle_completion ignores a still-owned FAILED request.
            failed_request = self.requests.get(failed_request_id)
            if failed_request is None or failed_request.state == RequestState.FAILED:
                failed_queue.put_nowait(failure)
            else:
                await self.handle_completion(failure)

    def handle_admin_result(self, result: AdminResult) -> None:
        pending = self.admin_ops.get(result.op_id)
        if pending is None:
            logger.warning(
                "Coordinator received admin result for unknown op=%s stage=%s",
                result.op_id,
                result.stage,
            )
            return
        else:
            pass
        pending.results[result.stage] = result
        if (
            pending.future is not None
            and pending.results.keys() >= pending.expected_stages
        ):
            if not pending.future.done():
                pending.future.set_result(dict(pending.results))
            else:
                pass
        else:
            pass

    def resolve_admin_stages(self, stages: Sequence[str] | None) -> list[str]:
        if stages is None:
            return sorted(self.stages)
        else:
            pass
        # Note (wenyao): dedup preserving order so a caller passing both a
        # logical name and one of its instances does not double-send admin ops.
        resolved: list[str] = []
        for name in stages:
            for instance in self.replica_topology.instances(name):
                if instance not in resolved:
                    resolved.append(instance)
                else:
                    pass
        unknown = sorted(set(resolved) - set(self.stages))
        if unknown:
            raise ValueError(f"Unknown admin target stage(s): {unknown}")
        else:
            pass
        return resolved

    def aggregate_admin_results(
        self,
        *,
        op_id: str,
        action: str,
        results: list[AdminResult],
    ) -> AdminResponse:
        updated_results = [
            item
            for item in results
            if not item.data.get("skipped") and not item.data.get("unsupported")
        ]
        if is_update_action(action):
            success = bool(updated_results) and all(
                item.success for item in updated_results
            )
        else:
            success = all(item.success for item in results)

        errors = [item.error for item in results if item.error]
        if success:
            message = "ok"
        elif errors:
            message = "; ".join(errors)
        else:
            message = "admin operation did not complete successfully"

        return {
            "op_id": op_id,
            "action": action,
            "success": success,
            "message": message,
            "results": [item.to_dict() for item in results],
        }

    def get_request_info(self, request_id: str) -> RequestInfo | None:
        """Get info about a request."""
        return self.requests.get(request_id)

    def resolve_terminal_stages(self, request: OmniRequest) -> set[str]:
        if self.terminal_stages_resolver is None:
            return set(self.terminal_stages)
        else:
            pass
        resolved = self.terminal_stages_resolver(request)
        if resolved is None:
            return set(self.terminal_stages)
        else:
            pass
        if isinstance(resolved, str) or not isinstance(resolved, Sequence):
            raise ValueError(
                "terminal_stages_resolver must return a sequence of terminal "
                "stage names or None"
            )
        else:
            pass
        if not all(isinstance(stage, str) for stage in resolved):
            raise ValueError(
                "terminal_stages_resolver must return terminal stage names"
            )
        else:
            pass
        resolved_stages = set(resolved)
        if not resolved_stages:
            raise ValueError("terminal_stages_resolver returned no terminal stages")
        else:
            pass
        unknown = resolved_stages - self.terminal_stages
        if unknown:
            raise ValueError(
                "terminal_stages_resolver returned stages outside the static "
                f"terminal stages: {sorted(unknown)}. Allowed terminal stages: "
                f"{sorted(self.terminal_stages)}"
            )
        else:
            pass
        return resolved_stages

    def expected_terminal_stages(self, request_id: str) -> set[str]:
        info = self.requests.get(request_id)
        if info is None or info.terminal_stages is None:
            return set(self.terminal_stages)
        else:
            pass
        return info.terminal_stages

    def health(self) -> CoordinatorHealth:
        """Return health status."""
        state_counts = {}
        for info in self.requests.values():
            state = info.state.value
            state_counts[state] = state_counts.get(state, 0) + 1
        now_s = time.monotonic()
        stream_delivery: StreamDeliveryHealth = {
            "stream_backlog_bytes": self.stream_backlog_bytes,
            "open_stream_count": len(self.stream_queues),
            "generation_finished_stream_count": sum(
                1
                for request_id in self.stream_queues
                if request_id not in self.requests
            ),
            "longest_reader_idle_s": max(
                (
                    now_s - backlog.reader_idle_since_s
                    for backlog in self.stream_backlogs.values()
                    if backlog.undelivered_bytes > 0
                ),
                default=0.0,
            ),
            "failed_stream_count": self.failed_stream_count,
        }

        return {
            "running": self.running,
            "stages": list(self.stages.keys()),
            "entry_stage": self.entry_stage,
            "total_requests": len(self.requests),
            "pending_completions": len(self.completion_futures),
            "request_states": state_counts,
            "stream_delivery": stream_delivery,
        }
