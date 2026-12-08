# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import os
import queue
import threading
import time
from collections import OrderedDict, deque
from types import SimpleNamespace, TracebackType
from typing import Literal
from unittest import mock

import pytest
import torch
from sglang.srt.managers.scheduler_components.metrics_reporter import PrefillStats
from sglang.srt.observability.metrics_collector import QueueCount
from sglang.srt.runtime_context import get_context

from sglang_omni.models.minicpm_o import native_stages as minicpm_native_stages
from sglang_omni.pipeline import coordinator as coordinator_module
from sglang_omni.pipeline.control_plane import deserialize_message, serialize_message
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.pipeline.stage import runtime as runtime_mod
from sglang_omni.pipeline.stage.runtime import Stage
from sglang_omni.pipeline.tp_control import TPLeaderFanout
from sglang_omni.proto import (
    AdminMessage,
    AdminOperation,
    AdminResult,
    AdminResultMessage,
    DataAckMessage,
    ProfilerStartMessage,
    ProfilerStopMessage,
    parse_message,
)
from sglang_omni.proto.admin import (
    ADMIN_CACHE_STATS,
    ADMIN_CHECK_FLUSH_CACHE,
    ADMIN_FLUSH_CACHE,
    AdminTimeoutError,
    SerializedAdminResult,
)
from sglang_omni.scheduling import omni_scheduler as scheduler_module
from sglang_omni.scheduling import stage_cache as stage_cache_module
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.scheduling.stage_cache import (
    StageCacheRegistry,
    StageOutputCache,
    stage_cache_scope,
)
from sglang_omni.scheduling.threaded_simple_scheduler import ThreadedSimpleScheduler
from tests.unit_test.fixtures.pipeline_fakes import (
    FakeRelay,
    FakeScheduler,
    RecordingCoordinatorControlPlane,
    RecordingStageControlPlane,
)


class AdminScheduler(FakeScheduler):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, dict]] = []
        self.tp_rank = 0

    def admin(self, action: str, payload: dict):
        self.calls.append((action, payload))
        return {"success": True, "message": "ok", "data": {"action": action}}


class ProfilerControlScheduler(FakeScheduler):
    def __init__(self, *, thread_ready: bool = True, succeed: bool = True) -> None:
        super().__init__()
        self.profiler_calls: list[tuple] = []
        self.thread_ready = thread_ready
        self.succeed = succeed

    def response(self) -> dict:
        if self.succeed:
            return {"success": True}
        return {"success": False, "error": "kineto unavailable"}

    def wait_until_scheduler_thread_ready(self, timeout_s: float) -> bool:
        return self.thread_ready

    def start_torch_profiler(self, trace_path_template: str, run_id: str | None):
        self.profiler_calls.append(("start", trace_path_template, run_id))
        return self.response()

    def stop_torch_profiler(self, run_id: str | None):
        self.profiler_calls.append(("stop", run_id))
        return self.response()


def patch_direct_torch_profiler(
    monkeypatch: pytest.MonkeyPatch, calls: list[tuple]
) -> None:
    """Record direct (non-delegated) TorchProfiler singleton access."""
    monkeypatch.setattr(
        runtime_mod.TorchProfiler,
        "start",
        classmethod(
            lambda cls, template, run_id=None: calls.append(("start", template, run_id))
        ),
    )
    monkeypatch.setattr(
        runtime_mod.TorchProfiler,
        "stop",
        classmethod(lambda cls, *, run_id=None: calls.append(("stop", run_id))),
    )
    monkeypatch.setattr(
        runtime_mod.TorchProfiler, "is_active", classmethod(lambda cls: bool(calls))
    )
    monkeypatch.setattr(
        runtime_mod.TorchProfiler, "get_active_run_id", classmethod(lambda cls: "run-1")
    )


async def release_profiler_lane(stage: Stage) -> None:
    """Drain and tear down the profiler lane, as Stage.stop does.

    Each helper below gets its own asyncio.run loop, and the queue and
    worker are bound to the loop that created them. Production keeps one loop
    for the stage's whole life; tests have to reset between calls.
    """
    await stage.shutdown_profiler_operations()
    stage.profiler_operation_queue = None
    stage.profiler_shutdown.clear()
    stage.profiler_lane_abandoned.clear()


def profile_start(stage: Stage, msg: ProfilerStartMessage) -> None:
    """Handle a start, then wait for the deferred profiler operation."""

    async def run() -> None:
        stage.on_profiler_start(msg)
        await release_profiler_lane(stage)

    asyncio.run(run())


def profile_stop(stage: Stage, msg: ProfilerStopMessage) -> None:
    """Handle a stop, then wait for the deferred profiler operation."""

    async def run() -> None:
        stage.on_profiler_stop(msg)
        await release_profiler_lane(stage)

    asyncio.run(run())


def profiler_stage(scheduler, *, name: str, owner: bool, process_has_owner: bool):
    return Stage(
        name=name,
        role="single",
        get_next=lambda request_id, output: None,
        gpu_id=None,
        endpoints={},
        control_plane=RecordingStageControlPlane(),
        relay=FakeRelay(),
        scheduler=scheduler,
        torch_profiler_owner=owner,
        torch_profiler_process_has_owner=process_has_owner,
    )


def test_admin_messages_round_trip() -> None:
    op = AdminOperation(
        op_id="op-1",
        action="model_info",
        payload={"x": 1},
        target_stages=["decode"],
        timeout_s=12.5,
    )
    msg = AdminMessage(op)

    decoded = deserialize_message(serialize_message(msg))

    assert isinstance(decoded, AdminMessage)
    assert decoded.operation.op_id == "op-1"
    assert decoded.operation.payload == {"x": 1}

    result = AdminResultMessage(
        AdminResult(
            op_id="op-1",
            stage="decode",
            action="model_info",
            success=True,
            data={"model_path": "m"},
        )
    )
    parsed = parse_message(result.to_dict())
    assert isinstance(parsed, AdminResultMessage)
    assert parsed.result.data["model_path"] == "m"


def test_omni_scheduler_admin_enqueues_to_scheduler_thread() -> None:
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    scheduler = object.__new__(OmniScheduler)
    scheduler.running = True
    scheduler.tp_size = 1
    scheduler.admin_queue = queue.Queue()
    scheduler.scheduler_thread_id = None

    ready = threading.Event()
    done = threading.Event()
    calls: list[tuple[int, str, dict]] = []

    def run_admin_action(action: str, payload: dict) -> dict:
        calls.append((threading.get_ident(), action, payload))
        done.set()
        return {"success": True, "data": {"thread": "scheduler"}}

    scheduler.run_admin_action = run_admin_action

    def scheduler_thread() -> None:
        scheduler.scheduler_thread_id = threading.get_ident()
        ready.set()
        while not done.is_set():
            OmniScheduler.process_admin_requests(scheduler)
            time.sleep(0.001)

    thread = threading.Thread(target=scheduler_thread)
    thread.start()
    assert ready.wait(timeout=1.0)
    caller_thread_id = threading.get_ident()

    result = OmniScheduler.admin(
        scheduler,
        "model_info",
        {"detail": True, "_admin_timeout_s": 1.0},
    )

    done.set()
    thread.join(timeout=1.0)
    assert result == {"success": True, "data": {"thread": "scheduler"}}
    assert len(calls) == 1
    scheduler_thread_id, action, payload = calls[0]
    assert action == "model_info"
    assert payload == {"detail": True}
    assert scheduler_thread_id != caller_thread_id


def test_omni_scheduler_update_weights_rejects_active_requests_by_default() -> None:
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    update_calls: list[dict] = []
    scheduler = object.__new__(OmniScheduler)
    scheduler.model_worker = SimpleNamespace(
        update_weights_from_disk=lambda payload: update_calls.append(payload)
        or (True, "ok")
    )
    scheduler.admin_lock = threading.Lock()
    scheduler._engine_paused = False  # noqa: leading-underscore  # production name
    scheduler.last_pause_mode = None
    scheduler.async_pending = None
    scheduler.resolve_pending_async = lambda: None
    scheduler.active_request_ids = lambda: ["req-1"]

    result = OmniScheduler.admin_update_weights_from_disk(
        scheduler,
        {
            "model_path": "/tmp/new-model",
            "flush_cache": False,
            "abort_all_requests": False,
        },
    )

    assert result["success"] is False
    assert "active requests are present" in result["message"]
    assert result["data"]["active_request_count"] == 1
    assert (
        scheduler._engine_paused is False
    )  # noqa: leading-underscore  # production name
    assert result["data"]["engine_paused"] is False
    assert update_calls == []


def test_omni_scheduler_weights_checker_compare_change_is_success() -> None:
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    scheduler = object.__new__(OmniScheduler)
    scheduler.admin_lock = threading.Lock()
    scheduler.model_worker = SimpleNamespace(
        weights_checker=lambda action: {
            "action": action,
            "matched": False,
            "changed": ["weight"],
        }
    )
    result = OmniScheduler.admin_weights_checker(scheduler, {"action": "compare"})
    assert result["success"] is True
    assert result["data"]["matched"] is False
    assert result["data"]["changed"] == ["weight"]


@pytest.mark.parametrize(
    ("admin_method", "worker_method", "payload"),
    [
        pytest.param(
            "admin_update_weights_from_disk",
            "update_weights_from_disk",
            {"model_path": "/tmp/new-model", "torch_empty_cache": True},
            id="disk",
        ),
    ],
)
def test_omni_scheduler_weight_updates_flush_and_advance_epoch(
    admin_method: str, worker_method: str, payload: dict
) -> None:
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    update_calls: list[dict] = []
    flush_calls = 0
    empty_cache_calls = 0

    def update_weights(payload: dict) -> tuple[bool, str]:
        update_calls.append(dict(payload))
        return True, "ok"

    def flush_cache() -> bool:
        nonlocal flush_calls
        flush_calls += 1
        return True

    def empty_torch_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    scheduler = object.__new__(OmniScheduler)
    scheduler.model_worker = SimpleNamespace(**{worker_method: update_weights})
    scheduler.admin_lock = threading.Lock()
    scheduler._engine_paused = False  # noqa: leading-underscore  # production name
    scheduler.last_pause_mode = None
    scheduler.async_pending = None
    scheduler.request_admission_lock = threading.RLock()
    scheduler.prompt_cache_epoch = 0
    scheduler.waiting_queue = []
    scheduler.resolve_pending_async = lambda: None
    scheduler.active_request_ids = lambda: []
    scheduler.flush_cache = flush_cache
    scheduler.empty_torch_cache = empty_torch_cache

    result = getattr(OmniScheduler, admin_method)(scheduler, payload)

    assert result["success"] is True
    assert result["data"]["flush_cache"] is True
    assert result["data"]["flush_success"] is True
    assert update_calls == [payload]
    assert flush_calls == 1
    assert empty_cache_calls == 1
    assert scheduler.prompt_cache_epoch == 1


def test_weight_swap_isolates_prompt_cache_when_flush_fails() -> None:
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    cache_key = "qwen3_tts:prompt:v1"
    retracted = SimpleNamespace(
        extra_key=f"{cache_key}:weights:0",
        _omni_prompt_cache_key=cache_key,
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.model_worker = SimpleNamespace(
        update_weights_from_disk=lambda _: (True, "swapped")
    )
    scheduler.admin_lock = threading.Lock()
    scheduler.request_admission_lock = threading.RLock()
    scheduler._engine_paused = True  # noqa: leading-underscore  # production name
    scheduler.last_pause_mode = "retract"
    scheduler.prompt_cache_epoch = 0
    scheduler.waiting_queue = [retracted]
    scheduler.resolve_pending_async = lambda: None
    scheduler.active_request_ids = lambda: ["req-1"]
    scheduler.flush_cache = lambda: False
    scheduler.empty_torch_cache = lambda: None

    result = OmniScheduler.admin_update_weights_from_disk(
        scheduler, {"model_path": "/tmp/new-model"}
    )

    fresh = SimpleNamespace(extra_key=cache_key, _omni_prompt_cache_key=cache_key)
    plain = SimpleNamespace(extra_key="plain")
    scheduler.apply_prompt_cache_epoch(fresh)
    scheduler.apply_prompt_cache_epoch(plain)
    assert result["success"] is False
    assert result["data"]["flush_success"] is False
    assert result["data"]["engine_paused"] is True
    assert retracted.extra_key == fresh.extra_key == f"{cache_key}:weights:1"
    assert plain.extra_key == "plain"


@pytest.mark.parametrize("failure_mode", ["return", "raise"])
def test_tensor_update_failure_keeps_engine_paused(failure_mode: str) -> None:
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    def update_weights_from_tensor(payload: dict) -> tuple[bool, str]:
        if failure_mode == "raise":
            raise RuntimeError("partially updated")
        return False, "partially updated"

    scheduler = object.__new__(OmniScheduler)
    scheduler.model_worker = SimpleNamespace(
        update_weights_from_tensor=update_weights_from_tensor
    )
    scheduler.admin_lock = threading.Lock()
    scheduler._engine_paused = False  # noqa: leading-underscore  # production name
    scheduler.last_pause_mode = None
    scheduler.prompt_cache_epoch = 0
    scheduler.resolve_pending_async = lambda: None
    scheduler.active_request_ids = lambda: []

    if failure_mode == "raise":
        with pytest.raises(RuntimeError, match="partially updated"):
            scheduler.admin_update_weights_from_tensor({})
    else:
        result = scheduler.admin_update_weights_from_tensor({})
        assert result["success"] is False
        assert result["data"]["engine_paused"] is True

    assert (
        scheduler._engine_paused is True
    )  # noqa: leading-underscore  # production name
    assert scheduler.prompt_cache_epoch == 0


def build_idle_cache_scheduler(
    reset_calls: list[str],
) -> scheduler_module.OmniScheduler:
    class EmptyBatch:
        reqs: list = []

        def is_empty(self) -> bool:
            return True

    scheduler = object.__new__(scheduler_module.OmniScheduler)
    scheduler.device = "cuda"
    scheduler.session_adapter = None
    scheduler.tree_cache = SimpleNamespace(reset=lambda: reset_calls.append("tree"))
    scheduler.init_upstream_compat_flags(
        SimpleNamespace(
            enable_hisparse=False,
            enable_priority_scheduling=False,
            disable_priority_preemption=False,
        ),
    )
    scheduler.running_batch = EmptyBatch()
    scheduler.chunked_req = None
    scheduler.last_batch = None
    scheduler.cur_batch = None
    scheduler.enable_overlap = False
    scheduler.pp_size = 1
    scheduler.waiting_queue = []
    scheduler.grammar_manager = SimpleNamespace(
        grammar_queue=[], clear=lambda: reset_calls.append("grammar")
    )
    scheduler.disaggregation_mode = None
    scheduler.enable_hierarchical_cache = False
    scheduler.enable_lmcache = False
    scheduler._engine_paused = False  # noqa: leading-underscore  # production name
    scheduler.req_to_token_pool = SimpleNamespace(
        clear=lambda: reset_calls.append("req_pool"),
        reset_aux_cache_allocator=lambda: reset_calls.append("aux_cache"),
    )
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        clear=lambda: reset_calls.append("kv_pool")
    )
    scheduler.metrics_reporter = SimpleNamespace(
        reset_metrics=lambda: reset_calls.append("metrics"),
        is_stats_logging_rank=False,
    )
    scheduler.draft_worker = None
    return scheduler


def test_omni_scheduler_flush_cache_has_upstream_idle_compat_fields() -> None:
    reset_calls: list[str] = []
    scheduler = build_idle_cache_scheduler(reset_calls)
    with get_context().override_server_args():
        assert scheduler.flush_cache_after_update() is True
    assert scheduler.device_module is not None
    assert reset_calls == [
        "tree",
        "req_pool",
        "kv_pool",
        "aux_cache",
        "grammar",
        "metrics",
    ]


def test_prefix_cache_stats_accumulate_reported_prefills_across_flush() -> None:
    scheduler = build_idle_cache_scheduler([])
    reporter = object.__new__(scheduler_module.OmniSchedulerMetricsReporter)
    reporter.is_stats_logging_rank = False
    reporter.current_scheduler_metrics_enabled = False
    scheduler.metrics_reporter = reporter

    def prefix_stats() -> dict[str, int | float | None]:
        return scheduler.run_admin_action(ADMIN_CACHE_STATS)["data"]["prefix_cache"]

    def report(new_tokens: int, cached_tokens: int) -> None:
        reporter.report_prefill_stats(
            batch=None,
            prefill_stats=PrefillStats(
                log_input_tokens=new_tokens,
                log_hit_tokens=cached_tokens,
                log_replay_tokens=3,
                new_token_ratio=0.5,
                num_running_reqs=QueueCount(),
                num_new_seqs=1,
            ),
            can_run_cuda_graph=False,
        )

    assert prefix_stats() == {"new_tokens": 0, "cached_tokens": 0, "cached_share": None}
    report(new_tokens=7, cached_tokens=9)
    report(new_tokens=8, cached_tokens=0)
    before = {"new_tokens": 15, "cached_tokens": 9, "cached_share": 0.375}
    assert prefix_stats() == before
    with get_context().override_server_args():
        assert scheduler.flush_cache(empty_cache=False) is True
    assert prefix_stats() == before
    report(new_tokens=12, cached_tokens=0)
    assert prefix_stats() == {
        "new_tokens": 27,
        "cached_tokens": 9,
        "cached_share": 0.25,
    }


@pytest.mark.parametrize("action", (ADMIN_CACHE_STATS, ADMIN_CHECK_FLUSH_CACHE))
def test_read_only_cache_admin_follows_tp_scheduler_admin_broadcast(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    schedulers: list[scheduler_module.OmniScheduler] = []
    broadcast_messages: list[IncomingMessage] = []
    for rank in range(2):
        scheduler = object.__new__(scheduler_module.OmniScheduler)
        scheduler.running = True
        scheduler.scheduler_thread_id = threading.get_ident()
        scheduler.tp_size = 2
        scheduler.is_entry_rank = rank == 0
        scheduler.tp_group = SimpleNamespace(rank=rank, ranks=[0, 1])
        scheduler.tp_cpu_group = None
        scheduler.can_flush_prefix_cache = mock.Mock(return_value=rank == 0)
        scheduler.poll_request_timeout_aborts = lambda: ()
        scheduler.inbox = queue.Queue()
        scheduler.idle_wait_message = None
        scheduler.admin_queue = queue.Queue()
        scheduler.tp_admin_waiters = deque()
        scheduler.tp_admin_results = deque()
        reporter = object.__new__(scheduler_module.OmniSchedulerMetricsReporter)
        reporter.prefix_cache_new_tokens = 4
        reporter.prefix_cache_cached_tokens = 12
        scheduler.metrics_reporter = reporter
        schedulers.append(scheduler)

    def broadcast(
        messages: list[IncomingMessage], rank: int, group: None, *, src: int
    ) -> list[IncomingMessage]:
        if rank == src:
            broadcast_messages.extend(messages)
        return broadcast_messages

    monkeypatch.setattr(scheduler_module, "broadcast_pyobj", broadcast)

    async def run() -> None:
        deadline = time.monotonic() + 5
        pending = [
            asyncio.create_task(
                asyncio.to_thread(
                    scheduler.admin,
                    action,
                    {
                        "_admin_op_id": action,
                        "_admin_timeout_s": 5,
                        "_deadline": deadline,
                    },
                )
            )
            for scheduler in schedulers
        ]

        async def process() -> None:
            while any(scheduler.admin_queue.empty() for scheduler in schedulers):
                await asyncio.sleep(0)
            for scheduler in schedulers:
                assert scheduler.process_admin_requests() == 1
                assert scheduler.recv_requests() == []

        await asyncio.wait_for(process(), timeout=5)
        results = await asyncio.gather(*pending)
        if action == ADMIN_CACHE_STATS:
            expected = {
                "success": True,
                "message": "ok",
                "data": {
                    "prefix_cache": {
                        "new_tokens": 4,
                        "cached_tokens": 12,
                        "cached_share": 0.75,
                    }
                },
            }
            assert results == [expected, expected]
        else:
            assert [result["success"] for result in results] == [True, False]
            assert [result["data"]["prefix_cache"] for result in results] == [
                "idle",
                "busy",
            ]

    asyncio.run(run())


def test_omni_scheduler_abort_pause_ends_each_dropped_request() -> None:
    from sglang_omni.admission import AdminDroppedRequestError
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    aborted: list[str] = []
    scheduler = object.__new__(OmniScheduler)
    scheduler.admin_lock = threading.Lock()
    scheduler._engine_paused = False  # noqa: leading-underscore  # production name
    scheduler.resolve_pending_async = lambda: None
    scheduler.active_request_ids = lambda: ["req-1", "req-2"]
    scheduler.abort = lambda request_id, **_kwargs: aborted.append(request_id)
    scheduler.running_batch = scheduler.cur_batch = scheduler.last_batch = None
    scheduler.async_pending = None
    scheduler.result_queue = deque()
    scheduler.is_entry_rank = True
    scheduler.outbox = queue.Queue()

    result = OmniScheduler.admin_pause_generation(scheduler, {"mode": "abort"})

    assert aborted == ["req-1", "req-2"]
    assert result["data"]["num_paused_requests"] == 2
    assert "aborted_request_ids" not in result["data"]
    ended = [scheduler.outbox.get_nowait() for _ in range(2)]
    assert [(msg.request_id, msg.type) for msg in ended] == [
        ("req-1", "error"),
        ("req-2", "error"),
    ]
    assert all(AdminDroppedRequestError.matches(msg.data) for msg in ended)


def test_omni_scheduler_distributed_update_aborts_and_flushes_cache() -> None:
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    update_calls: list[dict] = []
    flush_calls = 0
    empty_cache_calls = 0
    abort_calls = 0

    def update_weights_from_distributed(payload: dict) -> tuple[bool, str]:
        update_calls.append(dict(payload))
        return True, "ok"

    def flush_cache() -> bool:
        nonlocal flush_calls
        flush_calls += 1
        return True

    def empty_torch_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    def abort_all_requests() -> list[str]:
        nonlocal abort_calls
        abort_calls += 1
        return ["req-1"]

    scheduler = object.__new__(OmniScheduler)
    scheduler.model_worker = SimpleNamespace(
        update_weights_from_distributed=update_weights_from_distributed
    )
    scheduler.admin_lock = threading.Lock()
    scheduler._engine_paused = False  # noqa: leading-underscore  # production name
    scheduler.last_pause_mode = None
    scheduler.async_pending = None
    scheduler.request_admission_lock = threading.RLock()
    scheduler.prompt_cache_epoch = 0
    scheduler.waiting_queue = []
    scheduler.resolve_pending_async = lambda: None
    scheduler.active_request_ids = lambda: ["req-1"]
    scheduler.abort_all_requests = abort_all_requests
    scheduler.flush_cache = flush_cache
    scheduler.empty_torch_cache = empty_torch_cache

    payload = {
        "names": ["w.0"],
        "dtypes": ["bfloat16"],
        "shapes": [[2, 2]],
        "group_name": "talker_group",
        "abort_all_requests": True,
        "torch_empty_cache": True,
    }
    result = OmniScheduler.admin_update_weights_from_distributed(scheduler, payload)

    assert result["success"] is True
    assert result["data"]["num_paused_requests"] == 1
    assert result["data"]["flush_cache"] is True
    assert result["data"]["flush_success"] is True
    assert result["data"]["group_name"] == "talker_group"
    assert result["data"]["names"] == ["w.0"]
    assert update_calls == [payload]
    assert abort_calls == 1
    assert flush_calls == 1
    assert empty_cache_calls == 1
    assert scheduler.prompt_cache_epoch == 1


def test_omni_scheduler_distributed_update_failure_keeps_engine_paused() -> None:
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    def update_weights_from_distributed(payload: dict) -> tuple[bool, str]:
        return (
            False,
            "Failed to update parameter online: partially updated; discard weights",
        )

    scheduler = object.__new__(OmniScheduler)
    scheduler.model_worker = SimpleNamespace(
        update_weights_from_distributed=update_weights_from_distributed
    )
    scheduler.admin_lock = threading.Lock()
    scheduler._engine_paused = False  # noqa: leading-underscore  # production name
    scheduler.last_pause_mode = None
    scheduler.async_pending = None
    scheduler.resolve_pending_async = lambda: None
    scheduler.active_request_ids = lambda: []

    result = OmniScheduler.admin_update_weights_from_distributed(
        scheduler,
        {
            "names": ["w.0"],
            "dtypes": ["bfloat16"],
            "shapes": [[2, 2]],
            "flush_cache": False,
        },
    )

    assert result["success"] is False
    assert "partially updated" in result["message"]
    assert result["data"]["engine_paused"] is True
    assert (
        scheduler._engine_paused is True
    )  # noqa: leading-underscore  # production name


def test_coordinator_admin_waits_for_all_stage_results() -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.running = True
        coordinator.register_stage("decode", "inproc://decode")
        coordinator.register_stage("vocoder", "inproc://vocoder")

        task = asyncio.create_task(
            coordinator.admin("model_info", {"detail": True}, timeout_s=1)
        )
        while len(control_plane.submitted) < 2:
            await asyncio.sleep(0)

        for stage, _, msg in control_plane.submitted:
            assert isinstance(msg, AdminMessage)
            coordinator.handle_admin_result(
                AdminResult(
                    op_id=msg.operation.op_id,
                    stage=stage,
                    action=msg.operation.action,
                    success=True,
                    data={"stage": stage},
                )
            )

        result = await task
        assert result["success"] is True
        assert {item["stage"] for item in result["results"]} == {"decode", "vocoder"}

    asyncio.run(run())


def test_stage_admin_dispatches_to_scheduler() -> None:
    async def run() -> None:
        scheduler = AdminScheduler()
        control_plane = RecordingStageControlPlane()
        stage = Stage(
            name="decode",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=None,
            endpoints={},
            control_plane=control_plane,
            relay=FakeRelay(),
            scheduler=scheduler,
        )

        await stage.on_admin(
            AdminMessage(
                AdminOperation(
                    op_id="op-1",
                    action="pause_generation",
                    payload={"mode": "in_place"},
                )
            )
        )

        assert scheduler.calls == [("pause_generation", {"mode": "in_place"})]
        result_msg = control_plane.completions[0]
        assert isinstance(result_msg, AdminResultMessage)
        assert result_msg.result.success is True
        assert result_msg.result.data["action"] == "pause_generation"

    asyncio.run(run())


@pytest.mark.parametrize("active_work", ["none", "request", "session"])
def test_flush_cache_reports_colocated_stages_and_preserves_active_ar_work(
    active_work: Literal["none", "request", "session"], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An AR refusal preserves its pools while every stage reports its own outcome."""

    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="encoder",
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.running = True

        process_caches = StageCacheRegistry()
        monkeypatch.setattr(runtime_mod, "PROCESS_STAGE_CACHES", process_caches)
        with stage_cache_scope(process_caches):
            shared_cache = StageOutputCache()
        shared_cache.put("key", b"shared output")
        shared_cache.clear = mock.Mock(wraps=shared_cache.clear)

        reset_calls: list[str] = []
        ar_scheduler = build_idle_cache_scheduler(reset_calls)
        ar_scheduler.running = True
        ar_scheduler.scheduler_thread_id = threading.get_ident()
        ar_scheduler.tp_size = 1
        ar_scheduler.admin_queue = queue.Queue()
        ar_scheduler.request_admission_lock = threading.Lock()
        ar_scheduler.pending_request_builds = {}
        ar_scheduler.pending_request_admissions = {}
        ar_scheduler.backlogged_request_build_payloads = []
        ar_scheduler.deferred_request_payloads = {}
        ar_scheduler.async_pending = None
        ar_scheduler.result_queue = deque()
        ar_scheduler.metrics_reporter.prefix_cache_stats = lambda: {
            "new_tokens": 2,
            "cached_tokens": 6,
            "cached_share": 0.75,
        }
        if active_work == "request":
            ar_scheduler._engine_paused = True  # noqa: leading-underscore  # SGLang
            ar_scheduler.waiting_queue = [
                SimpleNamespace(rid="queued", kv=SimpleNamespace(holds_kv=False))
            ]
        elif active_work == "session":
            ar_scheduler.session_bridge = SimpleNamespace(sessions={"retained": None})
        else:
            pass

        stages: dict[str, Stage] = {}
        stage_output_caches: list[StageOutputCache] = []
        for stage_name in ("encoder", "thinker"):
            registry = StageCacheRegistry()
            with stage_cache_scope(registry):
                cache = StageOutputCache()
            cache.put("key", b"stage output")
            stage_output_caches.append(cache)
            coordinator.register_stage(stage_name, f"inproc://{stage_name}")
            stages[stage_name] = Stage(
                name=stage_name,
                role="single",
                get_next=lambda request_id, output: None,
                gpu_id=None,
                endpoints={},
                control_plane=RecordingStageControlPlane(),
                relay=FakeRelay(),
                scheduler=ar_scheduler if stage_name == "thinker" else FakeScheduler(),
                stage_caches=registry,
                process_cache_owner="encoder",
            )

        async def run_cache_admin(action: str) -> dict[str, SerializedAdminResult]:
            control_plane.submitted.clear()
            dispatched_actions: list[str] = []
            operation = asyncio.create_task(coordinator.admin(action))

            async def drive_round() -> None:
                for _ in range(200):
                    if control_plane.submitted or operation.done():
                        break
                    else:
                        await asyncio.sleep(0)
                if not control_plane.submitted and operation.done():
                    operation.result()
                else:
                    pass
                batch = list(control_plane.submitted)
                control_plane.submitted.clear()
                assert {name for name, _, _ in batch} == stages.keys()
                dispatched_actions.extend(msg.operation.action for _, _, msg in batch)
                stage_tasks = [
                    asyncio.create_task(stages[name].handle_message(message))
                    for name, _, message in batch
                ]

                async def run_scheduler_actions() -> None:
                    while ar_scheduler.admin_queue.empty():
                        await asyncio.sleep(0)
                    with get_context().override_server_args():
                        ar_scheduler.process_admin_requests()

                await asyncio.wait_for(run_scheduler_actions(), timeout=5)
                await asyncio.gather(*stage_tasks)
                for stage in stages.values():
                    stage_reply = stage.control_plane.completions.pop()
                    coordinator.handle_admin_result(stage_reply.result)

            await drive_round()
            if action == ADMIN_FLUSH_CACHE and active_work == "none":
                await drive_round()
            response = await operation
            assert response["action"] == action
            assert response["success"] is (
                action == ADMIN_CACHE_STATS or active_work == "none"
            )
            if action == ADMIN_FLUSH_CACHE:
                if active_work == "none":
                    assert dispatched_actions.count(ADMIN_CHECK_FLUSH_CACHE) == len(
                        stages
                    )
                    assert dispatched_actions.count(ADMIN_FLUSH_CACHE) == len(stages)
                else:
                    assert dispatched_actions.count(ADMIN_CHECK_FLUSH_CACHE) == len(
                        stages
                    )
                    assert dispatched_actions.count(ADMIN_FLUSH_CACHE) == 0
            return {result["stage"]: result for result in response["results"]}

        snapshots = await run_cache_admin(ADMIN_CACHE_STATS)
        assert snapshots["thinker"]["data"]["prefix_cache"] == {
            "new_tokens": 2,
            "cached_tokens": 6,
            "cached_share": 0.75,
        }
        assert snapshots["encoder"]["data"]["prefix_cache"] is None
        assert "process_caches" not in snapshots["thinker"]["data"]
        (shared_snapshot,) = snapshots["encoder"]["data"]["process_caches"].values()
        assert shared_snapshot["bytes"] == len(b"shared output")
        for snapshot in snapshots.values():
            (stage_snapshot,) = snapshot["data"]["stage_caches"].values()
            assert stage_snapshot["bytes"] == len(b"stage output")
            assert snapshot["data"]["process_cache_owner"] == "encoder"
        shared_cache.clear.assert_not_called()
        assert not reset_calls

        stage_results = await run_cache_admin(ADMIN_FLUSH_CACHE)
        assert stage_results.keys() == stages.keys()
        thinker = stage_results["thinker"]
        assert thinker["success"] is (active_work == "none")
        assert thinker["data"]["prefix_cache"] == (
            "flushed" if active_work == "none" else "busy"
        )
        assert bool(reset_calls) is (active_work == "none")
        assert stage_results["encoder"]["success"] is True
        assert stage_results["encoder"]["data"]["prefix_cache"] == "not_applicable"
        assert all(
            result["data"]["process_cache_owner"] == "encoder"
            for result in stage_results.values()
        )
        if active_work == "none":
            assert all(cache.get("key") is None for cache in stage_output_caches)
            assert shared_cache.get("key") is None
            shared_cache.clear.assert_called_once_with()
        else:
            assert all(
                cache.get("key") == b"stage output" for cache in stage_output_caches
            )
            assert shared_cache.get("key") == b"shared output"
            shared_cache.clear.assert_not_called()

    asyncio.run(run())


def test_omni_scheduler_model_info_adds_the_model_runner_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.scheduling import omni_scheduler
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    monkeypatch.setattr(
        omni_scheduler,
        "get_model",
        lambda: SimpleNamespace(model_path="/ckpt", load_format="auto"),
    )
    monkeypatch.setattr(
        omni_scheduler, "get_serving", lambda: SimpleNamespace(weight_version="v1")
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.model_worker = SimpleNamespace(
        model_info=lambda: {"prefill_cuda_graph": {"replay_count": 3}}
    )
    scheduler.model_runner = SimpleNamespace(
        model_info=lambda: {"predictor_cuda_graph": {"replays": 5}}
    )
    scheduler.request_admission_lock = threading.Lock()
    scheduler.pending_request_builds = {}
    scheduler.pending_request_admissions = {}
    scheduler.backlogged_request_build_payloads = []
    scheduler.waiting_queue = []
    scheduler.tp_rank = 0
    scheduler.tp_size = 1
    scheduler._engine_paused = False  # noqa: leading-underscore  # production name
    scheduler.request_build_max_workers = 1
    scheduler.request_build_max_pending = 16
    scheduler.request_build_max_pending_observed = 0
    scheduler.running_batch = SimpleNamespace(reqs=[])

    result = OmniScheduler.admin_model_info(scheduler)

    assert result["data"]["prefill_cuda_graph"] == {"replay_count": 3}
    assert result["data"]["predictor_cuda_graph"] == {"replays": 5}
    assert result["data"]["weight_version"] == "v1"


def test_stage_routes_torch_profiler_to_explicit_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", "1")
    scheduler = ProfilerControlScheduler()
    stage = Stage(
        name="ar-with-an-arbitrary-name",
        role="single",
        get_next=lambda request_id, output: None,
        gpu_id=None,
        endpoints={},
        control_plane=RecordingStageControlPlane(),
        relay=FakeRelay(),
        scheduler=scheduler,
        torch_profiler_owner=True,
    )

    profile_start(
        stage,
        ProfilerStartMessage(
            run_id="run-1",
            trace_path_template="/tmp/{run_id}/{stage}/trace",
        ),
    )
    profile_stop(stage, ProfilerStopMessage(run_id="run-1"))

    assert scheduler.profiler_calls == [
        (
            "start",
            f"/tmp/run-1/ar-with-an-arbitrary-name/trace_pid{os.getpid()}",
            "run-1",
        ),
        ("stop", "run-1"),
    ]


def test_stage_rejects_profiler_owner_without_control_capability() -> None:
    with pytest.raises(TypeError, match="does not implement"):
        Stage(
            name="decode",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=None,
            endpoints={},
            control_plane=RecordingStageControlPlane(),
            relay=FakeRelay(),
            scheduler=FakeScheduler(),
            torch_profiler_owner=True,
        )


def test_ownerless_process_still_profiles_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A process with no owner keeps the pre-existing direct path, so a partial
    rollout never silently drops that process's Torch trace."""
    monkeypatch.setenv("SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", "1")
    direct_calls: list[tuple] = []
    patch_direct_torch_profiler(monkeypatch, direct_calls)

    scheduler = ProfilerControlScheduler()
    stage = profiler_stage(
        scheduler, name="vocoder", owner=False, process_has_owner=False
    )

    profile_start(
        stage,
        ProfilerStartMessage(run_id="run-1", trace_path_template="/tmp/{stage}/trace"),
    )
    profile_stop(stage, ProfilerStopMessage(run_id="run-1"))

    assert direct_calls == [
        ("start", f"/tmp/vocoder/trace_pid{os.getpid()}", "run-1"),
        ("stop", "run-1"),
    ]
    assert scheduler.profiler_calls == []


def test_ownerless_process_forwards_a_new_run_to_the_profiler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The process-wide singleton decides whether a start is idempotent or
    replaces an active run. The stage must not hide a different run from it."""
    monkeypatch.setenv("SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", "1")
    direct_calls: list[tuple] = []
    patch_direct_torch_profiler(monkeypatch, direct_calls)

    scheduler = ProfilerControlScheduler()
    stage = profiler_stage(
        scheduler, name="vocoder", owner=False, process_has_owner=False
    )

    profile_start(
        stage,
        ProfilerStartMessage(run_id="run-1", trace_path_template="/tmp/{stage}/trace"),
    )
    profile_start(
        stage,
        ProfilerStartMessage(run_id="run-2", trace_path_template="/tmp/{stage}/trace"),
    )

    assert direct_calls == [
        ("start", f"/tmp/vocoder/trace_pid{os.getpid()}", "run-1"),
        ("start", f"/tmp/vocoder/trace_pid{os.getpid()}", "run-2"),
    ]
    assert scheduler.profiler_calls == []


def test_colocated_sibling_never_touches_the_profiler_singleton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MOSS-TTS-Local runs preprocessing and the owning tts_engine in
    one process. If the sibling handled the broadcast directly it would create
    the singleton on the control thread and the owner's start would then no-op
    on it -- a trace with CUDA activity but no CPU operators, the exact defect
    this mode exists to fix."""
    monkeypatch.setenv("SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", "1")
    direct_calls: list[tuple] = []
    patch_direct_torch_profiler(monkeypatch, direct_calls)

    scheduler = ProfilerControlScheduler()
    sibling = profiler_stage(
        scheduler, name="preprocessing", owner=False, process_has_owner=True
    )
    owner = profiler_stage(
        scheduler, name="tts_engine", owner=True, process_has_owner=True
    )

    # The sibling is handed the broadcast first: worst-case ordering.
    msg = ProfilerStartMessage(run_id="run-1", trace_path_template="/tmp/{stage}/trace")
    profile_start(sibling, msg)
    profile_start(owner, msg)
    profile_stop(sibling, ProfilerStopMessage(run_id="run-1"))
    profile_stop(owner, ProfilerStopMessage(run_id="run-1"))

    assert direct_calls == []
    assert scheduler.profiler_calls == [
        ("start", f"/tmp/tts_engine/trace_pid{os.getpid()}", "run-1"),
        ("stop", "run-1"),
    ]


def test_owner_refuses_to_profile_before_the_scheduler_thread_is_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage.start does not wait for the scheduler thread to publish its id,
    so a start can arrive early. Falling back to a direct start would silently
    profile on the wrong thread; refusing is the honest outcome."""
    monkeypatch.setenv("SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", "1")
    direct_calls: list[tuple] = []
    patch_direct_torch_profiler(monkeypatch, direct_calls)

    scheduler = ProfilerControlScheduler(thread_ready=False)
    owner = profiler_stage(
        scheduler, name="tts_engine", owner=True, process_has_owner=True
    )

    profile_start(
        owner,
        ProfilerStartMessage(run_id="run-1", trace_path_template="/tmp/{stage}/trace"),
    )

    assert direct_calls == []
    assert scheduler.profiler_calls == []


def test_profiler_control_failure_does_not_kill_the_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Profiler broadcasts are fire-and-forget PUSH with no response channel,
    and an exception escaping a message handler tears down every stage in the
    process. A failed profiler start must not cost the serving process."""
    monkeypatch.setenv("SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", "1")
    direct_calls: list[tuple] = []
    patch_direct_torch_profiler(monkeypatch, direct_calls)

    failures: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        Stage,
        "profiler_control_failed",
        lambda self, operation, detail: failures.append((operation, detail)),
    )

    scheduler = ProfilerControlScheduler(succeed=False)
    owner = profiler_stage(
        scheduler, name="tts_engine", owner=True, process_has_owner=True
    )

    profile_start(
        owner,
        ProfilerStartMessage(run_id="run-1", trace_path_template="/tmp/{stage}/trace"),
    )
    profile_stop(owner, ProfilerStopMessage(run_id="run-1"))

    assert [name for name, *_ in scheduler.profiler_calls] == ["start", "stop"]
    assert direct_calls == []
    # The failure must reach the stage log, not die as an exception inside the worker.
    assert failures == [
        ("start", "kineto unavailable"),
        ("stop", "kineto unavailable"),
    ]


def test_scheduler_thread_mode_off_keeps_legacy_behavior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the env flag an owner stage behaves exactly as before the PR."""
    monkeypatch.delenv("SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", raising=False)
    direct_calls: list[tuple] = []
    patch_direct_torch_profiler(monkeypatch, direct_calls)

    scheduler = ProfilerControlScheduler()
    owner = profiler_stage(
        scheduler, name="tts_engine", owner=True, process_has_owner=True
    )

    profile_start(
        owner,
        ProfilerStartMessage(run_id="run-1", trace_path_template="/tmp/{stage}/trace"),
    )
    profile_stop(owner, ProfilerStopMessage(run_id="run-1"))

    assert direct_calls == [
        ("start", f"/tmp/tts_engine/trace_pid{os.getpid()}", "run-1"),
        ("stop", "run-1"),
    ]
    assert scheduler.profiler_calls == []


def test_enable_torch_false_never_starts_the_profiler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The event recorder still runs, but no Torch profiler is touched."""
    monkeypatch.setenv("SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", "1")
    direct_calls: list[tuple] = []
    patch_direct_torch_profiler(monkeypatch, direct_calls)

    scheduler = ProfilerControlScheduler()
    owner = profiler_stage(
        scheduler, name="tts_engine", owner=True, process_has_owner=True
    )

    profile_start(
        owner,
        ProfilerStartMessage(
            run_id="run-1",
            trace_path_template="/tmp/{stage}/trace",
            enable_torch=False,
        ),
    )

    assert direct_calls == []
    assert scheduler.profiler_calls == []


def test_scheduler_admin_runs_torch_profiler_on_the_scheduler_thread() -> None:
    """The point of the fix: Kineto CPU callbacks are thread-local, so
    TorchProfiler.start/stop must execute on the model-execution thread, not
    on the caller's control-plane thread."""
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    scheduler = OmniScheduler.__new__(OmniScheduler)
    scheduler.tp_size = 1
    scheduler.admin_queue = queue.Queue()
    scheduler.scheduler_thread_id = None
    scheduler.running = True

    executed_on: list[tuple[str, int]] = []

    class RecordingTorchProfiler:
        @staticmethod
        def start(template: str, run_id: str | None = None) -> str:
            executed_on.append(("start", threading.get_ident()))
            return f"{template}_rank0.trace.json.gz"

        @staticmethod
        def stop(*, run_id: str | None = None) -> dict:
            executed_on.append(("stop", threading.get_ident()))
            return {"trace": "t", "table": None}

    stop_event = threading.Event()
    ready = threading.Event()

    def scheduler_loop() -> None:
        scheduler.scheduler_thread_id = threading.get_ident()
        ready.set()
        while not stop_event.is_set():
            scheduler.process_admin_requests()
            time.sleep(0.001)

    thread = threading.Thread(target=scheduler_loop, daemon=True)
    thread.start()
    ready.wait(timeout=5.0)

    with mock.patch.object(scheduler_module, "TorchProfiler", RecordingTorchProfiler):
        try:
            start_response = scheduler.start_torch_profiler("/tmp/trace", "run-1")
            stop_response = scheduler.stop_torch_profiler("run-1")
        finally:
            stop_event.set()
            thread.join(timeout=5.0)

    assert start_response["success"] is True
    assert stop_response["success"] is True

    caller_thread_id = threading.get_ident()
    assert [name for name, _ in executed_on] == ["start", "stop"]
    for name, thread_id in executed_on:
        assert thread_id == scheduler.scheduler_thread_id, name
        assert thread_id != caller_thread_id, name


def test_scheduler_admin_profiler_failure_surfaces_to_the_caller() -> None:
    """Exceptions raised on the scheduler thread come back as admin errors so
    Stage can turn them into a RuntimeError instead of hanging."""
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    scheduler = OmniScheduler.__new__(OmniScheduler)
    scheduler.tp_size = 1
    scheduler.enable_overlap = False
    scheduler.admin_queue = queue.Queue()
    scheduler.scheduler_thread_id = None
    scheduler.running = True

    class ExplodingTorchProfiler:
        @staticmethod
        def start(template: str, run_id: str | None = None) -> str:
            raise RuntimeError("kineto unavailable")

    stop_event = threading.Event()
    ready = threading.Event()

    def scheduler_loop() -> None:
        scheduler.scheduler_thread_id = threading.get_ident()
        ready.set()
        while not stop_event.is_set():
            scheduler.process_admin_requests()
            time.sleep(0.001)

    thread = threading.Thread(target=scheduler_loop, daemon=True)
    thread.start()
    ready.wait(timeout=5.0)

    with mock.patch.object(scheduler_module, "TorchProfiler", ExplodingTorchProfiler):
        try:
            response = scheduler.start_torch_profiler("/tmp/trace", "run-1")
        finally:
            stop_event.set()
            thread.join(timeout=5.0)

    assert response["success"] is False
    assert "kineto unavailable" in response["error"]


def test_scheduler_thread_readiness_reports_when_admin_would_run_inline() -> None:
    """should_enqueue_admin silently runs inline until the scheduler thread
    publishes its id. The profiler owner needs to distinguish those states."""
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    scheduler = OmniScheduler.__new__(OmniScheduler)
    scheduler.tp_size = 1
    scheduler.admin_queue = queue.Queue()
    scheduler.scheduler_thread_id = None
    scheduler.running = False

    assert scheduler.wait_until_scheduler_thread_ready(0.05) is False

    scheduler.running = True
    assert scheduler.wait_until_scheduler_thread_ready(0.05) is False

    def publish() -> None:
        time.sleep(0.02)
        scheduler.scheduler_thread_id = threading.get_ident()

    thread = threading.Thread(target=publish, daemon=True)
    thread.start()
    try:
        assert scheduler.wait_until_scheduler_thread_ready(5.0) is True
    finally:
        thread.join(timeout=5.0)


def test_owner_refuses_to_stop_after_the_scheduler_thread_is_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stopping inline on the control thread is the same wrong-thread defect as
    starting there, so a shutting-down scheduler must not be worked around."""
    monkeypatch.setenv("SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", "1")
    direct_calls: list[tuple] = []
    patch_direct_torch_profiler(monkeypatch, direct_calls)

    scheduler = ProfilerControlScheduler(thread_ready=False)
    owner = profiler_stage(
        scheduler, name="tts_engine", owner=True, process_has_owner=True
    )

    profile_stop(owner, ProfilerStopMessage(run_id="run-1"))

    assert direct_calls == []
    assert scheduler.profiler_calls == []


def test_profiler_admin_never_runs_inline_after_the_loop_exits() -> None:
    """OmniScheduler.start clears scheduler_thread_id in its finally
    but leaves _running set until stop runs, so an exited scheduler loop
    leaves a durable window where should_enqueue_admin reports inline. A
    readiness check on the Stage side cannot close it -- the loop can exit
    between that check and the handoff -- so the profiler path must re-check and
    fail rather than run TorchProfiler on the caller's thread."""
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    scheduler = OmniScheduler.__new__(OmniScheduler)
    scheduler.tp_size = 1
    scheduler.admin_queue = queue.Queue()
    # Exactly the post-loop state: id cleared, _running not yet cleared.
    scheduler.running = True
    scheduler.scheduler_thread_id = None

    executed_on: list[int] = []

    class RecordingTorchProfiler:
        @staticmethod
        def start(template: str, run_id: str | None = None) -> str:
            executed_on.append(threading.get_ident())
            return "trace"

        @staticmethod
        def stop(*, run_id: str | None = None) -> dict:
            executed_on.append(threading.get_ident())
            return {}

    with mock.patch.object(scheduler_module, "TorchProfiler", RecordingTorchProfiler):
        start_response = scheduler.start_torch_profiler("/tmp/trace", "run-1")
        stop_response = scheduler.stop_torch_profiler("run-1")

    assert start_response["success"] is False
    assert stop_response["success"] is False
    # The whole point: nothing ran on this thread.
    assert executed_on == []
    assert scheduler.admin_queue.empty()


def test_profiler_admin_runs_inline_when_already_on_the_scheduler_thread() -> None:
    """Being the scheduler thread is the goal state, not a fallback."""
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    scheduler = OmniScheduler.__new__(OmniScheduler)
    scheduler.tp_size = 1
    scheduler.admin_queue = queue.Queue()
    scheduler.running = True
    scheduler.scheduler_thread_id = threading.get_ident()

    executed_on: list[int] = []

    class RecordingTorchProfiler:
        @staticmethod
        def start(template: str, run_id: str | None = None) -> str:
            executed_on.append(threading.get_ident())
            return "trace"

    with mock.patch.object(scheduler_module, "TorchProfiler", RecordingTorchProfiler):
        response = scheduler.start_torch_profiler("/tmp/trace", "run-1")

    assert response["success"] is True
    assert executed_on == [threading.get_ident()]


def test_expired_profiler_start_is_dropped_when_drained_late() -> None:
    """enqueue_admin reports a timeout but leaves the request queued. A
    scheduler that was busy past the deadline must drop it: the caller was told
    the start failed and will never issue a stop, so running it late leaves an
    orphan profiler taxing the serving path."""
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    scheduler = OmniScheduler.__new__(OmniScheduler)
    scheduler.tp_size = 1
    scheduler.admin_queue = queue.Queue()
    scheduler.running = True
    # A live scheduler thread that is too busy to drain: forces the enqueue path.
    scheduler.scheduler_thread_id = threading.get_ident() + 1

    started: list[str] = []

    class RecordingTorchProfiler:
        @staticmethod
        def start(template: str, run_id: str | None = None) -> str:
            started.append(template)
            return "trace"

    with mock.patch.object(
        OmniScheduler, "enqueue_admin", autospec=True
    ) as enqueue_admin:

        def queue_and_time_out(self, action, payload):
            # Mirror the real body, minus the blocking wait the caller gave up on.
            queued = dict(payload)
            queued.pop("_admin_timeout_s", None)
            self.admin_queue.put((action, queued, queue.Queue(maxsize=1)))
            return {"success": False, "error": "admin operation timed out"}

        enqueue_admin.side_effect = queue_and_time_out
        response = scheduler.start_torch_profiler("/tmp/trace", "run-1")

    assert response["success"] is False
    assert scheduler.admin_queue.qsize() == 1

    # The scheduler frees up after the deadline and drains what it missed.
    action, payload, _ = scheduler.admin_queue.get_nowait()
    payload["_deadline"] = time.monotonic() - 1.0
    with mock.patch.object(scheduler_module, "TorchProfiler", RecordingTorchProfiler):
        late = scheduler.run_admin_action(action, payload)

    assert late["success"] is False
    assert "expired" in late["error"]
    assert started == []


def test_expired_profiler_stop_still_runs_when_drained_late() -> None:
    """A caller timing out while the scheduler is busy must still stop the recording."""
    scheduler = scheduler_module.OmniScheduler.__new__(scheduler_module.OmniScheduler)
    scheduler.tp_size = 1
    scheduler.admin_queue = queue.Queue()
    scheduler.tp_admin_waiters = deque()
    stopped: list[str | None] = []

    class RecordingTorchProfiler:
        @staticmethod
        def stop(run_id: str | None = None) -> None:
            stopped.append(run_id)

    response = scheduler.enqueue_admin(
        scheduler_module.ADMIN_TORCH_PROFILER_STOP,
        {
            "run_id": "run-1",
            "_deadline": time.monotonic() - 1.0,
            "_admin_timeout_s": 0.0,
        },
    )
    assert response["success"] is False

    with mock.patch.object(scheduler_module, "TorchProfiler", RecordingTorchProfiler):
        assert scheduler.process_admin_requests() == 1

    assert stopped == ["run-1"]


@pytest.mark.parametrize("run_id", [None, "run-1"])
def test_tp_late_profiler_stop_does_not_consume_next_reply(run_id: str | None) -> None:
    """Each TP profiler stop keeps its place in the reply queue if its caller times out."""
    scheduler = scheduler_module.OmniScheduler.__new__(scheduler_module.OmniScheduler)
    scheduler.tp_size = 2
    scheduler.is_entry_rank = True
    scheduler.admin_queue = queue.Queue()
    scheduler.inbox = queue.Queue()
    scheduler.tp_admin_waiters = deque()
    scheduler.idle_wait_message = None
    scheduler.tp_admin_results = deque()
    scheduler.poll_request_timeout_aborts = lambda: ()
    stop_action = scheduler_module.ADMIN_TORCH_PROFILER_STOP

    response = scheduler.enqueue_admin(
        stop_action, {"run_id": run_id, "_admin_timeout_s": 0.0}
    )
    assert response["success"] is False
    first_request = scheduler.admin_queue.get_nowait()
    first_reply_queue = first_request[2]
    scheduler.admin_queue.put(first_request)
    second_reply_queue: queue.Queue[scheduler_module.AdminActionResult] = queue.Queue()
    scheduler.admin_queue.put((stop_action, {"run_id": run_id}, second_reply_queue))

    assert scheduler.process_admin_requests() == 2
    first_result = {"success": True, "message": "first"}
    second_result = {"success": False, "message": "second"}
    with (
        mock.patch.object(
            scheduler,
            "recv_scheduler_messages",
            side_effect=scheduler.drain_local_inbox,
        ),
        mock.patch.object(
            scheduler,
            "run_admin_action_safely",
            side_effect=[first_result, second_result],
        ),
    ):
        assert scheduler.recv_requests() == []

    assert first_reply_queue.get_nowait() == first_result
    assert second_reply_queue.get_nowait() == second_result


def test_live_profiler_request_carries_a_deadline_but_still_runs() -> None:
    """The deadline must not reject requests that arrive in time."""
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    scheduler = OmniScheduler.__new__(OmniScheduler)
    scheduler.tp_size = 1
    started: list[str] = []

    class RecordingTorchProfiler:
        @staticmethod
        def start(template: str, run_id: str | None = None) -> str:
            started.append(template)
            return "trace"

    with mock.patch.object(scheduler_module, "TorchProfiler", RecordingTorchProfiler):
        response = scheduler.run_admin_action(
            "torch_profiler_start",
            {
                "trace_path_template": "/tmp/trace",
                "run_id": "run-1",
                "_deadline": time.monotonic() + 30.0,
            },
        )

    assert response["success"] is True
    assert started == ["/tmp/trace"]


def test_profiler_delegation_does_not_stall_control_message_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The readiness wait and the admin handoff each block for up to 30s. If a
    handler awaited them, run would not reach its next control_plane.recv()
    and this stage's submits and acks would queue behind a profiler request."""
    monkeypatch.setenv("SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", "1")
    direct_calls: list[tuple] = []
    patch_direct_torch_profiler(monkeypatch, direct_calls)

    release = threading.Event()

    class BlockingScheduler(ProfilerControlScheduler):
        def wait_until_scheduler_thread_ready(self, timeout_s: float) -> bool:
            release.wait(timeout=5.0)
            return True

    owner = profiler_stage(
        BlockingScheduler(), name="tts_engine", owner=True, process_has_owner=True
    )
    handled: list[str] = []

    async def run() -> None:
        # Exactly what Stage.run does: dispatch, then take the next message.
        await owner.handle_message(
            ProfilerStartMessage(
                run_id="run-1", trace_path_template="/tmp/{stage}/trace"
            )
        )
        handled.append("profiler_start")

        for index in range(3):
            await owner.handle_message(
                DataAckMessage(
                    request_id=f"req-{index}",
                    from_stage="upstream",
                    to_stage="tts_engine",
                    object_id=f"obj-{index}",
                )
            )
            handled.append(f"ack-{index}")

        # Dispatch kept flowing while the delegation was still blocked.
        assert owner.scheduler.profiler_calls == []
        release.set()
        await asyncio.wait_for(owner.profiler_operation_queue.join(), timeout=5.0)
        await owner.stop()

    asyncio.run(run())

    assert handled == ["profiler_start", "ack-0", "ack-1", "ack-2"]
    assert owner.scheduler.profiler_calls == [
        ("start", f"/tmp/tts_engine/trace_pid{os.getpid()}", "run-1")
    ]


def test_profiler_operations_run_in_arrival_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deferring the work must not let a stop overtake its own start."""
    monkeypatch.setenv("SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", "1")
    direct_calls: list[tuple] = []
    patch_direct_torch_profiler(monkeypatch, direct_calls)

    class SlowStartScheduler(ProfilerControlScheduler):
        def start_torch_profiler(self, trace_path_template: str, run_id: str | None):
            time.sleep(0.05)
            return super().start_torch_profiler(trace_path_template, run_id)

    owner = profiler_stage(
        SlowStartScheduler(), name="tts_engine", owner=True, process_has_owner=True
    )

    async def run() -> None:
        owner.on_profiler_start(
            ProfilerStartMessage(
                run_id="run-1", trace_path_template="/tmp/{stage}/trace"
            )
        )
        owner.on_profiler_stop(ProfilerStopMessage(run_id="run-1"))
        await asyncio.wait_for(owner.profiler_operation_queue.join(), timeout=5.0)
        await owner.stop()

    asyncio.run(run())

    assert [name for name, *_ in owner.scheduler.profiler_calls] == ["start", "stop"]


def test_shutdown_drains_a_queued_profiler_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/stop_profile immediately followed by shutdown is an ordinary operator
    sequence. The queued stop is what exports the trace, so shutdown has to let
    it run instead of cancelling it away."""
    monkeypatch.setenv("SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", "1")
    direct_calls: list[tuple] = []
    patch_direct_torch_profiler(monkeypatch, direct_calls)

    scheduler = ProfilerControlScheduler()
    owner = profiler_stage(
        scheduler, name="tts_engine", owner=True, process_has_owner=True
    )

    async def run() -> None:
        owner.on_profiler_stop(ProfilerStopMessage(run_id="run-1"))
        # No drain here: shutdown lands while the stop is still queued.
        await owner.stop()

    asyncio.run(run())

    assert scheduler.profiler_calls == [("stop", "run-1")]


def test_shutdown_is_bounded_when_a_profiler_operation_is_stuck(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown must not hang on a scheduler that is already gone, and must not
    accept new profiler work once it has begun."""
    monkeypatch.setenv("SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", "1")
    monkeypatch.setattr(runtime_mod, "PROFILER_SHUTDOWN_DRAIN_TIMEOUT_S", 0.05)
    direct_calls: list[tuple] = []
    patch_direct_torch_profiler(monkeypatch, direct_calls)

    release = threading.Event()

    class StuckScheduler(ProfilerControlScheduler):
        def wait_until_scheduler_thread_ready(self, timeout_s: float) -> bool:
            release.wait(timeout=5.0)
            return True

    scheduler = StuckScheduler()
    owner = profiler_stage(
        scheduler, name="tts_engine", owner=True, process_has_owner=True
    )

    async def run() -> float:
        owner.on_profiler_start(
            ProfilerStartMessage(
                run_id="run-1", trace_path_template="/tmp/{stage}/trace"
            )
        )
        await asyncio.sleep(0)  # let the worker reach the stuck call
        started = time.monotonic()
        await owner.stop()
        elapsed = time.monotonic() - started

        # Shutdown has begun: further profiler work is refused outright.
        owner.on_profiler_stop(ProfilerStopMessage(run_id="run-1"))
        assert owner.profiler_operation_queue is not None
        assert owner.profiler_operation_queue.empty()
        return elapsed

    try:
        elapsed = asyncio.run(run())
    finally:
        release.set()

    assert elapsed < 2.0
    assert direct_calls == []
    # The executor call outlived shutdown -- Task.cancel cannot reach it -- but
    # it found the lane abandoned and never reached the scheduler.
    assert [name for name, *_ in scheduler.profiler_calls] == []


@pytest.mark.parametrize(
    "busy_kind",
    ["request", "completion_future", "abort_task", "session", "graph"],
)
def test_coordinator_upfront_busy_refusal_sends_zero_stage_messages(
    busy_kind: Literal[
        "request", "completion_future", "abort_task", "session", "graph"
    ],
) -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="thinker",
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.running = True
        coordinator.register_stage("thinker", "inproc://thinker")

        loop = asyncio.get_running_loop()
        if busy_kind == "request":
            coordinator.requests["req-1"] = SimpleNamespace(
                counts_toward_admission=True
            )
        elif busy_kind == "completion_future":
            coordinator.completion_futures["req-1"] = loop.create_future()
        elif busy_kind == "abort_task":
            blocker = asyncio.Event()
            task = asyncio.create_task(blocker.wait())
            coordinator.abort_tasks["req-1"] = task
        elif busy_kind == "session":
            coordinator.sessions["sess-1"] = SimpleNamespace()
        else:
            coordinator.graphs["graph-1"] = SimpleNamespace()

        try:
            response = await coordinator.admin(ADMIN_FLUSH_CACHE)
        finally:
            for t in list(coordinator.abort_tasks.values()):
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass

        assert response["success"] is False
        assert response["action"] == ADMIN_FLUSH_CACHE
        assert control_plane.submitted == []
        assert len(response["results"]) == 1
        assert response["results"][0]["stage"] == "coordinator"
        assert response["results"][0]["data"]["phase"] == "preflight"

        # With include_api_process_caches=True, upfront refusal also includes skipped api_server row.
        response_with_api = await coordinator.admin(
            ADMIN_FLUSH_CACHE, include_api_process_caches=True
        )
        assert response_with_api["success"] is False
        by_stage = {r["stage"]: r for r in response_with_api["results"]}
        assert set(by_stage) == {"coordinator", "api_server"}
        assert by_stage["api_server"]["data"]["skipped"] is True
        assert by_stage["api_server"]["data"]["phase"] == "preflight"

    asyncio.run(run())


def test_stage_flush_preserves_non_ar_caches_when_scheduler_commit_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process_caches = StageCacheRegistry()
    monkeypatch.setattr(runtime_mod, "PROCESS_STAGE_CACHES", process_caches)
    with stage_cache_scope(process_caches):
        proc_cache = StageOutputCache(name="proc_shared")
    proc_cache.put("k", b"proc")

    stage_registry = StageCacheRegistry()
    with stage_cache_scope(stage_registry):
        local_cache = StageOutputCache(name="stage_local")
    local_cache.put("k", b"local")

    class FailingCommitScheduler:
        def admin(self, action: str, payload: dict[str, object]) -> dict[str, object]:
            del action, payload
            return {
                "success": False,
                "message": "busy during commit",
                "error": "busy during commit",
                "data": {"prefix_cache": "busy"},
            }

    stage = Stage(
        name="thinker",
        role="single",
        get_next=lambda request_id, output: None,
        gpu_id=None,
        endpoints={},
        control_plane=RecordingStageControlPlane(),
        relay=FakeRelay(),
        scheduler=FailingCommitScheduler(),
        stage_caches=stage_registry,
        process_cache_owner="thinker",
    )

    result = asyncio.run(
        stage.run_admin_operation(
            AdminOperation(op_id="op-commit-fail", action=ADMIN_FLUSH_CACHE)
        )
    )
    assert result.success is False
    assert result.data["skipped_stage_caches"] is True
    assert local_cache.get("k") == b"local"
    assert proc_cache.get("k") == b"proc"


def test_flush_admission_gate_blocks_racing_submit_and_session_open() -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="stage_a",
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.running = True
        coordinator.register_stage("stage_a", "inproc://stage_a")

        flush_task = asyncio.create_task(coordinator.admin(ADMIN_FLUSH_CACHE))
        for _ in range(200):
            if control_plane.submitted or flush_task.done():
                break
            else:
                await asyncio.sleep(0)
        if not control_plane.submitted and flush_task.done():
            flush_task.result()
        else:
            pass
        assert not coordinator.flush_admission_open.is_set()

        # Racing submit_request and open_route must wait until flush releases gate.
        submit_task = asyncio.create_task(
            coordinator.submit_request("req-race", SimpleNamespace())
        )
        open_task = asyncio.create_task(
            coordinator.open_route(
                SimpleNamespace(),
                stages=["stage_a"],
                limits=None,
                session_id="sess-race",
            )
        )
        await asyncio.sleep(0.02)
        assert not submit_task.done()
        assert not open_task.done()
        assert "req-race" not in coordinator.requests
        assert "sess-race" not in coordinator.sessions

        # Fail preflight so flush finishes cleanly and releases gate.
        _, _, preflight_msg = control_plane.submitted.pop(0)
        coordinator.handle_admin_result(
            AdminResult(
                op_id=preflight_msg.operation.op_id,
                stage="stage_a",
                action=ADMIN_CHECK_FLUSH_CACHE,
                success=False,
                message="busy",
                error="busy",
            )
        )
        resp = await flush_task
        assert resp["success"] is False
        assert coordinator.flush_admission_open.is_set()

        # Both racing tasks now unblock past the gate.
        submit_task.cancel()
        open_task.cancel()
        for task in (submit_task, open_task):
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    asyncio.run(run())


def test_flush_preflight_and_commit_timeouts_raise_admin_timeout_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        api_caches = StageCacheRegistry()
        monkeypatch.setattr(runtime_mod, "PROCESS_STAGE_CACHES", api_caches)
        monkeypatch.setattr(
            "sglang_omni.pipeline.coordinator.PROCESS_STAGE_CACHES", api_caches
        )
        with stage_cache_scope(api_caches):
            api_cache = StageOutputCache(name="api_speaker")
        api_cache.put("v1", b"audio-bytes")

        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="stage_a",
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.running = True
        coordinator.register_stage("stage_a", "inproc://stage_a")
        coordinator.register_stage("stage_b", "inproc://stage_b")

        # 1. Preflight timeout sends zero commit commands and preserves API cache.
        with pytest.raises(AdminTimeoutError) as exc_info:
            await coordinator.admin(
                ADMIN_FLUSH_CACHE, timeout_s=0.05, include_api_process_caches=True
            )
        assert all(
            msg.operation.action == ADMIN_CHECK_FLUSH_CACHE
            for _, _, msg in control_plane.submitted
        )
        assert api_cache.get("v1") == b"audio-bytes"
        by_stage = {r["stage"]: r for r in exc_info.value.response["results"]}
        assert by_stage["stage_a"]["data"]["timed_out"] is True
        assert by_stage["stage_b"]["data"]["timed_out"] is True
        assert by_stage["api_server"]["data"]["skipped"] is True

        # 2. Commit timeout with partial reply preserves API cache and reports stage_a ok + stage_b timed_out.
        control_plane.submitted.clear()
        flush_task = asyncio.create_task(
            coordinator.admin(
                ADMIN_FLUSH_CACHE, timeout_s=0.35, include_api_process_caches=True
            )
        )

        async def wait_submitted(count: int) -> None:
            while len(control_plane.submitted) < count:
                await asyncio.sleep(0)

        await asyncio.wait_for(wait_submitted(2), timeout=5.0)
        for stage_name, _, msg in list(control_plane.submitted):
            coordinator.handle_admin_result(
                AdminResult(
                    op_id=msg.operation.op_id,
                    stage=stage_name,
                    action=ADMIN_CHECK_FLUSH_CACHE,
                    success=True,
                    message="ok",
                )
            )
        control_plane.submitted.clear()
        await asyncio.wait_for(wait_submitted(2), timeout=5.0)
        # Only stage_a answers commit; stage_b times out.
        stage_a_msg = next(
            msg for name, _, msg in control_plane.submitted if name == "stage_a"
        )
        coordinator.handle_admin_result(
            AdminResult(
                op_id=stage_a_msg.operation.op_id,
                stage="stage_a",
                action=ADMIN_FLUSH_CACHE,
                success=True,
                message="ok",
                data={"prefix_cache": "flushed"},
            )
        )
        with pytest.raises(AdminTimeoutError) as commit_exc:
            await flush_task
        commit_by_stage = {r["stage"]: r for r in commit_exc.value.response["results"]}
        assert commit_by_stage["stage_a"]["success"] is True
        assert commit_by_stage["stage_b"]["success"] is False
        assert commit_by_stage["stage_b"]["data"]["timed_out"] is True
        assert commit_by_stage["api_server"]["success"] is False
        assert commit_by_stage["api_server"]["data"]["skipped"] is True
        assert api_cache.get("v1") == b"audio-bytes"

    asyncio.run(run())


def test_expired_queued_flush_and_tp_entry_rank_expiration_do_not_flush() -> None:
    reset_calls: list[str] = []
    scheduler = build_idle_cache_scheduler(reset_calls)
    scheduler.running = True
    scheduler.scheduler_thread_id = threading.get_ident()
    scheduler.tp_size = 1
    scheduler.admin_queue = queue.Queue()
    scheduler.request_admission_lock = threading.Lock()
    scheduler.pending_request_builds = {}
    scheduler.pending_request_admissions = {}
    scheduler.backlogged_request_build_payloads = []
    scheduler.deferred_request_payloads = {}
    scheduler.async_pending = None
    scheduler.previous_pending_decode = None
    scheduler.result_queue = deque()

    expired_deadline = time.monotonic() - 1.0
    for action in (ADMIN_CHECK_FLUSH_CACHE, ADMIN_FLUSH_CACHE, ADMIN_CACHE_STATS):
        res = scheduler.run_admin_action(action, {"_deadline": expired_deadline})
        assert res["success"] is False
        assert res["data"]["prefix_cache"] == "expired"
    assert reset_calls == []

    # Verify TP post-broadcast collective expiration & readiness & profiler _deadline preservation.
    ADMIN_TORCH_PROFILER_START = scheduler_module.ADMIN_TORCH_PROFILER_START
    from sglang_omni.scheduling.omni_scheduler import IncomingMessage

    # 1. Profiler start retains _deadline across TP broadcast and expires properly.
    tp_sched = build_idle_cache_scheduler(reset_calls)
    tp_sched.tp_size = 2
    tp_sched.is_entry_rank = True
    tp_sched.tp_group = SimpleNamespace(rank=0, ranks=[0, 1])
    tp_sched.tp_cpu_group = None
    tp_sched.inbox = queue.Queue()
    tp_sched.idle_wait_message = None
    tp_sched.inbox.put(
        IncomingMessage(
            request_id="",
            type="admin",
            data=(
                ADMIN_TORCH_PROFILER_START,
                {"run_id": "prof-1", "_deadline": expired_deadline},
            ),
        )
    )
    orig_bcast = scheduler_module.broadcast_pyobj
    try:
        scheduler_module.broadcast_pyobj = lambda msgs, rank, grp, src: msgs
        bcast_msgs = tp_sched.recv_scheduler_messages()
    finally:
        scheduler_module.broadcast_pyobj = orig_bcast
    assert bcast_msgs[0].data[1]["_deadline"] == expired_deadline
    prof_res = tp_sched.run_admin_action(*bcast_msgs[0].data)
    assert prof_res["success"] is False
    assert "expired" in prof_res["error"]

    # 2. Delayed TP broadcast past deadline -> BOTH ranks see expired after broadcast and skip flush.
    tp_sched.tp_cpu_group = object()
    tp_sched.can_flush_prefix_cache = lambda: True
    tp_sched.running = True
    tp_sched.scheduler_thread_id = threading.get_ident()
    tp_sched.tp_all_gather_objects = lambda local_val: (
        [local_val, (False, True, None)]
        if isinstance(local_val, tuple)
        else [local_val, False]
    )
    late_res = tp_sched.run_admin_action(
        ADMIN_FLUSH_CACHE, {"_deadline": expired_deadline}
    )
    assert late_res["success"] is False
    assert late_res["data"]["prefix_cache"] == "expired"
    assert late_res["data"]["expired"] is True
    assert reset_calls == []

    # 3. Rank 0 idle + Rank 1 busy -> BOTH ranks skip flush_cache().
    tp_sched.tp_all_gather_objects = lambda local_val: (
        [local_val, (False, False, None)]
        if isinstance(local_val, tuple)
        else [local_val, False]
    )
    busy_res = tp_sched.run_admin_action(
        ADMIN_FLUSH_CACHE, {"_deadline": time.monotonic() + 60.0}
    )
    assert busy_res["success"] is False
    assert busy_res["data"]["prefix_cache"] == "busy"
    assert reset_calls == []


def test_tp_collect_admin_results_skips_stale_op_id() -> None:
    result_queue: queue.Queue[AdminResultMessage] = queue.Queue()
    fanout = TPLeaderFanout(
        stage_name="thinker",
        follower_work_queues=[],
        follower_abort_queues=[],
        follower_admin_result_queues=[result_queue],
    )
    [original_timeout] = asyncio.run(
        fanout.collect_admin_results_with_errors("stale-op", timeout_s=0.0)
    )
    assert isinstance(original_timeout, queue.Empty)

    stale_reply = AdminResultMessage(
        AdminResult(
            op_id="stale-op",
            stage="thinker",
            action=ADMIN_FLUSH_CACHE,
            success=False,
            message="stale",
        )
    )
    result_queue.put(stale_reply)
    result_queue.put(
        AdminResultMessage(
            AdminResult(
                op_id="fresh-op",
                stage="thinker",
                action=ADMIN_FLUSH_CACHE,
                success=True,
                message="ok",
            )
        )
    )
    [reply] = asyncio.run(
        fanout.collect_admin_results_with_errors("fresh-op", timeout_s=2.0)
    )
    assert isinstance(reply, AdminResultMessage)
    assert reply.result.op_id == "fresh-op"
    assert reply.result.success is True

    result_queue.put(stale_reply)
    [timeout] = asyncio.run(
        fanout.collect_admin_results_with_errors("missing-op", timeout_s=0.05)
    )
    assert isinstance(timeout, queue.Empty)


def test_api_process_speaker_cache_owned_once_in_same_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.scheduling.speaker_cache import SpeakerArtifactCache

    async def run() -> None:
        api_caches = StageCacheRegistry()
        monkeypatch.setattr(runtime_mod, "PROCESS_STAGE_CACHES", api_caches)
        monkeypatch.setattr(
            "sglang_omni.pipeline.coordinator.PROCESS_STAGE_CACHES", api_caches
        )
        with stage_cache_scope(api_caches):
            speaker_cache = SpeakerArtifactCache(max_bytes=1024 * 1024)
        speaker_cache.cache.put("voice-1", b"wav-bytes")

        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="encoder",
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.running = True
        coordinator.register_stage("encoder", "inproc://encoder")

        stage_registry = StageCacheRegistry()
        with stage_cache_scope(stage_registry):
            stage_cache = StageOutputCache(name="encoder_out")
        stage_cache.put("k1", b"val")

        stage = Stage(
            name="encoder",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=None,
            endpoints={},
            control_plane=RecordingStageControlPlane(),
            relay=FakeRelay(),
            scheduler=FakeScheduler(),
            stage_caches=stage_registry,
            process_cache_owner="encoder",
        )

        async def drive(action: str) -> dict[str, SerializedAdminResult]:
            control_plane.submitted.clear()
            op = asyncio.create_task(
                coordinator.admin(action, include_api_process_caches=True)
            )

            async def next_admin_message() -> AdminMessage:
                while not control_plane.submitted:
                    if op.done():
                        raise AssertionError(
                            f"{action} returned before stage dispatch: {op.result()}"
                        )
                    else:
                        await asyncio.sleep(0)
                _, _, message = control_plane.submitted.pop(0)
                return message

            rounds = 2 if action == ADMIN_FLUSH_CACHE else 1
            for _ in range(rounds):
                await stage.handle_message(
                    await asyncio.wait_for(next_admin_message(), timeout=5)
                )
                reply = stage.control_plane.completions.pop()
                coordinator.handle_admin_result(reply.result)
            resp = await op
            assert resp["success"] is True
            return {r["stage"]: r for r in resp["results"]}

        stats = await drive(ADMIN_CACHE_STATS)
        assert set(stats) == {"encoder", "api_server"}
        assert "process_caches" not in stats["encoder"]["data"]
        assert stats["encoder"]["data"]["process_cache_owner"] == "api_server"
        api_entries = stats["api_server"]["data"]["process_caches"]
        assert len(api_entries) == 1
        assert next(iter(api_entries.values()))["entries"] == 1

        flush = await drive(ADMIN_FLUSH_CACHE)
        assert set(flush) == {"encoder", "api_server"}
        assert "busy_process_caches" not in flush["encoder"]["data"]
        assert flush["api_server"]["data"]["busy_process_caches"] == []
        assert stage_cache.get("k1") is None
        assert speaker_cache.cache.get("voice-1") is None

    asyncio.run(run())


def test_tp_partial_prefix_reset_calls_terminate_gpu_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_calls: list[str] = []
    scheduler = build_idle_cache_scheduler(reset_calls)
    scheduler.tp_size = 2
    scheduler.is_entry_rank = True
    scheduler.tp_cpu_group = object()
    scheduler.can_flush_prefix_cache = lambda: True
    scheduler.flush_cache = lambda empty_cache=False: True

    terminated: list[str] = []
    monkeypatch.setattr(
        scheduler_module, "terminate_gpu_worker", lambda: terminated.append("killed")
    )

    gather_calls = 0

    def fake_gather(local_val: object) -> list[object]:
        nonlocal gather_calls
        gather_calls += 1
        if gather_calls == 1:
            return [(False, True, None), (False, True, None)]
        elif gather_calls == 2:
            return [False, False]
        else:
            # Rank 0 reset succeeded, rank 1 reset failed -> diverged KV trees!
            return [(True, None), (False, "RuntimeError: rank 1 boom")]

    scheduler.tp_all_gather_objects = fake_gather
    res = scheduler.run_admin_action(
        ADMIN_FLUSH_CACHE, {"_deadline": time.monotonic() + 60.0}
    )
    assert res["success"] is False
    assert res["data"]["prefix_cache"] == "partial_failure"
    assert "rank 1 boom" in str(res["error"])
    assert terminated == ["killed"]

    # Local exception in TP>1 flush_cache must still enter tp_all_gather_objects AND fail-stop
    # because upstream flush_cache resets tree_cache before token_to_kv_pool.
    terminated.clear()
    gather_seen: list[object] = []

    def boom_flush(empty_cache: bool = False) -> bool:
        raise RuntimeError("local flush failure")

    def fake_gather_both_fail(local_val: object) -> list[object]:
        gather_seen.append(local_val)
        if len(gather_seen) == 1:
            return [(False, True, None), (False, True, None)]
        elif len(gather_seen) == 2:
            return [False, False]
        else:
            return [local_val, (False, "RuntimeError: peer failure")]

    scheduler.flush_cache = boom_flush
    scheduler.tp_all_gather_objects = fake_gather_both_fail
    res_fail = scheduler.run_admin_action(
        ADMIN_FLUSH_CACHE, {"_deadline": time.monotonic() + 60.0}
    )
    assert res_fail["success"] is False
    assert res_fail["data"]["prefix_cache"] == "partial_failure"
    assert len(gather_seen) == 3
    assert terminated == ["killed"]

    # Missing tp_cpu_group on TP>1 must fail closed instead of making a 1-rank decision.
    scheduler_no_grp = build_idle_cache_scheduler(reset_calls)
    scheduler_no_grp.tp_size = 2
    scheduler_no_grp.is_entry_rank = True
    scheduler_no_grp.tp_cpu_group = None
    scheduler_no_grp.can_flush_prefix_cache = lambda: True
    no_grp_res = scheduler_no_grp.run_admin_action_safely(
        ADMIN_FLUSH_CACHE, {"_deadline": time.monotonic() + 60.0}
    )
    assert no_grp_res["success"] is False
    assert "TP CPU process group unavailable" in str(no_grp_res["error"])


def test_tp_keyed_admin_correlation_prevents_profiler_cross_delivery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opposite enqueue ordering of profiler (unkeyed) and keyed cache preflight must never swap results."""
    ADMIN_TORCH_PROFILER_STOP = scheduler_module.ADMIN_TORCH_PROFILER_STOP
    from sglang_omni.scheduling.omni_scheduler import IncomingMessage

    schedulers: list[scheduler_module.OmniScheduler] = []
    broadcast_batches: list[list[IncomingMessage]] = []
    for rank in range(2):
        sched = object.__new__(scheduler_module.OmniScheduler)
        sched.running = True
        sched.scheduler_thread_id = threading.get_ident()
        sched.tp_size = 2
        sched.is_entry_rank = rank == 0
        sched.tp_group = SimpleNamespace(rank=rank, ranks=[0, 1])
        sched.tp_cpu_group = None
        sched.poll_request_timeout_aborts = lambda: ()
        sched.inbox = queue.Queue()
        sched.idle_wait_message = None
        sched.admin_queue = queue.Queue()
        sched.tp_admin_waiters = deque()
        sched.tp_admin_results = deque()
        sched.run_admin_action_safely = lambda action, payload, r=rank: (
            {"success": True, "message": "prof-ok", "data": {"kind": "profiler"}}
            if action == ADMIN_TORCH_PROFILER_STOP
            else {
                "success": False,
                "message": "busy",
                "error": "busy",
                "data": {"prefix_cache": "busy"},
            }
        )
        schedulers.append(sched)

    def fake_bcast(
        msgs: list[IncomingMessage], rank: int, group: None, *, src: int
    ) -> list[IncomingMessage]:
        if rank == src:
            broadcast_batches.append(list(msgs))
        return broadcast_batches[-1]

    monkeypatch.setattr(scheduler_module, "broadcast_pyobj", fake_bcast)

    # Enqueue in OPPOSITE order on rank 0 vs rank 1:
    # Rank 0: profiler first, then cache preflight (op_id="op-check-1")
    # Rank 1: cache preflight (op_id="op-check-1") first, then profiler
    r0_prof_q: queue.Queue = queue.Queue(maxsize=1)
    r0_cache_q: queue.Queue = queue.Queue(maxsize=1)
    r1_cache_q: queue.Queue = queue.Queue(maxsize=1)
    r1_prof_q: queue.Queue = queue.Queue(maxsize=1)

    schedulers[0].admin_queue.put(
        (ADMIN_TORCH_PROFILER_STOP, {"run_id": "r1"}, r0_prof_q)
    )
    schedulers[0].admin_queue.put(
        (ADMIN_CHECK_FLUSH_CACHE, {"_admin_op_id": "op-check-1"}, r0_cache_q)
    )
    schedulers[1].admin_queue.put(
        (ADMIN_CHECK_FLUSH_CACHE, {"_admin_op_id": "op-check-1"}, r1_cache_q)
    )
    schedulers[1].admin_queue.put(
        (ADMIN_TORCH_PROFILER_STOP, {"run_id": "r1"}, r1_prof_q)
    )

    for sched in schedulers:
        assert sched.process_admin_requests() == 2
    for sched in schedulers:
        assert sched.recv_requests() == []

    # Follower cache preflight MUST receive busy, NEVER profiler's success=True!
    assert r0_prof_q.get_nowait()["data"] == {"kind": "profiler"}
    assert r1_prof_q.get_nowait()["data"] == {"kind": "profiler"}
    assert r0_cache_q.get_nowait()["success"] is False
    assert r1_cache_q.get_nowait()["success"] is False


def test_tp_zero_timeout_preserves_available_partial_receipts() -> None:
    q1: queue.Queue = queue.Queue()
    q2: queue.Queue = queue.Queue()
    q1.put(
        AdminResultMessage(
            AdminResult(
                op_id="op-tp3",
                stage="thinker",
                action=ADMIN_FLUSH_CACHE,
                success=True,
                message="ok",
                data={"prefix_cache": "flushed"},
                rank=1,
                role="follower",
            )
        )
    )
    fanout_tp3 = TPLeaderFanout(
        stage_name="thinker",
        follower_work_queues=[],
        follower_abort_queues=[],
        follower_admin_result_queues=[q1, q2],
    )
    stage_registry = StageCacheRegistry()
    with stage_cache_scope(stage_registry):
        leader_cache = StageOutputCache(name="leader_local")
    leader_cache.put("k", b"v")

    stage = Stage(
        name="thinker",
        role="leader",
        get_next=lambda request_id, output: None,
        gpu_id=None,
        endpoints={},
        control_plane=RecordingStageControlPlane(),
        relay=FakeRelay(),
        scheduler=FakeScheduler(),
        tp_fanout=fanout_tp3,
        stage_caches=stage_registry,
        process_cache_owner="thinker",
    )
    op = AdminOperation(op_id="op-tp3", action=ADMIN_FLUSH_CACHE, timeout_s=0.0)
    asyncio.run(stage.on_admin(AdminMessage(operation=op)))
    reply = stage.control_plane.completions.pop().result
    assert reply.success is False
    assert reply.data["tp_size"] == 3
    assert reply.data["timed_out"] is True
    assert reply.data["rank_results"][1]["success"] is True
    assert reply.data["rank_results"][2]["data"]["timed_out"] is True
    # Leader must NOT have cleared its local stage cache because follower rank 2 failed/timed out!
    assert leader_cache.get("k") == b"v"


def test_stage_busy_refuses_before_scheduler_mutation_and_deadline_guards_process_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process_caches = StageCacheRegistry()
    monkeypatch.setattr(runtime_mod, "PROCESS_STAGE_CACHES", process_caches)
    with stage_cache_scope(process_caches):
        proc_cache = StageOutputCache(name="proc_shared")
    proc_cache.put("k", b"proc")

    stage_registry = StageCacheRegistry()
    with stage_cache_scope(stage_registry):
        local_cache = StageOutputCache(name="stage_local")
    local_cache.put("k", b"local")

    scheduler_calls: list[str] = []

    class TrackingScheduler:
        tp_size = 1

        def admin(self, action: str, payload: dict[str, object]) -> dict[str, object]:
            scheduler_calls.append(action)
            return {
                "success": True,
                "message": "ok",
                "data": {"prefix_cache": "flushed"},
            }

    stage = Stage(
        name="thinker",
        role="single",
        get_next=lambda request_id, output: None,
        gpu_id=None,
        endpoints={},
        control_plane=RecordingStageControlPlane(),
        relay=FakeRelay(),
        scheduler=TrackingScheduler(),
        stage_caches=stage_registry,
        process_cache_owner="thinker",
    )
    stage.active_requests.add("req-in-flight")
    res = asyncio.run(
        stage.run_admin_operation(
            AdminOperation(op_id="op-stage-busy", action=ADMIN_FLUSH_CACHE)
        )
    )
    assert res.success is False
    assert scheduler_calls == []
    assert local_cache.get("k") == b"local"
    assert proc_cache.get("k") == b"proc"

    # When stage_caches consumes the rest of the deadline, PROCESS_STAGE_CACHES must NOT clear.
    stage.active_requests.clear()
    slow_registry = StageCacheRegistry()

    class SlowCache:
        def clear(self) -> bool:
            time.sleep(0.06)
            return True

        def cache_stats(self) -> dict[str, int | None]:
            return {
                "hits": None,
                "misses": None,
                "merged": None,
                "evictions": 0,
                "entries": 0,
                "bytes": 0,
            }

    slow_cache = SlowCache()
    slow_registry.register(slow_cache, name="slow_stage")
    stage.stage_caches = slow_registry
    deadline = time.monotonic() + 0.03
    res2 = asyncio.run(
        stage.run_admin_operation(
            AdminOperation(
                op_id="op-slow-stage",
                action=ADMIN_FLUSH_CACHE,
                payload={"_deadline": deadline},
            )
        )
    )
    assert res2.success is False
    assert res2.data["expired"] is True
    assert proc_cache.get("k") == b"proc"


def test_coordinator_deadline_bounds_blocked_send_expired_worker_and_cancel_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        # 1. Blocked send_admin times out within deadline and reopens admission gate.
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="stage_a",
        )
        send_blocker = asyncio.Event()

        class BlockingControlPlane(RecordingCoordinatorControlPlane):
            async def send_admin(self, stage_name, endpoint, msg) -> None:
                await send_blocker.wait()

        coordinator.control_plane = BlockingControlPlane()
        coordinator.running = True
        coordinator.register_stage("stage_a", "inproc://stage_a")
        with pytest.raises(AdminTimeoutError) as send_exc:
            await coordinator.admin(
                ADMIN_FLUSH_CACHE, timeout_s=0.05, include_api_process_caches=True
            )
        assert coordinator.flush_admission_open.is_set()
        by_stage = {r["stage"]: r for r in send_exc.value.response["results"]}
        assert by_stage["stage_a"]["data"]["timed_out"] is True
        assert by_stage["api_server"]["data"]["timed_out"] is True

        # 2. Explicit worker expired result maps to AdminTimeoutError (HTTP 504), not HTTP 400.
        cp = RecordingCoordinatorControlPlane()
        coordinator.control_plane = cp
        flush_task = asyncio.create_task(
            coordinator.admin(
                ADMIN_FLUSH_CACHE, timeout_s=2.0, include_api_process_caches=True
            )
        )

        async def wait_next_submit(owner_task: asyncio.Task[object]) -> None:
            for _ in range(500):
                if cp.submitted or owner_task.done():
                    return
                else:
                    await asyncio.sleep(0.005)
            raise TimeoutError("timed out waiting for admin dispatch")

        await wait_next_submit(flush_task)
        _, _, msg = cp.submitted.pop(0)
        coordinator.handle_admin_result(
            AdminResult(
                op_id=msg.operation.op_id,
                stage="stage_a",
                action=ADMIN_CHECK_FLUSH_CACHE,
                success=False,
                message="expired",
                error="expired",
                data={"prefix_cache": "expired", "expired": True},
            )
        )
        with pytest.raises(AdminTimeoutError) as exp_exc:
            await flush_task
        exp_by_stage = {r["stage"]: r for r in exp_exc.value.response["results"]}
        assert exp_by_stage["stage_a"]["data"]["expired"] is True
        assert exp_by_stage["api_server"]["data"]["skipped"] is True
        assert exp_by_stage["api_server"]["data"]["timed_out"] is True

        # 3. Cancelling during in-flight API cache clear keeps admission closed until clear exits.
        clear_entered = threading.Event()
        release_clear = threading.Event()
        slow_api_caches = StageCacheRegistry()

        class BlockingApiCache:
            def clear(self) -> bool:
                clear_entered.set()
                release_clear.wait(timeout=5.0)
                return True

            def cache_stats(self) -> dict[str, int | None]:
                return {
                    "hits": None,
                    "misses": None,
                    "merged": None,
                    "evictions": 0,
                    "entries": 0,
                    "bytes": 0,
                }

        blocking_api = BlockingApiCache()
        slow_api_caches.register(blocking_api, name="blocking_api")
        monkeypatch.setattr(
            "sglang_omni.pipeline.coordinator.PROCESS_STAGE_CACHES", slow_api_caches
        )
        cp.submitted.clear()
        flush_task2 = asyncio.create_task(
            coordinator.admin(
                ADMIN_FLUSH_CACHE, timeout_s=5.0, include_api_process_caches=True
            )
        )
        # Complete preflight + commit for stage_a
        for expected_action in (ADMIN_CHECK_FLUSH_CACHE, ADMIN_FLUSH_CACHE):
            await wait_next_submit(flush_task2)
            _, _, m = cp.submitted.pop(0)
            assert m.operation.action == expected_action
            coordinator.handle_admin_result(
                AdminResult(
                    op_id=m.operation.op_id,
                    stage="stage_a",
                    action=expected_action,
                    success=True,
                    message="ok",
                )
            )
        assert await asyncio.to_thread(clear_entered.wait, 5.0)
        flush_task2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await flush_task2
        # Gate MUST stay closed while BlockingApiCache.clear() is still executing!
        assert not coordinator.flush_admission_open.is_set()
        # A second flush arriving while the previous clear is draining must refuse upfront
        # without reopening the gate prematurely.
        overlap_resp = await coordinator.admin(
            ADMIN_FLUSH_CACHE, include_api_process_caches=True
        )
        assert overlap_resp["success"] is False
        assert (
            "api_cache_clear_in_progress"
            in overlap_resp["results"][0]["data"]["busy_reasons"]
        )
        assert not coordinator.flush_admission_open.is_set()
        release_clear.set()
        for _ in range(100):
            if coordinator.flush_admission_open.is_set():
                break
            await asyncio.sleep(0.01)
        assert coordinator.flush_admission_open.is_set()

        # 4. run_api_preparation() blocks flush even if the caller task is cancelled mid-thread.
        prep_entered = threading.Event()
        release_prep = threading.Event()

        def blocking_voice_prep() -> str:
            prep_entered.set()
            release_prep.wait(timeout=5.0)
            return "resolved"

        prep_task = asyncio.create_task(
            coordinator.run_api_preparation(blocking_voice_prep)
        )
        assert await asyncio.to_thread(prep_entered.wait, 5.0)
        prep_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await prep_task
        cp.submitted.clear()
        busy_resp = await coordinator.admin(
            ADMIN_FLUSH_CACHE, include_api_process_caches=True
        )
        assert busy_resp["success"] is False
        assert cp.submitted == []
        assert "api_preparations=1" in busy_resp["results"][0]["data"]["busy_reasons"]
        release_prep.set()
        for _ in range(100):
            if coordinator.pending_api_preparations == 0:
                break
            else:
                pass
            await asyncio.sleep(0.01)
        assert coordinator.pending_api_preparations == 0

    asyncio.run(run())


def test_round3_replica_targeting_gate_generation_and_submission_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.proto.admin import ADMIN_MODEL_INFO

    async def run() -> None:
        # 1. resolve_admin_stages() expands logical replica names, deduplicates, and rejects empty targets.
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="worker#0",
        )
        cp = RecordingCoordinatorControlPlane()
        coordinator.control_plane = cp
        coordinator.running = True
        with pytest.raises(ValueError, match="No stages registered"):
            await coordinator.admin(ADMIN_MODEL_INFO)
        coordinator.register_stage("worker#0", "inproc://worker0")
        coordinator.register_stage("worker#1", "inproc://worker1")
        coordinator.replica_topology = SimpleNamespace(
            instances=lambda name: (
                ["worker#0", "worker#1"] if name == "worker" else [name]
            )
        )
        task = asyncio.create_task(
            coordinator.admin(ADMIN_MODEL_INFO, stages=["worker", "worker#0"])
        )
        for _ in range(200):
            if len(cp.submitted) >= 2 or task.done():
                break
            else:
                await asyncio.sleep(0.005)
        assert [s for s, _, _ in cp.submitted] == ["worker#0", "worker#1"]
        for s_name, _, msg in list(cp.submitted):
            coordinator.handle_admin_result(
                AdminResult(
                    op_id=msg.operation.op_id,
                    stage=s_name,
                    action=ADMIN_MODEL_INFO,
                    success=True,
                    message="ok",
                )
            )
        resp = await task
        assert resp["success"] is True

        # 2. run_api_preparation() rolls back pending_api_preparations if executor submission raises.
        loop = asyncio.get_running_loop()
        orig_exec = loop.run_in_executor

        def broken_exec(*args: object, **kwargs: object) -> object:
            raise RuntimeError("executor closed")

        monkeypatch.setattr(loop, "run_in_executor", broken_exec)
        with pytest.raises(RuntimeError, match="executor closed"):
            await coordinator.run_api_preparation(lambda: "x")
        monkeypatch.setattr(loop, "run_in_executor", orig_exec)
        assert coordinator.pending_api_preparations == 0

        # 3. Late /model_info reply after deadline produces 504 with success=False (never success=True).
        cp.submitted.clear()
        import sglang_omni.pipeline.coordinator as coord_mod

        orig_coord_time = coord_mod.time
        clock = [100.0]
        monkeypatch.setattr(
            coord_mod, "time", SimpleNamespace(monotonic=lambda: clock[0])
        )
        t_late = asyncio.create_task(
            coordinator.admin(ADMIN_MODEL_INFO, stages=["worker#0"], timeout_s=1.0)
        )
        for _ in range(200):
            if cp.submitted or t_late.done():
                break
            else:
                await asyncio.sleep(0.005)
        s_name, _, msg = cp.submitted.pop(0)
        clock[0] = 105.0
        coordinator.handle_admin_result(
            AdminResult(
                op_id=msg.operation.op_id,
                stage=s_name,
                action=ADMIN_MODEL_INFO,
                success=True,
                message="ok",
            )
        )
        with pytest.raises(AdminTimeoutError) as late_exc:
            await t_late
        assert late_exc.value.response["success"] is False
        monkeypatch.setattr(coord_mod, "time", orig_coord_time)

        # 4. Cancelling during worker commit keeps admission closed until worker reply arrives.
        cp.submitted.clear()
        t_commit_cancel = asyncio.create_task(
            coordinator.admin(
                ADMIN_FLUSH_CACHE,
                stages=["worker#0"],
                timeout_s=5.0,
                include_api_process_caches=True,
            )
        )
        for _ in range(200):
            if cp.submitted or t_commit_cancel.done():
                break
            else:
                await asyncio.sleep(0.005)
        s_name, _, pre_msg = cp.submitted.pop(0)
        assert pre_msg.operation.action == ADMIN_CHECK_FLUSH_CACHE
        coordinator.handle_admin_result(
            AdminResult(
                op_id=pre_msg.operation.op_id,
                stage=s_name,
                action=ADMIN_CHECK_FLUSH_CACHE,
                success=True,
                message="ok",
            )
        )
        for _ in range(200):
            if cp.submitted or t_commit_cancel.done():
                break
            else:
                await asyncio.sleep(0.005)
        s_name, _, com_msg = cp.submitted.pop(0)
        assert com_msg.operation.action == ADMIN_FLUSH_CACHE
        t_commit_cancel.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_commit_cancel
        assert not coordinator.flush_admission_open.is_set()
        coordinator.handle_admin_result(
            AdminResult(
                op_id=com_msg.operation.op_id,
                stage=s_name,
                action=ADMIN_FLUSH_CACHE,
                success=False,
                message="TP follower results timed out",
                data={"timed_out": True, "tp_size": 2},
            )
        )
        await asyncio.sleep(0)
        assert not coordinator.flush_admission_open.is_set()
        coordinator.handle_admin_result(
            AdminResult(
                op_id=com_msg.operation.op_id,
                stage=s_name,
                action=ADMIN_FLUSH_CACHE,
                success=True,
                message="ok",
            )
        )
        await asyncio.sleep(0)
        assert coordinator.flush_admission_open.is_set()

        # 5. API cache clear raising exception returns worker receipts (not unhandled 500).
        bad_api_caches = StageCacheRegistry()

        class ExplodingCache:
            def clear(self) -> bool:
                raise RuntimeError("api clear boom")

            def cache_stats(self) -> dict[str, int | None]:
                return {
                    "hits": None,
                    "misses": None,
                    "merged": None,
                    "evictions": 0,
                    "entries": 0,
                    "bytes": 0,
                }

        exploding_ref = ExplodingCache()
        bad_api_caches.register(exploding_ref, name="exploding_api")
        monkeypatch.setattr(
            "sglang_omni.pipeline.coordinator.PROCESS_STAGE_CACHES", bad_api_caches
        )
        cp.submitted.clear()
        t_boom = asyncio.create_task(
            coordinator.admin(
                ADMIN_FLUSH_CACHE,
                stages=["worker#0"],
                timeout_s=5.0,
                include_api_process_caches=True,
            )
        )
        for expected_act in (ADMIN_CHECK_FLUSH_CACHE, ADMIN_FLUSH_CACHE):
            for _ in range(200):
                if cp.submitted or t_boom.done():
                    break
                else:
                    await asyncio.sleep(0.005)
            s_name, _, m = cp.submitted.pop(0)
            assert m.operation.action == expected_act
            coordinator.handle_admin_result(
                AdminResult(
                    op_id=m.operation.op_id,
                    stage=s_name,
                    action=expected_act,
                    success=True,
                    message="ok",
                )
            )
        boom_resp = await t_boom
        assert boom_resp["success"] is False
        by_st = {r["stage"]: r for r in boom_resp["results"]}
        assert by_st["worker#0"]["success"] is True
        assert by_st["api_server"]["success"] is False
        assert "api clear boom" in str(by_st["api_server"]["error"])
        assert by_st["api_server"]["data"].get("skipped") is not True
        del exploding_ref

    asyncio.run(run())


def test_round3_stage_output_cache_rechecks_cancel_under_lock_and_tp_waiters_do_not_leak() -> (
    None
):
    # 1. StageOutputCache.clear_before_deadline rechecks cancel_event under lock before mutating.
    cache = StageOutputCache(name="locked_cache")
    cache.put("k", b"payload")
    cancel_ev = threading.Event()
    entered = threading.Event()
    result_holder: list[tuple[bool, bool]] = []

    def run_clear() -> None:
        entered.set()
        result_holder.append(cache.clear_before_deadline(cancel_event=cancel_ev))

    with cache.lock:
        th = threading.Thread(target=run_clear)
        th.start()
        assert entered.wait(2.0)
        time.sleep(0.02)
        cancel_ev.set()
    th.join(timeout=2.0)
    assert result_holder == [(True, True)]
    assert cache.get("k") == b"payload"

    # 2. 1,024 timed-out TP keyed waiters with no peer broadcast leave 0 leaked waiters.
    sched = object.__new__(scheduler_module.OmniScheduler)
    sched.tp_size = 2
    sched.is_entry_rank = False
    sched.admin_queue = queue.Queue()
    sched.tp_admin_waiters = deque()
    sched.tp_admin_results = deque()
    for i in range(1024):
        res = sched.enqueue_admin(
            ADMIN_FLUSH_CACHE,
            {"_admin_op_id": f"to-{i}", "_admin_timeout_s": 0.0},
        )
        assert res["success"] is False
    sched.process_admin_requests()
    assert len(sched.tp_keyed_admin_waiters) == 0


def test_flush_preflight_refuses_work_still_running_after_abort() -> None:
    stage_registry = StageCacheRegistry()
    with stage_cache_scope(stage_registry):
        cache = StageOutputCache(name="reference_waveform")
    started = threading.Event()
    proceed = threading.Event()

    def process_reference(payload: bytes) -> bytes:
        started.set()
        assert proceed.wait(timeout=5)
        cache.put("reference", payload)
        return payload

    scheduler = ThreadedSimpleScheduler(process_reference, max_concurrency=1)
    stage = Stage(
        name="preprocessing",
        role="single",
        get_next=lambda request_id, output: None,
        gpu_id=None,
        endpoints={},
        control_plane=RecordingStageControlPlane(),
        relay=FakeRelay(),
        scheduler=scheduler,
        stage_caches=stage_registry,
    )
    scheduler_thread = threading.Thread(target=scheduler.start)
    scheduler_thread.start()
    try:
        stage.active_requests.add("cancelled")
        scheduler.enqueue(
            IncomingMessage(
                request_id="cancelled", type="new_request", data=b"reference audio"
            )
        )
        assert started.wait(timeout=5)
        stage.on_abort("cancelled")
        preflight = asyncio.run(
            stage.run_admin_operation(
                AdminOperation(op_id="busy", action=ADMIN_CHECK_FLUSH_CACHE)
            )
        )
        assert not preflight.success
        assert "scheduler" in preflight.message
    finally:
        proceed.set()
        scheduler.stop()
        scheduler_thread.join(timeout=5)
        assert not scheduler_thread.is_alive()
        assert scheduler.executor is not None
        scheduler.executor.shutdown()

    assert cache.get("reference") == b"reference audio"
    cleared = asyncio.run(
        stage.run_admin_operation(
            AdminOperation(op_id="idle", action=ADMIN_FLUSH_CACHE)
        )
    )
    assert cleared.success
    assert cache.get("reference") is None


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_flush_preflight_refuses_simple_scheduler_work_after_abort(
    max_concurrency: int,
) -> None:
    stage_registry = StageCacheRegistry()
    with stage_cache_scope(stage_registry):
        cache = StageOutputCache(name="encoder_outputs")
    started = threading.Event()
    proceed = threading.Event()
    called: list[bytes] = []

    def encode_payload(payload: bytes) -> bytes:
        called.append(payload)
        started.set()
        assert proceed.wait(timeout=5)
        cache.put("item", payload)
        return payload

    scheduler: SimpleScheduler[bytes, bytes] = SimpleScheduler(
        encode_payload, max_concurrency=max_concurrency
    )
    stage = Stage(
        name="image_encoder",
        role="single",
        get_next=lambda request_id, output: None,
        gpu_id=None,
        endpoints={},
        control_plane=RecordingStageControlPlane(),
        relay=FakeRelay(),
        scheduler=scheduler,
        stage_caches=stage_registry,
    )
    scheduler.abort("already-aborted")
    scheduler.enqueue(
        IncomingMessage(request_id="already-aborted", type="new_request", data=b"skip")
    )
    stage.active_requests.add("cancelled")
    scheduler.enqueue(
        IncomingMessage(request_id="cancelled", type="new_request", data=b"encoded")
    )
    scheduler_thread = threading.Thread(target=scheduler.start)
    scheduler_thread.start()
    try:
        assert started.wait(timeout=5)
        stage.on_abort("cancelled")
        preflight = asyncio.run(
            stage.run_admin_operation(
                AdminOperation(op_id="busy", action=ADMIN_CHECK_FLUSH_CACHE)
            )
        )
        assert not preflight.success
        assert "scheduler" in preflight.message
        proceed.set()
        deadline = time.monotonic() + 5.0
        while scheduler.has_pending_cache_writes() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not scheduler.has_pending_cache_writes()
    finally:
        proceed.set()
        scheduler.stop()
        scheduler_thread.join(timeout=5)
        assert not scheduler_thread.is_alive()

    assert called == [b"encoded"]
    assert cache.get("item") == b"encoded"
    cleared = asyncio.run(
        stage.run_admin_operation(
            AdminOperation(op_id="idle", action=ADMIN_FLUSH_CACHE)
        )
    )
    assert cleared.success
    assert cache.get("item") is None


def test_flush_preflight_refuses_simple_scheduler_batch_after_abort() -> None:
    stage_registry = StageCacheRegistry()
    with stage_cache_scope(stage_registry):
        cache = StageOutputCache(name="encoder_outputs")
    started = threading.Event()
    proceed = threading.Event()
    batch_sizes: list[int] = []

    def encode_batch(payloads: list[tuple[str, bytes]]) -> list[bytes]:
        batch_sizes.append(len(payloads))
        started.set()
        assert proceed.wait(timeout=5)
        for key, data in payloads:
            cache.put(key, data)
        return [item[1] for item in payloads]

    scheduler: SimpleScheduler[tuple[str, bytes], bytes] = SimpleScheduler(
        lambda payload: payload[1],
        batch_compute_fn=encode_batch,
        max_batch_size=2,
        max_batch_wait_ms=200,
    )
    stage = Stage(
        name="audio_encoder",
        role="single",
        get_next=lambda request_id, output: None,
        gpu_id=None,
        endpoints={},
        control_plane=RecordingStageControlPlane(),
        relay=FakeRelay(),
        scheduler=scheduler,
        stage_caches=stage_registry,
    )
    for req_id, payload in (("r1", ("k1", b"v1")), ("r2", ("k2", b"v2"))):
        stage.active_requests.add(req_id)
        scheduler.enqueue(
            IncomingMessage(request_id=req_id, type="new_request", data=payload)
        )
    scheduler_thread = threading.Thread(target=scheduler.start)
    scheduler_thread.start()
    try:
        assert started.wait(timeout=5)
        stage.on_abort("r1")
        stage.on_abort("r2")
        preflight = asyncio.run(
            stage.run_admin_operation(
                AdminOperation(op_id="busy-batch", action=ADMIN_CHECK_FLUSH_CACHE)
            )
        )
        assert not preflight.success
        assert "scheduler" in preflight.message
        proceed.set()
        deadline = time.monotonic() + 5.0
        while scheduler.has_pending_cache_writes() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not scheduler.has_pending_cache_writes()
    finally:
        proceed.set()
        scheduler.stop()
        scheduler_thread.join(timeout=5)
        assert not scheduler_thread.is_alive()

    assert batch_sizes == [2]
    assert cache.get("k1") == b"v1"
    assert cache.get("k2") == b"v2"
    cleared = asyncio.run(
        stage.run_admin_operation(
            AdminOperation(op_id="idle-batch", action=ADMIN_FLUSH_CACHE)
        )
    )
    assert cleared.success
    assert cache.get("k1") is None
    assert cache.get("k2") is None


@pytest.mark.parametrize("action", [ADMIN_FLUSH_CACHE, ADMIN_CACHE_STATS])
def test_cache_admin_budget_includes_waiting_for_the_admin_lock(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete", "inproc://abort", entry_stage="worker"
        )
        coordinator.running = True
        coordinator.register_stage("worker", "inproc://worker")
        clock_seconds = 1_000.0
        monkeypatch.setattr(
            coordinator_module, "time", SimpleNamespace(monotonic=lambda: clock_seconds)
        )

        class AnsweringControlPlane(RecordingCoordinatorControlPlane):
            async def send_admin(
                self, stage_name: str, endpoint: str, message: AdminMessage
            ) -> None:
                await super().send_admin(stage_name, endpoint, message)
                coordinator.handle_admin_result(
                    AdminResult(
                        op_id=message.operation.op_id,
                        stage=stage_name,
                        action=message.operation.action,
                        success=True,
                        message="ok",
                    )
                )

        control_plane = AnsweringControlPlane()
        coordinator.control_plane = control_plane
        async with coordinator.admin_lock:
            request = asyncio.create_task(coordinator.admin(action, timeout_s=60))
            await asyncio.sleep(0)
            assert not control_plane.submitted
            clock_seconds += 61
        with pytest.raises(AdminTimeoutError) as expired:
            await request
        assert expired.value.response["results"][0]["data"]["timed_out"] is True
        assert not control_plane.submitted
        assert coordinator.flush_admission_open.is_set()
        async with coordinator.admin_lock:
            with pytest.raises(AdminTimeoutError):
                await asyncio.wait_for(
                    coordinator.admin(action, timeout_s=0.0), timeout=1.0
                )
            assert coordinator.admin_lock.locked()
            assert not control_plane.submitted

    asyncio.run(run())


def test_minicpm_reference_cache_checks_deadline_after_acquiring_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock_seconds = 1_000.0
    deadline = clock_seconds + 1

    class LockAcquiredAfterDeadline:
        def __enter__(self) -> None:
            nonlocal clock_seconds
            clock_seconds = deadline + 1

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_value: BaseException | None,
            traceback: TracebackType | None,
        ) -> None:
            pass

    clock = SimpleNamespace(monotonic=lambda: clock_seconds)
    monkeypatch.setattr(stage_cache_module, "time", clock)
    monkeypatch.setattr(minicpm_native_stages, "time", clock, raising=False)
    perception = minicpm_native_stages.PerceptionHooks.__new__(
        minicpm_native_stages.PerceptionHooks
    )
    perception.reference_cache_lock = LockAcquiredAfterDeadline()
    reference = torch.zeros(1)
    perception.reference_embeds_cache = OrderedDict(reference=reference)
    registry = StageCacheRegistry()
    registry.register(perception, name="reference_embeds")

    assert registry.clear_before_deadline(deadline) == ([], True)
    assert perception.reference_embeds_cache["reference"] is reference
    assert registry.clear_before_deadline(deadline + 2) == ([], False)
    assert not perception.reference_embeds_cache
