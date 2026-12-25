# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import os
import queue
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler_components.deferred_responses import (
    DeferredResponses,
)
from sglang.srt.managers.scheduler_components.gc_freezer import GCFreezer
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
)
from sglang.srt.managers.scheduler_components.metrics_reporter import PrefillStats
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_components.state_check import CheckPhase
from sglang.srt.observability.metrics_collector import QueueCount
from sglang.srt.runtime_context import get_context

from sglang_omni.comm import stage_io
from sglang_omni.pipeline import coordinator as coordinator_module
from sglang_omni.pipeline.control_plane import deserialize_message, serialize_message
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.pipeline.local_dispatch import LocalStageDispatcher, LocalStreamChunk
from sglang_omni.pipeline.stage import runtime as runtime_mod
from sglang_omni.pipeline.stage.runtime import Stage
from sglang_omni.pipeline.stage.stream_queue import StreamQueue
from sglang_omni.pipeline.tp_control import TPLeaderFanout
from sglang_omni.proto import (
    AdminMessage,
    AdminOperation,
    AdminResult,
    AdminResultMessage,
    CompleteMessage,
    DataAckMessage,
    ProfilerStartMessage,
    ProfilerStopMessage,
    parse_message,
)
from sglang_omni.proto.admin import (
    ADMIN_CACHE_STATS,
    ADMIN_FLUSH_CACHE,
    AdminTimeoutError,
)
from sglang_omni.proto.messages import (
    DataReadyMessage,
    StreamChunkBatchMessage,
    SubmitMessage,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling import omni_scheduler as scheduler_module
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.scheduling.stage_cache import (
    StageCacheRegistry,
    StageOutputCache,
    stage_cache_scope,
)
from sglang_omni.scheduling.streaming_detokenizer import StreamingDetokenizeScheduler
from sglang_omni.scheduling.threaded_simple_scheduler import ThreadedSimpleScheduler
from sglang_omni.scheduling.types import DeferredAdmission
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
    scheduler.tp_size = 1
    scheduler.model_worker = SimpleNamespace(
        update_weights_from_disk=lambda payload: update_calls.append(payload)
        or (True, "ok")
    )
    scheduler.admin_lock = threading.Lock()
    scheduler.pause_state = PauseState()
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
    assert scheduler.pause_state.paused is False
    assert result["data"]["engine_paused"] is False
    assert update_calls == []


@pytest.mark.parametrize("retracted", [False, True])
@pytest.mark.parametrize("entry", [True, False])
def test_weight_update_waits_for_entry_rank_alignment(
    entry: bool, retracted: bool
) -> None:
    scheduler = build_bare_omni_cache_scheduler(tp_size=2, is_entry_rank=entry)
    scheduler.admin_lock = threading.Lock()
    scheduler.pause_state = PauseState()
    if retracted:
        scheduler.pause_state.pause()
        scheduler.last_pause_mode = "retract"
    else:
        scheduler.last_pause_mode = None
    scheduler.model_worker = mock.Mock()
    scheduler.model_worker.update_weights_from_disk.return_value = (True, "swapped")
    scheduler.prompt_cache_epoch = 0
    scheduler.resolve_pending_async = lambda: None
    scheduler.running_batch = scheduler.cur_batch = scheduler.last_batch = None
    del scheduler.active_request_ids
    if entry:
        scheduler.pending_results = {
            "alignment": scheduler_module.PendingResult("alignment", 8, False)
        }
    else:
        pass
    local = ["alignment"] if entry else []
    assert scheduler.active_request_ids() == local
    scheduler.tp_all_gather_objects = mock.Mock(return_value=[["alignment"], []])

    result = scheduler.admin_update_weights_from_disk({"model_path": "/tmp/new-model"})

    scheduler.tp_all_gather_objects.assert_called_once_with(local)
    assert not result["success"]
    assert result["data"]["active_request_ids"] == ["alignment"]
    assert scheduler.pause_state.paused is retracted
    scheduler.model_worker.update_weights_from_disk.assert_not_called()
    if entry and retracted:
        scheduler.pending_results["alignment"].cancel()
        scheduler.tp_all_gather_objects.return_value = [[], []]
        assert scheduler.weight_update_blockers(True) == []
        scheduler.tp_all_gather_objects.assert_called_with([])
    else:
        pass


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
    scheduler.tp_size = 1
    scheduler.model_worker = SimpleNamespace(**{worker_method: update_weights})
    scheduler.admin_lock = threading.Lock()
    scheduler.pause_state = PauseState()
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
    scheduler.tp_size = 1
    scheduler.model_worker = SimpleNamespace(
        update_weights_from_disk=lambda _: (True, "swapped")
    )
    scheduler.admin_lock = threading.Lock()
    scheduler.request_admission_lock = threading.RLock()
    scheduler.pause_state = PauseState()
    scheduler.pause_state.pause()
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
    scheduler.tp_size = 1
    scheduler.model_worker = SimpleNamespace(
        update_weights_from_tensor=update_weights_from_tensor
    )
    scheduler.admin_lock = threading.Lock()
    scheduler.pause_state = PauseState()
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

    assert scheduler.pause_state.paused is True
    assert scheduler.prompt_cache_epoch == 0


def test_omni_scheduler_flush_cache_has_upstream_idle_compat_fields() -> None:

    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    class EmptyBatch:
        reqs: list = []

        def is_empty(self) -> bool:
            return True

    reset_calls: list[str] = []
    scheduler = object.__new__(OmniScheduler)
    scheduler.device = "cuda"
    scheduler.session_adapter = None
    scheduler.tree_cache = SimpleNamespace(reset=lambda: reset_calls.append("tree"))
    OmniScheduler.init_upstream_compat_flags(
        scheduler,
        SimpleNamespace(
            enable_hisparse=False,
            enable_priority_scheduling=False,
            disable_priority_preemption=False,
        ),
    )
    scheduler.running_batch = EmptyBatch()
    scheduler.running_reqs = KeyedReqList(ListKind.DECODING)
    scheduler.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
    scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    scheduler.disagg_prefill_bootstrap_queue = None
    scheduler.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
    scheduler.disagg_decode_prealloc_queue = None
    scheduler.disagg_decode_transfer_queue = None
    scheduler.dllm_config = None
    scheduler.decode_offload_manager = None
    scheduler.last_batch = None
    scheduler.cur_batch = None
    scheduler.enable_overlap = False
    scheduler.pp_size = 1
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.deferred_responses = DeferredResponses(
        disaggregation_mode=DisaggregationMode.NULL,
        output_streamer=mock.Mock(),
        request_retirer=mock.Mock(),
        send_abort=mock.Mock(),
    )
    scheduler.grammar_manager = SimpleNamespace(
        grammar_queue=[], clear=lambda: reset_calls.append("grammar")
    )
    scheduler.disaggregation_mode = None
    scheduler.enable_hierarchical_cache = False
    scheduler.enable_lmcache = False
    scheduler.enable_unified_cache_external_linker = False
    scheduler.pause_state = PauseState()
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
    scheduler.invariant_checker = mock.Mock(spec=SchedulerInvariantChecker)
    scheduler.gc_freezer = GCFreezer(freeze_on_idle_secs=0)

    with get_context().override_server_args():
        assert OmniScheduler.flush_cache_after_update(scheduler) is True
    scheduler.invariant_checker.run.assert_called_once_with(CheckPhase.FLUSH)
    assert scheduler.device_module is not None
    assert reset_calls == [
        "tree",
        "req_pool",
        "kv_pool",
        "aux_cache",
        "grammar",
        "metrics",
    ]


def test_omni_scheduler_abort_pause_ends_each_dropped_request() -> None:
    from sglang_omni.admission import AdminDroppedRequestError
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    aborted: list[str] = []
    scheduler = object.__new__(OmniScheduler)
    scheduler.admin_lock = threading.Lock()
    scheduler.request_admission_lock = threading.RLock()
    scheduler.pause_state = PauseState()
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
    scheduler.pause_state = PauseState()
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
    scheduler.tp_size = 1
    scheduler.model_worker = SimpleNamespace(
        update_weights_from_distributed=update_weights_from_distributed
    )
    scheduler.admin_lock = threading.Lock()
    scheduler.pause_state = PauseState()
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
    assert scheduler.pause_state.paused is True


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
    scheduler.pause_state = PauseState()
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


@pytest.mark.parametrize(
    "invalid_template",
    [
        "/tmp/t_{pid}",
        "/tmp/t_{",
        "/tmp/t_{}",
        "/tmp/t_{run_id.__class__}",
    ],
)
@pytest.mark.parametrize(
    ("scheduler_thread", "owner", "process_has_owner"),
    [(False, False, False), (True, True, True)],
)
def test_invalid_trace_path_template_does_not_kill_the_stage(
    invalid_template: str,
    scheduler_thread: bool,
    owner: bool,
    process_has_owner: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A malformed trace_path_template must skip torch profiling with a warning instead of crashing the stage process, while still starting the event recorder."""
    monkeypatch.setenv(
        "SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", "1" if scheduler_thread else "0"
    )
    direct_calls: list[tuple] = []
    patch_direct_torch_profiler(monkeypatch, direct_calls)
    recorder = mock.Mock()
    monkeypatch.setattr(runtime_mod, "_get_recorder", lambda: recorder)

    scheduler = ProfilerControlScheduler()
    stage = profiler_stage(
        scheduler, name="tts_engine", owner=owner, process_has_owner=process_has_owner
    )

    with caplog.at_level("WARNING", logger=runtime_mod.__name__):
        profile_start(
            stage,
            ProfilerStartMessage(
                run_id="run-1",
                trace_path_template=invalid_template,
                event_dir="/tmp/events",
                enable_torch=True,
            ),
        )

    assert direct_calls == []
    assert scheduler.profiler_calls == []
    recorder.start.assert_called_once_with(
        run_id="run-1",
        event_dir="/tmp/events",
        stage="tts_engine",
        event_buffer_capacity=None,
        mode="performance",
        sampling_unit=None,
        sample_rate=None,
        max_event_file_bytes=None,
    )
    assert any(
        "Stage tts_engine failed to start torch profiler" in record.getMessage()
        for record in caplog.records
    )


def test_direct_torch_profiler_start_failure_does_not_kill_the_stage(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A direct TorchProfiler.start exception must log and skip instead of crashing the stage process, matching the event-recorder branch."""
    monkeypatch.delenv("SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", raising=False)

    def failing_start(
        cls: type[runtime_mod.TorchProfiler],
        template: str,
        run_id: str | None = None,
    ) -> str:
        raise RuntimeError("kineto unavailable")

    monkeypatch.setattr(
        runtime_mod.TorchProfiler,
        "start",
        classmethod(failing_start),
    )
    recorder = mock.Mock()
    monkeypatch.setattr(runtime_mod, "_get_recorder", lambda: recorder)

    scheduler = ProfilerControlScheduler()
    stage = profiler_stage(
        scheduler, name="vocoder", owner=False, process_has_owner=False
    )

    with caplog.at_level("WARNING", logger=runtime_mod.__name__):
        profile_start(
            stage,
            ProfilerStartMessage(
                run_id="run-1",
                trace_path_template="/tmp/{stage}/trace",
                event_dir="/tmp/events",
                enable_torch=True,
            ),
        )

    recorder.start.assert_called_once_with(
        run_id="run-1",
        event_dir="/tmp/events",
        stage="vocoder",
        event_buffer_capacity=None,
        mode="performance",
        sampling_unit=None,
        sample_rate=None,
        max_event_file_bytes=None,
    )
    assert any(
        "Stage vocoder failed to start torch profiler" in record.getMessage()
        for record in caplog.records
    )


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


@pytest.mark.parametrize(
    ("scheduler_thread", "owner", "process_has_owner"),
    [(False, False, False), (True, True, True), (True, False, True)],
)
def test_runtime_registers_recorder_without_starting_torch(
    monkeypatch: pytest.MonkeyPatch,
    scheduler_thread: bool,
    owner: bool,
    process_has_owner: bool,
) -> None:
    monkeypatch.setenv(
        "SGLANG_TORCH_PROFILER_SCHEDULER_THREAD", "1" if scheduler_thread else "0"
    )
    direct_calls: list[tuple] = []
    patch_direct_torch_profiler(monkeypatch, direct_calls)
    recorder = mock.Mock()
    recorder.is_active.return_value = True
    recorder.active_run_id.return_value = "run-1"
    monkeypatch.setattr(runtime_mod, "_get_recorder", lambda: recorder)
    scheduler = ProfilerControlScheduler()
    stage = profiler_stage(
        scheduler, name="tts_engine", owner=owner, process_has_owner=process_has_owner
    )

    profile_start(
        stage,
        ProfilerStartMessage(
            run_id="run-1",
            trace_path_template="/tmp/{stage}/trace",
            event_dir="/tmp/events",
            enable_torch=True,
            event_buffer_capacity=23,
            mode="runtime",
            sampling_unit="session",
            sample_rate=0.5,
            max_event_file_bytes=4096,
        ),
    )
    recorder.start.assert_called_once_with(
        run_id="run-1",
        event_dir="/tmp/events",
        stage="tts_engine",
        event_buffer_capacity=23,
        mode="runtime",
        sampling_unit="session",
        sample_rate=0.5,
        max_event_file_bytes=4096,
    )
    assert direct_calls == []
    assert scheduler.profiler_calls == []
    profile_stop(stage, ProfilerStopMessage(run_id="other"))
    recorder.release_stage.assert_not_called()
    profile_stop(stage, ProfilerStopMessage(run_id="run-1"))
    profile_stop(stage, ProfilerStopMessage())
    assert recorder.release_stage.call_args_list == [mock.call("tts_engine")] * 2
    assert direct_calls == []
    if scheduler_thread and owner:
        assert scheduler.profiler_calls == [
            ("stop", "other"),
            ("stop", "run-1"),
            ("stop", None),
        ]
    else:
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
    """Dropping a late stop would leave the profiler recording, so unlike a
    start, a stop past its deadline must still run."""
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    scheduler = OmniScheduler.__new__(OmniScheduler)
    scheduler.tp_size = 1
    stopped: list[str | None] = []

    class RecordingTorchProfiler:
        @staticmethod
        def stop(run_id: str | None = None) -> None:
            stopped.append(run_id)

    with mock.patch.object(scheduler_module, "TorchProfiler", RecordingTorchProfiler):
        response = scheduler.run_admin_action(
            "torch_profiler_stop",
            {"run_id": "run-1", "_deadline": time.monotonic() - 1.0},
        )

    assert response["success"] is True
    assert stopped == ["run-1"]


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


def build_bare_omni_cache_scheduler(
    *,
    tp_size: int = 1,
    is_entry_rank: bool = True,
    idle: bool = True,
    reset_fn: object | None = None,
) -> scheduler_module.OmniScheduler[object]:
    scheduler = object.__new__(scheduler_module.OmniScheduler)
    scheduler.tp_size = tp_size
    scheduler.is_entry_rank = is_entry_rank
    scheduler.tp_cpu_group = None
    scheduler.enable_overlap = False
    scheduler.running = True
    scheduler.scheduler_thread_id = threading.get_ident()
    scheduler.admin_queue = queue.Queue()
    scheduler.tp_admin_waiters = deque()
    scheduler.tp_admin_results = deque()
    scheduler.stage_busy_check = None
    scheduler.session_bridge = None
    scheduler.async_pending = None
    scheduler.previous_pending_decode = None
    scheduler.request_admission_lock = threading.Lock()
    scheduler.pending_request_builds = {}
    scheduler.aborted_build_futures = {}
    scheduler.aborted_completion_futures = {}
    scheduler.early_request_builds = False
    scheduler.early_request_build_futures = {}
    scheduler.early_request_build_declined_ids = set()
    scheduler.pending_request_admissions = {}
    scheduler.backlogged_request_build_payloads = deque()
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.pending_stream_ingress = {}
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.aborted_request_id_limit = 10000
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.result_queue = deque()
    scheduler.inbox = queue.Queue()
    scheduler.active_request_ids = lambda: []  # type: ignore[method-assign]
    scheduler.is_fully_idle = lambda: idle  # type: ignore[method-assign]
    scheduler.flush_cache = (  # type: ignore[method-assign]
        reset_fn if reset_fn is not None else (lambda empty_cache=False: idle)
    )
    return scheduler


def test_prefix_cache_stats_accumulate_reported_prefills_across_flush() -> None:
    scheduler = build_bare_omni_cache_scheduler()
    reporter = object.__new__(scheduler_module.OmniSchedulerMetricsReporter)
    reporter.is_stats_logging_rank = False
    reporter.current_scheduler_metrics_enabled = False
    reporter.prefix_cache_new_tokens = 0
    reporter.prefix_cache_cached_tokens = 0
    scheduler.metrics_reporter = reporter

    def stats() -> dict[str, int | float | None]:
        return scheduler.run_admin_action(ADMIN_CACHE_STATS)["data"]["prefix_cache"]

    assert stats() == {"new_tokens": 0, "cached_tokens": 0, "cached_share": None}
    with mock.patch.object(
        scheduler_module.SchedulerMetricsReporter, "report_prefill_stats"
    ):
        reporter.report_prefill_stats(
            batch=None,
            prefill_stats=PrefillStats(
                log_input_tokens=60,
                log_hit_tokens=40,
                log_replay_tokens=0,
                new_token_ratio=0.6,
                num_running_reqs=QueueCount(),
                num_new_seqs=1,
            ),
            can_run_cuda_graph=False,
        )
    assert stats() == {"new_tokens": 60, "cached_tokens": 40, "cached_share": 0.4}
    assert scheduler.run_admin_action(ADMIN_FLUSH_CACHE)["success"] is True
    assert stats() == {"new_tokens": 60, "cached_tokens": 40, "cached_share": 0.4}


def test_coordinator_upfront_busy_refusal_sends_zero_stage_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        api_registry = StageCacheRegistry()
        monkeypatch.setattr(coordinator_module, "PROCESS_STAGE_CACHES", api_registry)
        cleared = False

        class BusyCache:
            def __init__(self, busy: bool) -> None:
                self.busy = busy

            def can_clear(self) -> bool:
                return not self.busy

            def clear(self) -> bool:
                nonlocal cleared
                cleared = True
                return not self.busy

            def cache_stats(self) -> dict[str, int | None]:
                return {
                    "hits": None,
                    "misses": None,
                    "merged": None,
                    "evictions": None,
                    "entries": 1,
                    "bytes": None,
                }

        api_cache = BusyCache(busy=False)
        api_registry.register(api_cache, "speaker_artifacts")

        control_plane = RecordingCoordinatorControlPlane()
        coordinator = Coordinator(
            "inproc://complete", "inproc://abort", entry_stage="worker"
        )
        coordinator.control_plane = control_plane
        coordinator.register_stage("worker", "inproc://worker")
        coordinator.running = True

        coordinator.requests["r1"] = SimpleNamespace()  # type: ignore[assignment]
        resp = await coordinator.admin(
            ADMIN_FLUSH_CACHE, include_api_process_caches=True
        )
        assert not resp["success"]
        assert control_plane.submitted == []
        assert not cleared
        assert resp["results"][-1]["stage"] == "api_server"
        assert resp["results"][-1]["data"]["skipped"] is True
        coordinator.requests.pop("r1")

        api_cache.busy = True
        resp_api = await coordinator.admin(
            ADMIN_FLUSH_CACHE, include_api_process_caches=True
        )
        assert not resp_api["success"]
        assert control_plane.submitted == []
        assert resp_api["results"][0]["data"]["busy_process_caches"] == [
            "speaker_artifacts:1"
        ]

    asyncio.run(run())


def test_single_round_flush_reports_per_stage_receipts_and_skips_api_on_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        proc_registry = StageCacheRegistry()
        monkeypatch.setattr(coordinator_module, "PROCESS_STAGE_CACHES", proc_registry)
        monkeypatch.setattr(runtime_mod, "PROCESS_STAGE_CACHES", proc_registry)
        with stage_cache_scope(proc_registry):
            api_cache = StageOutputCache(name="speaker_artifacts")
        api_cache.put("v1", b"voice")

        enc_reg = StageCacheRegistry()
        with stage_cache_scope(enc_reg):
            enc_cache = StageOutputCache(name="encoder_outputs")
        enc_cache.put("img", b"bytes")

        ar_reg = StageCacheRegistry()
        with stage_cache_scope(ar_reg):
            ar_cache = StageOutputCache(name="ar_aux")
        ar_cache.put("k", b"v")

        ar_flushed = False

        class ToggleArScheduler(FakeScheduler):
            def __init__(self) -> None:
                super().__init__()
                self.busy = True
                self.tp_size = 1

            def admin(
                self, action: str, payload: dict[str, object]
            ) -> dict[str, object]:
                nonlocal ar_flushed
                if action == ADMIN_CACHE_STATS:
                    return {
                        "success": True,
                        "message": "ok",
                        "data": {
                            "prefix_cache": {
                                "new_tokens": 10,
                                "cached_tokens": 5,
                                "cached_share": 0.5,
                            }
                        },
                    }
                elif self.busy:
                    return {
                        "success": False,
                        "message": "prefix cache busy",
                        "error": "prefix cache busy",
                        "data": {"prefix_cache": "busy"},
                    }
                else:
                    ar_flushed = True
                    return {
                        "success": True,
                        "message": "ok",
                        "data": {"prefix_cache": "flushed"},
                    }

        ar_sched = ToggleArScheduler()
        enc_stage = Stage(
            name="encoder",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=None,
            endpoints={},
            control_plane=RecordingStageControlPlane(),
            relay=FakeRelay(),
            scheduler=FakeScheduler(),
            stage_caches=enc_reg,
            process_cache_owner="encoder",
        )
        ar_stage = Stage(
            name="ar",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=None,
            endpoints={},
            control_plane=RecordingStageControlPlane(),
            relay=FakeRelay(),
            scheduler=ar_sched,
            stage_caches=ar_reg,
            process_cache_owner="encoder",
        )
        stages = {"encoder": enc_stage, "ar": ar_stage}

        class InlineControlPlane(RecordingCoordinatorControlPlane):
            async def send_admin(
                self, stage_name: str, endpoint: str, message: AdminMessage
            ) -> None:
                self.submitted.append((stage_name, endpoint, message))
                res = await stages[stage_name].run_admin_operation(message.operation)
                coordinator.handle_admin_result(res)

        coordinator = Coordinator(
            "inproc://complete", "inproc://abort", entry_stage="encoder"
        )
        coordinator.control_plane = InlineControlPlane()
        coordinator.register_stage("encoder", "inproc://encoder")
        coordinator.register_stage("ar", "inproc://ar")
        coordinator.running = True

        # Round 1: AR busy -> encoder cleared & reported, AR untouched, API cache skipped.
        partial = await coordinator.admin(
            ADMIN_FLUSH_CACHE, include_api_process_caches=True
        )
        assert not partial["success"]
        by_stage = {row["stage"]: row for row in partial["results"]}
        assert by_stage["encoder"]["success"] is True
        assert by_stage["encoder"]["data"]["cleared_stage_caches"] == [
            "encoder_outputs:1"
        ]
        assert by_stage["encoder"]["data"]["process_cache_owner"] == "api_server"
        assert by_stage["ar"]["success"] is False
        assert by_stage["ar"]["data"]["skipped_stage_caches"] is True
        assert ar_cache.get("k") == b"v"
        assert by_stage["api_server"]["data"]["skipped"] is True
        assert api_cache.get("v1") == b"voice"

        # Round 2: AR idle -> all stages + API cache cleared; stats own process cache once.
        ar_sched.busy = False
        ok = await coordinator.admin(ADMIN_FLUSH_CACHE, include_api_process_caches=True)
        assert ok["success"] is True
        assert ar_flushed is True
        assert ar_cache.get("k") is None
        assert api_cache.get("v1") is None
        ok_by_stage = {row["stage"]: row for row in ok["results"]}
        assert ok_by_stage["api_server"]["data"]["cleared_process_caches"] == [
            "speaker_artifacts:1"
        ]

        stats = await coordinator.admin(
            ADMIN_CACHE_STATS, include_api_process_caches=True
        )
        assert stats["success"] is True
        stats_by_stage = {row["stage"]: row for row in stats["results"]}
        assert "process_caches" not in stats_by_stage["encoder"]["data"]
        assert (
            "speaker_artifacts:1"
            in stats_by_stage["api_server"]["data"]["process_caches"]
        )
        assert stats_by_stage["ar"]["data"]["prefix_cache"]["cached_tokens"] == 5

    asyncio.run(run())


@pytest.mark.parametrize("action", [ADMIN_FLUSH_CACHE, ADMIN_CACHE_STATS])
def test_cache_admin_timeout_carries_partial_receipts_and_lock_budget(
    action: str,
) -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete", "inproc://abort", entry_stage="fast"
        )

        class OneFastControlPlane(RecordingCoordinatorControlPlane):
            async def send_admin(
                self, stage_name: str, endpoint: str, message: AdminMessage
            ) -> None:
                self.submitted.append((stage_name, endpoint, message))
                if stage_name == "fast":
                    coordinator.handle_admin_result(
                        AdminResult(
                            op_id=message.operation.op_id,
                            stage="fast",
                            action=action,
                            success=True,
                            message="ok",
                            data={"prefix_cache": "flushed"},
                        )
                    )

        coordinator.control_plane = OneFastControlPlane()
        coordinator.register_stage("fast", "inproc://fast")
        coordinator.register_stage("slow", "inproc://slow")
        coordinator.running = True

        with pytest.raises(AdminTimeoutError) as exc_info:
            await coordinator.admin(
                action, timeout_s=0.05, include_api_process_caches=True
            )
        rows = {row["stage"]: row for row in exc_info.value.response["results"]}
        assert rows["fast"]["success"] is True
        assert rows["slow"]["data"]["timed_out"] is True
        assert rows["api_server"]["data"]["skipped"] is True

        await coordinator.admin_lock.acquire()
        try:
            with pytest.raises(AdminTimeoutError) as lock_exc:
                await coordinator.admin(
                    action, timeout_s=0.02, include_api_process_caches=True
                )
            assert lock_exc.value.response["results"][0]["stage"] == "coordinator"
            assert lock_exc.value.response["results"][0]["data"]["timed_out"] is True
        finally:
            coordinator.admin_lock.release()

    asyncio.run(run())


def test_expired_queued_flush_and_tp_entry_rank_expiration_do_not_flush() -> None:
    flushed = False

    def do_flush(empty_cache: bool = False) -> bool:
        nonlocal flushed
        flushed = True
        return True

    tp1 = build_bare_omni_cache_scheduler(reset_fn=do_flush)
    expired = tp1.run_admin_action(
        ADMIN_FLUSH_CACHE, {"_deadline": time.monotonic() - 1.0}
    )
    assert not expired["success"]
    assert expired["data"]["expired"] is True
    assert not flushed

    follower = build_bare_omni_cache_scheduler(
        tp_size=2, is_entry_rank=False, reset_fn=do_flush
    )
    follower.tp_all_gather_objects = lambda local: [(True, True, None), local]  # type: ignore[method-assign]
    tp_expired = follower.run_admin_action(
        ADMIN_FLUSH_CACHE, {"_deadline": time.monotonic() + 60.0}
    )
    assert not tp_expired["success"]
    assert tp_expired["data"]["expired"] is True
    assert not flushed


def test_tp_collect_admin_results_skips_stale_op_id() -> None:
    follower_queue: queue.Queue[AdminResultMessage] = queue.Queue()
    follower_queue.put(
        AdminResultMessage(
            result=AdminResult(
                op_id="stale-op",
                stage="ar",
                action=ADMIN_FLUSH_CACHE,
                success=False,
                message="stale",
                rank=1,
                role="follower",
            )
        )
    )
    follower_queue.put(
        AdminResultMessage(
            result=AdminResult(
                op_id="live-op",
                stage="ar",
                action=ADMIN_FLUSH_CACHE,
                success=True,
                message="ok",
                rank=1,
                role="follower",
            )
        )
    )
    fanout = TPLeaderFanout(
        "ar",
        follower_work_queues=[],
        follower_admin_result_queues=[follower_queue],  # type: ignore[list-item]
        follower_abort_queues=[],
    )
    outcomes = asyncio.run(
        fanout.collect_admin_results_with_errors("live-op", timeout_s=1.0)
    )
    assert len(outcomes) == 1
    assert isinstance(outcomes[0], AdminResultMessage)
    assert outcomes[0].result.op_id == "live-op"
    assert outcomes[0].result.success is True


@pytest.mark.parametrize(
    ("peer_outcome", "expect_terminate", "expected_status"),
    [
        ((False, "RuntimeError: same"), False, "failed"),
        ((True, None), True, "partial_failure"),
        ((False, "RuntimeError: rank 1 detail"), False, "failed"),
        ((False, "ValueError: other"), True, "partial_failure"),
    ],
)
def test_tp_flush_only_terminates_worker_when_ranks_diverge(
    monkeypatch: pytest.MonkeyPatch,
    peer_outcome: tuple[bool, str | None],
    expect_terminate: bool,
    expected_status: str,
) -> None:
    def failing_flush(empty_cache: bool = False) -> bool:
        raise RuntimeError("same")

    sched = build_bare_omni_cache_scheduler(tp_size=2, reset_fn=failing_flush)
    responses = iter(
        [
            [(False, True, None), (False, True, None)],
            [(False, "RuntimeError: same"), peer_outcome],
        ]
    )
    sched.tp_all_gather_objects = lambda local: next(responses)  # type: ignore[method-assign]
    terminated: list[bool] = []
    monkeypatch.setattr(
        scheduler_module, "terminate_gpu_worker", lambda: terminated.append(True)
    )

    result = sched.run_admin_action(ADMIN_FLUSH_CACHE, {})
    assert not result["success"]
    assert result["data"]["prefix_cache"] == expected_status
    assert bool(terminated) is expect_terminate


def test_flush_refuses_threaded_simple_scheduler_work_after_abort() -> None:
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
        refused = asyncio.run(
            stage.run_admin_operation(
                AdminOperation(op_id="busy", action=ADMIN_FLUSH_CACHE)
            )
        )
        assert not refused.success
        assert "scheduler" in refused.message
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
def test_flush_refuses_simple_scheduler_work_after_abort(max_concurrency: int) -> None:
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
        refused = asyncio.run(
            stage.run_admin_operation(
                AdminOperation(op_id="busy", action=ADMIN_FLUSH_CACHE)
            )
        )
        assert not refused.success
        assert "scheduler" in refused.message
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


def test_flush_refuses_simple_scheduler_batch_after_abort() -> None:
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
        refused = asyncio.run(
            stage.run_admin_operation(
                AdminOperation(op_id="busy-batch", action=ADMIN_FLUSH_CACHE)
            )
        )
        assert not refused.success
        assert "scheduler" in refused.message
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


def test_omni_scheduler_flush_refuses_aborted_running_request_build() -> None:
    stage_registry = StageCacheRegistry()
    with stage_cache_scope(stage_registry):
        cache = StageOutputCache(name="encoder_outputs")

    started_pending = threading.Event()
    started_early = threading.Event()
    release = threading.Event()
    flushed_calls: list[bool] = []

    scheduler = build_bare_omni_cache_scheduler(
        reset_fn=lambda empty_cache=False: (flushed_calls.append(True) or True)
    )
    scheduler.early_request_builds = True
    scheduler.running_batch = None
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.mark_request_finished_immediately = lambda rid, batch: []  # type: ignore[method-assign]
    scheduler.run_abort_callback = lambda rid: None  # type: ignore[method-assign]
    scheduler.emit_model_path_end_once = lambda rid, status="": None  # type: ignore[method-assign]
    scheduler.current_running_batch = lambda: None  # type: ignore[method-assign]

    def run_build(key: str, started: threading.Event) -> object:
        started.set()
        assert release.wait(timeout=5)
        cache.put(key, b"late-encode")
        return object()

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending_fut: Future[object] = pool.submit(run_build, "pending", started_pending)
        early_fut: Future[object] = pool.submit(run_build, "early", started_early)
        assert started_pending.wait(timeout=5)
        assert started_early.wait(timeout=5)
        scheduler.pending_request_builds["req-p"] = (
            SimpleNamespace(request_id="req-p"),  # type: ignore[dict-item]
            False,
            pending_fut,
        )
        scheduler.early_request_build_futures["req-e"] = early_fut
        assert scheduler.has_pending_cache_writes() is True

        scheduler.abort("req-p")
        scheduler.abort("req-e")
        assert "req-p" not in scheduler.pending_request_builds
        assert "req-e" not in scheduler.early_request_build_futures
        assert scheduler.has_pending_cache_writes() is True
        busy = scheduler.run_admin_action(ADMIN_FLUSH_CACHE, {})
        assert not busy["success"]
        assert busy["data"]["prefix_cache"] == "busy"
        assert flushed_calls == []

        release.set()
        pending_fut.result(timeout=5)
        early_fut.result(timeout=5)

    assert scheduler.has_pending_cache_writes() is False
    assert not scheduler.aborted_build_futures
    assert not scheduler.aborted_completion_futures
    assert cache.get("pending") == b"late-encode"
    assert cache.get("early") == b"late-encode"
    ok = scheduler.run_admin_action(ADMIN_FLUSH_CACHE, {})
    assert ok["success"] is True
    assert flushed_calls == [True]


def test_omni_scheduler_flush_refuses_aborted_deferred_admission() -> None:
    @dataclass
    class SimpleCompletion:
        finished: bool = False

        def done(self) -> bool:
            return self.finished

        def result(self, timeout: float | None = None) -> None:
            return None

    flushed_calls: list[bool] = []
    scheduler = build_bare_omni_cache_scheduler(
        reset_fn=lambda empty_cache=False: (flushed_calls.append(True) or True)
    )
    scheduler.running_batch = None
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.mark_request_finished_immediately = lambda rid, batch: []  # type: ignore[method-assign]
    scheduler.run_abort_callback = lambda rid: None  # type: ignore[method-assign]
    scheduler.emit_model_path_end_once = lambda rid, status="": None  # type: ignore[method-assign]
    scheduler.current_running_batch = lambda: None  # type: ignore[method-assign]

    # (a) pending_request_admissions entry aborted: must stay busy and never cancel shared future.
    shared_ready: Future[None] = Future()
    scheduler.pending_request_admissions["req-d"] = (
        SimpleNamespace(request_id="req-d"),  # type: ignore[dict-item]
        False,
        DeferredAdmission(value=object(), ready=shared_ready),
    )
    assert scheduler.has_pending_cache_writes() is True
    scheduler.abort("req-d")
    assert "req-d" not in scheduler.pending_request_admissions
    assert shared_ready.cancelled() is False
    assert scheduler.has_pending_cache_writes() is True
    busy = scheduler.run_admin_action(ADMIN_FLUSH_CACHE, {})
    assert busy["success"] is False
    assert busy["data"]["prefix_cache"] == "busy"
    shared_ready.set_result(None)
    assert scheduler.has_pending_cache_writes() is False

    # (b) aborted outer build future finishing with a non-Future DeferredAdmission.ready chains cleanly.
    outer_fut: Future[object] = Future()
    assert outer_fut.set_running_or_notify_cancel() is True
    chained_ready = SimpleCompletion()
    scheduler.pending_request_builds["req-chain"] = (
        SimpleNamespace(request_id="req-chain"),  # type: ignore[dict-item]
        False,
        outer_fut,
    )
    scheduler.abort("req-chain")
    outer_fut.set_result(DeferredAdmission(value=object(), ready=chained_ready))
    assert scheduler.has_pending_cache_writes() is True
    assert scheduler.run_admin_action(ADMIN_FLUSH_CACHE, {})["success"] is False
    chained_ready.finished = True
    assert scheduler.has_pending_cache_writes() is False
    assert not scheduler.aborted_build_futures
    assert not scheduler.aborted_completion_futures

    # (c) inline admit_or_defer_built_request after concurrent abort still tracks ready without cancelling.
    late_ready: Future[None] = Future()
    scheduler.aborted_request_ids.add("req-late")
    scheduler.admit_or_defer_built_request(
        SimpleNamespace(request_id="req-late"),  # type: ignore[arg-type]
        False,
        DeferredAdmission(value=object(), ready=late_ready),
    )
    assert late_ready.cancelled() is False
    assert scheduler.has_pending_cache_writes() is True
    late_ready.set_result(None)
    assert scheduler.has_pending_cache_writes() is False

    ok = scheduler.run_admin_action(ADMIN_FLUSH_CACHE, {})
    assert ok["success"] is True
    assert flushed_calls == [True]


@pytest.mark.parametrize("action", [ADMIN_FLUSH_CACHE, ADMIN_CACHE_STATS])
def test_api_process_cache_step_skips_when_expired_at_pickup(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    async def run() -> None:
        proc_registry = StageCacheRegistry()
        monkeypatch.setattr(coordinator_module, "PROCESS_STAGE_CACHES", proc_registry)
        with stage_cache_scope(proc_registry):
            api_cache = StageOutputCache(name="speaker_artifacts")
        api_cache.put("v1", b"voice")

        coordinator = Coordinator(
            "inproc://complete", "inproc://abort", entry_stage="fast"
        )

        class FastControlPlane(RecordingCoordinatorControlPlane):
            async def send_admin(
                self, stage_name: str, endpoint: str, message: AdminMessage
            ) -> None:
                self.submitted.append((stage_name, endpoint, message))
                coordinator.handle_admin_result(
                    AdminResult(
                        op_id=message.operation.op_id,
                        stage=stage_name,
                        action=action,
                        success=True,
                        message="ok",
                        data={"prefix_cache": "flushed"},
                    )
                )

        coordinator.control_plane = FastControlPlane()
        coordinator.register_stage("fast", "inproc://fast")
        coordinator.running = True

        clock = {"now": 100.0}
        monkeypatch.setattr(coordinator_module.time, "monotonic", lambda: clock["now"])
        real_to_thread = coordinator_module.asyncio.to_thread
        calls = 0

        async def delayed_pickup(fn: object, *args: object, **kwargs: object) -> object:
            nonlocal calls
            calls += 1
            if action == ADMIN_CACHE_STATS or calls == 2:
                clock["now"] = 105.0
            return await real_to_thread(fn, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(coordinator_module.asyncio, "to_thread", delayed_pickup)

        with pytest.raises(AdminTimeoutError) as exc_info:
            await coordinator.admin(
                action, include_api_process_caches=True, timeout_s=1.0
            )

        by_stage = {row["stage"]: row for row in exc_info.value.response["results"]}
        assert by_stage["fast"]["success"] is True
        assert by_stage["api_server"]["data"]["timed_out"] is True
        assert by_stage["api_server"]["data"]["skipped"] is True
        if action == ADMIN_FLUSH_CACHE:
            assert by_stage["api_server"]["data"]["cleared_process_caches"] == []
        assert api_cache.get("v1") == b"voice"

    asyncio.run(run())


def test_api_process_cache_step_reports_unconfirmed_timeout_when_already_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        proc_registry = StageCacheRegistry()
        monkeypatch.setattr(coordinator_module, "PROCESS_STAGE_CACHES", proc_registry)
        with stage_cache_scope(proc_registry):
            api_cache = StageOutputCache(name="speaker_artifacts")
        api_cache.put("v1", b"voice")

        entered = threading.Event()
        release = threading.Event()
        done_clear = threading.Event()
        real_clear = proc_registry.clear

        def slow_clear() -> tuple[list[str], list[str]]:
            entered.set()
            assert release.wait(timeout=5)
            try:
                return real_clear()
            finally:
                done_clear.set()

        monkeypatch.setattr(proc_registry, "clear", slow_clear)

        coordinator = Coordinator(
            "inproc://complete", "inproc://abort", entry_stage="fast"
        )

        class FastControlPlane(RecordingCoordinatorControlPlane):
            async def send_admin(
                self, stage_name: str, endpoint: str, message: AdminMessage
            ) -> None:
                self.submitted.append((stage_name, endpoint, message))
                coordinator.handle_admin_result(
                    AdminResult(
                        op_id=message.operation.op_id,
                        stage=stage_name,
                        action=ADMIN_FLUSH_CACHE,
                        success=True,
                        message="ok",
                        data={"prefix_cache": "flushed"},
                    )
                )

        coordinator.control_plane = FastControlPlane()
        coordinator.register_stage("fast", "inproc://fast")
        coordinator.running = True

        try:
            with pytest.raises(AdminTimeoutError) as exc_info:
                await coordinator.admin(
                    ADMIN_FLUSH_CACHE, include_api_process_caches=True, timeout_s=0.05
                )
            assert entered.is_set()
            by_stage = {row["stage"]: row for row in exc_info.value.response["results"]}
            assert by_stage["fast"]["success"] is True
            assert by_stage["api_server"]["role"] == "api_server"
            api_data = by_stage["api_server"]["data"]
            assert api_data["timed_out"] is True
            assert "skipped" not in api_data
            assert "cleared_process_caches" not in api_data
        finally:
            release.set()
            assert done_clear.wait(timeout=5)
        assert api_cache.get("v1") is None

        # Upfront read-only busy_cache_ids timeout before dispatch stays a confirmed skip.
        busy_entered = threading.Event()
        busy_release = threading.Event()
        busy_done = threading.Event()

        def slow_busy() -> list[str]:
            busy_entered.set()
            assert busy_release.wait(timeout=5)
            try:
                return []
            finally:
                busy_done.set()

        monkeypatch.setattr(proc_registry, "busy_cache_ids", slow_busy)
        coordinator.control_plane.submitted.clear()
        try:
            with pytest.raises(AdminTimeoutError) as busy_exc:
                await coordinator.admin(
                    ADMIN_FLUSH_CACHE, include_api_process_caches=True, timeout_s=0.05
                )
            assert busy_entered.is_set()
            assert coordinator.control_plane.submitted == []
            [api_row] = busy_exc.value.response["results"]
            assert api_row["stage"] == "api_server"
            assert api_row["role"] == "api_server"
            assert api_row["data"]["timed_out"] is True
            assert api_row["data"]["skipped"] is True
            assert api_row["data"]["cleared_process_caches"] == []
        finally:
            busy_release.set()
            assert busy_done.wait(timeout=5)

    asyncio.run(run())


def test_owner_stage_skip_receipt_includes_empty_cleared_process_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        proc_registry = StageCacheRegistry()
        monkeypatch.setattr(runtime_mod, "PROCESS_STAGE_CACHES", proc_registry)
        with stage_cache_scope(proc_registry):
            proc_cache = StageOutputCache(name="shared_proc")
        proc_cache.put("k", b"v")

        class BusyScheduler(FakeScheduler):
            def admin(
                self, action: str, payload: dict[str, object]
            ) -> dict[str, object]:
                return {
                    "success": False,
                    "message": "prefix cache busy",
                    "error": "prefix cache busy",
                    "data": {"prefix_cache": "busy"},
                }

        stage = Stage(
            name="owner",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=None,
            endpoints={},
            control_plane=RecordingStageControlPlane(),
            relay=FakeRelay(),
            scheduler=BusyScheduler(),
            stage_caches=StageCacheRegistry(),
            process_cache_owner="owner",
        )
        res = await stage.run_admin_operation(
            AdminOperation(
                op_id="op-owner-skip",
                action=ADMIN_FLUSH_CACHE,
                payload={"api_process_pid": os.getpid() + 1},
            )
        )
        assert res.success is False
        assert res.data["skipped_stage_caches"] is True
        assert res.data["cleared_stage_caches"] == []
        assert res.data["cleared_process_caches"] == []
        assert proc_cache.get("k") == b"v"

    asyncio.run(run())


@pytest.mark.parametrize(
    ("ref_type", "chunk_id"),
    [("TorchCudaIpcStreamChunk", 0), ("TorchCudaIpcPayload", None)],
)
def test_stage_discards_malformed_retired_cuda_ipc(
    ref_type: str, chunk_id: int | None
) -> None:
    async def run() -> None:
        control = RecordingStageControlPlane()
        stage = Stage(
            name="decoder",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=None,
            endpoints={},
            control_plane=control,
            relay=FakeRelay(),
            scheduler=FakeScheduler(),
        )
        stage.running = True
        stage.record_completed_request_id("req-1", 2)
        stage.schedule_receive_task(
            DataReadyMessage(
                request_id="req-1",
                from_stage="upstream",
                to_stage="decoder",
                data_ref={"_type": ref_type, "version": 1},
                chunk_id=chunk_id,
                generation=1,
            )
        )
        await asyncio.gather(*stage.receive_tasks)

        assert stage.running
        assert stage.background_task_error is None
        assert not control.completions

    asyncio.run(run())


def test_stage_late_stream_chunk_and_done_do_not_reopen_completed_request() -> None:
    async def run() -> None:
        stage_registry = StageCacheRegistry()
        with stage_cache_scope(stage_registry):
            cache = StageOutputCache(name="stage_out")
        cache.put("k", b"v")

        stage = Stage(
            name="decoder",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=None,
            endpoints={},
            control_plane=RecordingStageControlPlane(),
            relay=FakeRelay(),
            scheduler=FakeScheduler(),
            stage_caches=stage_registry,
            can_accept_stream_before_payload=True,
        )
        stage.active_requests.add("req-1")
        await stage.route_result(
            "req-1", StagePayload(request_id="req-1", request=SimpleNamespace(metadata={}), data={})  # type: ignore[arg-type]
        )
        assert "req-1" not in stage.active_requests
        assert "req-1" in stage.completed_requests

        # Late stream_chunk via batched, local, and relay paths + late stream_done.
        batched_chunk = stage_io.BatchedStreamChunk(
            request_id="req-1", chunk_id=1, data=torch.zeros(1), metadata=None
        )
        with mock.patch.object(
            stage_io, "unpack_stream_chunk_batch", return_value=[batched_chunk]
        ):
            stage.schedule_stream_chunk_batch(
                SimpleNamespace(from_stage="upstream", replica_bindings={})  # type: ignore[arg-type]
            )
        await stage.receive_local_stream_chunks(
            "upstream",
            [
                LocalStreamChunk(
                    request_id="req-1",
                    chunk_id=2,
                    data=b"y",
                    metadata=None,
                    replica_bindings=None,
                )
            ],
        )
        with mock.patch.object(
            stage, "discard_stream_chunk_data", new_callable=mock.AsyncMock
        ) as discard_mock:
            await stage.on_stream_chunk(
                DataReadyMessage(
                    request_id="req-1",
                    from_stage="upstream",
                    to_stage="decoder",
                    data_ref=None,
                    chunk_id=3,
                )
            )
        assert discard_mock.await_count == 1
        await stage.receive_local_stream_signal(
            "req-1",
            "upstream",
            is_done=True,
            replica_bindings={"decoder": 0},
        )
        assert "req-1" not in stage.active_requests
        assert "req-1" not in stage.replica_bindings
        res = await stage.run_admin_operation(
            AdminOperation(op_id="flush-after-late", action=ADMIN_FLUSH_CACHE)
        )
        assert res.success is True
        assert cache.get("k") is None

        # Late remote signal/chunk scheduled right before ID reuse must not reach the reused request.
        with (
            mock.patch.object(
                stage, "discard_stream_chunk_data", new_callable=mock.AsyncMock
            ) as late_discard_mock,
            mock.patch.object(
                stage, "on_stream_signal", new_callable=mock.AsyncMock
            ) as late_signal_mock,
            mock.patch.object(
                stage, "on_stream_chunk", new_callable=mock.AsyncMock
            ) as late_chunk_mock,
        ):
            stage.schedule_receive_task(
                DataReadyMessage(
                    request_id="req-1",
                    from_stage="upstream",
                    to_stage="decoder",
                    data_ref=None,
                    is_done=True,
                    replica_bindings={"decoder": 0},
                )
            )
            stage.schedule_receive_task(
                DataReadyMessage(
                    request_id="req-1",
                    from_stage="upstream",
                    to_stage="decoder",
                    data_ref=None,
                    chunk_id=4,
                    replica_bindings={"decoder": 0},
                )
            )
            await stage.on_submit(
                SubmitMessage(
                    request_id="req-1",
                    data=StagePayload(request_id="req-1", request=SimpleNamespace(metadata={}), data={}),  # type: ignore[arg-type]
                    replica_bindings={"decoder": 1},
                )
            )
            await asyncio.gather(*stage.receive_tasks)
        assert late_signal_mock.await_count == 0
        assert late_chunk_mock.await_count == 0
        assert late_discard_mock.await_count == 1
        assert "req-1" in stage.active_requests
        assert "req-1" not in stage.completed_requests
        assert stage.replica_bindings["req-1"] == {"decoder": 1}

        # Tombstone bound evicts oldest entries first so a just-completed ID survives.
        stage.completed_requests = {f"old-{i}": 0 for i in range(10000)}
        stage.record_completed_request_id("newest")
        assert len(stage.completed_requests) == 5000
        assert "newest" in stage.completed_requests
        assert "old-0" not in stage.completed_requests
        await stage.receive_stream_signal("newest", "upstream", is_done=True)
        assert "newest" not in stage.active_requests

    asyncio.run(run())


class StreamingStageControlPlane(RecordingStageControlPlane):
    def __init__(self, recv_endpoint: str = "inproc://stage") -> None:
        super().__init__(recv_endpoint=recv_endpoint)
        self.streams: list[object] = []

    async def send_stream(self, msg: object) -> None:
        self.streams.append(msg)


class FakeDecodeTokenizer:
    def __init__(self, vocab: dict[int, str]) -> None:
        self.vocab = vocab

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join(self.vocab[token_id] for token_id in token_ids)


def test_message_generation_round_trip_and_validation() -> None:
    submit = SubmitMessage(request_id="req-1", data={"x": 1}, generation=3)
    submit_dict = submit.to_dict()
    assert submit_dict["generation"] == 3
    assert SubmitMessage.from_dict(submit_dict).generation == 3
    assert (
        "generation" not in SubmitMessage(request_id="req-1", data={"x": 1}).to_dict()
    )

    signal = DataReadyMessage(
        request_id="req-1",
        from_stage="thinker",
        to_stage="decode",
        data_ref=None,
        is_done=True,
        generation=4,
    )
    signal_dict = signal.to_dict()
    assert signal_dict["generation"] == 4
    assert DataReadyMessage.from_dict(signal_dict).generation == 4
    assert (
        "generation"
        not in DataReadyMessage(
            request_id="req-1",
            from_stage="thinker",
            to_stage="decode",
            data_ref=None,
            is_done=True,
        ).to_dict()
    )

    chunks = [
        stage_io.BatchedStreamChunk(
            request_id="req-1",
            chunk_id=0,
            data=torch.tensor([1]),
            metadata=None,
            generation=1,
        ),
        stage_io.BatchedStreamChunk(
            request_id="req-1",
            chunk_id=1,
            data=torch.tensor([2]),
            metadata=None,
            generation=2,
        ),
    ]
    batch_msg = stage_io.pack_stream_chunk_batch(
        chunks, from_stage="thinker", to_stage="decode", replica_bindings={}
    )
    batch_dict = batch_msg.to_dict()
    assert batch_dict["generations"] == [1, 2]
    restored = StreamChunkBatchMessage.from_dict(batch_dict)
    unpacked = stage_io.unpack_stream_chunk_batch(restored)
    assert [item.generation for item in unpacked] == [1, 2]

    zero_batch = stage_io.pack_stream_chunk_batch(
        [
            stage_io.BatchedStreamChunk(
                request_id="req-1", chunk_id=0, data=torch.tensor([1]), metadata=None
            )
        ],
        from_stage="thinker",
        to_stage="decode",
        replica_bindings={},
    )
    assert "generations" not in zero_batch.to_dict()
    assert [
        item.generation for item in stage_io.unpack_stream_chunk_batch(zero_batch)
    ] == [0]

    with pytest.raises(ValueError, match="generations"):
        StreamChunkBatchMessage.from_dict({**batch_dict, "generations": [1]})
    with pytest.raises(TypeError, match="generation"):
        DataReadyMessage(
            request_id="req-1",
            from_stage="thinker",
            to_stage="decode",
            data_ref=None,
            is_done=True,
            generation=-1,
        ).to_dict()


def test_streaming_request_id_reuse_completes_across_coordinator_and_decode() -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="thinker",
            terminal_stages=["decode"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("thinker", "inproc://thinker")
        coordinator.register_stage("decode", "inproc://decode")

        decode_registry = StageCacheRegistry()
        with stage_cache_scope(decode_registry):
            decode_cache = StageOutputCache(name="decode_cache")
        decode_cache.put("warm", b"value")

        tokenizer = FakeDecodeTokenizer({1: "first", 2: "second"})
        decode_scheduler = StreamingDetokenizeScheduler(
            tokenizer=tokenizer,
            eos_token_id=None,
            build_result=lambda payload, is_streaming: {
                "stream": is_streaming,
                "round": payload.data["round"],
            },
        )
        decode_control = StreamingStageControlPlane()
        decode_stage = Stage(
            name="decode",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=None,
            endpoints={},
            control_plane=decode_control,
            relay=FakeRelay(),
            scheduler=decode_scheduler,
            stage_caches=decode_registry,
            is_terminal=True,
            can_accept_stream_before_payload=True,
        )
        decode_stage.stream_queue = StreamQueue()
        thinker_control = RecordingStageControlPlane()
        thinker_stage = Stage(
            name="thinker",
            role="single",
            get_next=lambda request_id, output: "decode",
            gpu_id=None,
            endpoints={"decode": "inproc://decode"},
            control_plane=thinker_control,
            relay=FakeRelay(),
            scheduler=FakeScheduler(),
            stream_targets=["decode"],
        )
        dispatcher = LocalStageDispatcher()
        dispatcher.register_many([thinker_stage, decode_stage])
        thinker_stage.local_dispatcher = dispatcher
        thinker_stage.same_process_targets = {"decode"}

        def drain_decode_scheduler() -> list[OutgoingMessage]:
            while not decode_scheduler.inbox.empty():
                msg = decode_scheduler.inbox.get_nowait()
                if msg.type == "new_request":
                    decode_scheduler.on_new_request(msg.request_id, msg.data)
                elif msg.type == "stream_chunk":
                    decode_scheduler.on_stream_chunk(msg.request_id, msg.data)
                elif msg.type == "stream_done":
                    decode_scheduler.on_stream_done(msg.request_id)
                else:
                    pass
            outputs: list[OutgoingMessage] = []
            while not decode_scheduler.outbox.empty():
                outputs.append(decode_scheduler.outbox.get_nowait())
            return outputs

        async def run_round(
            token_id: int, label: str
        ) -> tuple[list[str], dict[str, object]]:
            stream = coordinator.stream(
                "req-1",
                OmniRequest(inputs={"round": label}, params={"stream": True}),
            )
            next_event_task = asyncio.create_task(anext(stream))
            for _ in range(100):
                if control_plane.submitted:
                    break
                await asyncio.sleep(0)
            _, _, submit_msg = control_plane.submitted.pop(0)
            await thinker_stage.on_submit(submit_msg)
            await thinker_stage.send_stream_to_target(
                "req-1",
                torch.tensor([token_id]),
                "decode",
                metadata={"modality": "text"},
            )
            round_payload = StagePayload(
                request_id="req-1",
                request=OmniRequest(inputs={"round": label}, params={"stream": True}),
                data={"round": label},
            )
            # Production order: route_result sends stream_done before the full payload.
            await thinker_stage.route_result("req-1", round_payload)

            streamed_texts: list[str] = []
            terminal_result: dict[str, object] | None = None
            for out in drain_decode_scheduler():
                if out.type == "stream":
                    await decode_stage.send_stream_to_coordinator(
                        out.request_id, out.data, out.metadata
                    )
                    stream_msg = decode_control.streams.pop(0)
                    await coordinator.handle_stream(stream_msg)
                    evt = await next_event_task
                    streamed_texts.append(evt.chunk["text"])
                    next_event_task = asyncio.create_task(anext(stream))
                elif out.type == "result":
                    await decode_stage.route_result(out.request_id, out.data)
                    complete_msg = decode_control.completions.pop(0)
                    assert isinstance(complete_msg, CompleteMessage)
                    await coordinator.handle_completion(complete_msg)
                    evt = await next_event_task
                    assert isinstance(evt, CompleteMessage)
                    assert evt.success is True
                    terminal_result = evt.result
                else:
                    pass
            await stream.aclose()
            assert terminal_result is not None
            return streamed_texts, terminal_result

        texts1, res1 = await run_round(1, "round-1")
        assert texts1 == ["first"]
        assert res1 == {"stream": True, "round": "round-1"}
        assert decode_stage.completed_requests["req-1"] == 1
        assert "req-1" not in decode_stage.active_requests

        texts2, res2 = await run_round(2, "round-2")
        assert texts2 == ["second"]
        assert res2 == {"stream": True, "round": "round-2"}
        assert decode_stage.completed_requests["req-1"] == 2
        assert "req-1" not in decode_stage.active_requests
        assert "req-1" not in decode_stage.request_generations

        flush_res = await decode_stage.run_admin_operation(
            AdminOperation(op_id="flush-after-reuse", action=ADMIN_FLUSH_CACHE)
        )
        assert flush_res.success is True
        assert decode_cache.get("warm") is None

    asyncio.run(run())


def test_late_old_generation_traffic_does_not_corrupt_reused_decode_or_flush() -> None:
    async def run() -> None:
        decode_registry = StageCacheRegistry()
        with stage_cache_scope(decode_registry):
            decode_cache = StageOutputCache(name="decode_cache")
        decode_cache.put("warm", b"value")

        tokenizer = FakeDecodeTokenizer({1: "stale", 2: "fresh", 3: "-ok"})
        decode_scheduler = StreamingDetokenizeScheduler(
            tokenizer=tokenizer,
            eos_token_id=None,
            build_result=lambda payload, is_streaming: {
                "stream": is_streaming,
                "round": payload.data["round"],
            },
        )
        decode_control = RecordingStageControlPlane()
        decode_stage = Stage(
            name="decode",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=None,
            endpoints={},
            control_plane=decode_control,
            relay=FakeRelay(),
            scheduler=decode_scheduler,
            stage_caches=decode_registry,
            can_accept_stream_before_payload=True,
        )
        decode_stage.stream_queue = StreamQueue()

        # Round 1 (generation=1) completed normally.
        decode_stage.record_request_generation("req-1", 1)
        decode_stage.active_requests.add("req-1")
        await decode_stage.route_result(
            "req-1",
            StagePayload(
                request_id="req-1",
                request=OmniRequest(inputs="r1", params={"stream": True}),
                data={"round": 1},
            ),
        )
        decode_control.completions.clear()
        assert decode_stage.completed_requests["req-1"] == 1
        assert "req-1" not in decode_stage.active_requests

        # Round 2 (generation=2) starts pre-payload with its first chunk and replica binding.
        await decode_stage.receive_local_stream_chunks(
            "thinker",
            [
                LocalStreamChunk(
                    request_id="req-1",
                    chunk_id=0,
                    data=torch.tensor([2]),
                    metadata={"modality": "text"},
                    replica_bindings={"decode": 1},
                    generation=2,
                )
            ],
        )
        assert decode_stage.request_generations["req-1"] == 2
        assert decode_stage.replica_bindings["req-1"] == {"decode": 1}

        # Mixed-generation batch: gen=1 chunk must be dropped, gen=2 chunk must pass.
        mixed_batch = stage_io.pack_stream_chunk_batch(
            [
                stage_io.BatchedStreamChunk(
                    request_id="req-1",
                    chunk_id=9,
                    data=torch.tensor([1]),
                    metadata={"modality": "text"},
                    generation=1,
                ),
                stage_io.BatchedStreamChunk(
                    request_id="req-1",
                    chunk_id=1,
                    data=torch.tensor([3]),
                    metadata={"modality": "text"},
                    generation=2,
                ),
            ],
            from_stage="thinker",
            to_stage="decode",
            replica_bindings={"req-1": {"decode": 0}},
        )
        decode_stage.schedule_stream_chunk_batch(mixed_batch)

        # Late gen=1 done signals (local and remote) and stale cleanup/failure must be ignored.
        await decode_stage.receive_local_stream_signal(
            "req-1",
            "thinker",
            is_done=True,
            replica_bindings={"decode": 0},
            generation=1,
        )
        decode_stage.schedule_receive_task(
            DataReadyMessage(
                request_id="req-1",
                from_stage="thinker",
                to_stage="decode",
                data_ref=None,
                is_done=True,
                replica_bindings={"decode": 0},
                generation=1,
            )
        )
        decode_stage.clear_request_state("req-1", expected_generation=1)
        await decode_stage.send_failure("req-1", "stale failure", expected_generation=1)
        if decode_stage.receive_tasks:
            await asyncio.gather(*decode_stage.receive_tasks)
        assert "req-1" in decode_stage.active_requests
        assert decode_stage.request_generations["req-1"] == 2
        assert decode_stage.replica_bindings["req-1"] == {"decode": 1}
        assert decode_control.completions == []

        # Deliver Round 2's payload and gen=2 stream_done.
        await decode_stage.receive_local_payload(
            "req-1",
            "thinker",
            StagePayload(
                request_id="req-1",
                request=OmniRequest(inputs="r2", params={"stream": True}),
                data={"round": 2},
            ),
            replica_bindings={"decode": 1},
            generation=2,
        )
        while not decode_scheduler.inbox.empty():
            msg = decode_scheduler.inbox.get_nowait()
            if msg.type == "new_request":
                decode_scheduler.on_new_request(msg.request_id, msg.data)
            elif msg.type == "stream_chunk":
                decode_scheduler.on_stream_chunk(msg.request_id, msg.data)
            elif msg.type == "stream_done":
                decode_scheduler.on_stream_done(msg.request_id)
            else:
                pass
        # Round 2 must NOT have finalized from Round 1's late stream_done.
        assert "req-1" in decode_scheduler.request_states

        await decode_stage.receive_local_stream_signal(
            "req-1", "thinker", is_done=True, generation=2
        )
        while not decode_scheduler.inbox.empty():
            msg = decode_scheduler.inbox.get_nowait()
            assert msg.type == "stream_done"
            decode_scheduler.on_stream_done(msg.request_id)

        streamed: list[str] = []
        completed_payload: StagePayload | None = None
        while not decode_scheduler.outbox.empty():
            out = decode_scheduler.outbox.get_nowait()
            if out.type == "stream":
                streamed.append(out.data["text"])
            elif out.type == "result":
                completed_payload = out.data
                await decode_stage.route_result(out.request_id, out.data)
            else:
                pass

        assert "".join(streamed) == "fresh-ok"
        assert completed_payload is not None
        assert completed_payload.data == {"stream": True, "round": 2}
        assert decode_stage.completed_requests["req-1"] == 2
        assert "req-1" not in decode_stage.active_requests

        # A late gen=2 signal after Round 2 completes must not reopen active_requests.
        await decode_stage.receive_local_stream_signal(
            "req-1", "thinker", is_done=True, generation=2
        )
        assert "req-1" not in decode_stage.active_requests
        flush_res = await decode_stage.run_admin_operation(
            AdminOperation(op_id="flush-after-late-gen", action=ADMIN_FLUSH_CACHE)
        )
        assert flush_res.success is True
        assert decode_cache.get("warm") is None

        # A stale send_failure for gen=1 after gen=2 completed must not abort req-1.
        decode_control.completions.clear()
        await decode_stage.send_failure(
            "req-1", "late gen-1 failure", expected_generation=1
        )
        assert "req-1" not in decode_stage.aborted
        assert decode_control.completions == []

        # An untagged (generation=0) payload after gen=2 completed must be dropped
        # without clearing the tombstone or reopening active_requests.
        await decode_stage.receive_local_payload(
            "req-1",
            "thinker",
            StagePayload(
                request_id="req-1",
                request=OmniRequest(inputs="untagged"),
                data={"round": 0},
            ),
            generation=0,
        )
        assert decode_stage.completed_requests["req-1"] == 2
        assert "req-1" not in decode_stage.active_requests

    asyncio.run(run())


def test_same_generation_return_hop_keeps_tombstone_and_discards_late_streams() -> None:
    async def run() -> None:
        control = RecordingStageControlPlane()
        scheduler = FakeScheduler()
        relay = FakeRelay()
        stage = Stage(
            name="stage_a",
            role="single",
            get_next=lambda _rid, _out: "stage_b",
            gpu_id=None,
            endpoints={"stage_b": "inproc://stage_b"},
            control_plane=control,
            relay=relay,
            scheduler=scheduler,
            can_accept_stream_before_payload=True,
        )
        stage.stream_queue = StreamQueue()
        stage.record_request_generation("req-loop", 42)
        stage.active_requests.add("req-loop")
        # Simulate stage_a completing pass 1 -> stage_b at generation 42.
        stage.record_completed_request_id("req-loop", 42)
        stage.clear_request_state("req-loop", expected_generation=42)
        assert stage.completed_requests["req-loop"] == 42

        # Pass 2 returns cross-process via schedule_receive_task with the SAME generation 42.
        remote_return = StagePayload(
            request_id="req-loop",
            request=OmniRequest(inputs="pass2"),
            data={"hop": 2},
        )
        data_ref, _ = await stage_io.write_payload(
            relay,
            "req-loop",
            remote_return,
            transport=stage.comm.outbound("stage_b"),
            from_stage="stage_b",
            to_stage="stage_a",
        )
        stage.schedule_receive_task(
            DataReadyMessage(
                request_id="req-loop",
                from_stage="stage_b",
                to_stage="stage_a",
                data_ref=data_ref.to_dict(),
                generation=42,
            )
        )
        await asyncio.gather(*stage.receive_tasks)
        assert "req-loop" in stage.active_requests
        assert stage.completed_requests["req-loop"] == 42
        assert stage.request_generations["req-loop"] == 42
        enqueued_remote = scheduler.inbox.get_nowait()
        assert enqueued_remote.type == "new_request"
        assert enqueued_remote.generation == 42
        assert enqueued_remote.data.data == {"hop": 2}

        # Late gen=42 cross-process stream chunk, done signal, and batched chunk must be discarded.
        late_chunk_ref, _ = await stage_io.write_stream_chunk(
            relay,
            request_id="req-loop",
            data=torch.tensor([0.0], dtype=torch.float32),
            target_stage="stage_a",
            from_stage="stage_b",
            chunk_id=0,
            transport=stage.comm.outbound("stage_b"),
        )
        stage.schedule_receive_task(
            DataReadyMessage(
                request_id="req-loop",
                from_stage="stage_b",
                to_stage="stage_a",
                data_ref=late_chunk_ref.to_dict(),
                chunk_id=0,
                generation=42,
            )
        )
        stage.schedule_receive_task(
            DataReadyMessage(
                request_id="req-loop",
                from_stage="stage_b",
                to_stage="stage_a",
                data_ref=None,
                is_done=True,
                generation=42,
            )
        )
        late_batch = stage_io.pack_stream_chunk_batch(
            from_stage="stage_b",
            to_stage="stage_a",
            chunks=[
                stage_io.BatchedStreamChunk(
                    request_id="req-loop",
                    chunk_id=1,
                    data=torch.tensor([1.0], dtype=torch.float32),
                    metadata=None,
                    generation=42,
                )
            ],
            replica_bindings={},
        )
        stage.schedule_stream_chunk_batch(late_batch)
        bad_late_batch = stage_io.pack_stream_chunk_batch(
            from_stage="stage_b",
            to_stage="stage_a",
            chunks=[
                stage_io.BatchedStreamChunk(
                    request_id="req-loop",
                    chunk_id=2,
                    data=torch.tensor([2.0], dtype=torch.float32),
                    metadata=None,
                    generation=42,
                )
            ],
            replica_bindings={},
        )
        bad_late_batch.tensor_bytes[0] = 64
        stage.schedule_stream_chunk_batch(bad_late_batch)
        await asyncio.gather(*stage.receive_tasks)
        assert stage.stream_queue.queues["req-loop"].empty()
        assert scheduler.inbox.empty()
        assert "req-loop" not in stage.aborted
        assert not control.completions

        # Pass 3 returns in-process with the SAME generation 42 and also keeps the tombstone.
        stage.record_completed_request_id("req-loop", 42)
        stage.clear_request_state("req-loop", expected_generation=42)
        local_return = StagePayload(
            request_id="req-loop",
            request=OmniRequest(inputs="pass3"),
            data={"hop": 3},
        )
        await stage.receive_local_payload(
            "req-loop", "stage_b", local_return, generation=42
        )
        assert "req-loop" in stage.active_requests
        assert stage.completed_requests["req-loop"] == 42
        assert stage.request_generations["req-loop"] == 42
        enqueued_local = scheduler.inbox.get_nowait()
        assert enqueued_local.type == "new_request"
        assert enqueued_local.generation == 42
        assert enqueued_local.data.data == {"hop": 3}

        # A strictly older gen=41 payload must still be dropped while gen=42 is active.
        await stage.receive_local_payload(
            "req-loop",
            "stage_b",
            StagePayload(
                request_id="req-loop",
                request=OmniRequest(inputs="stale"),
                data={"hop": 0},
            ),
            generation=41,
        )
        assert scheduler.inbox.empty()

        # Late gen=42 in-process stream chunks and done signals must also be discarded.
        await stage.receive_local_stream_chunks(
            "stage_b",
            [
                LocalStreamChunk(
                    request_id="req-loop",
                    chunk_id=3,
                    data=torch.tensor([3.0], dtype=torch.float32),
                    metadata=None,
                    replica_bindings=None,
                    generation=42,
                )
            ],
        )
        await stage.receive_local_stream_signal(
            "req-loop",
            "stage_b",
            is_done=True,
            generation=42,
        )
        assert stage.stream_queue.queues["req-loop"].empty()
        assert scheduler.inbox.empty()
        assert "req-loop" not in stage.aborted
        assert not control.completions

    asyncio.run(run())


def test_corrupted_stream_batch_fails_active_newer_generation() -> None:
    async def run() -> None:
        control = RecordingStageControlPlane()
        scheduler = FakeScheduler()
        stage = Stage(
            name="stage_a",
            role="single",
            get_next=lambda _rid, _out: "stage_b",
            gpu_id=None,
            endpoints={"stage_b": "inproc://stage_b"},
            control_plane=control,
            relay=FakeRelay(),
            scheduler=scheduler,
            can_accept_stream_before_payload=True,
        )
        stage.stream_queue = StreamQueue()
        stage.record_completed_request_id("req-loop", 42)

        # A strictly newer gen=43 payload clears the gen=42 tombstone.
        await stage.receive_local_payload(
            "req-loop",
            "stage_b",
            StagePayload(
                request_id="req-loop",
                request=OmniRequest(inputs="gen43"),
                data={"hop": 1},
            ),
            generation=43,
        )
        assert "req-loop" not in stage.completed_requests
        assert stage.request_generations["req-loop"] == 43

        # Corrupted untagged (generation=0 -> generations=None) batch must be ignored as stale.
        untagged_bad_batch = stage_io.pack_stream_chunk_batch(
            from_stage="stage_b",
            to_stage="stage_a",
            chunks=[
                stage_io.BatchedStreamChunk(
                    request_id="req-loop",
                    chunk_id=0,
                    data=torch.tensor([0.0], dtype=torch.float32),
                    metadata=None,
                    generation=0,
                )
            ],
            replica_bindings={},
        )
        assert untagged_bad_batch.generations is None
        untagged_bad_batch.tensor_bytes[0] = 64
        stage.schedule_stream_chunk_batch(untagged_bad_batch)
        await asyncio.gather(*stage.receive_tasks)
        assert "req-loop" not in stage.aborted
        assert not control.completions

        # Corrupted batched stream chunk for active gen=43 must abort and report failure.
        bad_batch = stage_io.pack_stream_chunk_batch(
            from_stage="stage_b",
            to_stage="stage_a",
            chunks=[
                stage_io.BatchedStreamChunk(
                    request_id="req-loop",
                    chunk_id=0,
                    data=torch.tensor([1.0], dtype=torch.float32),
                    metadata=None,
                    generation=43,
                )
            ],
            replica_bindings={},
        )
        bad_batch.tensor_bytes[0] = 64
        stage.schedule_stream_chunk_batch(bad_batch)
        await asyncio.gather(*stage.receive_tasks)
        assert "req-loop" in stage.aborted
        assert any(
            c.request_id == "req-loop" and c.success is False
            for c in control.completions
        )

    asyncio.run(run())


def test_model_info_only_admin_stage_reports_not_applicable_when_busy_or_expired() -> (
    None
):
    async def run() -> None:
        class ModelInfoOnlyScheduler(FakeScheduler):
            def admin(
                self, action: str, payload: dict[str, object] | None = None
            ) -> dict[str, object]:
                del payload
                return {
                    "success": True,
                    "message": f"unsupported admin action: {action}",
                    "data": {"skipped": True, "unsupported": True},
                }

        stage = Stage(
            name="preprocess",
            role="single",
            get_next=lambda _rid, _out: None,
            gpu_id=None,
            endpoints={},
            control_plane=RecordingStageControlPlane(),
            relay=FakeRelay(),
            scheduler=ModelInfoOnlyScheduler(),
            stage_caches=StageCacheRegistry(),
        )
        stage.active_requests.add("req-busy")
        busy_res = await stage.run_admin_operation(
            AdminOperation(op_id="op-busy", action=ADMIN_FLUSH_CACHE)
        )
        assert busy_res.success is False
        assert busy_res.data["prefix_cache"] == "not_applicable"

        stage.active_requests.clear()
        expired_res = await stage.run_admin_operation(
            AdminOperation(
                op_id="op-expired",
                action=ADMIN_FLUSH_CACHE,
                payload={"_deadline": time.monotonic() - 1.0},
            )
        )
        assert expired_res.success is False
        assert expired_res.data["expired"] is True
        assert expired_res.data["prefix_cache"] == "not_applicable"

    asyncio.run(run())


def test_tp_leader_on_admin_aggregates_rank_results_with_rank_zero() -> None:
    async def run() -> None:
        class AdminRecorderControlPlane(RecordingStageControlPlane):
            def __init__(self) -> None:
                super().__init__()
                self.admin_results: list[AdminResultMessage] = []

            async def send_admin_result(self, msg: AdminResultMessage) -> None:
                self.admin_results.append(msg)

        class LeaderScheduler(FakeScheduler):
            tp_size = 2
            tp_rank = 0

            def can_flush_prefix_cache(self) -> tuple[bool, str | None]:
                return True, None

            def admin(
                self, action: str, payload: dict[str, object] | None = None
            ) -> dict[str, object]:
                del payload
                if action == ADMIN_FLUSH_CACHE:
                    return {
                        "success": True,
                        "message": "ok",
                        "data": {"prefix_cache": "flushed"},
                    }
                else:
                    return {
                        "success": True,
                        "message": "ok",
                        "data": {"prefix_cache": {"cached_tokens": 7}},
                    }

        caches = StageCacheRegistry()
        with stage_cache_scope(caches):
            cache = StageOutputCache(name="encoder")
        cache.put("k1", "v1")

        follower_queue: queue.Queue[AdminResultMessage] = queue.Queue()
        fanout = TPLeaderFanout(
            "ar",
            follower_work_queues=[],
            follower_admin_result_queues=[follower_queue],  # type: ignore[list-item]
            follower_abort_queues=[],
        )
        control = AdminRecorderControlPlane()
        stage = Stage(
            name="ar",
            role="leader",
            get_next=lambda _rid, _out: None,
            gpu_id=None,
            endpoints={},
            control_plane=control,
            relay=FakeRelay(),
            scheduler=LeaderScheduler(),
            tp_fanout=fanout,
            stage_caches=caches,
        )

        follower_queue.put(
            AdminResultMessage(
                result=AdminResult(
                    op_id="op-flush",
                    stage="ar",
                    action=ADMIN_FLUSH_CACHE,
                    success=True,
                    message="ok",
                    data={"prefix_cache": "flushed"},
                    rank=1,
                    role="follower",
                )
            )
        )
        await stage.on_admin(
            AdminMessage(
                operation=AdminOperation(
                    op_id="op-flush",
                    action=ADMIN_FLUSH_CACHE,
                    payload={"_deadline": time.monotonic() + 30.0},
                )
            )
        )

        follower_queue.put(
            AdminResultMessage(
                result=AdminResult(
                    op_id="op-stats",
                    stage="ar",
                    action=ADMIN_CACHE_STATS,
                    success=True,
                    message="ok",
                    data={"prefix_cache": {"cached_tokens": 7}},
                    rank=1,
                    role="follower",
                )
            )
        )
        await stage.on_admin(
            AdminMessage(
                operation=AdminOperation(
                    op_id="op-stats",
                    action=ADMIN_CACHE_STATS,
                    payload={"_deadline": time.monotonic() + 30.0},
                )
            )
        )

        assert len(control.admin_results) == 2
        flush_res = control.admin_results[0].result
        stats_res = control.admin_results[1].result
        assert flush_res.success is True
        assert flush_res.rank == 0
        assert flush_res.role == "leader"
        assert flush_res.data["tp_size"] == 2
        assert flush_res.data["cleared_stage_caches"] == ["encoder:1"]
        assert cache.cache_stats()["entries"] == 0
        assert stats_res.success is True
        assert stats_res.rank == 0
        assert stats_res.role == "leader"
        assert stats_res.data["tp_size"] == 2

    asyncio.run(run())


def test_flush_stage_caches_skips_clear_when_deadline_expires_after_scheduler() -> None:
    async def run() -> None:
        class SlowFlushScheduler(FakeScheduler):
            tp_size = 1

            def can_flush_prefix_cache(self) -> tuple[bool, str | None]:
                return True, None

            def admin(
                self, action: str, payload: dict[str, object] | None = None
            ) -> dict[str, object]:
                del action
                assert payload is not None
                # Simulate deadline elapsing during prefix cache flush before stage cache clear.
                payload["_deadline"] = time.monotonic() - 1.0
                return {
                    "success": True,
                    "message": "ok",
                    "data": {"prefix_cache": "flushed"},
                }

        caches = StageCacheRegistry()
        with stage_cache_scope(caches):
            cache = StageOutputCache(name="encoder")
        cache.put("k1", "v1")

        stage = Stage(
            name="ar",
            role="single",
            get_next=lambda _rid, _out: None,
            gpu_id=None,
            endpoints={},
            control_plane=RecordingStageControlPlane(),
            relay=FakeRelay(),
            scheduler=SlowFlushScheduler(),
            stage_caches=caches,
        )

        res = await stage.run_admin_operation(
            AdminOperation(
                op_id="op-late-stage-cache",
                action=ADMIN_FLUSH_CACHE,
                payload={"_deadline": time.monotonic() + 30.0},
            )
        )
        assert res.success is False
        assert res.data["expired"] is True
        assert res.data["prefix_cache"] == "flushed"
        assert res.data["cleared_stage_caches"] == []
        assert cache.cache_stats()["entries"] == 1

    asyncio.run(run())


def test_pd_decode_admission_preserves_request_generation() -> None:
    from sglang_omni.proto import KVBufferSpec, KVPoolLayout, KVTransferPrepareMessage
    from sglang_omni.scheduling.pd_utils import (
        DecodeContinuation,
        DecodeKVReceiver,
        ReservedKV,
    )

    class StubAllocator:
        def available_size(self) -> int:
            return 8

        def alloc(self, count: int) -> torch.Tensor:
            return torch.arange(count, dtype=torch.int64)

        def free(self, _slots: torch.Tensor) -> None:
            pass

    admissions: queue.SimpleQueue = queue.SimpleQueue()
    receiver = DecodeKVReceiver(
        pool_id="decode:kv",
        allocator=StubAllocator(),
        admissions=admissions,
        resume_schema="test",
        lifecycle_lock=threading.RLock(),
    )
    payload = StagePayload(
        request_id="req-pd",
        request=OmniRequest(inputs="hi", params={"stream": True}),
        data={"prompt": [1, 2]},
    )
    continuation = DecodeContinuation(
        request_id="req-pd",
        transfer_id="tx-1",
        origin_input_ids=[1, 2],
        output_ids=[3],
        vocab_size=32,
        sampling_params={},
        stage_payload=payload.to_dict(),
    )
    prepare = KVTransferPrepareMessage(
        request_id="req-pd",
        from_stage="prefill",
        to_stage="decode",
        transfer_id="tx-1",
        source_pool_id="prefill:kv",
        target_pool_id="decode:kv",
        source_page_indices=(0, 1),
        source_layout=KVPoolLayout("test", 1, (KVBufferSpec("kv", 4),)),
        metadata={
            "decode_continuation": continuation.encode(),
            "replica_bindings": {"detokenize": 0},
            "generation": 7,
        },
    )
    dest = receiver.reserve(prepare)
    receiver.commit(prepare, dest)
    admission = admissions.get_nowait()
    assert isinstance(admission.allocation, ReservedKV)
    assert admission.generation == 7
    assert admission.replica_bindings == {"detokenize": 0}

    # Verify Stage.outbox admitted path records the transferred generation.
    async def run_stage_admitted() -> None:
        scheduler = FakeScheduler()
        stage = Stage(
            name="decode",
            role="single",
            get_next=lambda _rid, _out: None,
            gpu_id=None,
            endpoints={},
            control_plane=RecordingStageControlPlane(),
            relay=FakeRelay(),
            scheduler=scheduler,
        )
        stage.record_completed_request_id("req-pd", 6)
        scheduler.outbox.put(
            OutgoingMessage(
                request_id="req-pd",
                type="admitted",
                metadata={
                    "replica_bindings": admission.replica_bindings,
                    "generation": admission.generation,
                },
            )
        )
        scheduler.outbox.put(OutgoingMessage(request_id="", type="wakeup"))
        await stage.drain_outbox_external()
        assert stage.request_generations["req-pd"] == 7
        assert "req-pd" not in stage.completed_requests
        assert "req-pd" in stage.active_requests
        assert stage.replica_bindings["req-pd"] == {"detokenize": 0}

    asyncio.run(run_stage_admitted())
