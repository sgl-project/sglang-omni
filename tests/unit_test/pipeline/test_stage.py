# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import logging
import pickle
import threading
import time
import weakref
from typing import Literal
from unittest.mock import Mock

import pytest
import torch
import zmq.asyncio

import sglang_omni.platforms as platforms
from sglang_omni.comm import stage_io
from sglang_omni.comm.data_ref import DataRef, TransportKind
from sglang_omni.pipeline.control_plane import (
    ControlPlaneContext,
    PullSocket,
    PushSocket,
    deserialize_message,
    serialize_message,
)
from sglang_omni.pipeline.local_dispatch import LocalStageDispatcher
from sglang_omni.pipeline.stage import runtime as stage_runtime_module
from sglang_omni.pipeline.stage.input import AggregatedInput
from sglang_omni.pipeline.stage.runtime import Stage
from sglang_omni.pipeline.stage.stream_queue import StreamQueue
from sglang_omni.pipeline.stage_workers import StageLaunchConfig, construct_stage
from sglang_omni.pipeline.tp_control import TPWorkMessage
from sglang_omni.proto import (
    CompleteMessage,
    DataReadyMessage,
    ShutdownMessage,
    StagePayload,
    SubmitMessage,
)
from sglang_omni.proto.messages import (
    AbortMessage,
    StreamChunkBatchMessage,
    StreamMessage,
)
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
)
from sglang_omni.proto.streams import CONTROL, SESSION_CONTROL, YIELD_OUTPUT
from sglang_omni.scheduling import omni_scheduler as omni_scheduler_module
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.session import SessionHooks, SessionScheduler
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.scheduling.threaded_simple_scheduler import ThreadedSimpleScheduler
from tests.unit_test.fixtures.pipeline_fakes import (
    EventLog,
    FakeRelay,
    FakeScheduler,
    RecordingStageControlPlane,
    collect_event_names,
    fake_factory_path,
    make_noop_projector,
    make_result_message,
    make_stage_payload,
    make_stream_message,
    make_tensor_payload,
    tensor_equal,
)
from tests.unit_test.pipeline.helpers import make_stage


@pytest.fixture(autouse=True)
def cuda_ipc_capable_platform(monkeypatch):
    """These stage tests assert the cuda_ipc transport contract on any host, so pin
    the policy that supplies it rather than the host's own platform.
    """
    monkeypatch.setattr(
        platforms.current_platform,
        "get_intra_node_transport",
        lambda: TransportKind.CUDA_IPC,
        raising=False,
    )


class CloseAwareControlPlane(RecordingStageControlPlane):
    async def recv(self):
        while not self.closed:
            await asyncio.sleep(0)
        raise RuntimeError("control plane closed")


def test_aggregated_input_waits_per_request_without_cross_talk() -> None:
    """Preserves per-request fan-in isolation when requests interleave."""
    handler = AggregatedInput(
        {"preprocess", "image"},
        lambda payloads: make_stage_payload(data={"sources": sorted(payloads)}),
    )

    assert handler.receive("req-1", "preprocess", make_stage_payload()) is None
    assert handler.receive("req-2", "preprocess", make_stage_payload()) is None
    req2 = handler.receive("req-2", "image", make_stage_payload())
    req1 = handler.receive("req-1", "image", make_stage_payload())

    assert req2.data == {"sources": ["image", "preprocess"]}
    assert req1.data == {"sources": ["image", "preprocess"]}


def test_aggregated_input_supports_request_dynamic_source_sets() -> None:
    """Preserves early-arriving payloads while narrowing fan-in per request."""

    def expected_sources(request_id, from_stage, payload):
        del request_id
        if from_stage != "preprocess":
            return None
        return payload.data["expected"]

    handler = AggregatedInput(
        {"preprocess", "image", "audio"},
        lambda payloads: make_stage_payload(data={"sources": sorted(payloads)}),
        expected_sources_fn=expected_sources,
    )

    assert handler.receive("req-audio", "audio", make_stage_payload()) is None
    audio = handler.receive(
        "req-audio",
        "preprocess",
        make_stage_payload(data={"expected": ["preprocess", "audio"]}),
    )
    assert audio.data == {"sources": ["audio", "preprocess"]}

    text = handler.receive(
        "req-text",
        "preprocess",
        make_stage_payload(data={"expected": ["preprocess"]}),
    )
    assert text.data == {"sources": ["preprocess"]}


def test_aggregated_input_rejects_dynamic_sources_outside_static_fanin() -> None:
    def invalid_sources(request_id, from_stage, payload):
        del request_id, from_stage, payload
        return ["preprocess", "audio"]

    handler = AggregatedInput(
        {"preprocess", "image"},
        lambda payloads: make_stage_payload(data={"sources": sorted(payloads)}),
        expected_sources_fn=invalid_sources,
    )

    with pytest.raises(ValueError, match="outside static wait_for"):
        handler.receive("req-1", "preprocess", make_stage_payload())


def test_stage_routes_results_streams_and_clears_abort_state(monkeypatch) -> None:
    """Preserves result routing, stream forwarding, and abort cleanup."""

    monkeypatch.setattr(
        platforms.current_platform, "device_type", "cuda", raising=False
    )

    async def run() -> None:
        relay = FakeRelay()
        scheduler = FakeScheduler()
        control_plane = RecordingStageControlPlane()
        stage_obj = make_stage(
            name="thinker",
            get_next=lambda request_id, output: "decode",
            endpoints={"decode": "inproc://decode", "talker": "inproc://talker"},
            project_payload={"decode": make_noop_projector("decode-only")},
            stream_targets=["talker"],
            relay=relay,
            scheduler=scheduler,
            control_plane=control_plane,
        )
        stage_obj.active_requests.add("req-1")
        scheduler.outbox.put(make_stream_message("req-1", data=torch.tensor([7])))
        scheduler.outbox.put(make_result_message("req-1", data={"answer": 1}))

        stage_obj.end_outbox_drain()
        await stage_obj.drain_outbox()

        decode_msg = next(
            msg for target, _, msg in control_plane.sent_to_stage if target == "decode"
        )
        restored = await stage_io.read_payload(
            relay, "req-1", DataRef.from_dict(decode_msg.data_ref)
        )
        assert restored.data == {"marker": "decode-only", "data": {"answer": 1}}
        stream_msg = next(
            msg
            for target, _, msg in control_plane.sent_to_stage
            if target == "talker" and isinstance(msg, StreamChunkBatchMessage)
        )
        assert stream_msg.chunk_ids == [0]

        stage_obj.stream_queue = StreamQueue()
        stage_obj.stream_queue.open("req-1")
        stage_obj.on_abort("req-1")

        assert "req-1" in stage_obj.aborted
        assert relay.cleaned[-1] == "req-1"
        assert scheduler.aborted == ["req-1"]
        assert not stage_obj.stream_queue.has("req-1")

    asyncio.run(run())


class FirstAbortFailsScheduler(FakeScheduler):
    def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)
        if len(self.aborted) == 1:
            raise RuntimeError("release_kv_cache failed")
        else:
            pass


def test_abort_listener_applies_later_aborts_after_one_fails(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A scheduler abort that raises must not stop the stage from applying later aborts."""

    async def run() -> None:
        scheduler = FirstAbortFailsScheduler()
        control_plane = RecordingStageControlPlane()
        stage_obj = make_stage(
            name="asr", scheduler=scheduler, control_plane=control_plane
        )
        stage_obj.running = True
        control_plane.abort_inbox.put_nowait(AbortMessage(request_id="req-1"))
        control_plane.abort_inbox.put_nowait(AbortMessage(request_id="req-2"))

        listener = asyncio.create_task(stage_obj.abort_listener())
        await asyncio.sleep(0)

        assert scheduler.aborted == ["req-1", "req-2"]
        assert not listener.done()
        assert "Stage asr failed to abort request req-1" in caplog.text
        listener.cancel()
        await listener

    with caplog.at_level(logging.ERROR):
        asyncio.run(run())


class AbortReceiveFailsControlPlane(CloseAwareControlPlane):
    async def recv_abort(self) -> AbortMessage:
        raise RuntimeError("abort socket failed")


def test_stage_run_raises_when_abort_receive_fails() -> None:
    """A broken abort channel must fail the stage instead of leaving it serving without aborts."""
    reported = threading.Event()

    async def run() -> None:
        stage_obj = make_stage(
            scheduler=FakeScheduler(),
            control_plane=AbortReceiveFailsControlPlane(),
            process_failure_callback=reported.set,
        )
        with pytest.raises(RuntimeError, match="abort socket failed"):
            await asyncio.wait_for(stage_obj.run(), timeout=2.0)
        assert isinstance(stage_obj.background_task_error, RuntimeError)
        assert str(stage_obj.background_task_error) == "abort socket failed"

    asyncio.run(run())
    assert reported.is_set()


def test_stage_process_rejects_dynamic_targets_outside_static_topology() -> None:
    spec = StageLaunchConfig(
        stage_name="thinker",
        factory=fake_factory_path("make_scheduler"),
        next_stages=["decode"],
        route_fn=fake_factory_path("route_to_undeclared_talker"),
        stream_targets=["decode"],
        stream_done_to_fn=fake_factory_path("stream_done_to_undeclared_talker"),
        recv_endpoint="inproc://thinker",
        coordinator_endpoint="inproc://coordinator",
        abort_endpoint="inproc://abort",
        stage_endpoints={
            "decode": "inproc://decode",
            "talker": "inproc://talker",
        },
        comm_config={"slot_size_mb": 1},
    )
    stage_obj = construct_stage(spec, logging.getLogger(__name__))
    payload = make_stage_payload()

    with pytest.raises(ValueError, match="route_fn.*outside the static topology"):
        stage_obj.get_next("req-1", payload)

    with pytest.raises(
        ValueError, match="stream_done_to_fn.*outside the static topology"
    ):
        stage_obj.get_stream_done_targets("req-1", payload)


def test_stage_process_rejects_dynamic_wait_sources_outside_static_fanin() -> None:
    spec = StageLaunchConfig(
        stage_name="aggregate",
        factory=fake_factory_path("make_scheduler"),
        next_stages="decode",
        wait_for=["preprocess", "thinker"],
        wait_for_fn=fake_factory_path("wait_sources_to_undeclared_stage"),
        merge_fn=fake_factory_path("merge_payloads"),
        recv_endpoint="inproc://aggregate",
        coordinator_endpoint="inproc://coordinator",
        abort_endpoint="inproc://abort",
        stage_endpoints={"decode": "inproc://decode"},
        comm_config={"slot_size_mb": 1},
    )
    stage_obj = construct_stage(spec, logging.getLogger(__name__))

    with pytest.raises(ValueError, match="outside static wait_for"):
        stage_obj.input_handler.receive("req-1", "preprocess", make_stage_payload())


def test_stage_process_accepts_iterable_dynamic_wait_sources() -> None:
    spec = StageLaunchConfig(
        stage_name="aggregate",
        factory=fake_factory_path("make_scheduler"),
        next_stages="decode",
        wait_for=["preprocess", "thinker"],
        wait_for_fn=fake_factory_path("tuple_wait_sources"),
        merge_fn=fake_factory_path("merge_payloads"),
        recv_endpoint="inproc://aggregate",
        coordinator_endpoint="inproc://coordinator",
        abort_endpoint="inproc://abort",
        stage_endpoints={"decode": "inproc://decode"},
        comm_config={"slot_size_mb": 1},
    )
    stage_obj = construct_stage(spec, logging.getLogger(__name__))

    assert (
        stage_obj.input_handler.receive("req-1", "preprocess", make_stage_payload())
        is None
    )
    merged = stage_obj.input_handler.receive("req-1", "thinker", make_stage_payload())

    assert merged is not None
    assert merged.data["merged_sources"] == ["preprocess", "thinker"]


@pytest.mark.parametrize("role", ["single", "follower"])
def test_idle_stage_releases_processed_payloads(
    role: Literal["single", "follower"]
) -> None:
    """The stage held the last request and result while waiting for more work."""

    async def run() -> None:
        control_plane = RecordingStageControlPlane()
        scheduler = FakeScheduler()
        stage = make_stage(role=role, scheduler=scheduler, control_plane=control_plane)
        running = asyncio.create_task(stage.run())
        try:
            payload = make_stage_payload()
            request_reference = weakref.ref(payload)
            message_type = TPWorkMessage if role == "follower" else SubmitMessage
            control_plane.inbox.put_nowait(message_type("req-1", payload))
            received = await asyncio.to_thread(scheduler.inbox.get, timeout=2)
            assert received.data is payload
            del received, payload

            result = make_result_message()
            result_released = threading.Event()
            weakref.finalize(result.data, result_released.set)
            scheduler.outbox.put(result)
            del result
            assert await asyncio.to_thread(result_released.wait, 2)
            assert request_reference() is None
            assert [message.result for message in control_plane.completions] == (
                [] if role == "follower" else [{"result": "ok"}]
            )
            assert not running.done()
        finally:
            control_plane.inbox.put_nowait(ShutdownMessage())
            await asyncio.wait_for(running, timeout=2)

    asyncio.run(run())


def test_stage_run_raises_when_scheduler_thread_crashes() -> None:
    async def run() -> None:
        scheduler = FakeScheduler(fail_start=RuntimeError("boom"))
        reported = threading.Event()
        stage_obj = make_stage(
            scheduler=scheduler,
            control_plane=CloseAwareControlPlane(),
            process_failure_callback=reported.set,
        )

        with pytest.raises(RuntimeError, match="Scheduler thread"):
            await asyncio.wait_for(stage_obj.run(), timeout=2.0)

        assert scheduler.stopped is True
        assert reported.is_set()

    asyncio.run(run())


class BlockingWarmUpHooks(SessionHooks):
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.warm_up_thread_names: list[str] = []

    def warm_up_serving_thread(self) -> None:
        self.warm_up_thread_names.append(threading.current_thread().name)
        self.entered.set()
        self.release.wait()


def test_stage_start_propagates_warmup_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduler = FakeScheduler()
    monkeypatch.setattr(
        scheduler,
        "warm_up_serving_thread",
        Mock(
            spec=scheduler.warm_up_serving_thread,
            side_effect=RuntimeError("warmup failed"),
        ),
    )

    async def run() -> None:
        stage = make_stage(scheduler=scheduler)
        try:
            with pytest.raises(RuntimeError, match="warmup failed"):
                await asyncio.wait_for(stage.start(), timeout=2.0)
        finally:
            await stage.stop()

    asyncio.run(run())


def test_stage_starts_only_after_its_session_hooks_warm_the_scheduler_thread() -> None:
    async def run() -> None:
        hooks = BlockingWarmUpHooks()
        scheduler = SessionScheduler(hooks)
        stage_obj = make_stage(name="speech", scheduler=scheduler)
        start_task = asyncio.create_task(stage_obj.start())
        assert await asyncio.to_thread(hooks.entered.wait, 1.0)
        assert not start_task.done()

        hooks.release.set()
        await asyncio.wait_for(start_task, timeout=1.0)
        assert hooks.warm_up_thread_names == ["scheduler-speech"]
        await stage_obj.stop()

    asyncio.run(run())


@pytest.mark.parametrize(
    "scheduler_kind", ["serial", "serial-finishing", "threaded-full"]
)
def test_idle_stage_blocks_without_timed_polls_until_shutdown(
    monkeypatch, scheduler_kind: str
) -> None:
    release = threading.Event()
    held = threading.Event()

    def hold(payload: str) -> str:
        held.set()
        release.wait(timeout=5.0)
        return payload

    if scheduler_kind == "serial":
        scheduler = SimpleScheduler(lambda payload: payload)
    elif scheduler_kind == "serial-finishing":
        # Two requests finish while the stage waits for its stopped scheduler,
        # and the second result publishes after the drain caught up.
        scheduler = SimpleScheduler(
            hold,
            batch_compute_fn=lambda payloads: [hold(p) for p in payloads],
            max_batch_size=2,
            max_batch_wait_ms=1000,
        )
        stop = scheduler.stop
        publish = scheduler.outbox.put

        def publish_apart(message, *args, **kwargs):
            if message.request_id == "late-1":
                time.sleep(0.2)
            else:
                pass
            publish(message, *args, **kwargs)

        monkeypatch.setattr(scheduler.outbox, "put", publish_apart)

        def stop_then_finish() -> None:
            stop()
            threading.Timer(0.2, release.set).start()

        monkeypatch.setattr(scheduler, "stop", stop_then_finish)
    else:
        # The held request takes the only slot, so the scheduler waits for capacity.
        scheduler = ThreadedSimpleScheduler(hold, max_concurrency=1)
        scheduler.inbox.put(IncomingMessage("held", "new_request", "held"))
    timed_reads: list[str] = []
    for name, queue_obj in (("inbox", scheduler.inbox), ("outbox", scheduler.outbox)):

        def record_timed_read(block=True, timeout=None, name=name, read=queue_obj.get):
            if block and timeout is not None:
                timed_reads.append(name)
            return read(block, timeout)

        monkeypatch.setattr(queue_obj, "get", record_timed_read)

    async def run() -> None:
        control_plane = RecordingStageControlPlane()
        stage_obj = make_stage(scheduler=scheduler, control_plane=control_plane)
        run_task = asyncio.create_task(stage_obj.run())
        if scheduler_kind == "serial-finishing":
            for request_id in ("late-0", "late-1"):
                control_plane.inbox.put_nowait(
                    SubmitMessage(
                        request_id=request_id,
                        data=make_stage_payload(request_id=request_id),
                    )
                )
            assert await asyncio.to_thread(held.wait, 5.0)
        else:
            pass
        await asyncio.sleep(0.3)
        if scheduler_kind != "serial-finishing":
            assert timed_reads == []
        else:
            # Its batch window may wait on the inbox with a deadline.
            pass

        control_plane.inbox.put_nowait(ShutdownMessage())
        await asyncio.wait_for(run_task, timeout=2.0)
        assert stage_obj.scheduler_thread is None
        # A result published while the scheduler stopped still completes.
        assert [c.request_id for c in control_plane.completions] == (
            ["late-0", "late-1"] if scheduler_kind == "serial-finishing" else []
        )
        # The drain's waiter thread ends with the stage.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and any(
            thread.name.startswith("outbox-stage") for thread in threading.enumerate()
        ):
            await asyncio.sleep(0.01)
        assert not any(
            thread.name.startswith("outbox-stage") for thread in threading.enumerate()
        )

    try:
        asyncio.run(run())
    finally:
        release.set()


def test_stage_stop_waits_for_scheduler_model_path_terminalization(
    monkeypatch,
) -> None:
    async def run() -> None:
        entered = threading.Event()
        release = threading.Event()
        stop_called = threading.Event()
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
        scheduler.prefill_start_done = {"req-active"}
        scheduler.prefill_end_done = set()
        scheduler.request_build_executor = None
        scheduler.request_admission_lock = threading.RLock()
        scheduler.pending_request_admissions = {}
        scheduler.shutdown_lock = threading.Lock()
        scheduler.shutdown_callback = None
        scheduler.async_d2h_worker = None

        def run_loop() -> None:
            entered.set()
            release.wait()

        scheduler.event_loop_normal = run_loop
        stop_scheduler = scheduler.stop

        def stop() -> None:
            stop_scheduler()
            stop_called.set()

        scheduler.stop = stop
        stage_obj = make_stage(scheduler=scheduler)

        await stage_obj.start()
        assert await asyncio.to_thread(entered.wait, 1.0)

        stop_task = asyncio.create_task(stage_obj.stop())
        assert await asyncio.to_thread(stop_called.wait, 1.0)
        await asyncio.sleep(0)
        assert not stop_task.done()

        release.set()
        await asyncio.wait_for(stop_task, timeout=1.0)

        assert stage_obj.scheduler_thread is None
        assert scheduler.prefill_start_done == set()
        assert model_path_ends == [("req-active", "aborted")]

    asyncio.run(run())


def test_stage_stop_warns_but_succeeds_on_a_stuck_scheduler_thread(
    monkeypatch, caplog
) -> None:
    async def run() -> None:
        entered = threading.Event()
        release = threading.Event()
        scheduler = object.__new__(OmniScheduler)
        scheduler.enable_async_decode = False
        scheduler.enable_overlap = False
        scheduler.should_run_top_priority_stream = False
        scheduler.prefill_start_done = set()
        scheduler.prefill_end_done = set()
        scheduler.request_build_executor = None
        scheduler.request_admission_lock = threading.RLock()
        scheduler.pending_request_admissions = {}
        scheduler.shutdown_lock = threading.Lock()
        scheduler.shutdown_callback = None
        scheduler.async_d2h_worker = None

        def run_loop() -> None:
            entered.set()
            release.wait()

        scheduler.event_loop_normal = run_loop
        stage_obj = make_stage(scheduler=scheduler)
        monkeypatch.setattr(
            stage_runtime_module,
            "_SCHEDULER_THREAD_JOIN_TIMEOUT_S",
            0.01,
        )

        await stage_obj.start()
        assert await asyncio.to_thread(entered.wait, 1.0)

        try:
            # Shutdown must not start failing because of this join; the stage
            # only waits so the scheduler thread can flush its terminal events.
            with caplog.at_level(logging.WARNING):
                await stage_obj.stop()
            assert "scheduler thread did not stop within" in caplog.text
            assert stage_obj.scheduler_thread is not None
            assert stage_obj.scheduler_thread.is_alive()
        finally:
            release.set()
            if stage_obj.scheduler_thread is not None:
                await asyncio.to_thread(stage_obj.scheduler_thread.join, 1.0)

    asyncio.run(run())


def test_spec_stage_stop_retains_communication_until_inflight_work_drains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid speculative drain used to hard-exit when the local join timeout elapsed."""

    async def run() -> None:
        entered = threading.Event()
        release = threading.Event()
        joining = threading.Event()
        drained = threading.Event()
        join_timeouts: list[float | None] = []
        scheduler = FakeScheduler()
        scheduler.enable_overlap = True

        def forward() -> None:
            entered.set()
            release.wait()
            drained.set()

        scheduler.start = forward
        relay = FakeRelay()
        stage = make_stage(scheduler=scheduler, relay=relay)
        monkeypatch.setattr(stage_runtime_module, "_SCHEDULER_THREAD_JOIN_TIMEOUT_S", 0)
        monkeypatch.setattr(
            stage_runtime_module,
            "terminate_gpu_worker",
            Mock(side_effect=RuntimeError("unexpected hard exit")),
            raising=False,
        )
        await stage.start()
        assert await asyncio.to_thread(entered.wait, 2)
        thread = stage.scheduler_thread
        original_join = thread.join

        def join(timeout: float | None = None) -> None:
            join_timeouts.append(timeout)
            joining.set()
            original_join(timeout)

        monkeypatch.setattr(thread, "join", join)
        stopping = asyncio.create_task(stage.stop())
        try:
            assert await asyncio.to_thread(joining.wait, 2)
            assert join_timeouts == [None]
            assert not stopping.done()
            assert not stage.control_plane.closed
            assert not relay.closed
            assert not drained.is_set()
        finally:
            release.set()
            await asyncio.wait_for(stopping, 2)
        assert drained.is_set()
        assert not thread.is_alive()
        assert stage.control_plane.closed and relay.closed

    asyncio.run(run())


def test_relay_payload_and_cross_gpu_stream_contracts() -> None:
    """Preserves tensor payload round-trips and stream control-before-wait ordering."""

    async def run() -> None:
        relay = FakeRelay()
        payload = make_tensor_payload()
        data_ref, op = await stage_io.write_payload(
            relay,
            payload.request_id,
            payload,
            transport=TransportKind.SHM,
        )
        await op.wait_for_completion()
        restored = await stage_io.read_payload(relay, payload.request_id, data_ref)
        assert tensor_equal(restored.data, payload.data)

        log = EventLog()
        stream_relay = FakeRelay(log=log)
        control_plane = RecordingStageControlPlane()
        control_plane.log = log
        stream_ref, stream_ops = await stage_io.write_stream_chunk(
            stream_relay,
            request_id="req-1",
            data=torch.tensor([1, 2, 3]),
            target_stage="talker",
            from_stage="thinker",
            chunk_id=0,
            metadata={"token_id": 1, "hidden": torch.tensor([4])},
            transport=TransportKind.SHM,
        )
        await control_plane.send_to_stage(
            "talker",
            "inproc://talker",
            DataReadyMessage(
                request_id="req-1",
                from_stage="thinker",
                to_stage="talker",
                data_ref=stream_ref.to_dict(),
                chunk_id=0,
            ),
        )
        for op in stream_ops:
            op.mark_receiver_done()
            await op.wait_for_completion()

        names = collect_event_names(log)
        assert names.index("stage_cp_send_to_stage") < names.index("op_wait")
        msg = control_plane.sent_to_stage[0][2]
        stream_ref = DataRef.from_dict(msg.data_ref)
        assert stream_ref.metadata["token_id"] == 1
        assert [ref.path for ref in stream_ref.metadata_tensors] == ["hidden"]

    asyncio.run(run())


@pytest.mark.parametrize("stream", [False, True])
def test_audio_messages_survive_queued_sends(monkeypatch, stream: bool) -> None:
    async def run() -> None:
        context = zmq.asyncio.Context()
        monkeypatch.setattr(ControlPlaneContext, "context", context)
        receiver = PullSocket("inproc://audio")
        sender = PushSocket(receiver.endpoint)
        await receiver.start()
        await sender.connect()
        accepted = Mock()
        sizes = (zmq.COPY_THRESHOLD - 1, zmq.COPY_THRESHOLD, 2**20, 2, 2**21)
        try:
            for index, size in enumerate(sizes):
                audio = bytes([index]) * size
                payload = {"audio_data": memoryview(audio) if index % 2 else audio}
                if stream:
                    message = StreamMessage(
                        request_id=str(index), from_stage="vocoder", chunk=payload
                    )
                else:
                    message = CompleteMessage(
                        request_id=str(index),
                        from_stage="vocoder",
                        success=True,
                        result=payload,
                    )
                await sender.send(message, on_submitted=accepted)
            assert accepted.call_count == len(sizes)
            for index, size in enumerate(sizes):
                if index == 0:
                    received = await asyncio.wait_for(receiver.recv(), timeout=2)
                else:
                    received = await receiver.recv_nowait()
                assert received.request_id == str(index)
                expected = {"audio_data": bytes([index]) * size}
                if stream:
                    assert isinstance(received, StreamMessage)
                    assert received.chunk == expected
                else:
                    assert isinstance(received, CompleteMessage)
                    assert received.result == expected
            assert await receiver.recv_nowait() is None
        finally:
            sender.close()
            receiver.close()
            context.destroy(linger=0)

    asyncio.run(run())


@pytest.mark.parametrize("accepted", [False, True])
def test_audio_send_cancellation_reports_transport_acceptance(accepted) -> None:
    async def run() -> None:
        message = CompleteMessage(
            request_id="audio",
            from_stage="vocoder",
            success=True,
            result={"audio_data": bytes(zmq.COPY_THRESHOLD)},
        )
        raw = asyncio.get_running_loop().create_future()
        sender = PushSocket("unused")
        sender.socket = Mock()
        sender.socket.send_multipart.return_value = raw
        submitted = Mock()
        pending = asyncio.create_task(sender.send(message, on_submitted=submitted))
        await asyncio.sleep(0)
        sender.socket.send_multipart.assert_called_once()
        header, audio = sender.socket.send_multipart.call_args.args[0]
        assert deserialize_message(header).result == {"audio_data": None}
        assert audio is message.result["audio_data"]
        assert sender.socket.send_multipart.call_args.kwargs == {"copy": False}
        if accepted:
            raw.set_result(None)
        else:
            pass
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert submitted.call_count == int(accepted)

    asyncio.run(run())


@pytest.mark.parametrize("legacy_header", [False, True])
def test_payload_header_round_trips_binary_control_plane(
    legacy_header: bool,
) -> None:
    async def run() -> None:
        relay = FakeRelay()
        payload = make_stage_payload(
            request_id="binary-header",
            data={"hidden": torch.arange(32, dtype=torch.bfloat16).reshape(4, 8)},
        )
        payload.request.params = {"seed": 42, "temperature": 0.7}
        payload.request.metadata = {"ref_audio": b"\x00\xff\x01" * 4096}
        reference, operation = await stage_io.write_payload(
            relay, payload.request_id, payload, transport=TransportKind.SHM
        )
        assert isinstance(reference.header, bytes)
        serialized = reference.to_dict()
        if legacy_header:
            serialized["header"] = base64.b64encode(reference.header).decode("ascii")
        else:
            pass
        message = DataReadyMessage(
            request_id=payload.request_id,
            from_stage="thinker",
            to_stage="talker",
            data_ref=serialized,
        )
        received = deserialize_message(serialize_message(message))
        received_reference = DataRef.from_dict(received.data_ref)
        assert received_reference.header == reference.header
        restored = await stage_io.read_payload(
            relay, payload.request_id, received_reference
        )
        assert tensor_equal(restored.data, payload.data)
        assert restored.request.params == payload.request.params
        assert restored.request.metadata == payload.request.metadata
        operation.mark_receiver_done()
        await operation.wait_for_completion()

    asyncio.run(run())


@pytest.mark.parametrize("invalid_header", [42, [], {}, bytearray(b"header")])
def test_payload_header_rejects_invalid_wire_type(invalid_header) -> None:
    async def run() -> None:
        relay = FakeRelay()
        reference, operation = await stage_io.write_payload(
            relay,
            "invalid-header",
            make_stage_payload(request_id="invalid-header"),
            transport=TransportKind.SHM,
        )
        serialized = reference.to_dict()
        serialized["header"] = invalid_header
        with pytest.raises(TypeError, match="header must be"):
            DataRef.from_dict(serialized)
        operation.mark_receiver_done()
        await operation.wait_for_completion()

    asyncio.run(run())


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_payload_round_trip_preserves_cpu_tensor_devices() -> None:
    async def run() -> None:
        relay = FakeRelay(device="cuda:0")
        payload = make_stage_payload(
            request_id="req-mixed-devices",
            data={
                "embeds": torch.arange(4, device="cuda:0"),
                "grid": torch.ones(1, dtype=torch.long),
            },
        )

        data_ref, _ = await stage_io.write_payload(
            relay,
            payload.request_id,
            payload,
            transport=TransportKind.CUDA_IPC,
        )
        restored = await stage_io.read_payload(relay, payload.request_id, data_ref)

        assert restored.data["embeds"].device.type == "cuda"
        assert restored.data["grid"].device.type == "cpu"
        assert torch.equal(restored.data["grid"], torch.ones(1, dtype=torch.long))

    asyncio.run(run())


def test_stage_relay_read_failure_completes_with_error() -> None:
    """Preserves failure reporting when a stage cannot read its relay payload."""

    async def run() -> None:
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        stage_obj = make_stage(
            relay=relay,
            control_plane=control_plane,
            endpoints={"upstream": "inproc://upstream"},
        )
        payload = make_stage_payload(request_id="req-1")
        data_ref, _ = await stage_io.write_payload(
            relay,
            "req-1",
            payload,
            transport=TransportKind.SHM,
        )
        relay.fail_get = RuntimeError("read failed")

        await stage_obj.on_data_ready(
            DataReadyMessage("req-1", "upstream", "stage", data_ref.to_dict())
        )

        assert control_plane.completions[0].success is False
        assert "relay read failed" in control_plane.completions[0].error
        assert relay.cleaned[-1] == "req-1"

    asyncio.run(run())


def test_stage_uses_dynamic_route_and_stream_done_targets() -> None:
    async def run() -> None:
        control_plane = RecordingStageControlPlane()
        stage_obj = make_stage(
            control_plane=control_plane,
            endpoints={"decode": "inproc://decode", "talker": "inproc://talker"},
            get_next=lambda request_id, output: output.request.metadata["next"],
            stream_targets=["talker", "decode"],
            get_stream_done_targets=lambda request_id, output: output.request.metadata[
                "stream_targets"
            ],
        )
        payload = make_stage_payload(request_id="req-1")
        payload.request.metadata["next"] = "decode"
        payload.request.metadata["stream_targets"] = ["decode"]
        stage_obj.active_requests.add("req-1")

        await stage_obj.route_result("req-1", payload)

        stream_done_target, _, stream_done_msg = control_plane.sent_to_stage[0]
        routed_target, _, routed_msg = control_plane.sent_to_stage[1]
        assert stream_done_target == "decode"
        assert isinstance(stream_done_msg, DataReadyMessage)
        assert stream_done_msg.is_done
        assert routed_target == "decode"
        assert isinstance(routed_msg, DataReadyMessage)
        assert not routed_msg.is_done

    asyncio.run(run())


def test_stage_sends_same_process_payload_as_local_object(monkeypatch) -> None:
    events: list[dict] = []
    monkeypatch.setattr(
        "sglang_omni.pipeline.stage.runtime._emit_event",
        lambda **kwargs: events.append(kwargs),
    )

    async def run() -> None:
        dispatcher = LocalStageDispatcher()
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        receiver_scheduler = FakeScheduler()
        receiver = make_stage(name="decode", scheduler=receiver_scheduler)
        sender = make_stage(
            name="thinker",
            endpoints={"decode": "inproc://decode"},
            relay=relay,
            control_plane=control_plane,
            same_process_targets={"decode"},
            local_dispatcher=dispatcher,
        )
        dispatcher.register_many([sender, receiver])

        tensor = torch.arange(4)
        payload = make_stage_payload(request_id="req-local", data={"tensor": tensor})

        await sender.send_to_stage(
            "req-local",
            "decode",
            payload,
            allow_local_object=True,
        )

        assert relay.storage == {}
        assert control_plane.sent_to_stage == []
        queued = receiver_scheduler.inbox.get_nowait()
        assert queued.type == "new_request"
        assert queued.data is payload
        assert queued.data.data["tensor"] is tensor

    asyncio.run(run())

    hop_events = [event for event in events if event["event_name"] == "stage_hop_sent"]
    assert hop_events == [
        {
            "request_id": "req-local",
            "stage": "thinker",
            "event_name": "stage_hop_sent",
            "metadata": {"to_stage": "decode", "transport": "local_object"},
        }
    ]


def test_stage_applies_projector_before_local_object_send() -> None:
    async def run() -> None:
        dispatcher = LocalStageDispatcher()
        receiver_scheduler = FakeScheduler()
        receiver = make_stage(name="decode", scheduler=receiver_scheduler)
        sender = make_stage(
            name="thinker",
            endpoints={"decode": "inproc://decode"},
            project_payload={"decode": make_noop_projector("decode-only")},
            same_process_targets={"decode"},
            local_dispatcher=dispatcher,
        )
        dispatcher.register_many([sender, receiver])

        await sender.send_to_stage(
            "req-local",
            "decode",
            make_stage_payload(request_id="req-local", data={"answer": 7}),
            allow_local_object=True,
        )

        queued = receiver_scheduler.inbox.get_nowait()
        assert queued.data.data == {
            "marker": "decode-only",
            "data": {"answer": 7},
        }

    asyncio.run(run())


def test_stage_local_object_preserves_fan_in_semantics() -> None:
    async def run() -> None:
        dispatcher = LocalStageDispatcher()
        receiver_scheduler = FakeScheduler()
        receiver = make_stage(
            name="aggregate",
            scheduler=receiver_scheduler,
            input_handler=AggregatedInput(
                {"preprocess", "thinker"},
                lambda payloads: make_stage_payload(
                    request_id="req-local",
                    data={
                        "sources": sorted(payloads),
                        "values": {
                            name: payload.data for name, payload in payloads.items()
                        },
                    },
                ),
            ),
        )
        preprocess = make_stage(
            name="preprocess",
            endpoints={"aggregate": "inproc://aggregate"},
            same_process_targets={"aggregate"},
            local_dispatcher=dispatcher,
        )
        thinker = make_stage(
            name="thinker",
            endpoints={"aggregate": "inproc://aggregate"},
            same_process_targets={"aggregate"},
            local_dispatcher=dispatcher,
        )
        dispatcher.register(receiver)

        await preprocess.send_to_stage(
            "req-local",
            "aggregate",
            make_stage_payload(request_id="req-local", data={"p": 1}),
            allow_local_object=True,
        )
        assert receiver_scheduler.inbox.empty()

        await thinker.send_to_stage(
            "req-local",
            "aggregate",
            make_stage_payload(request_id="req-local", data={"t": 2}),
            allow_local_object=True,
        )

        queued = receiver_scheduler.inbox.get_nowait()
        assert queued.type == "new_request"
        assert queued.data.data["sources"] == ["preprocess", "thinker"]
        assert queued.data.data["values"] == {
            "preprocess": {"p": 1},
            "thinker": {"t": 2},
        }

    asyncio.run(run())


def test_stage_fan_out_payloads_materialize_when_local_object_is_unsafe() -> None:
    async def run() -> None:
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        sender = make_stage(
            name="thinker",
            get_next=lambda request_id, output: ["decode", "archive"],
            endpoints={
                "decode": "inproc://decode",
                "archive": "inproc://archive",
            },
            relay=relay,
            control_plane=control_plane,
            same_process_targets={"decode", "archive"},
        )

        await sender.route_result(
            "req-fanout",
            make_stage_payload(request_id="req-fanout", data={"answer": 7}),
        )

        assert [target for target, _, _ in control_plane.sent_to_stage] == [
            "decode",
            "archive",
        ]
        assert control_plane.sent_to_stage[0][2].chunk_id is None
        assert control_plane.sent_to_stage[1][2].chunk_id is None

    asyncio.run(run())


def test_stage_projected_fan_out_payloads_use_local_object_when_isolated() -> None:
    def isolated_projector(marker):
        def project(payload):
            return make_stage_payload(
                request_id=payload.request_id,
                inputs=payload.request.inputs,
                params=payload.request.params,
                data={"marker": marker, "data": dict(payload.data)},
            )

        return project

    async def run() -> None:
        dispatcher = LocalStageDispatcher()
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        decode_scheduler = FakeScheduler()
        archive_scheduler = FakeScheduler()
        decode = make_stage(name="decode", scheduler=decode_scheduler)
        archive = make_stage(name="archive", scheduler=archive_scheduler)
        sender = make_stage(
            name="thinker",
            get_next=lambda request_id, output: ["decode", "archive"],
            endpoints={
                "decode": "inproc://decode",
                "archive": "inproc://archive",
            },
            relay=relay,
            control_plane=control_plane,
            project_payload={
                "decode": isolated_projector("decode-only"),
                "archive": isolated_projector("archive-only"),
            },
            same_process_targets={"decode", "archive"},
            local_dispatcher=dispatcher,
        )
        dispatcher.register_many([sender, decode, archive])

        await sender.route_result(
            "req-fanout",
            make_stage_payload(request_id="req-fanout", data={"answer": 7}),
        )

        assert relay.storage == {}
        assert control_plane.sent_to_stage == []
        decode_msg = decode_scheduler.inbox.get_nowait()
        archive_msg = archive_scheduler.inbox.get_nowait()
        assert decode_msg.data.data == {
            "marker": "decode-only",
            "data": {"answer": 7},
        }
        assert archive_msg.data.data == {
            "marker": "archive-only",
            "data": {"answer": 7},
        }

    asyncio.run(run())


def test_stage_projected_fan_out_requires_isolated_data_container() -> None:
    def shared_data_projector(payload):
        return make_stage_payload(
            request_id=payload.request_id,
            inputs=payload.request.inputs,
            params=payload.request.params,
            data=payload.data,
        )

    async def run() -> None:
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        sender = make_stage(
            name="thinker",
            get_next=lambda request_id, output: ["decode", "archive"],
            endpoints={
                "decode": "inproc://decode",
                "archive": "inproc://archive",
            },
            relay=relay,
            control_plane=control_plane,
            project_payload={
                "decode": shared_data_projector,
                "archive": shared_data_projector,
            },
            same_process_targets={"decode", "archive"},
            local_dispatcher=LocalStageDispatcher(),
        )

        await sender.route_result(
            "req-fanout",
            make_stage_payload(request_id="req-fanout", data={"answer": 7}),
        )

        assert [target for target, _, _ in control_plane.sent_to_stage] == [
            "decode",
            "archive",
        ]
        assert relay.storage

    asyncio.run(run())


def test_stage_projected_fan_out_rejects_nested_mutable_aliases() -> None:
    def shallow_copy_projector(payload):
        return make_stage_payload(
            request_id=payload.request_id,
            inputs=payload.request.inputs,
            params=payload.request.params,
            data={"projected": dict(payload.data)},
        )

    async def run() -> None:
        dispatcher = LocalStageDispatcher()
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        decode = make_stage(name="decode", scheduler=FakeScheduler())
        archive = make_stage(name="archive", scheduler=FakeScheduler())
        sender = make_stage(
            name="thinker",
            get_next=lambda request_id, output: ["decode", "archive"],
            endpoints={
                "decode": "inproc://decode",
                "archive": "inproc://archive",
            },
            relay=relay,
            control_plane=control_plane,
            project_payload={
                "decode": shallow_copy_projector,
                "archive": shallow_copy_projector,
            },
            same_process_targets={"decode", "archive"},
            local_dispatcher=dispatcher,
        )
        dispatcher.register_many([sender, decode, archive])

        await sender.route_result(
            "req-fanout",
            make_stage_payload(
                request_id="req-fanout",
                data={"nested": {"tokens": [1, 2, 3]}, "answer": 7},
            ),
        )

        assert [target for target, _, _ in control_plane.sent_to_stage] == [
            "decode",
            "archive",
        ]
        assert relay.storage

    asyncio.run(run())


def test_stage_projected_fan_out_rejects_wrapped_original_data() -> None:
    def wrapped_data_projector(payload):
        return make_stage_payload(
            request_id=payload.request_id,
            inputs=payload.request.inputs,
            params=payload.request.params,
            data={"projected": payload.data},
        )

    async def run() -> None:
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        sender = make_stage(
            name="thinker",
            get_next=lambda request_id, output: ["decode", "archive"],
            endpoints={
                "decode": "inproc://decode",
                "archive": "inproc://archive",
            },
            relay=relay,
            control_plane=control_plane,
            project_payload={
                "decode": wrapped_data_projector,
                "archive": wrapped_data_projector,
            },
            same_process_targets={"decode", "archive"},
            local_dispatcher=LocalStageDispatcher(),
        )

        await sender.route_result(
            "req-fanout",
            make_stage_payload(request_id="req-fanout", data={"answer": 7}),
        )

        assert [target for target, _, _ in control_plane.sent_to_stage] == [
            "decode",
            "archive",
        ]
        assert relay.storage

    asyncio.run(run())


def test_stage_projected_fan_out_allows_tensor_leaf_sharing() -> None:
    def tensor_leaf_projector(payload):
        return make_stage_payload(
            request_id=payload.request_id,
            inputs=payload.request.inputs,
            params=payload.request.params,
            data={"tensor": payload.data["tensor"], "target_only": []},
        )

    async def run() -> None:
        dispatcher = LocalStageDispatcher()
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        decode_scheduler = FakeScheduler()
        decode = make_stage(name="decode", scheduler=decode_scheduler)
        sender = make_stage(
            name="thinker",
            get_next=lambda request_id, output: "decode",
            endpoints={"decode": "inproc://decode"},
            relay=relay,
            control_plane=control_plane,
            project_payload={"decode": tensor_leaf_projector},
            same_process_targets={"decode"},
            local_dispatcher=dispatcher,
        )
        dispatcher.register_many([sender, decode])
        tensor = torch.arange(4)

        await sender.route_result(
            "req-tensor-leaf",
            make_stage_payload(
                request_id="req-tensor-leaf",
                data={"tensor": tensor, "scratch": []},
            ),
        )

        assert relay.storage == {}
        assert control_plane.sent_to_stage == []
        queued = decode_scheduler.inbox.get_nowait()
        assert queued.data.data["tensor"] is tensor

    asyncio.run(run())


def test_stage_projected_fan_out_requires_stage_payload_projection() -> None:
    def invalid_projector(payload):
        del payload
        return {"not": "a-stage-payload"}

    async def run() -> None:
        sender = make_stage(
            name="thinker",
            get_next=lambda request_id, output: ["decode", "archive"],
            endpoints={
                "decode": "inproc://decode",
                "archive": "inproc://archive",
            },
            project_payload={
                "decode": invalid_projector,
                "archive": invalid_projector,
            },
            same_process_targets={"decode", "archive"},
            local_dispatcher=LocalStageDispatcher(),
        )

        with pytest.raises(
            TypeError,
            match="projectors to return StagePayload",
        ):
            await sender.route_result(
                "req-fanout",
                make_stage_payload(request_id="req-fanout", data={"answer": 7}),
            )

    asyncio.run(run())


def test_stage_sends_same_process_stream_chunk_as_local_object(monkeypatch) -> None:
    events: list[dict] = []
    monkeypatch.setattr(
        "sglang_omni.pipeline.stage.runtime._emit_event",
        lambda **kwargs: events.append(kwargs),
    )

    async def run() -> None:
        dispatcher = LocalStageDispatcher()
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        receiver_scheduler = FakeScheduler()
        receiver = make_stage(
            name="talker",
            scheduler=receiver_scheduler,
            can_accept_stream_before_payload=True,
        )
        receiver.stream_queue = StreamQueue()
        sender = make_stage(
            name="thinker",
            endpoints={"talker": "inproc://talker"},
            relay=relay,
            control_plane=control_plane,
            same_process_targets={"talker"},
            local_dispatcher=dispatcher,
        )
        dispatcher.register_many([sender, receiver])

        chunk = torch.arange(4)
        metadata: dict[str, object] = {"modality": "audio"}

        await sender.send_stream_to_target(
            "req-stream-local",
            chunk,
            "talker",
            metadata,
        )

        assert relay.storage == {}
        assert control_plane.sent_to_stage == []
        queued = receiver_scheduler.inbox.get_nowait()
        assert queued.type == "stream_chunk"
        assert queued.data.chunk_id == 0
        assert queued.data.data is chunk
        assert queued.data.metadata is metadata

    asyncio.run(run())

    receive_events = [
        event
        for event in events
        if event["event_name"] == "stage_stream_chunk_received"
    ]
    assert receive_events == [
        {
            "request_id": "req-stream-local",
            "stage": "talker",
            "event_name": "stage_stream_chunk_received",
            "metadata": {"from_stage": "thinker", "chunk_id": 0},
            "sampling_session_identity": None,
        }
    ]


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_stage_sends_same_gpu_stream_chunk_as_direct_cuda_ipc(monkeypatch) -> None:
    monkeypatch.setattr(
        stage_io,
        "serialize_direct_cuda_ipc_stream_chunk",
        lambda data, metadata: {
            "_type": "TorchCudaIpcStreamChunk",
            "version": 1,
            "tensor_bytes": b"handle",
            "metadata": metadata,
        },
    )

    async def run() -> None:
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        sender = Stage(
            name="talker_ar",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=0,
            endpoints={"code2wav": "inproc://code2wav"},
            control_plane=control_plane,
            relay=relay,
            scheduler=FakeScheduler(),
            gpu_stage_names={"code2wav"},
            stage_gpu_ids={"code2wav": (0,)},
        )

        data = torch.arange(4, device="cuda:0")
        await sender.send_stream_to_target(
            "req-same-gpu",
            data,
            "code2wav",
            {"modality": "audio_codes"},
        )

        assert relay.storage == {}
        target, endpoint, msg = control_plane.sent_to_stage[0]
        assert target == "code2wav"
        assert endpoint == "inproc://code2wav"
        assert msg.data_ref["_type"] == "TorchCudaIpcStreamChunk"
        assert msg.chunk_id == 0

    asyncio.run(run())


def test_stage_can_disable_same_gpu_direct_cuda_payload(monkeypatch) -> None:
    monkeypatch.setattr(stage_io, "payload_has_cuda_tensor", lambda payload: True)

    def unexpected_direct_payload(payload):
        raise AssertionError("direct payload serializer should not be called")

    monkeypatch.setattr(
        stage_io,
        "serialize_direct_cuda_ipc_payload",
        unexpected_direct_payload,
    )

    async def run() -> None:
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        sender = Stage(
            name="mm_aggregate",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=0,
            endpoints={"thinker": "inproc://thinker"},
            control_plane=control_plane,
            relay=relay,
            scheduler=FakeScheduler(),
            gpu_stage_names={"thinker"},
            stage_gpu_ids={"thinker": (0,)},
            disable_direct_cuda_ipc_payload=True,
        )

        payload = make_tensor_payload(request_id="req-direct-disabled")
        await sender.send_to_stage("req-direct-disabled", "thinker", payload)

        target, endpoint, msg = control_plane.sent_to_stage[0]
        assert target == "thinker"
        assert endpoint == "inproc://thinker"
        assert msg.data_ref["_type"] == "DataRef"
        assert relay.storage

    asyncio.run(run())


def test_stage_uses_relay_when_direct_cuda_payload_is_reexported(monkeypatch) -> None:
    monkeypatch.setattr(stage_io, "payload_has_cuda_tensor", lambda payload: True)

    def raise_reexport(payload):
        raise RuntimeError(
            "Attempted to send CUDA tensor received from another process"
        )

    monkeypatch.setattr(stage_io, "serialize_direct_cuda_ipc_payload", raise_reexport)

    async def run() -> None:
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        sender = Stage(
            name="mm_aggregate",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=0,
            endpoints={"talker_ar": "inproc://talker"},
            control_plane=control_plane,
            relay=relay,
            scheduler=FakeScheduler(),
            gpu_stage_names={"talker_ar"},
            stage_gpu_ids={"talker_ar": (0,)},
        )

        payload = make_tensor_payload(request_id="req-reexport")
        await sender.send_to_stage("req-reexport", "talker_ar", payload)

        target, endpoint, msg = control_plane.sent_to_stage[0]
        assert target == "talker_ar"
        assert endpoint == "inproc://talker"
        assert msg.data_ref["_type"] == "DataRef"
        assert relay.storage

    asyncio.run(run())


def test_stage_receives_same_gpu_direct_cuda_ipc_payload(monkeypatch) -> None:
    payload = make_stage_payload(request_id="req-direct", data={"answer": 7})
    monkeypatch.setattr(
        stage_io,
        "deserialize_direct_cuda_ipc_payload",
        lambda data_ref: payload,
    )

    async def run() -> None:
        control_plane = RecordingStageControlPlane()
        scheduler = FakeScheduler()
        receiver = make_stage(
            name="mm_aggregate",
            scheduler=scheduler,
            control_plane=control_plane,
        )

        await receiver.on_data_ready(
            DataReadyMessage(
                request_id="req-direct",
                from_stage="encoder",
                to_stage="mm_aggregate",
                data_ref={
                    "_type": "TorchCudaIpcPayload",
                    "version": 1,
                    "header": b"payload",
                    "tensors": [],
                },
            )
        )

        queued = scheduler.inbox.get_nowait()
        assert queued.type == "new_request"
        assert queued.data is payload
        assert control_plane.sent_to_stage == []

    asyncio.run(run())


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_direct_cuda_ipc_payload_preserves_inline_cpu_tensors() -> None:
    payload = make_stage_payload(
        data={
            "gpu": torch.arange(2, device="cuda:0"),
            "cpu": torch.ones(1),
        }
    )

    ref = stage_io.serialize_direct_cuda_ipc_payload(payload)
    header = pickle.loads(ref["header"])

    assert header.data["gpu"]["_tensor_placeholder"] == "gpu"
    assert not header.data["cpu"].is_cuda
    assert torch.equal(header.data["cpu"], torch.ones(1))
    assert [entry["path"] for entry in ref["tensors"]] == ["gpu"]


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_direct_cuda_ipc_payload_header_sends_a_cpu_views_own_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transfer_buffer = torch.arange(1 << 20, dtype=torch.int64)
    grid = transfer_buffer[3:6].view(1, 3)
    positions = transfer_buffer[8:20].view(3, 4).t()
    payload = make_stage_payload(
        data={
            "gpu": torch.arange(2, device="cuda:0"),
            "grid": grid,
            "positions": positions,
        }
    )
    monkeypatch.setattr(stage_io, "ipc_pickle", lambda value: b"cuda-handle")

    payload_reference = stage_io.serialize_direct_cuda_ipc_payload(payload)
    header = pickle.loads(payload_reference["header"])

    assert len(payload_reference["header"]) < transfer_buffer.untyped_storage().nbytes()
    assert torch.equal(header.data["grid"], grid)
    assert torch.equal(header.data["positions"], positions)
    assert header.data["positions"].stride() == positions.stride()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_direct_cuda_ipc_payload_header_copies_only_views_of_a_larger_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transfer_buffer = torch.arange(1 << 20, dtype=torch.int64)
    features = transfer_buffer[: 3 << 18]
    mask = torch.ones(1, dtype=torch.int64).expand(1 << 20)
    payload = make_stage_payload(
        data={
            "gpu": torch.arange(2, device="cuda:0"),
            "features": features,
            "mask": mask,
        }
    )
    monkeypatch.setattr(stage_io, "ipc_pickle", lambda value: b"cuda-handle")

    payload_reference = stage_io.serialize_direct_cuda_ipc_payload(payload)
    header = pickle.loads(payload_reference["header"])

    assert len(payload_reference["header"]) < transfer_buffer.untyped_storage().nbytes()
    assert torch.equal(header.data["features"], features)
    assert torch.equal(header.data["mask"], mask)


def test_direct_cuda_ipc_payload_allows_large_ordinary_header(monkeypatch) -> None:
    payload = make_stage_payload(
        data={"gpu": "placeholder"},
        inputs={"header": "x" * (128 * 1024)},
    )
    tensor = object()
    monkeypatch.setattr(
        stage_io,
        "extract_cuda_tensors",
        lambda data: ({"gpu": {"_tensor_placeholder": "gpu"}}, {"gpu": tensor}),
    )
    monkeypatch.setattr(stage_io, "ipc_pickle", lambda value: b"cuda-handle")

    ref = stage_io.serialize_direct_cuda_ipc_payload(payload)
    header = pickle.loads(ref["header"])

    assert len(ref["header"]) > 128 * 1024
    assert header.request.inputs == payload.request.inputs
    assert ref["tensors"] == [{"path": "gpu", "tensor_bytes": b"cuda-handle"}]


def test_direct_cuda_ipc_payload_rejects_cpu_only_payloads() -> None:
    payload = make_stage_payload(data={"x": torch.ones(1)})

    with pytest.raises(ValueError, match="at least one CUDA tensor"):
        stage_io.serialize_direct_cuda_ipc_payload(payload)


def test_direct_cuda_ipc_payload_rejects_request_tensors() -> None:
    payload = make_stage_payload(data={"x": "ok"}, inputs={"tensor": torch.ones(1)})

    with pytest.raises(ValueError, match="request tensors"):
        stage_io.serialize_direct_cuda_ipc_payload(payload)


def test_stage_sends_same_process_stream_done_and_final_payload_locally() -> None:
    async def run() -> None:
        dispatcher = LocalStageDispatcher()
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        receiver_scheduler = FakeScheduler()
        receiver = make_stage(
            name="decode",
            scheduler=receiver_scheduler,
            can_accept_stream_before_payload=True,
        )
        receiver.stream_queue = StreamQueue()
        sender = make_stage(
            name="thinker",
            get_next=lambda request_id, output: "decode",
            endpoints={"decode": "inproc://decode"},
            relay=relay,
            control_plane=control_plane,
            stream_targets=["decode"],
            same_process_targets={"decode"},
            local_dispatcher=dispatcher,
        )
        dispatcher.register_many([sender, receiver])

        payload = make_stage_payload(request_id="req-stream-local", data={"answer": 7})
        await sender.route_result("req-stream-local", payload)

        assert relay.storage == {}
        assert control_plane.sent_to_stage == []
        stream_done = receiver_scheduler.inbox.get_nowait()
        full_payload = receiver_scheduler.inbox.get_nowait()
        assert stream_done.type == "stream_done"
        assert full_payload.type == "new_request"
        assert full_payload.data is payload

    asyncio.run(run())


def test_stage_allows_local_payload_when_static_stream_target_is_inactive() -> None:
    async def run() -> None:
        dispatcher = LocalStageDispatcher()
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        receiver_scheduler = FakeScheduler()
        receiver = make_stage(name="decode", scheduler=receiver_scheduler)
        sender = make_stage(
            name="thinker",
            get_next=lambda request_id, output: "decode",
            get_stream_done_targets=lambda request_id, output: None,
            endpoints={"decode": "inproc://decode"},
            relay=relay,
            control_plane=control_plane,
            stream_targets=["decode"],
            same_process_targets={"decode"},
            local_dispatcher=dispatcher,
        )
        dispatcher.register_many([sender, receiver])

        payload = make_stage_payload(request_id="req-no-stream", data={"answer": 7})
        await sender.route_result("req-no-stream", payload)

        assert relay.storage == {}
        assert control_plane.sent_to_stage == []
        queued = receiver_scheduler.inbox.get_nowait()
        assert queued.type == "new_request"
        assert queued.data is payload

    asyncio.run(run())


def test_stage_preserves_relay_order_when_target_also_receives_stream() -> None:
    async def run() -> None:
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        sender = make_stage(
            name="thinker",
            get_next=lambda request_id, output: "decode",
            endpoints={"decode": "inproc://decode"},
            relay=relay,
            control_plane=control_plane,
            stream_targets=["decode"],
        )

        await sender.route_result(
            "req-streamed",
            make_stage_payload(request_id="req-streamed", data={"answer": 7}),
        )

        assert [msg.is_done for _, _, msg in control_plane.sent_to_stage] == [
            True,
            False,
        ]
        assert control_plane.sent_to_stage[1][2].chunk_id is None
        assert relay.storage

    asyncio.run(run())


def test_stage_payload_send_requires_endpoint() -> None:
    async def run() -> None:
        sender = make_stage(name="thinker", endpoints={})

        with pytest.raises(RuntimeError, match="no endpoint configured"):
            await sender.send_to_stage(
                "req-1",
                "decode",
                make_stage_payload(request_id="req-1"),
            )

    asyncio.run(run())


def test_stage_local_object_requires_registered_target() -> None:
    async def run() -> None:
        sender = make_stage(
            name="thinker",
            endpoints={"decode": "inproc://decode"},
            same_process_targets={"decode"},
            local_dispatcher=LocalStageDispatcher(),
        )

        with pytest.raises(RuntimeError, match="not registered"):
            await sender.send_to_stage(
                "req-local",
                "decode",
                make_stage_payload(request_id="req-local"),
                allow_local_object=True,
            )

    asyncio.run(run())


@pytest.mark.parametrize("replicated", [False, True])
def test_stage_self_route_preserves_reentered_request_state(replicated: bool) -> None:
    async def _run() -> None:
        dispatcher = LocalStageDispatcher()
        scheduler = FakeScheduler()
        name = "thinker@r1" if replicated else "thinker"
        stage = make_stage(
            name=name,
            get_next=lambda request_id, output: "thinker",
            endpoints={name: "inproc://thinker"},
            scheduler=scheduler,
            same_process_targets={name},
            local_dispatcher=dispatcher,
            replica_topology=(
                {"thinker": ["thinker@r0", "thinker@r1"]} if replicated else None
            ),
        )
        dispatcher.register(stage)
        stage.active_requests.add("req-reentry")
        if replicated:
            stage.record_replica_bindings("req-reentry", {"thinker": 1})

        await stage.route_result(
            "req-reentry",
            make_stage_payload(request_id="req-reentry", data={"phase": 2}),
        )

        queued = scheduler.inbox.get_nowait()
        assert queued.request_id == "req-reentry"
        assert queued.data.data == {"phase": 2}
        assert "req-reentry" in stage.active_requests
        if replicated:
            assert stage.replica_bindings["req-reentry"] == {"thinker": 1}

    asyncio.run(_run())


def test_local_dispatch_propagates_replica_bindings_to_receiver() -> None:
    async def run() -> None:
        dispatcher = LocalStageDispatcher()
        receiver = make_stage(
            name="thinker",
            scheduler=FakeScheduler(),
            replica_topology={"decode": ["decode@r0", "decode@r1"]},
        )
        sender = make_stage(
            name="mm_aggregate",
            endpoints={"thinker": "inproc://thinker"},
            same_process_targets={"thinker"},
            local_dispatcher=dispatcher,
        )
        sender.record_replica_bindings("req-local", {"decode": 1})
        dispatcher.register_many([sender, receiver])

        await sender.send_to_stage(
            "req-local",
            "thinker",
            make_stage_payload(request_id="req-local", data={"x": 1}),
            allow_local_object=True,
        )

        assert receiver.replica_bindings["req-local"] == {"decode": 1}
        assert receiver.resolve_target_instance("req-local", "decode") == "decode@r1"

    asyncio.run(run())


def test_resolve_target_instance_without_binding_raises() -> None:
    stage = make_stage(
        name="talker_ar",
        replica_topology={"code2wav": ["code2wav@r0", "code2wav@r1"]},
    )
    with pytest.raises(RuntimeError, match="no replica binding"):
        stage.resolve_target_instance("req-x", "code2wav")


def test_completed_request_id_can_record_new_replica_bindings() -> None:
    async def run() -> None:
        stage = make_stage(
            name="thinker",
            replica_topology={"decode": ["decode@r0", "decode@r1"]},
        )
        stage.record_replica_bindings("req-1", {"decode": 0})
        stage.clear_request_state("req-1")

        await stage.on_submit(
            SubmitMessage(
                request_id="req-1",
                data=make_stage_payload(request_id="req-1"),
                replica_bindings={"decode": 1},
            )
        )

        assert stage.replica_bindings["req-1"] == {"decode": 1}
        assert stage.resolve_target_instance("req-1", "decode") == "decode@r1"

    asyncio.run(run())


def test_aborted_request_id_resubmit_fails_without_new_state() -> None:
    async def run() -> None:
        stage = make_stage(
            name="thinker",
            replica_topology={"decode": ["decode@r0", "decode@r1"]},
        )
        stage.record_aborted_request_id("req-1")
        stage.record_replica_bindings("req-1", {"decode": 1})
        assert "req-1" not in stage.replica_bindings

        await stage.on_submit(
            SubmitMessage(
                request_id="req-1",
                data=make_stage_payload(request_id="req-1"),
                replica_bindings={"decode": 1},
            )
        )

        (completion,) = stage.control_plane.completions
        assert completion.success is False
        assert "use a fresh request ID" in completion.error
        assert stage.scheduler.inbox.empty()
        assert "req-1" not in stage.active_requests
        assert "req-1" not in stage.replica_bindings
        assert "req-1" in stage.aborted

    asyncio.run(run())


@pytest.mark.parametrize("role", ["leader", "follower"])
def test_tp_rank_runs_fanned_out_work_after_abort(role: str) -> None:
    async def run() -> None:
        scheduler = SimpleScheduler(lambda payload: payload)
        stage = make_stage(role=role, scheduler=scheduler, tp_fanout=Mock())
        payload = make_stage_payload(request_id="req-1")
        if role == "leader":
            await stage.execute(payload)
            stage.on_abort("req-1")
        else:
            stage.on_abort("req-1")
            await stage.execute(payload)
        threading.Thread(target=scheduler.start, daemon=True).start()
        try:
            assert scheduler.outbox.get(timeout=5).request_id == "req-1"
        finally:
            scheduler.stop()

    asyncio.run(run())


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_stage_routes_audio_cuda_payload_over_relay_when_direct_is_disabled(
    monkeypatch,
) -> None:
    def unexpected_direct_payload(payload):
        raise AssertionError("small payload must not take the direct CUDA IPC path")

    monkeypatch.setattr(
        stage_io, "serialize_direct_cuda_ipc_payload", unexpected_direct_payload
    )

    async def run() -> None:
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        sender = Stage(
            name="audio_encoder",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=0,
            endpoints={"mm_aggregate": "inproc://mm"},
            control_plane=control_plane,
            relay=relay,
            scheduler=FakeScheduler(),
            gpu_stage_names={"mm_aggregate"},
            stage_gpu_ids={"mm_aggregate": (0,)},
            disable_direct_cuda_ipc_payload=True,
        )

        tensor = torch.randn(63, 2048, dtype=torch.bfloat16, device="cuda:0")
        payload = make_stage_payload(request_id="req-small-hop", data={"t": tensor})
        await sender.send_to_stage("req-small-hop", "mm_aggregate", payload)

        target, endpoint, msg = control_plane.sent_to_stage[0]
        assert target == "mm_aggregate"
        assert endpoint == "inproc://mm"
        assert msg.data_ref["_type"] == "DataRef"
        assert relay.storage

    asyncio.run(run())


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_unrelated_stage_still_uses_direct_ipc_for_small_cuda_payload() -> None:
    async def run() -> None:
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        sender = Stage(
            name="image_encoder",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=0,
            endpoints={"mm_aggregate": "inproc://mm"},
            control_plane=control_plane,
            relay=relay,
            scheduler=FakeScheduler(),
            gpu_stage_names={"mm_aggregate"},
            stage_gpu_ids={"mm_aggregate": (0,)},
        )

        tensor = torch.zeros(63, 2048, dtype=torch.bfloat16, device="cuda:0")
        payload = make_stage_payload(request_id="req-small-hop", data={"t": tensor})
        await sender.send_to_stage("req-small-hop", "mm_aggregate", payload)

        assert relay.storage == {}
        _, _, msg = control_plane.sent_to_stage[0]
        assert msg.data_ref["_type"] == "TorchCudaIpcPayload"

    asyncio.run(run())


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_small_cuda_payload_survives_the_relay_route_bitwise() -> None:
    """The scoped audio policy changes transport only; values stay untouched."""

    async def run() -> None:
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        sender = Stage(
            name="audio_encoder",
            role="single",
            get_next=lambda request_id, output: None,
            gpu_id=0,
            endpoints={"mm_aggregate": "inproc://mm"},
            control_plane=control_plane,
            relay=relay,
            scheduler=FakeScheduler(),
            gpu_stage_names={"mm_aggregate"},
            stage_gpu_ids={"mm_aggregate": (0,)},
            disable_direct_cuda_ipc_payload=True,
        )

        torch.manual_seed(0)
        tensor = torch.randn(63, 2048, dtype=torch.bfloat16, device="cuda:0")
        original = tensor.clone()
        payload = make_stage_payload(request_id="req-bitwise", data={"t": tensor})
        await sender.send_to_stage("req-bitwise", "mm_aggregate", payload)

        _, _, msg = control_plane.sent_to_stage[0]
        assert msg.data_ref["_type"] == "DataRef"
        landed = await stage_io.read_payload(
            relay,
            "req-bitwise",
            DataRef.from_dict(msg.data_ref),
            local_device="cuda:0",
        )
        received = landed.data["t"]
        assert received.dtype == original.dtype
        assert tuple(received.shape) == tuple(original.shape)
        assert torch.equal(received.to(original.device), original)
        # the sender-side tensor must also be left alone
        assert torch.equal(tensor, original)

    asyncio.run(run())


def test_result_resources_survive_partial_fanout():
    released, sent = [], []

    class OwningScheduler(FakeScheduler):
        def claim_result(self, result, *, terminal):
            return True

        def release_result(self, result, *, delivered):
            released.append(delivered)

    async def run():
        stage_obj = make_stage(
            get_next=lambda request_id, result: ["first", "second"],
            scheduler=OwningScheduler(),
        )

        async def send(request_id, target, result, **kwargs):
            if target == "second":
                raise RuntimeError("second target failed")
            sent.append(target)

        stage_obj.send_to_stage = send
        with pytest.raises(RuntimeError, match="second target failed"):
            await stage_obj.route_result("request", {"output": "value"})
        assert sent == ["first"]
        assert released == [True]

    asyncio.run(run())


def session_append_payload(request_id: str, stages: tuple[str, ...]) -> StagePayload:
    chunk = TimedChunk("text", 0, 0, 1, {"text": "hi"}, format="text.delta", turn=1)
    operation = SessionOperation("append", SessionIdentity("tts"), stages, chunk)
    payload = make_stage_payload(request_id=request_id, data={"codes": [1]})
    payload.request.metadata[SESSION_METADATA_KEY] = operation.to_dict()
    return payload


def test_a_session_append_reaches_the_next_owner_before_the_stream() -> None:
    async def run() -> None:
        relay = FakeRelay()
        control_plane = RecordingStageControlPlane()
        sender = make_stage(
            name="tts_engine",
            get_next=lambda request_id, output: "vocoder",
            endpoints={"vocoder": "inproc://vocoder"},
            relay=relay,
            control_plane=control_plane,
            stream_targets=["vocoder"],
        )
        payload = session_append_payload("req-route", ("tts_engine", "vocoder"))
        await sender.execute(payload)
        assert [target for target, _, _ in control_plane.sent_to_stage] == ["vocoder"]
        await sender.route_result("req-route", payload)
        assert control_plane.completions == []
        assert [target for target, _, _ in control_plane.sent_to_stage] == [
            "vocoder",
            "vocoder",
        ]
        assert control_plane.sent_to_stage[1][2].is_done

    asyncio.run(run())


def test_invalid_reply_admission_does_not_preempt_requests() -> None:
    async def run() -> None:
        control_plane = RecordingStageControlPlane()
        scheduler = FakeScheduler()
        stage = make_stage(
            name="tts",
            scheduler=scheduler,
            control_plane=control_plane,
        )
        operation = SessionOperation(
            "reply_admission",
            SessionIdentity("graph:tts"),
            ("tts",),
            TimedChunk(
                CONTROL,
                0,
                0,
                0,
                {"type": YIELD_OUTPUT},
                SESSION_CONTROL,
                turn=1,
            ),
            preempted_request_ids=("append-1",),
        )
        payload = make_stage_payload(request_id="admission-1")
        payload.request.metadata[SESSION_METADATA_KEY] = operation.to_dict()

        await stage.execute(payload)

        assert scheduler.aborted == []
        assert control_plane.completions[0].success is False
        assert "invalid reply admission" in control_plane.completions[0].error

    asyncio.run(run())


def test_session_route_rejects_a_stream_edge_off_the_route() -> None:
    async def run() -> None:
        control_plane = RecordingStageControlPlane()
        sender = make_stage(
            name="tts_engine",
            get_next=lambda request_id, output: "vocoder",
            endpoints={"vocoder": "inproc://vocoder", "monitor": "inproc://monitor"},
            relay=FakeRelay(),
            control_plane=control_plane,
            stream_targets=["monitor"],
        )
        await sender.route_result(
            "req-off", session_append_payload("req-off", ("tts_engine", "vocoder"))
        )
        assert [msg.success for msg in control_plane.completions] == [False]
        assert "linear payload edges" in control_plane.completions[0].error

    asyncio.run(run())
