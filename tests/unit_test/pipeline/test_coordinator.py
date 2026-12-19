# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import gc
from collections.abc import AsyncGenerator

import pytest

from sglang_omni.admission import AdminDroppedRequestError, QueueFullError
from sglang_omni.client import Client, GenerateRequest
from sglang_omni.config import PipelineConfig, ProcessConfig
from sglang_omni.config.topology import compile_logical_processes
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.pipeline.replicas import (
    ReplicaTopology,
    RoundRobinBindingPolicy,
    expand_replica_stages,
)
from sglang_omni.proto import CompleteMessage, OmniRequest, StreamMessage
from sglang_omni.proto.messages import AbortMessage, SubmitMessage
from sglang_omni.proto.request import RequestState
from sglang_omni.proto.session import SESSION_METADATA_KEY, TimedChunk
from tests.unit_test.fixtures.pipeline_fakes import RecordingCoordinatorControlPlane
from tests.unit_test.pipeline.helpers import stage


def test_coordinator_multi_terminal_completion_and_abort_contracts() -> None:
    """Preserves multi-terminal completion and abort cancellation semantics."""

    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode", "code2wav"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        await coordinator.submit_request("req-1", {"text": "hello"})
        await coordinator.handle_completion(
            CompleteMessage("req-1", "decode", True, result={"text": "hi"})
        )
        assert not coordinator.completion_futures["req-1"].done()
        await coordinator.handle_completion(
            CompleteMessage("req-1", "code2wav", True, result={"audio": "ok"})
        )
        assert coordinator.completion_futures["req-1"].result() == {
            "decode": {"text": "hi"},
            "code2wav": {"audio": "ok"},
        }

        await coordinator.submit_request("req-2", "hello")
        future = coordinator.completion_futures["req-2"]
        assert await coordinator.abort("req-2") is True
        assert control_plane.aborts[0].request_id == "req-2"
        with pytest.raises(asyncio.CancelledError):
            await future

    asyncio.run(run())


def test_coordinator_resolves_active_terminal_subset_per_request() -> None:
    async def run() -> None:
        def terminal_stages(request: OmniRequest) -> list[str]:
            assert isinstance(request, OmniRequest)
            if request.metadata.get("audio"):
                return ["decode", "code2wav"]
            return ["decode"]

        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode", "code2wav"],
            terminal_stages_resolver=terminal_stages,
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")

        await coordinator.submit_request(
            "text-req",
            OmniRequest(inputs="hello", metadata={"audio": False}),
        )
        await coordinator.handle_completion(
            CompleteMessage("text-req", "decode", True, result={"text": "hi"})
        )
        assert coordinator.completion_futures["text-req"].result() == {"text": "hi"}

        await coordinator.submit_request("raw-text-req", "hello")
        await coordinator.handle_completion(
            CompleteMessage("raw-text-req", "decode", True, result={"text": "raw"})
        )
        assert coordinator.completion_futures["raw-text-req"].result() == {
            "text": "raw"
        }

        await coordinator.submit_request(
            "audio-req",
            OmniRequest(inputs="hello", metadata={"audio": True}),
        )
        await coordinator.handle_completion(
            CompleteMessage("audio-req", "decode", True, result={"text": "hi"})
        )
        assert not coordinator.completion_futures["audio-req"].done()
        await coordinator.handle_completion(
            CompleteMessage(
                "audio-req",
                "code2wav",
                True,
                result={"audio": "ok"},
            )
        )
        assert coordinator.completion_futures["audio-req"].result() == {
            "decode": {"text": "hi"},
            "code2wav": {"audio": "ok"},
        }

    asyncio.run(run())


def test_coordinator_rejects_invalid_resolved_terminal_subset() -> None:
    async def run() -> None:
        for resolved, error in (
            ([], "no terminal stages"),
            (["decode", "missing"], "outside the static terminal stages"),
            ("decode", "must return a sequence"),
        ):
            coordinator = Coordinator(
                "inproc://complete",
                "inproc://abort",
                entry_stage="preprocess",
                terminal_stages=["decode", "code2wav"],
                terminal_stages_resolver=lambda request, resolved=resolved: resolved,
            )
            coordinator.control_plane = RecordingCoordinatorControlPlane()
            coordinator.register_stage("preprocess", "inproc://preprocess")

            with pytest.raises(ValueError, match=error):
                await coordinator.submit_request("req-1", OmniRequest(inputs="hello"))
            assert coordinator.requests == {}
            assert coordinator.control_plane.submitted == []

    asyncio.run(run())


def test_coordinator_stream_cleans_queue_when_terminal_resolver_rejects() -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode", "code2wav"],
            terminal_stages_resolver=lambda request: [],
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")

        stream = coordinator.stream("req-1", OmniRequest(inputs="hello"))
        with pytest.raises(ValueError, match="no terminal stages"):
            await stream.__anext__()
        await stream.aclose()

        assert coordinator.stream_queues == {}
        assert coordinator.completion_futures == {}
        assert coordinator.control_plane.submitted == []

    asyncio.run(run())


def test_coordinator_stream_uses_request_terminal_subset_after_cleanup() -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode", "code2wav"],
            terminal_stages_resolver=lambda request: ["decode"],
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")

        events = []

        async def consume() -> None:
            async for event in coordinator.stream("req-1", OmniRequest(inputs="hello")):
                events.append(event)

        task = asyncio.create_task(consume())
        for _ in range(10):
            if "req-1" in coordinator.requests:
                break
            await asyncio.sleep(0)
        await coordinator.handle_completion(
            CompleteMessage("req-1", "decode", True, result={"text": "hi"})
        )
        await asyncio.wait_for(task, timeout=1)

        assert [event.from_stage for event in events] == ["decode"]

    asyncio.run(run())


def test_coordinator_stream_received_event_pairs_terminal_chunk(monkeypatch) -> None:
    events: list[dict] = []
    monkeypatch.setattr(
        "sglang_omni.pipeline.coordinator._emit_event",
        lambda **kwargs: events.append(kwargs),
    )

    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")
        queue: asyncio.Queue = asyncio.Queue()
        await coordinator.submit_request("req-1", "hello", stream_queue=queue)

        await coordinator.handle_stream(
            StreamMessage(
                request_id="req-1",
                from_stage="decode",
                chunk={"text": "hi"},
                modality="text",
                chunk_id=1,
            )
        )

        routed = queue.get_nowait()
        assert routed.chunk_id == 1

    asyncio.run(run())

    receive_events = [
        event
        for event in events
        if event["event_name"] == "stage_stream_chunk_received"
    ]
    assert len(receive_events) == 1
    assert receive_events[0]["stage"] == "coordinator"
    assert receive_events[0]["metadata"] == {
        "from_stage": "decode",
        "chunk_id": 1,
        "modality": "text",
    }


def test_stream_message_round_trips_terminal_chunk_id() -> None:
    msg = StreamMessage(
        request_id="req-1",
        from_stage="decode",
        chunk={"text": "hi"},
        modality="text",
        chunk_id=3,
    )

    round_trip = StreamMessage.from_dict(msg.to_dict())

    assert round_trip.chunk_id == 3
    assert round_trip.modality == "text"


@pytest.mark.parametrize("abort_fails", [False, True])
def test_coordinator_failure_completion_fails_fast_and_cleans_state(
    abort_fails: bool,
) -> None:
    """Preserves fail-fast behavior and cleanup after any terminal failure."""

    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode", "code2wav"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        await coordinator.submit_request("req-1", "hello")
        future = coordinator.completion_futures["req-1"]
        await coordinator.handle_completion(
            CompleteMessage("req-1", "decode", True, result={"text": "hi"})
        )
        assert coordinator.partial_results["req-1"] == {"decode": {"text": "hi"}}

        recording_abort = control_plane.broadcast_abort
        if abort_fails:

            async def unavailable_abort(msg) -> None:
                await recording_abort(msg)
                raise RuntimeError("abort transport unavailable")

            control_plane.broadcast_abort = unavailable_abort
        await coordinator.handle_completion(
            CompleteMessage("req-1", "code2wav", False, error="boom")
        )

        with pytest.raises(RuntimeError, match="boom"):
            await future
        assert "req-1" not in coordinator.partial_results
        assert control_plane.aborts[-1].request_id == "req-1"
        if abort_fails:
            # Stages may still hold the request, so late output cannot release it
            # and its ID stays reserved until an abort is delivered.
            for terminal in ("decode", "code2wav"):
                await coordinator.handle_completion(
                    CompleteMessage("req-1", terminal, True, result={"text": "late"})
                )
            with pytest.raises(ValueError, match="already exists"):
                await coordinator.submit_request("req-1", "hello")
            control_plane.broadcast_abort = recording_abort
            assert await coordinator.abort("req-1") is True
        assert "req-1" not in coordinator.requests

    asyncio.run(run())


@pytest.mark.parametrize("stopping", [False, True])
def test_coordinator_fail_pending_requests_resolves_waiters(stopping: bool) -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode", "code2wav"],
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")
        await coordinator.start()

        await coordinator.submit_request("req-1", "hello")
        future = coordinator.completion_futures["req-1"]

        expected_error = "Coordinator stopped" if stopping else "stage died"
        if stopping:
            await coordinator.stop()
        else:
            await coordinator.fail_pending_requests(RuntimeError(expected_error))

        with pytest.raises(RuntimeError, match=expected_error):
            await asyncio.wait_for(future, timeout=1)
        assert coordinator.requests == {}
        assert coordinator.partial_results == {}

        # Later work is rejected instead of being sent to a pipeline that is gone.
        with pytest.raises(RuntimeError, match=expected_error):
            await coordinator.submit_request("req-2", "hello")
        assert coordinator.requests == {}

    asyncio.run(run())


async def drive_stream_until_registered(coordinator: Coordinator, request_id: str):
    """Start consuming a stream and return (task, error_sink, future) once the
    request's completion future has been created."""
    error_sink: list[str] = []

    async def consume() -> None:
        try:
            async for _msg in coordinator.stream(request_id, "hello"):
                pass
        except RuntimeError as exc:
            error_sink.append(str(exc))

    task = asyncio.create_task(consume())
    for _ in range(100):
        if request_id in coordinator.completion_futures:
            break
        await asyncio.sleep(0)
    future = coordinator.completion_futures[request_id]
    return task, error_sink, future


def test_coordinator_stream_early_close_aborts_and_cleans_state() -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        stream = coordinator.stream("req-1", OmniRequest(inputs="hello"))
        first_chunk = asyncio.create_task(anext(stream))
        for _ in range(100):
            if "req-1" in coordinator.stream_queues:
                break
            await asyncio.sleep(0)
        await coordinator.handle_stream(
            StreamMessage(
                request_id="req-1",
                from_stage="decode",
                chunk={"text": "hello"},
                modality="text",
            )
        )
        await first_chunk
        await stream.aclose()

        assert [msg.request_id for msg in control_plane.aborts] == ["req-1"]
        assert "req-1" not in coordinator.requests
        assert "req-1" not in coordinator.stream_queues
        assert "req-1" not in coordinator.completion_futures

    asyncio.run(run())


@pytest.mark.parametrize(
    ("mode", "stages", "admin_fails", "ended"),
    [
        ("abort", None, False, True),
        ("abort", None, True, True),
        ("abort", ["decode"], False, False),
        ("in_place", None, False, False),
    ],
)
def test_abort_mode_pause_ends_in_flight_streams(
    mode: str, stages: list[str] | None, admin_fails: bool, ended: bool
) -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        async def paused(*_args, **_kwargs):
            if admin_fails:
                raise TimeoutError("pause_generation timed out")
            else:
                pass
            return {
                "op_id": "op",
                "action": "pause_generation",
                "success": True,
                "message": "",
                "results": [{"data": {"mode": mode}}],
            }

        coordinator.admin = paused
        stream = coordinator.stream("req-1", OmniRequest(inputs="hello"))
        next_message = asyncio.create_task(anext(stream))
        for _ in range(100):
            if "req-1" in coordinator.stream_queues:
                break
            await asyncio.sleep(0)

        if admin_fails:
            with pytest.raises(TimeoutError):
                await coordinator.pause_generation({"mode": mode}, stages=stages)
        else:
            await coordinator.pause_generation({"mode": mode}, stages=stages)
        await asyncio.sleep(0)

        assert next_message.done() is ended
        assert [msg.request_id for msg in control_plane.aborts] == (
            ["req-1"] if ended else []
        )
        next_message.cancel()
        await asyncio.gather(next_message, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("broadcast_fails", [False, True])
def test_request_a_stage_dropped_in_an_admin_action_ends_as_an_abort(
    broadcast_fails: bool,
) -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        recorded_abort = control_plane.broadcast_abort
        failing = [broadcast_fails]

        async def broadcast_abort(msg: AbortMessage) -> None:
            if failing[0]:
                raise RuntimeError("abort socket closed")
            else:
                await recorded_abort(msg)

        control_plane.broadcast_abort = broadcast_abort
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")
        stream = coordinator.stream("req-1", OmniRequest(inputs="hello"))
        next_message = asyncio.create_task(anext(stream))
        for _ in range(100):
            if "req-1" in coordinator.stream_queues:
                break
            await asyncio.sleep(0)

        dropped = CompleteMessage(
            "req-1", "decode", False, error=AdminDroppedRequestError.MESSAGE
        )
        await coordinator.handle_completion(dropped)
        await coordinator.handle_completion(dropped)

        with pytest.raises(
            Exception, match="dropped" if broadcast_fails else "aborted"
        ):
            await next_message
        if broadcast_fails:
            # The request stays owned until a later abort is delivered.
            assert "req-1" in coordinator.requests
            failing[0] = False
            assert await coordinator.abort("req-1")
        else:
            pass
        assert [msg.request_id for msg in control_plane.aborts] == ["req-1"]
        assert "req-1" not in coordinator.requests

    asyncio.run(run())


def test_stream_close_after_one_terminal_aborts_remaining_terminal_work() -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode", "code2wav"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        stream = coordinator.stream("req-1", "hello")
        first_terminal = asyncio.create_task(anext(stream))
        for _ in range(100):
            if "req-1" in coordinator.requests:
                break
            await asyncio.sleep(0)
        await coordinator.handle_completion(
            CompleteMessage("req-1", "decode", True, result={"text": "done"})
        )
        assert (await first_terminal).from_stage == "decode"
        assert coordinator.partial_results["req-1"] == {"decode": {"text": "done"}}

        await stream.aclose()

        assert [msg.request_id for msg in control_plane.aborts] == ["req-1"]
        assert coordinator.requests == {}
        assert coordinator.partial_results == {}
        assert coordinator.completion_futures == {}
        assert coordinator.stream_queues == {}

    asyncio.run(run())


def test_coordinator_stream_natural_completion_does_not_abort() -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        async def consume() -> list[CompleteMessage | StreamMessage]:
            return [
                message
                async for message in coordinator.stream(
                    "req-1", OmniRequest(inputs="hello")
                )
            ]

        task = asyncio.create_task(consume())
        for _ in range(100):
            if "req-1" in coordinator.requests:
                break
            await asyncio.sleep(0)
        await coordinator.handle_completion(
            CompleteMessage(
                request_id="req-1",
                from_stage="decode",
                success=True,
                result={"text": "hello"},
            )
        )
        messages = await task

        assert len(messages) == 1
        assert control_plane.aborts == []
        assert "req-1" not in coordinator.requests
        assert "req-1" not in coordinator.stream_queues
        assert "req-1" not in coordinator.completion_futures

    asyncio.run(run())


def test_duplicate_stream_preserves_existing_non_stream_request() -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        await coordinator.submit_request("req-1", "original")
        original_request = coordinator.requests["req-1"]
        original_future = coordinator.completion_futures["req-1"]

        duplicate = coordinator.stream("req-1", "duplicate")
        with pytest.raises(ValueError, match="already exists"):
            await anext(duplicate)

        assert coordinator.requests["req-1"] is original_request
        assert coordinator.completion_futures["req-1"] is original_future
        assert "req-1" not in coordinator.stream_queues
        assert control_plane.aborts == []

        assert await coordinator.abort("req-1") is True
        with pytest.raises(asyncio.CancelledError):
            await original_future

    asyncio.run(run())


def test_completed_stream_allows_request_id_reuse_after_owner_closes() -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        stream = coordinator.stream("req-1", "original")
        terminal_event = asyncio.create_task(anext(stream))
        for _ in range(100):
            if "req-1" in coordinator.requests:
                break
            await asyncio.sleep(0)
        await coordinator.handle_completion(
            CompleteMessage("req-1", "decode", True, result={"text": "done"})
        )
        assert (await terminal_event).result == {"text": "done"}

        old_future = coordinator.completion_futures["req-1"]
        old_queue = coordinator.stream_queues["req-1"]
        assert "req-1" not in coordinator.requests

        with pytest.raises(ValueError, match="already exists"):
            await coordinator.submit_request("req-1", "replacement")
        assert coordinator.completion_futures["req-1"] is old_future
        assert coordinator.stream_queues["req-1"] is old_queue

        await stream.aclose()
        assert "req-1" not in coordinator.completion_futures
        assert "req-1" not in coordinator.stream_queues
        await coordinator.submit_request("req-1", "replacement")
        assert coordinator.requests["req-1"].request_id == "req-1"

    asyncio.run(run())


def test_stream_abort_reserves_request_id_while_broadcast_is_in_flight() -> None:
    class BlockingAbortControlPlane(RecordingCoordinatorControlPlane):
        def __init__(self) -> None:
            super().__init__()
            self.abort_started = asyncio.Event()
            self.release_abort = asyncio.Event()

        async def broadcast_abort(self, msg) -> None:
            self.aborts.append(msg)
            self.abort_started.set()
            await self.release_abort.wait()

    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = BlockingAbortControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        stream = coordinator.stream("req-1", "original")
        first_chunk = asyncio.create_task(anext(stream))
        for _ in range(100):
            if "req-1" in coordinator.requests:
                break
            await asyncio.sleep(0)
        await coordinator.handle_stream(
            StreamMessage(
                request_id="req-1",
                from_stage="decode",
                chunk={"text": "partial"},
                modality="text",
            )
        )
        await first_chunk

        close_task = asyncio.create_task(stream.aclose())
        await control_plane.abort_started.wait()

        await coordinator.handle_completion(
            CompleteMessage("req-1", "decode", True, result={"text": "done"})
        )
        assert "req-1" not in coordinator.requests
        assert "req-1" in coordinator.abort_tasks

        with pytest.raises(ValueError, match="already exists"):
            await coordinator.submit_request("req-1", "replacement")

        control_plane.release_abort.set()
        await close_task
        assert coordinator.abort_tasks == {}
        assert coordinator.completion_futures == {}
        assert coordinator.stream_queues == {}

    asyncio.run(run())


@pytest.mark.parametrize("streaming", [False, True])
def test_cancellation_is_preserved_after_abort_cleanup(streaming: bool) -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        operation = (
            anext(coordinator.stream("req-1", "hello"))
            if streaming
            else coordinator.submit("req-1", "hello")
        )
        next_event = asyncio.create_task(operation)
        for _ in range(100):
            if "req-1" in coordinator.requests:
                break
            await asyncio.sleep(0)

        next_event.cancel()
        with pytest.raises(asyncio.CancelledError):
            await next_event

        assert [msg.request_id for msg in control_plane.aborts] == ["req-1"]
        assert coordinator.requests == {}
        assert coordinator.completion_futures == {}
        assert coordinator.stream_queues == {}
        assert coordinator.abort_tasks == {}

    asyncio.run(run())


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("failure", ["serialization", "cancelled_send"])
def test_failed_submission_releases_its_request(streaming: bool, failure: str) -> None:
    class FailingSendControlPlane(RecordingCoordinatorControlPlane):
        def __init__(self) -> None:
            super().__init__()
            self.send_started = asyncio.Event()

        async def submit_to_stage(self, stage: str, endpoint: str, msg) -> None:
            if msg.request_id != "failed":
                await super().submit_to_stage(stage, endpoint, msg)
            elif failure == "serialization":
                raise TypeError("cannot serialize request")
            else:
                self.send_started.set()
                await asyncio.Event().wait()

    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            max_in_flight=1,
        )
        control_plane = FailingSendControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        operation = (
            anext(coordinator.stream("failed", "hello"))
            if streaming
            else coordinator.submit("failed", "hello")
        )
        task = asyncio.create_task(operation)
        if failure == "serialization":
            with pytest.raises(TypeError, match="cannot serialize request"):
                await task
        else:
            await control_plane.send_started.wait()
            future = coordinator.completion_futures["failed"]
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            # The abort must not leave an exception that nobody retrieves.
            assert future.cancelled()

        # A send that raised queued nothing, so no abort retires the ID at the
        # stages. A cancelled send may already be queued for the stage, so that
        # request is aborted before its ID and admission slot are released.
        expected_aborts = [] if failure == "serialization" else ["failed"]
        assert [msg.request_id for msg in control_plane.aborts] == expected_aborts
        assert not coordinator.request_id_is_reserved("failed")
        assert coordinator.stream_backlogs == {}
        await coordinator.submit_request("healthy", "hello")
        assert list(coordinator.requests) == ["healthy"]

    asyncio.run(run())


def test_coordinator_stream_abort_failure_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingAbortControlPlane(RecordingCoordinatorControlPlane):
        async def broadcast_abort(self, msg) -> None:
            self.aborts.append(msg)
            raise RuntimeError("abort transport unavailable")

    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = FailingAbortControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        stream = coordinator.stream("req-1", OmniRequest(inputs="hello"))
        first_chunk = asyncio.create_task(anext(stream))
        for _ in range(100):
            if "req-1" in coordinator.stream_queues:
                break
            await asyncio.sleep(0)
        await coordinator.handle_stream(
            StreamMessage(
                request_id="req-1",
                from_stage="decode",
                chunk={"text": "hello"},
                modality="text",
            )
        )
        await first_chunk
        await stream.aclose()

        assert "req-1" not in coordinator.stream_queues
        assert "req-1" not in coordinator.completion_futures

    with caplog.at_level("WARNING"):
        asyncio.run(run())
    assert "Failed to abort request req-1" in caplog.text


def test_coordinator_stream_abort_cancels_future_without_unretrieved_exception() -> (
    None
):
    """Aborting a streaming request cancels its completion future instead of
    setting an exception no one retrieves, so the event loop never reports a
    'Future exception was never retrieved' error."""

    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")

        loop = asyncio.get_running_loop()
        handler_contexts: list = []
        loop.set_exception_handler(
            lambda _loop, context: handler_contexts.append(context)
        )

        task, error_sink, future = await drive_stream_until_registered(
            coordinator, "req-1"
        )

        assert await coordinator.abort("req-1") is True
        await asyncio.wait_for(task, timeout=1)

        # Stream terminated via its queue; the future is cancelled rather than
        # carrying an un-retrieved exception.
        assert error_sink == ["aborted"]
        assert future.cancelled() is True
        assert "req-1" not in coordinator.completion_futures

        # Dropping the future must not trip the loop's exception handler.
        del future
        gc.collect()
        assert not any(
            "never retrieved" in str(ctx.get("message", "")) for ctx in handler_contexts
        )

    asyncio.run(run())


@pytest.mark.parametrize("stopping", [False, True])
def test_coordinator_stream_fail_pending_requests_cancels_future(
    stopping: bool,
) -> None:
    """A coordinator failure reaches the stream without leaving an exception
    on its unused completion future."""

    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")

        loop = asyncio.get_running_loop()
        handler_contexts: list = []
        loop.set_exception_handler(
            lambda _loop, context: handler_contexts.append(context)
        )

        task, error_sink, future = await drive_stream_until_registered(
            coordinator, "req-1"
        )

        expected_error = "Coordinator stopped" if stopping else "stage died"
        if stopping:
            await coordinator.stop()
        else:
            await coordinator.fail_pending_requests(RuntimeError(expected_error))
        await asyncio.wait_for(task, timeout=1)

        assert error_sink == [expected_error]
        assert future.cancelled() is True
        assert "req-1" not in coordinator.completion_futures

        del future
        gc.collect()
        assert not any(
            "never retrieved" in str(ctx.get("message", "")) for ctx in handler_contexts
        )

    asyncio.run(run())


@pytest.mark.parametrize("abort_fails", [False, True])
def test_coordinator_stream_stage_failure_cancels_future(abort_fails: bool) -> None:
    """A stage failure on a streaming request cancels the completion future
    (which the stream consumer never awaits) rather than setting an exception
    that would be reported as never retrieved."""

    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")
        await coordinator.start()
        completion_loop = asyncio.create_task(coordinator.run_completion_loop())

        task, error_sink, future = await drive_stream_until_registered(
            coordinator, "req-1"
        )

        recording_abort = control_plane.broadcast_abort
        if abort_fails:

            async def abort_fails_once(msg) -> None:
                control_plane.broadcast_abort = recording_abort
                await recording_abort(msg)
                raise RuntimeError("abort transport unavailable")

            control_plane.broadcast_abort = abort_fails_once
        control_plane.events.put_nowait(
            CompleteMessage("req-1", "decode", False, error="boom")
        )
        await asyncio.wait_for(task, timeout=1)

        assert error_sink == ["boom"]
        assert future.cancelled() is True
        assert "req-1" not in coordinator.completion_futures
        assert "req-1" not in coordinator.requests

        # The same completion loop keeps serving other requests.
        healthy = asyncio.create_task(coordinator.submit("req-2", "hello"))
        for _ in range(100):
            if "req-2" in coordinator.requests:
                break
            await asyncio.sleep(0)
        control_plane.events.put_nowait(
            CompleteMessage("req-2", "decode", True, result={"text": "ok"})
        )
        assert await asyncio.wait_for(healthy, timeout=1) == {"text": "ok"}
        completion_loop.cancel()
        await asyncio.gather(completion_loop, return_exceptions=True)

    asyncio.run(run())


def test_session_operation_keeps_stage_error_when_abort_fails() -> None:
    """A failed session operation reports the stage error and releases its
    completion future even when every abort broadcast fails."""

    class FailingOpenControlPlane(RecordingCoordinatorControlPlane):
        def __init__(self, coordinator: Coordinator) -> None:
            super().__init__()
            self.coordinator = coordinator
            self.completions: list[asyncio.Task] = []

        async def submit_to_stage(self, stage: str, endpoint: str, msg) -> None:
            await super().submit_to_stage(stage, endpoint, msg)
            is_open = len(self.submitted) == 1
            completion = CompleteMessage(
                msg.request_id,
                stage,
                not is_open,
                result=None if is_open else {},
                error="open failed" if is_open else None,
            )
            self.completions.append(
                asyncio.create_task(self.coordinator.handle_completion(completion))
            )

        async def broadcast_abort(self, msg) -> None:
            await super().broadcast_abort(msg)
            raise RuntimeError("abort transport unavailable")

    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
        )
        control_plane = FailingOpenControlPlane(coordinator)
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")
        await coordinator.start()

        with pytest.raises(RuntimeError, match="open failed"):
            await asyncio.wait_for(
                coordinator.open_session(OmniRequest(None), stages=["preprocess"]),
                timeout=1,
            )
        assert coordinator.completion_futures == {}

    asyncio.run(run())


def test_a_sessions_avatar_picture_reaches_its_owner_only_with_its_open() -> None:
    """An append after a Session opens with an avatar picture carries the Session's params without the picture."""

    class CompletingControlPlane(RecordingCoordinatorControlPlane):
        def __init__(self, coordinator: Coordinator) -> None:
            super().__init__()
            self.coordinator = coordinator
            self.completions: list[asyncio.Task] = []

        async def submit_to_stage(self, stage: str, endpoint: str, msg) -> None:
            await super().submit_to_stage(stage, endpoint, msg)
            if msg.data.request.metadata[SESSION_METADATA_KEY]["operation"] != "read":
                self.completions.append(
                    asyncio.create_task(
                        self.coordinator.handle_completion(
                            CompleteMessage(msg.request_id, stage, True, result={})
                        )
                    )
                )
            else:
                pass

    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
        )
        control_plane = CompletingControlPlane(coordinator)
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")
        await coordinator.start()
        picture = {"media_type": "image/png", "data": b"picture"}
        identity = await coordinator.open_session(
            OmniRequest(
                None,
                {
                    "instructions": "Be terse.",
                    "avatar": {"image": picture, "prompt": "smile", "seed": 7},
                },
            ),
            stages=["preprocess"],
        )
        await coordinator.append_session(
            identity, TimedChunk("audio", 0, 20, 0, b"\x00" * 640)
        )
        for _ in range(100):
            if len(control_plane.submitted) >= 3:
                break
            else:
                await asyncio.sleep(0.01)
        params = {
            msg.data.request.metadata[SESSION_METADATA_KEY]["operation"]: (
                msg.data.request.params
            )
            for _, _, msg in control_plane.submitted
        }
        assert params["open"]["avatar"]["image"] == picture
        assert params["append"] == {
            "instructions": "Be terse.",
            "avatar": {"prompt": "smile", "seed": 7},
        }
        await coordinator.close_session(identity)

    asyncio.run(run())


def test_coordinator_rejects_submit_when_in_flight_cap_is_reached() -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            max_in_flight=1,
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        await coordinator.submit_request("req-1", "hello")
        with pytest.raises(QueueFullError, match="The request queue is full"):
            await coordinator.submit_request("req-2", "hello")

        assert [msg.request_id for _, _, msg in control_plane.submitted] == ["req-1"]
        assert list(coordinator.requests) == ["req-1"]

        await coordinator.handle_completion(
            CompleteMessage("req-1", "preprocess", True, result={"ok": True})
        )
        await coordinator.submit_request("req-2", "hello")
        assert [msg.request_id for _, _, msg in control_plane.submitted] == [
            "req-1",
            "req-2",
        ]

    asyncio.run(run())


def test_coordinator_rejects_bounded_stream_queue() -> None:
    async def run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        with pytest.raises(ValueError, match="stream_queue must be unbounded"):
            await coordinator.submit_request(
                "req-1", "hello", stream_queue=asyncio.Queue(maxsize=1)
            )
        assert not coordinator.request_id_is_reserved("req-1")
        assert control_plane.submitted == []

    asyncio.run(run())


def test_admin_resolves_logical_replica_target_to_all_instances() -> None:
    coordinator = Coordinator(
        "inproc://complete",
        "inproc://abort",
        entry_stage="preprocess",
        replica_topology=ReplicaTopology(
            replicas={"talker_ar": ("talker_ar@r0", "talker_ar@r1")}
        ),
    )
    coordinator.control_plane = RecordingCoordinatorControlPlane()
    coordinator.register_stage("talker_ar@r0", "inproc://t0")
    coordinator.register_stage("talker_ar@r1", "inproc://t1")
    coordinator.register_stage("thinker", "inproc://thinker")

    assert coordinator.resolve_admin_stages(["talker_ar"]) == [
        "talker_ar@r0",
        "talker_ar@r1",
    ]
    assert coordinator.resolve_admin_stages(
        ["talker_ar", "talker_ar@r0", "thinker"]
    ) == ["talker_ar@r0", "talker_ar@r1", "thinker"]
    assert coordinator.resolve_admin_stages(None) == [
        "talker_ar@r0",
        "talker_ar@r1",
        "thinker",
    ]
    with pytest.raises(ValueError, match="Unknown admin target"):
        coordinator.resolve_admin_stages(["nope"])


def test_coordinator_normalizes_replica_instance_name_on_stream_chunk() -> None:
    async def run() -> None:
        logical_plan, replica_topology = multi_terminal_replica_runtime()
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["code2wav"],
            replica_topology=replica_topology,
            logical_process_plan=logical_plan,
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")
        queue: asyncio.Queue = asyncio.Queue()
        await coordinator.submit_request("req-1", "hello", stream_queue=queue)
        bindings = coordinator.control_plane.submitted[0][2].replica_bindings
        instance = replica_topology.resolve("code2wav", bindings["code2wav"])

        await coordinator.handle_stream(
            StreamMessage(
                request_id="req-1",
                from_stage=instance,
                chunk={"audio": "x"},
                stage_name=instance,
                modality="audio",
                chunk_id=0,
            )
        )

        routed = queue.get_nowait()
        assert routed.from_stage == "code2wav"
        assert routed.stage_name == "code2wav"

    asyncio.run(run())


@pytest.mark.parametrize("success", [True, False])
def test_coordinator_normalizes_replica_instance_name_on_completion(
    success: bool,
) -> None:
    async def run() -> None:
        logical_plan, replica_topology = multi_terminal_replica_runtime()
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["code2wav"],
            replica_topology=replica_topology,
            logical_process_plan=logical_plan,
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")

        queue: asyncio.Queue = asyncio.Queue()
        await coordinator.submit_request("req-1", {"text": "hello"}, stream_queue=queue)
        bindings = coordinator.control_plane.submitted[0][2].replica_bindings
        instance = replica_topology.resolve("code2wav", bindings["code2wav"])

        await coordinator.handle_completion(
            CompleteMessage(
                "req-1",
                instance,
                success,
                result={"audio": "ok"} if success else None,
                error=None if success else "boom",
            )
        )

        assert queue.get_nowait().from_stage == "code2wav"

    asyncio.run(run())


def compile_replica_runtime(stages, **replicas: int):
    config = PipelineConfig(
        stages=stages,
        model_path="dummy",
        processes={
            process: ProcessConfig(num_replicas=count)
            for process, count in replicas.items()
            if count > 1
        },
    )
    logical_plan, compiled_stages = compile_logical_processes(config)
    _, replica_topology = expand_replica_stages(compiled_stages, logical_plan)
    return logical_plan, replica_topology


def linear_replica_runtime(**replicas: int):
    return compile_replica_runtime(
        [
            stage("normalize", process="front", next="decode"),
            stage("decode", process="tail", next="postprocess"),
            stage("postprocess", process="tail", terminal=True),
        ],
        **replicas,
    )


def multi_terminal_replica_runtime():
    return compile_replica_runtime(
        [
            stage(
                "preprocess",
                process="front",
                next=["decode", "code2wav"],
            ),
            stage("decode", process="text", terminal=True),
            stage("code2wav", process="audio", terminal=True),
        ],
        audio=2,
    )


def test_requests_sharing_replica_bindings_run_on_one_replica() -> None:
    """A language detection and its transcription were bound round robin, so they ran on different replicas."""

    async def run() -> None:
        logical_plan, replica_topology = linear_replica_runtime(front=2)
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="normalize",
            replica_topology=replica_topology,
            logical_process_plan=logical_plan,
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        for instance in replica_topology.replicas["normalize"]:
            coordinator.register_stage(instance, f"inproc://{instance}")
        replica_bindings = Client(coordinator).assign_replica_bindings("req")

        for request_id in ("req-lang", "req"):
            await coordinator.submit_request(
                request_id,
                Client.build_omni_request(
                    GenerateRequest(prompt="hello", replica_bindings=replica_bindings)
                ),
            )

        assert [instance for instance, _ep, _msg in control_plane.submitted] == [
            "normalize@r0",
            "normalize@r0",
        ]

    asyncio.run(run())


def test_coordinator_projects_one_process_choice_onto_member_stages(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def run() -> None:
        logical_plan, replica_topology = linear_replica_runtime(tail=2)
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="normalize",
            replica_topology=replica_topology,
            logical_process_plan=logical_plan,
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("normalize", "inproc://normalize")

        await coordinator.submit_request("req-0", "hello")
        await coordinator.submit_request("req-1", "hello")

        bindings = [
            msg.replica_bindings for _stage, _ep, msg in control_plane.submitted
        ]
        assert bindings == [
            {"decode": 0, "postprocess": 0},
            {"decode": 1, "postprocess": 1},
        ]
        assert [stage for stage, _ep, _msg in control_plane.submitted] == [
            "normalize",
            "normalize",
        ]

    with caplog.at_level("DEBUG", logger="sglang_omni.pipeline.coordinator"):
        asyncio.run(run())
    assert "Coordinator submitted req=req-0" in caplog.text
    assert "bindings={'decode': 1, 'postprocess': 1}" in caplog.text


def test_binding_validation_precedes_request_registration() -> None:
    class FailOnceBindingPolicy:
        def __init__(self) -> None:
            self.calls = 0

        def bind(self, process_name, num_replicas, request_id):
            del process_name, request_id
            self.calls += 1
            return num_replicas if self.calls == 1 else 0

    async def run() -> None:
        logical_plan, replica_topology = linear_replica_runtime(tail=2)
        policy = FailOnceBindingPolicy()
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="normalize",
            replica_topology=replica_topology,
            logical_process_plan=logical_plan,
            binding_policy=policy,
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("normalize", "inproc://normalize")

        with pytest.raises(ValueError, match="selected replica 2"):
            await coordinator.submit_request("req-retry", "hello")

        assert coordinator.requests == {}
        assert coordinator.completion_futures == {}

        await coordinator.submit_request("req-retry", "hello")
        assert control_plane.submitted[0][2].replica_bindings == {
            "decode": 0,
            "postprocess": 0,
        }

    asyncio.run(run())


def test_coordinator_submits_to_the_bound_entry_replica() -> None:
    async def run() -> None:
        logical_plan, replica_topology = linear_replica_runtime(front=2)
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="normalize",
            replica_topology=replica_topology,
            logical_process_plan=logical_plan,
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("normalize@r0", "inproc://n0")
        coordinator.register_stage("normalize@r1", "inproc://n1")

        await coordinator.submit_request("req-0", "hello")
        await coordinator.submit_request("req-1", "hello")

        assert [stage for stage, _ep, _msg in control_plane.submitted] == [
            "normalize@r0",
            "normalize@r1",
        ]
        assert [endpoint for _stage, endpoint, _msg in control_plane.submitted] == [
            "inproc://n0",
            "inproc://n1",
        ]

    asyncio.run(run())


def least_in_flight_coordinator(
    control_plane: RecordingCoordinatorControlPlane,
) -> Coordinator:
    logical_plan, replica_topology = linear_replica_runtime(tail=2)
    coordinator = Coordinator(
        "inproc://complete",
        "inproc://abort",
        entry_stage="normalize",
        replica_topology=replica_topology,
        logical_process_plan=logical_plan,
        replica_binding="least_in_flight",
    )
    coordinator.control_plane = control_plane
    coordinator.register_stage("normalize", "inproc://normalize")
    return coordinator


def tail_bindings(control_plane: RecordingCoordinatorControlPlane) -> list[int]:
    return [
        message.replica_bindings["decode"] for _, _, message in control_plane.submitted
    ]


def test_least_in_flight_counts_explicitly_bound_requests() -> None:
    async def run() -> None:
        control_plane = RecordingCoordinatorControlPlane()
        coordinator = least_in_flight_coordinator(control_plane)
        explicit_bindings = {"decode": 0, "postprocess": 0}

        # A session's input operation is an ordinary admission-counted request with explicit bindings.
        await coordinator.submit_request(
            "session-input", "hello", replica_bindings=explicit_bindings
        )
        await coordinator.submit_request(
            "explicit", "hello", replica_bindings=explicit_bindings
        )
        # A session's read bypasses admission and holds no slot.
        await coordinator.submit_request(
            "session-read",
            "hello",
            replica_bindings=explicit_bindings,
            should_bypass_admission=True,
        )
        await coordinator.submit_request("auto-0", "hello")
        await coordinator.submit_request("auto-1", "hello")
        await coordinator.submit_request("auto-2", "hello")

        assert tail_bindings(control_plane) == [0, 0, 0, 1, 1, 0]
        assert coordinator.count_in_flight_by_replica("tail", 2) == [3, 2]

    asyncio.run(run())


def test_least_in_flight_counts_requests_that_carry_their_bindings() -> None:
    """Bindings chosen before submit and carried by the request are counted like a caller's bindings."""

    async def run() -> None:
        control_plane = RecordingCoordinatorControlPlane()
        coordinator = least_in_flight_coordinator(control_plane)
        shared_bindings = Client(coordinator).assign_replica_bindings("req")

        for request_id in ("req-lang", "req"):
            await coordinator.submit_request(
                request_id,
                Client.build_omni_request(
                    GenerateRequest(prompt="hello", replica_bindings=shared_bindings)
                ),
            )
        await coordinator.submit_request("auto-0", "hello")
        await coordinator.submit_request("auto-1", "hello")

        assert tail_bindings(control_plane) == [0, 0, 1, 1]
        assert coordinator.count_in_flight_by_replica("tail", 2) == [2, 2]

    asyncio.run(run())


def test_least_in_flight_releases_a_completed_stream_before_its_reader_finishes() -> (
    None
):
    async def run() -> None:
        control_plane = RecordingCoordinatorControlPlane()
        coordinator = least_in_flight_coordinator(control_plane)
        queue: asyncio.Queue[CompleteMessage | StreamMessage] = asyncio.Queue()
        await coordinator.submit_request("streamed", "hello", stream_queue=queue)
        await coordinator.submit_request("other", "hello")
        await coordinator.handle_completion(
            CompleteMessage(
                request_id="streamed", from_stage="postprocess", success=True, result={}
            )
        )

        # Nobody has read the queue yet; the computation owner is done, so the slot is free.
        assert not queue.empty()
        assert coordinator.count_in_flight_by_replica("tail", 2) == [0, 1]

    asyncio.run(run())


def test_least_in_flight_releases_a_request_whose_submit_send_failed() -> None:
    class FailingSendControlPlane(RecordingCoordinatorControlPlane):
        async def submit_to_stage(
            self, stage: str, endpoint: str, msg: SubmitMessage
        ) -> None:
            if msg.request_id == "failed":
                raise TypeError("cannot serialize request")
            else:
                await super().submit_to_stage(stage, endpoint, msg)

    async def run() -> None:
        control_plane = FailingSendControlPlane()
        coordinator = least_in_flight_coordinator(control_plane)
        with pytest.raises(TypeError):
            await coordinator.submit_request("failed", "hello")
        await coordinator.submit_request("next", "hello")

        assert control_plane.aborts == []
        assert coordinator.count_in_flight_by_replica("tail", 2) == [0, 1]

    asyncio.run(run())


def test_least_in_flight_keeps_counting_a_request_whose_abort_was_not_delivered() -> (
    None
):
    class FailingAbortControlPlane(RecordingCoordinatorControlPlane):
        async def broadcast_abort(self, msg: AbortMessage) -> None:
            raise RuntimeError("abort transport unavailable")

    async def run() -> None:
        control_plane = FailingAbortControlPlane()
        coordinator = least_in_flight_coordinator(control_plane)
        await coordinator.submit_request("held", "hello")
        with pytest.raises(RuntimeError):
            await coordinator.abort("held")
        await coordinator.submit_request("other", "hello")
        await coordinator.handle_completion(
            CompleteMessage(
                request_id="other", from_stage="postprocess", success=True, result={}
            )
        )

        # The stage may still run it, so its replica stays loaded: the next request goes to replica 1, where the round-robin position would have sent it to 0.
        assert coordinator.count_in_flight_by_replica("tail", 2) == [1, 0]
        await coordinator.submit_request("next", "hello")
        assert tail_bindings(control_plane) == [0, 1, 1]

    asyncio.run(run())


def test_least_in_flight_keeps_equal_size_processes_paired() -> None:
    async def run() -> None:
        logical_plan, replica_topology = linear_replica_runtime(front=2, tail=2)
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="normalize",
            replica_topology=replica_topology,
            logical_process_plan=logical_plan,
            replica_binding="least_in_flight",
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("normalize@r0", "inproc://n0")
        coordinator.register_stage("normalize@r1", "inproc://n1")

        for request_id in ("a", "b", "c"):
            await coordinator.submit_request(request_id, "hello")
        await coordinator.handle_completion(
            CompleteMessage(
                request_id="b", from_stage="postprocess", success=True, result={}
            )
        )
        await coordinator.submit_request("d", "hello")
        await coordinator.submit_request("e", "hello")

        bindings = [
            message.replica_bindings for _, _, message in control_plane.submitted
        ]
        # "e" goes to replica 1, where round robin would send it to 0, on both Processes.
        assert [binding["normalize"] for binding in bindings] == [0, 1, 0, 1, 1]
        assert all(
            binding["normalize"] == binding["decode"] == binding["postprocess"]
            for binding in bindings
        )

    asyncio.run(run())


def test_least_in_flight_leaves_no_load_for_an_unregistered_entry_stage() -> None:
    async def run() -> None:
        control_plane = RecordingCoordinatorControlPlane()
        coordinator = least_in_flight_coordinator(control_plane)
        # Binding precedes entry validation; a rejected submit must not leave load behind.
        with pytest.raises(ValueError, match="not registered"):
            await coordinator.submit_request(
                "bad-entry", "hello", target_stage="missing"
            )
        await coordinator.submit_request("next", "hello")

        assert coordinator.count_in_flight_by_replica("tail", 2) == [0, 1]

    asyncio.run(run())


INCONSISTENT_CALLER_BINDINGS = [
    pytest.param({"decode": 2, "postprocess": 2}, id="out_of_range"),
    pytest.param({"postprocess": 2}, id="bound_stage_out_of_range"),
    pytest.param({"decode": 0, "postprocess": 1}, id="split_process"),
    pytest.param({"decode": "0", "postprocess": "0"}, id="non_integer"),
    pytest.param({"decode": 0, "postprocess": 0.0}, id="integer_and_float"),
    pytest.param({"decode": True, "postprocess": True}, id="boolean"),
    pytest.param({"decode": -1, "postprocess": -1}, id="negative"),
]


@pytest.mark.parametrize("bindings", INCONSISTENT_CALLER_BINDINGS)
def test_least_in_flight_rejects_caller_bindings_that_split_a_process_or_miss_its_replicas(
    bindings: dict[str, int | str | float | bool],
) -> None:
    """Under least_in_flight a caller's bindings must put a bound replicated Process on one of its replicas."""

    async def run() -> None:
        control_plane = RecordingCoordinatorControlPlane()
        coordinator = least_in_flight_coordinator(control_plane)
        with pytest.raises(ValueError, match="must put the stages of process 'tail'"):
            await coordinator.submit_request("bad", "hello", replica_bindings=bindings)
        assert not coordinator.request_id_is_reserved("bad")
        await coordinator.submit_request("next", "hello")

        assert [message.request_id for _, _, message in control_plane.submitted] == [
            "next"
        ]
        assert coordinator.count_in_flight_by_replica("tail", 2) == [1, 0]

    asyncio.run(run())


@pytest.mark.parametrize(
    "binding_policy",
    [None, RoundRobinBindingPolicy()],
    ids=["default_round_robin", "custom_policy"],
)
@pytest.mark.parametrize("bindings", INCONSISTENT_CALLER_BINDINGS)
def test_round_robin_and_custom_policies_admit_caller_bindings_as_before(
    binding_policy: RoundRobinBindingPolicy | None,
    bindings: dict[str, int | str | float | bool],
) -> None:
    """Without least_in_flight a caller's bindings are sent on unchecked, as before; only a stage that resolves a bad replica fails."""

    async def run() -> None:
        logical_plan, replica_topology = linear_replica_runtime(tail=2)
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="normalize",
            replica_topology=replica_topology,
            logical_process_plan=logical_plan,
            binding_policy=binding_policy,
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("normalize", "inproc://normalize")
        await coordinator.submit_request("caller", "hello", replica_bindings=bindings)

        assert [
            (stage, message.request_id, message.replica_bindings)
            for stage, _, message in control_plane.submitted
        ] == [("normalize", "caller", bindings)]

    asyncio.run(run())


def test_least_in_flight_admits_caller_bindings_that_leave_an_unreached_process_unbound() -> (
    None
):
    """A request routed past a replicated Process may leave it unbound and is not counted on it."""

    async def run() -> None:
        logical_plan, replica_topology = linear_replica_runtime(front=2, tail=2)
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="normalize",
            replica_topology=replica_topology,
            logical_process_plan=logical_plan,
            replica_binding="least_in_flight",
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("decode@r0", "inproc://decode")
        await coordinator.submit_request(
            "resume",
            "hello",
            target_stage="decode@r0",
            terminal_stages={"postprocess"},
            replica_bindings={"decode": 0, "postprocess": 0},
        )

        assert [
            (stage, message.request_id) for stage, _, message in control_plane.submitted
        ] == [("decode@r0", "resume")]
        assert coordinator.count_in_flight_by_replica("tail", 2) == [1, 0]
        assert coordinator.count_in_flight_by_replica("front", 2) == [0, 0]

    asyncio.run(run())


def test_least_in_flight_keeps_choosing_new_sessions_round_robin() -> None:
    """A new Session under least_in_flight takes the next round-robin replica, not the least loaded one."""

    async def run() -> None:
        control_plane = RecordingCoordinatorControlPlane()
        coordinator = least_in_flight_coordinator(control_plane)
        for stage_name in (
            "decode@r0",
            "decode@r1",
            "postprocess@r0",
            "postprocess@r1",
        ):
            coordinator.register_stage(stage_name, f"inproc://{stage_name}")
        await coordinator.submit_request("request", "hello")
        bindings, owners = coordinator.resolve_route_owners(
            ["normalize", "decode", "postprocess"], "session", False
        )

        assert coordinator.count_in_flight_by_replica("tail", 2) == [1, 0]
        assert bindings == {"decode": 0, "postprocess": 0}
        assert owners == ("normalize", "decode@r0", "postprocess@r0")

    asyncio.run(run())


def test_round_robin_requests_and_new_sessions_share_one_rotation() -> None:
    """Under the default binding a request and a new Session advance the same round-robin position, as before."""

    async def run() -> None:
        logical_plan, replica_topology = linear_replica_runtime(tail=2)
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="normalize",
            replica_topology=replica_topology,
            logical_process_plan=logical_plan,
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        for stage_name in (
            "normalize",
            "decode@r0",
            "decode@r1",
            "postprocess@r0",
            "postprocess@r1",
        ):
            coordinator.register_stage(stage_name, f"inproc://{stage_name}")
        await coordinator.submit_request("request", "hello")
        bindings, owners = coordinator.resolve_route_owners(
            ["normalize", "decode", "postprocess"], "session", False
        )

        assert bindings == {"decode": 1, "postprocess": 1}
        assert owners == ("normalize", "decode@r1", "postprocess@r1")

    asyncio.run(run())


def test_least_in_flight_releases_a_cancelled_send_once_its_abort_is_delivered() -> (
    None
):
    class BlockingSendControlPlane(RecordingCoordinatorControlPlane):
        def __init__(self) -> None:
            super().__init__()
            self.send_started = asyncio.Event()

        async def submit_to_stage(
            self, stage: str, endpoint: str, msg: SubmitMessage
        ) -> None:
            if msg.request_id == "cancelled":
                self.send_started.set()
                await asyncio.Event().wait()
            else:
                await super().submit_to_stage(stage, endpoint, msg)

    async def run() -> None:
        control_plane = BlockingSendControlPlane()
        coordinator = least_in_flight_coordinator(control_plane)
        task = asyncio.create_task(coordinator.submit("cancelled", "hello"))
        await control_plane.send_started.wait()
        # The send may already be queued at the stage, so it still counts.
        assert coordinator.count_in_flight_by_replica("tail", 2) == [1, 0]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert [message.request_id for message in control_plane.aborts] == ["cancelled"]
        assert coordinator.count_in_flight_by_replica("tail", 2) == [0, 0]

    asyncio.run(run())


@pytest.mark.parametrize(
    ("binding_policy", "replica_binding", "message"),
    [
        (
            RoundRobinBindingPolicy(),
            "least_in_flight",
            "conflicts with an explicit binding_policy",
        ),
        (None, "fewest", "unknown replica_binding"),
    ],
    ids=["least_in_flight_with_custom_policy", "unknown_value"],
)
def test_coordinator_rejects_an_invalid_replica_binding(
    binding_policy: RoundRobinBindingPolicy | None, replica_binding: str, message: str
) -> None:
    logical_plan, replica_topology = linear_replica_runtime(tail=2)

    with pytest.raises(ValueError, match=message):
        Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="normalize",
            replica_topology=replica_topology,
            logical_process_plan=logical_plan,
            binding_policy=binding_policy,
            replica_binding=replica_binding,
        )


def test_coordinator_without_replicas_sends_no_bindings() -> None:
    async def run() -> None:
        logical_plan, replica_topology = linear_replica_runtime()
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="normalize",
            replica_topology=replica_topology,
            logical_process_plan=logical_plan,
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("normalize", "inproc://normalize")

        await coordinator.submit_request("req-0", "hello")

        assert control_plane.submitted[0][2].replica_bindings is None

    asyncio.run(run())


def audio_chunk(request_id: str, payload_bytes: int) -> StreamMessage:
    return StreamMessage(
        request_id=request_id,
        from_stage="decode",
        chunk={"audio_waveform": bytes(payload_bytes), "sample_rate": 24000},
        stage_name="decode",
        modality="audio",
    )


def audio_completion(request_id: str, payload_bytes: int) -> CompleteMessage:
    return CompleteMessage(
        request_id,
        "decode",
        True,
        result={"audio_waveform": bytes(payload_bytes), "sample_rate": 24000},
    )


def backlog_coordinator(
    *,
    max_total_backlog_bytes: int | None = None,
    terminal_stages: list[str] | None = None,
) -> tuple[Coordinator, RecordingCoordinatorControlPlane]:
    coordinator = Coordinator(
        "inproc://complete",
        "inproc://abort",
        entry_stage="preprocess",
        terminal_stages=terminal_stages or ["decode"],
        max_total_backlog_bytes=max_total_backlog_bytes,
    )
    control_plane = RecordingCoordinatorControlPlane()
    coordinator.control_plane = control_plane
    coordinator.register_stage("preprocess", "inproc://preprocess")
    return coordinator, control_plane


async def open_stream(coordinator: Coordinator, request_id: str) -> tuple[
    AsyncGenerator[CompleteMessage | StreamMessage, None],
    asyncio.Task[CompleteMessage | StreamMessage],
]:
    """Start a reader and wait until its request is registered."""
    stream = coordinator.stream(request_id, "hello")
    first_message = asyncio.create_task(anext(stream))
    for _ in range(100):
        if request_id in coordinator.stream_queues:
            break
        else:
            await asyncio.sleep(0)
    return stream, first_message


async def open_stream_and_take_one(
    coordinator: Coordinator, request_id: str, payload_bytes: int
) -> AsyncGenerator[CompleteMessage | StreamMessage, None]:
    stream, first_message = await open_stream(coordinator, request_id)
    await coordinator.handle_stream(audio_chunk(request_id, payload_bytes))
    await first_message
    return stream


@pytest.mark.parametrize("is_generation_done", [False, True])
def test_total_backlog_cap_fails_the_longest_idle_reader(
    is_generation_done: bool,
) -> None:
    async def run() -> None:
        coordinator, control_plane = backlog_coordinator(max_total_backlog_bytes=10)
        stalled_stream = await open_stream_and_take_one(coordinator, "req-stalled", 4)
        await coordinator.handle_stream(audio_chunk("req-stalled", 4))
        await coordinator.handle_stream(audio_chunk("req-stalled", 4))
        coordinator.stream_backlogs["req-stalled"].reader_idle_since_s -= 100.0
        if is_generation_done:
            await coordinator.handle_completion(
                CompleteMessage("req-stalled", "decode", True, result={})
            )
        else:
            pass
        delivery = coordinator.health()["stream_delivery"]
        assert delivery["stream_backlog_bytes"] == 8
        assert delivery["generation_finished_stream_count"] == int(is_generation_done)

        reading_stream, reading_first_message = await open_stream(
            coordinator, "req-reading"
        )
        await coordinator.handle_stream(audio_chunk("req-reading", 4))

        assert (await reading_first_message).chunk["audio_waveform"] == bytes(4)
        delivery = coordinator.health()["stream_delivery"]
        assert delivery["stream_backlog_bytes"] == 0
        assert delivery["failed_stream_count"] == 1
        if is_generation_done:
            assert control_plane.aborts == []
        else:
            assert [msg.request_id for msg in control_plane.aborts] == ["req-stalled"]
        assert "req-stalled" not in coordinator.requests
        # note (Haoling Pu): the ID stays reserved until the stalled reader closes.
        assert "req-stalled" in coordinator.stream_queues
        await coordinator.handle_stream(audio_chunk("req-stalled", 4))
        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 0
        with pytest.raises(QueueFullError):
            await anext(stalled_stream)
        assert "req-stalled" not in coordinator.stream_queues

        await coordinator.handle_stream(audio_chunk("req-reading", 4))
        assert (await anext(reading_stream)).chunk["audio_waveform"] == bytes(4)
        await reading_stream.aclose()
        assert coordinator.stream_backlogs == {}
        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 0

    asyncio.run(run())


def test_total_backlog_cap_prefers_the_idle_reader_over_the_larger_backlog() -> None:
    async def run() -> None:
        coordinator, control_plane = backlog_coordinator(max_total_backlog_bytes=12)
        idle_stream = await open_stream_and_take_one(coordinator, "req-idle", 4)
        await coordinator.handle_stream(audio_chunk("req-idle", 4))
        coordinator.stream_backlogs["req-idle"].reader_idle_since_s -= 100.0
        behind_stream = await open_stream_and_take_one(coordinator, "req-behind", 4)
        await coordinator.handle_stream(audio_chunk("req-behind", 4))
        await coordinator.handle_stream(audio_chunk("req-behind", 4))
        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 12
        delivery = coordinator.health()["stream_delivery"]
        assert delivery["open_stream_count"] == 2
        assert delivery["longest_reader_idle_s"] >= 100.0

        await coordinator.handle_stream(audio_chunk("req-behind", 4))

        assert [msg.request_id for msg in control_plane.aborts] == ["req-idle"]
        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 12
        with pytest.raises(QueueFullError):
            await anext(idle_stream)
        for _ in range(3):
            assert (await anext(behind_stream)).chunk["audio_waveform"] == bytes(4)
        await behind_stream.aclose()
        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 0

    asyncio.run(run())


def test_total_backlog_cap_fails_streams_until_the_total_fits() -> None:
    async def run() -> None:
        coordinator, control_plane = backlog_coordinator(max_total_backlog_bytes=12)
        oldest_stream = await open_stream_and_take_one(coordinator, "req-oldest", 4)
        await coordinator.handle_stream(audio_chunk("req-oldest", 2))
        coordinator.stream_backlogs["req-oldest"].reader_idle_since_s -= 200.0
        older_stream = await open_stream_and_take_one(coordinator, "req-older", 4)
        await coordinator.handle_stream(audio_chunk("req-older", 4))
        coordinator.stream_backlogs["req-older"].reader_idle_since_s -= 100.0
        fresh_stream = await open_stream_and_take_one(coordinator, "req-fresh", 4)
        await coordinator.handle_stream(audio_chunk("req-fresh", 4))
        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 10

        await coordinator.handle_stream(audio_chunk("req-fresh", 6))

        assert [msg.request_id for msg in control_plane.aborts] == [
            "req-oldest",
            "req-older",
        ]
        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 10
        assert coordinator.health()["stream_delivery"]["failed_stream_count"] == 2
        for stream in (oldest_stream, older_stream):
            with pytest.raises(QueueFullError):
                await anext(stream)
        await fresh_stream.aclose()
        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 0

    asyncio.run(run())


def test_total_backlog_cap_skips_a_reader_that_holds_nothing() -> None:
    async def run() -> None:
        coordinator, control_plane = backlog_coordinator(max_total_backlog_bytes=10)
        waiting_stream, waiting_first_message = await open_stream(
            coordinator, "req-waiting"
        )
        coordinator.stream_backlogs["req-waiting"].reader_idle_since_s -= 300.0
        stalled_stream = await open_stream_and_take_one(coordinator, "req-stalled", 4)
        await coordinator.handle_stream(audio_chunk("req-stalled", 4))
        await coordinator.handle_stream(audio_chunk("req-stalled", 4))
        coordinator.stream_backlogs["req-stalled"].reader_idle_since_s -= 100.0

        await coordinator.handle_stream(audio_chunk("req-stalled", 4))

        assert [msg.request_id for msg in control_plane.aborts] == ["req-stalled"]
        with pytest.raises(QueueFullError):
            await anext(stalled_stream)
        await coordinator.handle_stream(audio_chunk("req-waiting", 4))
        assert (await waiting_first_message).chunk["audio_waveform"] == bytes(4)
        await waiting_stream.aclose()
        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 0

    asyncio.run(run())


def test_total_backlog_cap_measures_idle_from_the_last_read() -> None:
    async def run() -> None:
        coordinator, control_plane = backlog_coordinator(max_total_backlog_bytes=15)
        active_stream = await open_stream_and_take_one(coordinator, "req-active", 4)
        stalled_stream = await open_stream_and_take_one(coordinator, "req-stalled", 4)
        await coordinator.handle_stream(audio_chunk("req-stalled", 4))
        await coordinator.handle_stream(audio_chunk("req-active", 4))
        await coordinator.handle_stream(audio_chunk("req-active", 4))
        coordinator.stream_backlogs["req-active"].reader_idle_since_s -= 200.0
        coordinator.stream_backlogs["req-stalled"].reader_idle_since_s -= 100.0

        # note (Haoling Pu): reads reset the idle clock; chunks while behind do not.
        assert (await anext(active_stream)).chunk["audio_waveform"] == bytes(4)
        await coordinator.handle_stream(audio_chunk("req-active", 4))
        await coordinator.handle_stream(audio_chunk("req-stalled", 4))

        assert [msg.request_id for msg in control_plane.aborts] == ["req-stalled"]
        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 8
        with pytest.raises(QueueFullError):
            await anext(stalled_stream)
        await active_stream.aclose()
        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 0

    asyncio.run(run())


def test_stream_backlog_is_released_when_the_reader_closes_early() -> None:
    async def run() -> None:
        coordinator, _ = backlog_coordinator(max_total_backlog_bytes=100)
        stream = await open_stream_and_take_one(coordinator, "req-1", 4)
        await coordinator.handle_stream(audio_chunk("req-1", 4))
        await coordinator.handle_stream(audio_chunk("req-1", 4))
        delivery = coordinator.health()["stream_delivery"]
        assert delivery["stream_backlog_bytes"] == 8
        assert delivery["open_stream_count"] == 1

        await stream.aclose()

        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 0
        assert coordinator.stream_backlogs == {}

    asyncio.run(run())


def test_backlog_cap_reaches_a_reader_whose_failed_request_is_still_owned() -> None:
    async def run() -> None:
        coordinator, control_plane = backlog_coordinator(max_total_backlog_bytes=10)
        stream = await open_stream_and_take_one(coordinator, "req-1", 4)
        await coordinator.handle_stream(audio_chunk("req-1", 4))

        async def unavailable_abort(msg: AbortMessage) -> None:
            raise RuntimeError("abort transport unavailable")

        control_plane.broadcast_abort = unavailable_abort
        await coordinator.handle_completion(
            CompleteMessage("req-1", "decode", False, error="boom")
        )
        assert coordinator.requests["req-1"].state == RequestState.FAILED

        await coordinator.handle_stream(audio_chunk("req-1", 8))

        with pytest.raises(QueueFullError):
            await asyncio.wait_for(anext(stream), timeout=1)
        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 0

    asyncio.run(run())


def test_backlog_failure_after_one_of_two_terminals_cleans_partial_results() -> None:
    async def run() -> None:
        coordinator, control_plane = backlog_coordinator(
            max_total_backlog_bytes=10, terminal_stages=["thinker", "decode"]
        )
        stream = await open_stream_and_take_one(coordinator, "req-1", 4)
        await coordinator.handle_completion(
            CompleteMessage("req-1", "thinker", True, result={"text": "hi"})
        )
        assert "req-1" in coordinator.partial_results
        await coordinator.handle_stream(audio_chunk("req-1", 6))
        await coordinator.handle_stream(audio_chunk("req-1", 6))

        assert [msg.request_id for msg in control_plane.aborts] == ["req-1"]
        assert "req-1" not in coordinator.partial_results
        assert "req-1" not in coordinator.requests
        with pytest.raises(QueueFullError):
            await anext(stream)
        assert coordinator.stream_queues == {}
        assert coordinator.completion_futures == {}

    asyncio.run(run())


def test_total_backlog_cap_counts_a_terminal_waveform_the_reader_never_takes() -> None:
    async def run() -> None:
        coordinator, control_plane = backlog_coordinator(max_total_backlog_bytes=10)
        stalled_stream = await open_stream_and_take_one(coordinator, "req-stalled", 4)
        await coordinator.handle_completion(audio_completion("req-stalled", 8))
        coordinator.stream_backlogs["req-stalled"].reader_idle_since_s -= 100.0
        delivery = coordinator.health()["stream_delivery"]
        assert delivery["stream_backlog_bytes"] == 8
        assert delivery["generation_finished_stream_count"] == 1

        reading_stream, reading_first_message = await open_stream(
            coordinator, "req-reading"
        )
        await coordinator.handle_stream(audio_chunk("req-reading", 4))

        assert (await reading_first_message).chunk["audio_waveform"] == bytes(4)
        assert control_plane.aborts == []
        assert "req-stalled" not in coordinator.completion_futures
        delivery = coordinator.health()["stream_delivery"]
        assert delivery["stream_backlog_bytes"] == 0
        assert delivery["failed_stream_count"] == 1
        with pytest.raises(QueueFullError):
            await anext(stalled_stream)
        await reading_stream.aclose()
        assert coordinator.stream_backlogs == {}

    asyncio.run(run())


def test_reading_the_terminal_waveform_releases_its_backlog() -> None:
    async def run() -> None:
        coordinator, _ = backlog_coordinator(max_total_backlog_bytes=100)
        stream = await open_stream_and_take_one(coordinator, "req-1", 4)
        await coordinator.handle_completion(audio_completion("req-1", 8))
        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 8

        terminal_message = await anext(stream)

        assert terminal_message.result["audio_waveform"] == bytes(8)
        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 0
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
        assert coordinator.stream_backlogs == {}

    asyncio.run(run())


@pytest.mark.parametrize("terminal_stages", [["decode"], ["thinker", "decode"]])
def test_last_terminal_waveform_over_the_cap_fails_its_own_stream(
    terminal_stages: list[str],
) -> None:
    async def run() -> None:
        coordinator, control_plane = backlog_coordinator(
            max_total_backlog_bytes=10, terminal_stages=terminal_stages
        )
        stream = await open_stream_and_take_one(coordinator, "req-1", 4)
        for text_stage in terminal_stages[:-1]:
            await coordinator.handle_completion(
                CompleteMessage("req-1", text_stage, True, result={"text": "hi"})
            )

        await coordinator.handle_completion(audio_completion("req-1", 12))

        assert control_plane.aborts == []
        assert "req-1" not in coordinator.requests
        assert "req-1" not in coordinator.partial_results
        assert coordinator.health()["stream_delivery"]["stream_backlog_bytes"] == 0
        with pytest.raises(QueueFullError):
            await anext(stream)
        assert coordinator.stream_queues == {}

    asyncio.run(run())
