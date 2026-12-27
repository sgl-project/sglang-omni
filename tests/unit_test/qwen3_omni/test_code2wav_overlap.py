# SPDX-License-Identifier: Apache-2.0
"""Output-overlap (roadmap 4.5) coverage for Code2WavScheduler.

The depth-2 pipeline is CUDA-only in production, so CPU tests force it on and
stub the pinned allocation and CUDA event to reach every branch device-free.
Byte-identity tests always compare against a kill-switch control scheduler fed
the identical stream, so a drift in the shared code shows up as a failure in
both arms rather than a false pass. The accelerator cases run real pinned
buffers and events: eager/graph parity, in-flight completion queries, abort
recovery, and cross-device use.
"""

from __future__ import annotations

import queue
import threading
import time
import weakref

import numpy as np
import pytest
import torch

from sglang_omni.models.qwen3_omni.components import code2wav_scheduler
from sglang_omni.models.qwen3_omni.components.code2wav_cuda_graph import (
    Code2WavCudaGraphRunner,
    Code2WavRunResult,
    GraphKey,
)
from sglang_omni.models.qwen3_omni.components.code2wav_scheduler import (
    Code2WavScheduler,
)
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.utils import cuda_staging
from sglang_omni.utils.cuda_staging import PinnedTransferSlot
from tests.unit_test.fixtures.accelerator import require_cuda
from tests.unit_test.fixtures.qwen_fakes import (
    FakeCode2WavModel,
    deliver_code2wav_chunk,
    make_qwen_payload,
)


class FakeEvent:
    """CPU stand-in for a device event with controllable completion."""

    def __init__(self) -> None:
        self.complete = True
        self.sync_error: BaseException | None = None
        self.query_error: BaseException | None = None
        self.record_error: BaseException | None = None
        self.synchronize_calls = 0
        self.query_calls = 0
        self.record_calls = 0

    def record(self, stream=None) -> None:
        self.record_calls += 1
        if self.record_error is not None:
            raise self.record_error

    def query(self) -> bool:
        self.query_calls += 1
        if self.query_error is not None:
            raise self.query_error
        return self.complete

    def synchronize(self) -> None:
        self.synchronize_calls += 1
        if self.sync_error is not None:
            raise self.sync_error
        self.complete = True


def slot_event(slot: PinnedTransferSlot) -> FakeEvent:
    """Return the slot's lazily created completion event (a FakeEvent after
    force_pipeline); tests drive completion and failures through it."""
    return slot.event


class DeviceFakeModel(FakeCode2WavModel):
    """FakeCode2WavModel whose output follows the input device (GPU tests)."""

    def __call__(self, codes: torch.Tensor) -> torch.Tensor:
        self.calls.append(tuple(codes.shape))
        samples = int(codes.shape[-1]) * self.total_upsample - self.output_deficit
        base = codes.to(dtype=torch.float32).flatten(1).sum(dim=1).view(-1, 1, 1)
        return (
            torch.arange(samples, dtype=torch.float32, device=codes.device).view(
                1, 1, samples
            )
            + base
        )


class SlowDeviceFakeModel(DeviceFakeModel):
    """DeviceFakeModel that queues ~0.5 s of device work first, so the fenced
    D2H copy is observably in flight (GPU tests)."""

    def __call__(self, codes: torch.Tensor) -> torch.Tensor:
        torch.cuda._sleep(1_000_000_000)  # noqa: leading-underscore  # upstream name
        return super().__call__(codes)


class DeviceFakeModule(torch.nn.Module):
    """CUDA-graph-capturable twin of DeviceFakeModel (GPU tests)."""

    total_upsample = 2

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        samples = int(codes.shape[-1]) * self.total_upsample
        base = codes.to(dtype=torch.float32).flatten(1).sum(dim=1).view(-1, 1, 1)
        return (
            torch.arange(samples, dtype=torch.float32, device=codes.device).view(
                1, 1, samples
            )
            + base
        )


class SlowDeviceFakeModule(DeviceFakeModule):
    """DeviceFakeModule whose replay queues ~0.5 s of device work first; the
    spin kernel is captured with the graph."""

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        torch.cuda._sleep(1_000_000_000)  # noqa: leading-underscore  # upstream name
        return super().forward(codes)


def make_gpu_scheduler(
    *,
    overlap: bool,
    device: torch.device,
    model: FakeCode2WavModel | torch.nn.Module | None = None,
    cuda_graph: bool = False,
    slow: bool = False,
    decode_stream: torch.cuda.Stream | None = None,
) -> Code2WavScheduler:
    """Real-CUDA scheduler: real pinned buffers, real events, optionally a
    real graph runner over the serving-reachable serial keys."""
    if model is None:
        if cuda_graph:
            module = SlowDeviceFakeModule() if slow else DeviceFakeModule()
            model = module.to(device).eval()
        else:
            model = (
                SlowDeviceFakeModel(total_upsample=2)
                if slow
                else DeviceFakeModel(total_upsample=2)
            )
    runner = None
    if cuda_graph:
        runner = Code2WavCudaGraphRunner.build(
            model,
            device=device,
            num_quantizers=2,
            total_gpu_memory_fraction=1.0,
            graph_keys=code2wav_scheduler.window_graph_keys(10, 1, 1),
            best_effort_keys=tuple(
                GraphKey(batch_size=1, frames=frames) for frames in range(2, 10)
            ),
            model_footprint_bytes=0,
            decode_stream=decode_stream,
        )
        assert runner.stats()["enabled"] is True
    scheduler = Code2WavScheduler(
        model,
        device=str(device),
        stream_chunk_size=10,
        left_context_size=1,
        enable_output_overlap=overlap,
        enable_cuda_graph=cuda_graph,
        cuda_graph_runner=runner,
        decode_stream=decode_stream,
    )
    assert scheduler.pipeline_active is overlap
    if overlap:
        # Note (jiannan-17): cudaHostAlloc may synchronize the device, so no
        # pinned allocation may sit between queued device work and the fenced
        # copy the probe tests observe.
        scheduler.release_slot(scheduler.acquire_slot(scheduler.default_slot_samples))
    return scheduler


def stage_chunks(device: torch.device, n_chunks: int) -> list[torch.Tensor]:
    """Frames already on device: validate_chunk's blocking .to()
    from pageable memory synchronizes the decode stream, which would drain an
    in-flight copy before the probe."""
    chunks = [make_chunk(i).to(device) for i in range(n_chunks)]
    torch.cuda.synchronize(device)
    return chunks


def activate_event_capture(monkeypatch) -> list[dict]:
    events: list[dict] = []

    class ActiveRecorder:
        @staticmethod
        def is_active() -> bool:
            return True

        @staticmethod
        def active_run_id() -> str:
            return "test-overlap"

    monkeypatch.setattr(
        code2wav_scheduler, "_get_event_recorder", lambda: ActiveRecorder()
    )
    monkeypatch.setattr(
        code2wav_scheduler, "_emit_event", lambda **event: events.append(event)
    )
    return events


def make_scheduler(
    *,
    overlap: bool,
    model: FakeCode2WavModel | None = None,
    stream_chunk_size: int = 10,
    left_context_size: int = 1,
    cuda_graph_runner=None,
) -> Code2WavScheduler:
    return Code2WavScheduler(
        model or FakeCode2WavModel(total_upsample=2),
        device="cpu",
        stream_chunk_size=stream_chunk_size,
        left_context_size=left_context_size,
        enable_output_overlap=overlap,
        enable_cuda_graph=cuda_graph_runner is not None,
        cuda_graph_runner=cuda_graph_runner,
    )


def force_pipeline(scheduler: Code2WavScheduler, monkeypatch) -> list:
    """Enable the CUDA-only pipeline branch on a CPU scheduler.

    Returns the list of devices the launch asked torch.cuda.current_stream
    for, one entry per pipelined window.
    """
    scheduler.pipeline_active = True
    monkeypatch.setattr(
        cuda_staging,
        "allocate_pinned",
        lambda numel, dtype: torch.empty(numel, dtype=dtype),
    )
    monkeypatch.setattr(
        cuda_staging, "new_device_event", lambda device, blocking=False: FakeEvent()
    )
    stream_devices: list = []

    def current_stream(device=None):
        stream_devices.append(device)
        return None

    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    return stream_devices


def seed(scheduler: Code2WavScheduler, request_id: str = "req-1") -> None:
    scheduler.stream_payloads[request_id] = make_qwen_payload(request_id=request_id)
    scheduler.get_or_create_stream_state(request_id)


def make_chunk(index: int) -> torch.Tensor:
    return torch.tensor([index % 7 + 1, 10])


def feed(
    scheduler: Code2WavScheduler,
    request_id: str,
    indices: range,
    *,
    stream: bool = True,
    chunks: list[torch.Tensor] | None = None,
) -> None:
    for i in indices:
        codes = make_chunk(i) if chunks is None else chunks[i]
        deliver_code2wav_chunk(
            scheduler,
            request_id,
            StreamItem(i, codes, "talker", metadata={"stream": stream}),
        )


def drain_errors(scheduler: Code2WavScheduler) -> list[OutgoingMessage]:
    messages = [scheduler.outbox.get_nowait() for _ in range(scheduler.outbox.qsize())]
    return [message for message in messages if message.type == "error"]


def drain_snapshot(scheduler: Code2WavScheduler) -> list[tuple]:
    messages = [scheduler.outbox.get_nowait() for _ in range(scheduler.outbox.qsize())]
    snapshot: list[tuple] = []
    for message in messages:
        if message.type == "stream":
            snapshot.append(
                (
                    message.request_id,
                    message.type,
                    message.data["audio_waveform"],
                    message.data["sample_rate"],
                    message.metadata,
                )
            )
        else:
            snapshot.append((message.request_id, message.type, message.data.data))
    return snapshot


def run_stream(
    *, overlap: bool, n_chunks: int, stream: bool = True, monkeypatch=None
) -> list[tuple]:
    scheduler = make_scheduler(overlap=overlap)
    if overlap:
        force_pipeline(scheduler, monkeypatch)
    seed(scheduler)
    feed(scheduler, "req-1", range(n_chunks), stream=stream)
    scheduler.handle_stream_done("req-1")
    return drain_snapshot(scheduler)


@pytest.mark.parametrize(
    ("n_chunks", "expected_types"),
    [
        # Note (edwardzh): boundary-exact end is where a naive impl
        # silently drops the pending window.
        (20, ["stream", "stream", "result"]),
        # Note (edwardzh): pending and tail must not merge.
        (21, ["stream", "stream", "stream", "result"]),
    ],
)
def test_overlap_protocol_bitwise_matches_sync(
    monkeypatch, n_chunks: int, expected_types: list[str]
) -> None:
    sync_snapshot = run_stream(overlap=False, n_chunks=n_chunks)
    overlap_snapshot = run_stream(
        overlap=True, n_chunks=n_chunks, monkeypatch=monkeypatch
    )

    assert overlap_snapshot == sync_snapshot
    assert [item[1] for item in overlap_snapshot] == expected_types


def test_overlap_protocol_bitwise_matches_sync_with_threshold_eos(monkeypatch) -> None:
    def run(*, overlap: bool) -> list[tuple]:
        scheduler = make_scheduler(overlap=overlap)
        if overlap:
            force_pipeline(scheduler, monkeypatch)
        seed(scheduler)
        feed(scheduler, "req-1", range(9))
        deliver_code2wav_chunk(
            scheduler,
            "req-1",
            StreamItem(
                9,
                torch.tensor([2150, 0]),
                "talker",
                metadata={"stream": True},
            ),
        )
        feed(scheduler, "req-1", range(9, 20))
        scheduler.handle_stream_done("req-1")
        return drain_snapshot(scheduler)

    assert run(overlap=True) == run(overlap=False)


def test_overlap_first_window_sync_second_deferred(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pending window needs its inputs until completion, then old frames can go."""
    control = run_stream(overlap=False, n_chunks=30)

    scheduler = make_scheduler(overlap=True)
    stream_devices = force_pipeline(scheduler, monkeypatch)
    seed(scheduler)

    chunks = [make_chunk(i) for i in range(20)]
    left_context = weakref.ref(chunks[9])
    first_pending_frame = weakref.ref(chunks[10])
    feed(scheduler, "req-1", range(10), chunks=chunks)
    assert scheduler.outbox.qsize() == 1  # first window emits synchronously
    assert stream_devices == []

    feed(scheduler, "req-1", range(10, 20), chunks=chunks)
    del chunks
    assert left_context() is not None
    assert first_pending_frame() is not None
    assert scheduler.outbox.qsize() == 1  # second window launched, deferred
    # Note (jiannan-17): the fence is recorded on the scheduler device's
    # stream, not the thread-current device's.
    assert stream_devices == [scheduler.device]

    feed(scheduler, "req-1", range(20, 30))
    assert left_context() is None
    assert first_pending_frame() is None
    assert scheduler.outbox.qsize() == 2  # third launch flushed window 2
    assert stream_devices == [scheduler.device] * 2

    scheduler.handle_stream_done("req-1")
    snapshot = drain_snapshot(scheduler)
    assert snapshot == control


def test_overlap_completed_window_leaves_on_next_loop_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    control = run_stream(overlap=False, n_chunks=20)

    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler)
    feed(scheduler, "req-1", range(20))
    assert scheduler.outbox.qsize() == 1
    pending = scheduler.stream_states["req-1"].pending
    assert pending is not None

    assert scheduler.next_message() is None
    assert scheduler.outbox.qsize() == 2
    assert scheduler.stream_states["req-1"].pending is None
    assert slot_event(pending.slot).synchronize_calls == 0
    scheduler.handle_stream_done("req-1")
    assert drain_snapshot(scheduler) == control


def test_overlap_in_flight_window_waits_only_with_empty_inbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler)
    feed(scheduler, "req-1", range(20))
    pending = scheduler.stream_states["req-1"].pending
    assert pending is not None
    event = slot_event(pending.slot)
    event.complete = False

    queued = IncomingMessage(request_id="req-2", type="stream_done", data=None)
    scheduler.inbox.put(queued)
    assert scheduler.next_message() is queued
    assert event.synchronize_calls == 0
    assert scheduler.outbox.qsize() == 1

    assert scheduler.next_message() is None
    assert event.synchronize_calls == 1
    assert scheduler.outbox.qsize() == 1

    scheduler.inbox.put(queued)
    assert scheduler.next_message() is queued
    assert event.synchronize_calls == 1
    assert scheduler.outbox.qsize() == 2
    assert scheduler.stream_states["req-1"].pending is None


def test_overlap_windows_wait_and_send_in_launch_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler, "req-a")
    seed(scheduler, "req-b")
    feed(scheduler, "req-b", range(20))
    first = scheduler.stream_states["req-b"].pending
    assert first is not None
    slot_event(first.slot).complete = False
    feed(scheduler, "req-a", range(20))
    second = scheduler.stream_states["req-a"].pending
    assert second is not None
    slot_event(second.slot).complete = False

    assert scheduler.next_message() is None
    assert slot_event(first.slot).synchronize_calls == 1
    assert slot_event(second.slot).synchronize_calls == 0

    slot_event(second.slot).complete = True
    queued = IncomingMessage(request_id="req-c", type="stream_done", data=None)
    scheduler.inbox.put(queued)
    assert scheduler.next_message() is queued
    sent_request_ids = [entry[0] for entry in drain_snapshot(scheduler)]
    assert sent_request_ids == ["req-b", "req-a", "req-b", "req-a"]


def test_overlap_zero_context_window_leaves_after_its_pending_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without left context a first window and a later one have one length; the
    later one still leaves after its request's pending window."""

    def run(*, overlap: bool) -> list[tuple]:
        scheduler = make_scheduler(overlap=overlap, left_context_size=0)
        if overlap:
            force_pipeline(scheduler, monkeypatch)
        else:
            pass
        seed(scheduler, "req-a")
        seed(scheduler, "req-b")
        feed(scheduler, "req-b", range(20))
        if overlap:
            slot_event(scheduler.stream_states["req-b"].pending.slot).complete = False
        else:
            pass
        for index in range(10):
            scheduler.handle_stream_chunk(
                "req-a",
                StreamItem(
                    index, make_chunk(index), "talker", metadata={"stream": True}
                ),
            )
        scheduler.has_ready_work()
        for index in range(20, 30):
            scheduler.handle_stream_chunk(
                "req-b",
                StreamItem(
                    index, make_chunk(index), "talker", metadata={"stream": True}
                ),
            )
        while scheduler.has_ready_work():
            scheduler.run_ready_step()
        scheduler.handle_stream_done("req-a")
        scheduler.handle_stream_done("req-b")
        return sorted(drain_snapshot(scheduler), key=lambda entry: entry[0])

    assert run(overlap=True) == run(overlap=False)


@pytest.mark.parametrize("is_copy_complete", [False, True])
def test_overlap_nonstreaming_window_is_neither_waited_on_nor_sent(
    monkeypatch: pytest.MonkeyPatch, is_copy_complete: bool
) -> None:
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler)
    feed(scheduler, "req-1", range(20), stream=False)
    pending = scheduler.stream_states["req-1"].pending
    assert pending is not None
    event = slot_event(pending.slot)
    event.complete = is_copy_complete
    inbox_waits: list[float | None] = []

    def get(block: bool = True, timeout: float | None = None) -> IncomingMessage:
        if block:
            inbox_waits.append(timeout)
        else:
            pass
        raise queue.Empty

    monkeypatch.setattr(scheduler.inbox, "get", get)

    assert scheduler.next_message() is None
    assert len(inbox_waits) == 1
    assert event.synchronize_calls == 0
    assert scheduler.stream_states["req-1"].pending is pending
    assert scheduler.outbox.qsize() == 0


def test_overlap_wait_failure_aborts_only_that_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler, "req-1")
    seed(scheduler, "req-2")
    feed(scheduler, "req-1", range(20))
    pending = scheduler.stream_states["req-1"].pending
    assert pending is not None
    event = slot_event(pending.slot)
    event.complete = False
    feed(scheduler, "req-2", range(10))
    event.sync_error = RuntimeError("D2H synchronization failed")
    first_audio = drain_snapshot(scheduler)
    assert [item[0] for item in first_audio] == ["req-1", "req-2"]

    assert scheduler.next_message() is None

    error = scheduler.outbox.get_nowait()
    assert (error.request_id, error.type) == ("req-1", "error")
    assert scheduler.is_aborted("req-1")
    assert "req-1" not in scheduler.stream_states
    assert pending.slot in scheduler.pinned_retired
    feed(scheduler, "req-2", range(10, 20))
    assert "req-2" in scheduler.stream_states


def test_overlap_send_failure_runs_abort_cleanup_off_state_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler, "req-1")
    seed(scheduler, "req-2")
    feed(scheduler, "req-1", range(20))
    pending = scheduler.stream_states["req-1"].pending
    assert pending is not None
    slot_event(pending.slot).complete = False
    feed(scheduler, "req-2", range(10))
    slot_event(pending.slot).query_error = RuntimeError("D2H query failed")
    first_audio = drain_snapshot(scheduler)
    assert [item[0] for item in first_audio] == ["req-1", "req-2"]
    cleanups: list[tuple[str, bool]] = []

    def abort_callback(request_id: str) -> None:
        def probe() -> None:
            acquired = scheduler.state_lock.acquire(timeout=1.0)
            if acquired:
                scheduler.state_lock.release()
            else:
                pass
            cleanups.append((request_id, acquired))

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join()

    scheduler.abort_callback = abort_callback
    queued = IncomingMessage(request_id="req-3", type="stream_done", data=None)
    scheduler.inbox.put(queued)

    assert scheduler.next_message() is queued

    error = scheduler.outbox.get_nowait()
    assert (error.request_id, error.type) == ("req-1", "error")
    assert cleanups == [("req-1", True)]
    assert "req-1" not in scheduler.stream_states
    assert pending.slot in scheduler.pinned_retired
    feed(scheduler, "req-2", range(10, 20))
    assert "req-2" in scheduler.stream_states


def test_overlap_slots_sleep_on_their_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    blocking_flags: list[bool] = []

    def make_event(device: torch.device, blocking: bool = False) -> FakeEvent:
        blocking_flags.append(blocking)
        return FakeEvent()

    monkeypatch.setattr(cuda_staging, "new_device_event", make_event)
    seed(scheduler)
    feed(scheduler, "req-1", range(20))

    assert blocking_flags == [True]


def test_overlap_nonstreaming_pending_appends_parts_result_only(monkeypatch) -> None:
    control = run_stream(overlap=False, n_chunks=21, stream=False)
    overlap = run_stream(
        overlap=True, n_chunks=21, stream=False, monkeypatch=monkeypatch
    )

    assert overlap == control
    assert [item[1] for item in overlap] == ["result"]
    audio = np.frombuffer(overlap[0][2]["audio_waveform"], dtype=np.float32)
    assert audio.shape == (42,)


def test_overlap_flush_failure_keeps_pending_owned_until_abort(monkeypatch) -> None:
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler)
    feed(scheduler, "req-1", range(20))

    state = scheduler.stream_states["req-1"]
    pending = state.pending
    assert pending is not None
    event = slot_event(pending.slot)
    event.complete = False
    event.sync_error = RuntimeError("D2H synchronization failed")

    with pytest.raises(RuntimeError, match="D2H synchronization failed"):
        scheduler.flush_pending("req-1", state)

    assert state.pending is pending
    assert pending.slot not in scheduler.pinned_free

    scheduler.abort("req-1")

    assert state.pending is None
    assert pending.slot in scheduler.pinned_retired
    assert pending.slot not in scheduler.pinned_free


def test_overlap_abort_retires_inflight_slot_without_synchronizing(monkeypatch) -> None:
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler)
    feed(scheduler, "req-1", range(20))

    state = scheduler.stream_states["req-1"]
    pending = state.pending
    assert pending is not None
    event = slot_event(pending.slot)
    event.complete = False
    event.sync_error = AssertionError("abort must not synchronize")

    scheduler.abort("req-1")

    assert event.synchronize_calls == 0
    assert pending.slot in scheduler.pinned_retired
    assert pending.slot not in scheduler.pinned_free


def test_overlap_acquire_reaps_completed_retired_slot(monkeypatch) -> None:
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler)
    feed(scheduler, "req-1", range(20))

    pending = scheduler.stream_states["req-1"].pending
    assert pending is not None
    slot = pending.slot
    slot_event(slot).complete = False
    scheduler.abort("req-1")

    slot_event(slot).complete = True
    acquired = scheduler.acquire_slot(slot.capacity)

    assert acquired is slot
    assert scheduler.pinned_retired == []
    assert scheduler.pinned_created == 1


def test_overlap_query_failure_quarantines_slot(monkeypatch, caplog) -> None:
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler)
    feed(scheduler, "req-1", range(20))

    pending = scheduler.stream_states["req-1"].pending
    assert pending is not None
    slot = pending.slot
    slot_event(slot).query_error = RuntimeError("event query failed")
    scheduler.abort("req-1")

    scheduler.reap_retired()

    assert scheduler.pinned_retired == []
    assert scheduler.pinned_quarantined == [slot]
    assert slot not in scheduler.pinned_free
    assert scheduler.pipeline_active is False
    assert "failed to query a retired D2H copy" in caplog.text


def test_overlap_previous_flush_failure_keeps_both_slots_owned(monkeypatch) -> None:
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler)
    feed(scheduler, "req-1", range(20))

    state = scheduler.stream_states["req-1"]
    previous = state.pending
    assert previous is not None
    slot_event(previous.slot).complete = False
    slot_event(previous.slot).sync_error = RuntimeError("previous flush failed")

    feed(scheduler, "req-1", range(20, 30))

    error = drain_errors(scheduler)
    assert [(e.request_id, str(e.data)) for e in error] == [
        ("req-1", "previous flush failed")
    ]
    assert scheduler.is_aborted("req-1")
    # both copies may still be in flight, so both slots stay owned, neither returns to the pool
    assert len(scheduler.pinned_retired) == 2
    assert previous.slot in scheduler.pinned_retired
    (current_slot,) = [
        slot for slot in scheduler.pinned_retired if slot is not previous.slot
    ]
    assert slot_event(current_slot).record_calls == 1
    assert scheduler.pinned_free == []


def test_overlap_record_failure_quarantines_current_slot(monkeypatch) -> None:
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler)
    feed(scheduler, "req-1", range(10))

    event = FakeEvent()
    event.record_error = RuntimeError("event record failed")
    monkeypatch.setattr(
        cuda_staging, "new_device_event", lambda device, blocking=False: event
    )

    feed(scheduler, "req-1", range(10, 20))

    assert [(e.request_id, str(e.data)) for e in drain_errors(scheduler)] == [
        ("req-1", "event record failed")
    ]
    assert scheduler.is_aborted("req-1")
    assert event.record_calls == 1
    assert scheduler.pinned_created == 1
    assert len(scheduler.pinned_quarantined) == 1
    assert slot_event(scheduler.pinned_quarantined[0]) is event
    assert scheduler.pinned_retired == []
    assert scheduler.pinned_free == []
    assert scheduler.pipeline_active is False
    # The slot must not treat the failed transfer as complete.
    with pytest.raises(RuntimeError, match="not recorded"):
        scheduler.pinned_quarantined[0].query()


def test_overlap_rerecord_failure_on_reused_slot_quarantines_it(monkeypatch) -> None:
    """A free-pool slot whose second record() raises is quarantined and refuses
    completion reads; the request is aborted and the window still in flight stays owned.
    """
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler)
    state_lookup = scheduler.stream_states

    feed(scheduler, "req-1", range(20))  # window 2 pipelined on slot A
    first = state_lookup["req-1"].pending
    assert first is not None
    slot_a = first.slot
    # Keep each copy "in flight" until flushed; the fake completes on synchronize().
    slot_event(slot_a).complete = False
    feed(scheduler, "req-1", range(20, 30))  # window 3 on slot B, A flushed
    second = state_lookup["req-1"].pending
    assert second is not None and second.slot is not slot_a
    slot_b = second.slot
    slot_event(slot_b).complete = False
    assert scheduler.pinned_free == [slot_a]
    assert scheduler.pinned_created == 2
    assert slot_event(slot_a).record_calls == 1
    assert slot_event(slot_a).synchronize_calls == 1

    slot_event(slot_a).record_error = RuntimeError("event record failed")
    feed(scheduler, "req-1", range(30, 40))  # window 4 pops A again

    assert [(e.request_id, str(e.data)) for e in drain_errors(scheduler)] == [
        ("req-1", "event record failed")
    ]
    assert scheduler.is_aborted("req-1")
    assert slot_event(slot_a).record_calls == 2
    assert scheduler.pinned_quarantined == [slot_a]
    assert scheduler.pinned_free == []
    assert scheduler.pinned_retired == [slot_b], "window 3's copy is still owned"
    assert scheduler.pinned_created == 2
    assert scheduler.pipeline_active is False
    # The slot must not treat the failed transfer as complete.
    assert slot_event(slot_a).complete is True
    with pytest.raises(RuntimeError, match="not recorded"):
        slot_a.query()
    with pytest.raises(RuntimeError, match="not recorded"):
        slot_a.synchronize()


def test_overlap_slot_growth_failure_returns_original_free_slot(monkeypatch) -> None:
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    slot = scheduler.acquire_slot(2)
    assert slot is not None
    scheduler.release_slot(slot)

    def fail_alloc(numel: int, dtype: torch.dtype) -> torch.Tensor:
        raise RuntimeError(f"cannot grow to {numel}")

    monkeypatch.setattr(cuda_staging, "allocate_pinned", fail_alloc)

    with pytest.raises(RuntimeError, match="cannot grow"):
        scheduler.acquire_slot(slot.capacity + 1)

    assert scheduler.pinned_free == [slot]
    assert scheduler.pinned_created == 1


@pytest.mark.parametrize("complete", [True, False])
def test_overlap_flush_observes_completion_before_releasing_slot(
    monkeypatch: pytest.MonkeyPatch, complete: bool
) -> None:
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler)
    feed(scheduler, "req-1", range(20))

    pending = scheduler.stream_states["req-1"].pending
    assert pending is not None
    event = slot_event(pending.slot)
    event.complete = complete

    release_slot = scheduler.release_slot

    def release_after_completion(slot: PinnedTransferSlot) -> None:
        assert slot_event(slot).complete
        assert slot_event(slot).query_calls >= 1
        release_slot(slot)

    monkeypatch.setattr(scheduler, "release_slot", release_after_completion)

    scheduler.handle_stream_done("req-1")

    assert event.synchronize_calls == (0 if complete else 1)
    assert pending.slot in scheduler.pinned_free


def test_overlap_replay_failure_with_pending_aborts_and_releases(monkeypatch) -> None:
    class FailOnThirdRunner:
        def __init__(self, model, error: Exception) -> None:
            self.model = model
            self.error = error
            self.runs = 0

        def available_batch_sizes(self, frames: int, decode: str) -> tuple[int, ...]:
            return (1,)

        def run(self, codes: torch.Tensor, *, eligible: bool) -> Code2WavRunResult:
            self.runs += 1
            if self.runs == 3:
                raise self.error
            return Code2WavRunResult(
                self.model(codes),
                "cuda_graph",
                GraphKey(1, int(codes.shape[-1])),
                None,
            )

    model = FakeCode2WavModel(total_upsample=2)
    replay_error = RuntimeError("replay exploded")
    runner = FailOnThirdRunner(model, replay_error)
    scheduler = make_scheduler(overlap=True, model=model, cuda_graph_runner=runner)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler)

    thread = threading.Thread(target=scheduler.start, daemon=True)
    thread.start()
    try:
        for i in range(30):
            scheduler.inbox.put(
                IncomingMessage(
                    request_id="req-1",
                    type="stream_chunk",
                    data=StreamItem(
                        i, make_chunk(i), "talker", metadata={"stream": True}
                    ),
                )
            )
        messages = []
        while True:
            message = scheduler.outbox.get(timeout=2.0)
            messages.append(message)
            if message.type == "error":
                break
        # Note (wenyao): the reclaim must be observed while the scheduler is
        # still running — stopping first lets the shutdown drain synchronize
        # instead, which would hide a missing reap.
        deadline = time.monotonic() + 2.0
        while not scheduler.pinned_free and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        scheduler.stop()
        thread.join(timeout=2.0)
    assert not thread.is_alive()

    assert messages[-1].data is replay_error
    assert scheduler.is_aborted("req-1")
    assert "req-1" not in scheduler.stream_states
    # Note (edwardzh): reclaimed via release_stream_resources, which is
    # the only path an aborted request takes.
    # Note (wenyao): two — the second window's copy had drained before the third
    # replay failed, so its audio reaches the client instead of dying with the
    # aborted request.
    assert [message.type for message in messages] == ["stream", "stream", "error"]
    assert scheduler.pinned_retired == []
    assert len(scheduler.pinned_free) == 1
    assert slot_event(scheduler.pinned_free[0]).query_calls >= 1


def test_overlap_pool_exhaustion_falls_back_sync_per_window(monkeypatch) -> None:
    control = make_scheduler(overlap=False)
    seed(control, "req-a")
    seed(control, "req-b")

    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    scheduler.max_pinned_slots = 1
    seed(scheduler, "req-a")
    seed(scheduler, "req-b")

    for target in (control, scheduler):
        feed(target, "req-a", range(20))  # window 2 pipelined, holds the slot
        feed(target, "req-b", range(20))  # window 2 finds no slot: sync path
        feed(target, "req-a", range(20, 30))  # flush-own-pending reuses slot
        target.handle_stream_done("req-a")
        target.handle_stream_done("req-b")

    def by_request(snapshot: list[tuple]) -> dict[str, list[tuple]]:
        grouped: dict[str, list[tuple]] = {}
        for item in snapshot:
            grouped.setdefault(item[0], []).append(item)
        return grouped

    # Note (edwardzh): the pipeline defers req-a past req-b, so only
    # per-request order is contractual, not global order.
    assert by_request(drain_snapshot(scheduler)) == by_request(drain_snapshot(control))
    assert scheduler.pinned_created == 1


def test_eos_lazy_scan_one_scan_per_window_and_tail_stays_stream_done(
    monkeypatch,
) -> None:
    events = activate_event_capture(monkeypatch)
    model = FakeCode2WavModel(total_upsample=2)
    scheduler = make_scheduler(overlap=True, model=model)
    seed(scheduler)
    scans: list[int] = []
    original_scan = scheduler.scan_unchecked

    def counted_scan(state):
        scans.append(len(state.chunks) - state.checked)
        return original_scan(state)

    monkeypatch.setattr(scheduler, "scan_unchecked", counted_scan)

    # Note (edwardzh): raw ready hits the threshold here, so this fails
    # if the scan runs after the gate instead of before it.
    feed(scheduler, "req-1", range(9))
    deliver_code2wav_chunk(
        scheduler,
        "req-1",
        StreamItem(9, torch.tensor([2150, 0]), "talker", metadata={"stream": True}),
    )
    assert model.calls == []
    assert scans == [10]

    scheduler.handle_stream_done("req-1")
    assert model.calls == [(1, 2, 9)]
    decode_start = next(
        event for event in events if event["event_name"] == "code2wav_decode_start"
    )
    assert decode_start["metadata"]["trigger"] == "stream_done"
    assert decode_start["metadata"]["new_frames"] == 9


def test_eos_lazy_scan_batches_one_scan_per_threshold_window(monkeypatch) -> None:
    model = FakeCode2WavModel(total_upsample=2)
    scheduler = make_scheduler(overlap=True, model=model)
    seed(scheduler)
    scans: list[int] = []
    original_scan = scheduler.scan_unchecked

    def counted_scan(state):
        scans.append(len(state.chunks) - state.checked)
        return original_scan(state)

    monkeypatch.setattr(scheduler, "scan_unchecked", counted_scan)

    feed(scheduler, "req-1", range(30))
    assert model.calls == [(1, 2, 10), (1, 2, 11), (1, 2, 11)]
    assert scans == [10, 10, 10]

    scheduler.handle_stream_done("req-1")
    # Note (edwardzh): stream-done rescans unconditionally.
    assert scans == [10, 10, 10, 0]


def test_overlap_events_order_and_metadata(monkeypatch) -> None:
    events = activate_event_capture(monkeypatch)
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler)
    feed(scheduler, "req-1", range(20))
    scheduler.handle_stream_done("req-1")

    decode_events = [
        event["event_name"]
        for event in events
        if event["event_name"].startswith("code2wav_decode_")
    ]
    assert decode_events == [
        "code2wav_decode_start",
        "code2wav_decode_end",
        "code2wav_decode_start",
        "code2wav_decode_launched",
        "code2wav_decode_end",
    ]

    first_end, second_end = (
        event for event in events if event["event_name"] == "code2wav_decode_end"
    )
    assert first_end["metadata"]["pipelined"] is False
    assert first_end["metadata"]["d2h_wait_ns"] == 0
    assert first_end["metadata"]["audio_samples"] == 20
    assert second_end["metadata"]["pipelined"] is True
    assert second_end["metadata"]["d2h_wait_ns"] >= 0
    assert second_end["metadata"]["audio_samples"] == 20

    launched = next(
        event for event in events if event["event_name"] == "code2wav_decode_launched"
    )
    assert launched["metadata"] == {
        "execution_mode": "eager",
        "graph_key": None,
        "fallback_reason": None,
        "window_frames": 11,
        "new_frames": 10,
        "rows": 1,
    }

    first_audio_index = next(
        i
        for i, event in enumerate(events)
        if event["event_name"] == "code2wav_first_audio"
    )
    second_start_index = [
        i
        for i, event in enumerate(events)
        if event["event_name"] == "code2wav_decode_start"
    ][1]
    assert first_audio_index < second_start_index  # TTFA event timing unchanged


def test_overlap_drained_window_is_emitted_without_a_further_dispatch(
    monkeypatch,
) -> None:
    scheduler = make_scheduler(overlap=True)
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler)

    feed(scheduler, "req-1", range(20))
    assert scheduler.stream_states["req-1"].pending is not None
    assert [item[1] for item in drain_snapshot(scheduler)] == ["stream"]

    feed(scheduler, "req-1", range(20, 21))
    assert scheduler.stream_states["req-1"].pending is None
    assert [item[1] for item in drain_snapshot(scheduler)] == ["stream"]


def test_overlap_sync_scheduler_emits_no_new_event_keys(monkeypatch) -> None:
    events = activate_event_capture(monkeypatch)
    scheduler = make_scheduler(overlap=False)
    seed(scheduler)
    feed(scheduler, "req-1", range(10))

    decode_end = next(
        event for event in events if event["event_name"] == "code2wav_decode_end"
    )
    assert "pipelined" not in decode_end["metadata"]
    assert "d2h_wait_ns" not in decode_end["metadata"]
    assert not any(
        event["event_name"] == "code2wav_decode_launched" for event in events
    )


def test_overlap_borrowed_output_copied_before_next_replay(monkeypatch) -> None:
    class BorrowedOutputRunner:
        def __init__(self) -> None:
            self.static_output = torch.zeros((1, 1, 2), dtype=torch.float32)
            self.replays = 0

        def available_batch_sizes(self, frames: int, decode: str) -> tuple[int, ...]:
            return (1,)

        def run(self, codes: torch.Tensor, *, eligible: bool) -> Code2WavRunResult:
            assert eligible
            self.replays += 1
            self.static_output.fill_(float(self.replays))
            return Code2WavRunResult(
                self.static_output,
                "cuda_graph",
                GraphKey(1, int(codes.shape[-1])),
                None,
            )

    runner = BorrowedOutputRunner()
    scheduler = make_scheduler(
        overlap=True,
        stream_chunk_size=1,
        left_context_size=0,
        cuda_graph_runner=runner,
    )
    force_pipeline(scheduler, monkeypatch)
    seed(scheduler)
    feed(scheduler, "req-1", range(3))
    state = scheduler.stream_states["req-1"]
    scheduler.handle_stream_done("req-1")

    # Note (edwardzh): replay N+1 overwrites the static buffer before
    # window N flushes, so this fails if the copy is not launch-ordered.
    assert [chunk.tolist() for chunk in state.audio_parts] == [
        [1.0, 1.0],
        [2.0, 2.0],
        [3.0, 3.0],
    ]


@pytest.mark.accelerator
@pytest.mark.parametrize("cuda_graph", [False, True], ids=["eager", "cuda_graph"])
@pytest.mark.parametrize(
    ("n_chunks", "expected_types"),
    [
        # Note (edwardzh): boundary-exact end is where a naive impl
        # silently drops the pending window.
        (20, ["stream", "stream", "result"]),
        # Note (edwardzh): pending and tail must not merge.
        (21, ["stream", "stream", "stream", "result"]),
        # Note (jiannan-17): a replay over a pending copy's source; same-stream
        # ordering keeps the bytes identical.
        (30, ["stream", "stream", "stream", "result"]),
        (31, ["stream", "stream", "stream", "stream", "result"]),
    ],
)
def test_overlap_gpu_real_pinned_event_bitwise(
    cuda_graph: bool, n_chunks: int, expected_types: list[str]
) -> None:
    require_cuda()
    # Note (edwardzh): bare cuda has no index; only the factory normalizes it.
    device = torch.device("cuda", torch.cuda.current_device())

    def run(*, overlap: bool) -> list[tuple]:
        scheduler = make_gpu_scheduler(
            overlap=overlap, device=device, cuda_graph=cuda_graph
        )
        seed(scheduler)
        feed(scheduler, "req-1", range(n_chunks))
        scheduler.handle_stream_done("req-1")
        if cuda_graph:
            runtime = scheduler.cuda_graph_runner.stats()["runtime"]
            assert runtime["graph_replays"] == (n_chunks + 9) // 10
            assert runtime["replay_failures"] == 0
            assert runtime["fallback_counts"] == {}, "the stream-done tail replays too"
        return drain_snapshot(scheduler)

    overlap_snapshot = run(overlap=True)
    sync_snapshot = run(overlap=False)
    assert overlap_snapshot == sync_snapshot
    assert [item[1] for item in overlap_snapshot] == expected_types


@pytest.mark.accelerator
def test_overlap_gpu_query_is_false_until_inflight_copy_drains() -> None:
    """The per-frame probe is False while the copy is in flight, True once it
    drained, and the next chunk then flushes without a dispatch."""
    require_cuda()
    device = torch.device("cuda", torch.cuda.current_device())
    chunks = stage_chunks(device, 22)
    control = make_gpu_scheduler(
        overlap=False, device=device, model=SlowDeviceFakeModel(total_upsample=2)
    )
    seed(control)
    feed(control, "req-1", range(22), chunks=chunks)
    control.handle_stream_done("req-1")
    control_snapshot = drain_snapshot(control)

    scheduler = make_gpu_scheduler(
        overlap=True, device=device, model=SlowDeviceFakeModel(total_upsample=2)
    )
    seed(scheduler)
    feed(scheduler, "req-1", range(20), chunks=chunks)
    state = scheduler.stream_states["req-1"]
    pending = state.pending
    assert pending is not None
    assert pending.slot.device == device
    assert pending.slot.view(pending.samples).is_pinned()
    assert pending.slot.query() is False
    first_window = drain_snapshot(scheduler)
    assert [item[1] for item in first_window] == ["stream"]

    feed(scheduler, "req-1", range(20, 21), chunks=chunks)  # probe: in flight
    assert state.pending is pending
    assert scheduler.outbox.qsize() == 0

    pending.slot.synchronize()
    assert pending.slot.query() is True
    assert state.pending is pending, "observing completion is not a flush"

    feed(scheduler, "req-1", range(21, 22), chunks=chunks)  # True: flush
    assert state.pending is None
    second_window = drain_snapshot(scheduler)
    assert [item[1] for item in second_window] == ["stream"]
    assert scheduler.pinned_retired == []
    assert scheduler.pinned_free == [pending.slot]

    scheduler.handle_stream_done("req-1")
    tail = drain_snapshot(scheduler)
    assert [item[1] for item in tail] == ["stream", "result"]
    assert [*first_window, *second_window, *tail] == control_snapshot


@pytest.mark.accelerator
@pytest.mark.parametrize("cuda_graph", [False, True], ids=["eager", "cuda_graph"])
def test_overlap_gpu_abort_midstream_neither_blocks_nor_reuses_inflight_slot(
    cuda_graph: bool,
) -> None:
    """Abort with a copy in flight neither waits nor hands the slot out, and
    the bytes land intact even after a later replay rewrote their source."""
    require_cuda()
    device = torch.device("cuda", torch.cuda.current_device())
    chunks = stage_chunks(device, 31)
    control = make_gpu_scheduler(overlap=False, device=device, cuda_graph=cuda_graph)
    seed(control)
    feed(control, "req-1", range(20), chunks=chunks)
    control.handle_stream_done("req-1")
    expected_window_2 = np.frombuffer(
        drain_snapshot(control)[1][2], dtype=np.float32
    ).copy()

    scheduler = make_gpu_scheduler(
        overlap=True, device=device, cuda_graph=cuda_graph, slow=True
    )
    seed(scheduler)
    feed(scheduler, "req-1", range(20), chunks=chunks)
    state = scheduler.stream_states["req-1"]
    pending = state.pending
    assert pending is not None
    slot = pending.slot
    assert slot.query() is False

    scheduler.abort("req-1")

    # A synchronizing abort would have drained the copy.
    assert slot.query() is False
    assert state.pending is None
    assert "req-1" not in scheduler.stream_states
    assert scheduler.pinned_retired == [slot]
    assert scheduler.pinned_free == []

    # Note (jiannan-17): a same-key replay rewrites the retired copy's source;
    # same-stream ordering means the copy still lands with the old bytes. This
    # runs before any pinned allocation (cudaHostAlloc may synchronize).
    window = torch.stack(chunks[19:30], dim=0).transpose(0, 1).unsqueeze(0)
    _, execution = scheduler.forward_codes(window, graph_eligible=True)
    assert execution["execution_mode"] == ("cuda_graph" if cuda_graph else "eager")
    assert slot.query() is False, "the replay queues behind the copy, not before"

    # The reap precedes the allocation, so this holds even if cudaHostAlloc
    # synchronizes.
    other = scheduler.acquire_slot(pending.samples)
    assert other is not None and other is not slot
    assert scheduler.pinned_created == 2
    assert scheduler.pinned_retired == [slot]
    scheduler.release_slot(other)

    slot.synchronize()
    assert slot.query() is True
    assert np.array_equal(
        slot.view(pending.samples).numpy(), expected_window_2
    ), "the retired copy landed intact; nothing overwrote the buffer early"

    reaped = scheduler.acquire_slot(pending.samples)
    assert reaped is slot
    assert scheduler.pinned_retired == []
    assert scheduler.pinned_quarantined == []
    assert scheduler.pinned_created == 2
    scheduler.release_slot(reaped)
    assert sorted(map(id, scheduler.pinned_free)) == sorted(map(id, [other, slot]))


@pytest.mark.accelerator
def test_overlap_gpu_abort_holds_chunks_while_a_queued_window_reads_them() -> None:
    """An abort from another thread while a window's read of the chunks is
    still queued on the decode stream must not free them: the state is their
    only reference, and they go once the decode stream has passed the read."""
    require_cuda()
    device = torch.device("cuda", torch.cuda.current_device())
    chunks = stage_chunks(device, 20)
    scheduler = make_gpu_scheduler(
        overlap=True, device=device, decode_stream=torch.cuda.Stream(device=device)
    )
    scheduler.on_serving_start()
    try:
        seed(scheduler)
        feed(scheduler, "req-1", range(10), chunks=chunks)
        torch.cuda._sleep(1_000_000_000)  # noqa: leading-underscore  # upstream name
        feed(
            scheduler,
            "req-1",
            range(10, 11),
            chunks=[*chunks[:10], torch.stack(chunks[10:20])],
        )
        del chunks
        refs = [weakref.ref(chunk) for chunk in scheduler.stream_states["req-1"].chunks]
        assert scheduler.stream_states["req-1"].pending is not None

        abort = threading.Thread(target=scheduler.abort, args=("req-1",))
        abort.start()
        abort.join()

        (held,) = scheduler.retired_chunks
        assert held.event.query() is False, "the window's read is still queued"
        assert all(ref() is not None for ref in refs)
        scheduler.reap_retired()
        assert scheduler.retired_chunks == [held]
        held.event.synchronize()
        del held
        scheduler.reap_retired()
        assert scheduler.retired_chunks == []
        assert all(ref() is None for ref in refs)

        seed(scheduler, "req-2")
        feed(scheduler, "req-2", range(10), chunks=stage_chunks(device, 10))
        assert scheduler.stream_states["req-2"].audio_parts
    finally:
        torch.cuda.set_stream(torch.cuda.default_stream(device))


@pytest.mark.accelerator
@pytest.mark.multi_gpu
def test_overlap_gpu_slot_on_other_device_than_process_current() -> None:
    """Slots live on cuda:1; warm-up, probes, waits, flushes, reap and
    shutdown drain run from cuda:0 and leave it current. (forward_codes
    pins cuda:1 by design.)"""
    require_cuda(min_devices=2)
    previous_device = torch.cuda.current_device()
    try:
        device = torch.device("cuda", 1)
        torch.cuda.set_device(0)
        chunks = stage_chunks(device, 22)
        assert torch.cuda.current_device() == 0
        control = make_gpu_scheduler(
            overlap=False, device=device, model=SlowDeviceFakeModel(total_upsample=2)
        )
        seed(control)
        feed(control, "req-1", range(22), chunks=chunks)
        control.handle_stream_done("req-1")
        control_snapshot = drain_snapshot(control)

        # The control's forwards pinned cuda:1.
        torch.cuda.set_device(0)
        scheduler = make_gpu_scheduler(
            overlap=True, device=device, model=SlowDeviceFakeModel(total_upsample=2)
        )
        assert torch.cuda.current_device() == 0
        seed(scheduler)
        feed(scheduler, "req-1", range(20), chunks=chunks)
        state = scheduler.stream_states["req-1"]
        pending = state.pending
        assert pending is not None
        assert pending.slot.device == device
        first_window = drain_snapshot(scheduler)
        assert [item[1] for item in first_window] == ["stream"]

        # The forward pinned cuda:1; probe, wait and flush must start from cuda:0.
        torch.cuda.set_device(0)
        feed(scheduler, "req-1", range(20, 21), chunks=chunks)  # probe: in flight
        assert torch.cuda.current_device() == 0
        assert state.pending is pending
        assert scheduler.outbox.qsize() == 0

        pending.slot.synchronize()
        assert torch.cuda.current_device() == 0
        assert pending.slot.query() is True
        assert torch.cuda.current_device() == 0

        feed(scheduler, "req-1", range(21, 22), chunks=chunks)  # True: flush
        assert torch.cuda.current_device() == 0
        assert state.pending is None
        second_window = drain_snapshot(scheduler)
        assert [item[1] for item in second_window] == ["stream"]
        assert scheduler.pinned_free == [pending.slot]

        scheduler.handle_stream_done("req-1")
        tail = drain_snapshot(scheduler)
        assert [item[1] for item in tail] == ["stream", "result"]
        assert [*first_window, *second_window, *tail] == control_snapshot

        # Note (jiannan-17): the reap and the shutdown drain run on whichever
        # thread pumps or stops the stage.
        seed(scheduler, "req-2")
        feed(scheduler, "req-2", range(20), chunks=chunks)
        retired = scheduler.stream_states["req-2"].pending
        assert retired is not None
        torch.cuda.set_device(0)
        scheduler.abort("req-2")
        assert scheduler.pinned_retired == [retired.slot]
        scheduler.reap_retired()
        assert torch.cuda.current_device() == 0
        assert scheduler.pinned_retired == [retired.slot], "still in flight"
        scheduler.on_serving_stop()
        assert torch.cuda.current_device() == 0
        assert scheduler.pinned_retired == []
        assert scheduler.pinned_quarantined == []
        assert retired.slot in scheduler.pinned_free
        assert retired.slot.query() is True
    finally:
        torch.cuda.set_device(previous_device)


def test_stream_done_flushes_tail_before_the_payload_latch() -> None:
    # Note (wenyao): EOS precedes Talker's code-free latch payload; waiting for
    # that latch stalls a short tail that no decode threshold or deadline releases.
    scheduler = make_scheduler(overlap=False, stream_chunk_size=10)
    feed(scheduler, "req-1", range(13))
    assert [item[1] for item in drain_snapshot(scheduler)] == ["stream"]

    scheduler.handle_stream_done("req-1")
    assert "req-1" in scheduler.pending_done
    assert [item[1] for item in drain_snapshot(scheduler)] == ["stream"]
    scheduler.handle_stream_done("req-1")
    assert drain_snapshot(scheduler) == []

    scheduler.handle_streaming_new_request(
        "req-1", make_qwen_payload(request_id="req-1")
    )
    assert [item[1] for item in drain_snapshot(scheduler)] == ["result"]
    assert scheduler.stream_states == {}
