# SPDX-License-Identifier: Apache-2.0
"""How the Level-Zero IPC sender pool comes up, fails to, and goes away."""
from __future__ import annotations

import asyncio
import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import sglang_omni.relay.level_zero_ipc as level_zero_ipc
from sglang_omni.comm.router import CommRouter
from sglang_omni.platforms.level_zero import ExportedSegment
from sglang_omni.relay.level_zero_ipc import LevelZeroIpcRelay
from sglang_omni.relay.level_zero_rendezvous import HANDLE_REQUEST_LIMIT_BYTES
from sglang_omni.relay.slot_pool import ContiguousSlotAllocator

STAGED_BYTES = 4096
# Bigger than any pool these tests ask for, so the card-fit check passes.
ROOMY_CARD_BYTES = 1 << 40


@pytest.fixture(autouse=True)
def card_with_room(monkeypatch: pytest.MonkeyPatch) -> None:
    """local_pool_state asks the card how much is free before it allocates.

    These tests run on CPU workers too, and the ones that do have a card must not
    depend on how much of it is free; the low-memory tests override this.
    """
    monkeypatch.setattr(
        torch.xpu,
        "mem_get_info",
        lambda device_index: (ROOMY_CARD_BYTES, ROOMY_CARD_BYTES),
    )


def unallocated_sender(
    engine_id: str, level_zero: SimpleNamespace
) -> LevelZeroIpcRelay:
    """A sender relay that has not made its pool yet, over a fake Level-Zero context."""
    relay = LevelZeroIpcRelay.__new__(LevelZeroIpcRelay)
    relay.engine_id = engine_id
    relay.device = "xpu:0"
    relay.device_index = 0
    relay.pool_size_bytes = 1 << 20
    relay.slot_size_bytes = 64 * 1024
    relay.slot_count = 16
    relay.pool_tensor = None
    relay.pool_pointer = None
    relay.pool_id = None
    relay.exported_segment = None
    relay.rendezvous = None
    relay.allocator = None
    relay.level_zero = level_zero
    relay.on_failure = None
    return relay


def wrap_on_device(pointer: int, num_bytes: int, device_index: int) -> SimpleNamespace:
    return SimpleNamespace(device=SimpleNamespace(index=device_index))


def exported_at(pointer: int) -> ExportedSegment:
    return ExportedSegment(
        base_pointer=pointer, segment_bytes=64, handle_blob=b"", file_descriptor=-1
    )


def test_close_attempts_every_step_and_raises_the_first_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step close skips is never retried, so its memory, handle or context would
    outlive the relay."""
    events: list[str] = []

    def refuse_to_unmap() -> None:
        raise RuntimeError("unmap failed")

    def refuse_to_release(segment: ExportedSegment) -> None:
        raise RuntimeError("release failed")

    relay = unallocated_sender(
        "sender",
        SimpleNamespace(
            release_segment=refuse_to_release,
            free=lambda pointer: events.append(f"freed {pointer}"),
            destroy=lambda: events.append("destroyed"),
        ),
    )
    relay.wait_executor = ThreadPoolExecutor(max_workers=1)
    relay.peer_pools = SimpleNamespace(close=refuse_to_unmap)
    relay.rendezvous = SimpleNamespace(close=lambda: events.append("rendezvous closed"))
    relay.exported_segment = exported_at(4096)
    relay.pool_pointer = 4096
    monkeypatch.setattr(torch.xpu, "synchronize", lambda device=None: None)

    with pytest.raises(RuntimeError, match="unmap failed"):
        relay.close()
    assert events == ["rendezvous closed", "freed 4096", "destroyed"]
    assert relay.pool_pointer is None
    assert relay.rendezvous is None


@pytest.mark.parametrize("failing_step", ["wrap", "export", "rendezvous"])
def test_a_pool_that_fails_to_come_up_is_freed_every_time(
    monkeypatch: pytest.MonkeyPatch, failing_step: str
) -> None:
    """A failed setup keeps nothing: each attempt must give back what it allocated
    and exported."""
    events: list[str] = []
    pointers = iter((4096, 8192))

    def fail_at(step: str) -> None:
        if step == failing_step:
            raise RuntimeError(f"{step} failed")
        else:
            pass

    def wrap(pointer: int, num_bytes: int, device_index: int) -> SimpleNamespace:
        fail_at("wrap")
        return wrap_on_device(pointer, num_bytes, device_index)

    def export_segment(pointer: int) -> ExportedSegment:
        fail_at("export")
        return exported_at(pointer)

    def rendezvous(pool_id: str, segment: ExportedSegment) -> None:
        fail_at("rendezvous")
        raise AssertionError("every parametrized step fails before this returns")

    relay = unallocated_sender(
        "sender",
        SimpleNamespace(
            allocate_exportable=lambda device_index, num_bytes: next(pointers),
            export_segment=export_segment,
            release_segment=lambda segment: events.append(
                f"released {segment.base_pointer}"
            ),
            free=lambda pointer: events.append(f"freed {pointer}"),
        ),
    )
    monkeypatch.setattr(level_zero_ipc, "wrap_device_bytes", wrap)
    monkeypatch.setattr(level_zero_ipc, "HandleRendezvous", rendezvous)

    for _attempt in range(2):
        with pytest.raises(RuntimeError, match=f"{failing_step} failed"):
            relay.local_pool_state()

    exported = failing_step == "rendezvous"
    assert events == [
        *(["released 4096"] if exported else []),
        "freed 4096",
        *(["released 8192"] if exported else []),
        "freed 8192",
    ]
    assert relay.pool_pointer is None
    assert relay.exported_segment is None
    assert relay.rendezvous is None


def test_a_pool_is_freed_even_when_releasing_its_export_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    freed: list[int] = []

    def refuse_to_release(segment: ExportedSegment) -> None:
        raise RuntimeError("release failed")

    def refuse_to_serve(pool_id: str, segment: ExportedSegment) -> None:
        raise RuntimeError("rendezvous failed")

    relay = unallocated_sender(
        "sender",
        SimpleNamespace(
            allocate_exportable=lambda device_index, num_bytes: 4096,
            export_segment=exported_at,
            release_segment=refuse_to_release,
            free=freed.append,
        ),
    )
    monkeypatch.setattr(level_zero_ipc, "wrap_device_bytes", wrap_on_device)
    monkeypatch.setattr(level_zero_ipc, "HandleRendezvous", refuse_to_serve)

    with pytest.raises(RuntimeError, match="release failed"):
        relay.local_pool_state()
    assert freed == [4096]


def test_a_pool_id_fits_the_rendezvous_request_whatever_the_engine_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served: list[str] = []

    def serve(pool_id: str, segment: ExportedSegment) -> SimpleNamespace:
        served.append(pool_id)
        return SimpleNamespace(socket_name="unused")

    relay = unallocated_sender(
        "talker_ar_" * 100,
        SimpleNamespace(
            allocate_exportable=lambda device_index, num_bytes: 4096,
            export_segment=exported_at,
        ),
    )
    monkeypatch.setattr(level_zero_ipc, "wrap_device_bytes", wrap_on_device)
    monkeypatch.setattr(level_zero_ipc, "HandleRendezvous", serve)

    relay.local_pool_state()

    assert len(served[0].encode("utf-8")) <= HANDLE_REQUEST_LIMIT_BYTES


async def no_wait(
    event: SimpleNamespace,
    *,
    device_index: int,
    wait_executor: ThreadPoolExecutor,
    timeout: float,
) -> None:
    """The staging copy into a host tensor has already finished."""


def staging_sender(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[LevelZeroIpcRelay, ContiguousSlotAllocator]:
    """A sender whose pool is up, staging into a host tensor with the XPU calls
    stubbed out, so each one can be made to fail on its own."""
    allocator = ContiguousSlotAllocator(slot_count=4, slot_size=STAGED_BYTES)
    relay = unallocated_sender("sender", SimpleNamespace())
    relay.failure_reason = None
    relay.failed_event = asyncio.Event()
    relay.acquire_order = asyncio.Lock()
    relay.segment_offset_bytes = 0
    relay.wait_executor = ThreadPoolExecutor(max_workers=1)
    relay.slot_size_bytes = STAGED_BYTES
    rendezvous = SimpleNamespace(socket_name="unused")
    pool = torch.zeros(4 * STAGED_BYTES, dtype=torch.uint8)
    relay.local_pool_state = lambda: (pool, "pool", allocator, rendezvous)
    monkeypatch.setattr(torch.xpu, "current_stream", lambda device=None: None)
    monkeypatch.setattr(
        torch.xpu, "Event", lambda: SimpleNamespace(record=lambda stream: None)
    )
    monkeypatch.setattr(torch.xpu, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.xpu, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(level_zero_ipc, "wait_for_xpu_event", no_wait)
    return relay, allocator


def xpu_payload() -> SimpleNamespace:
    """A payload the relay takes for an XPU tensor; its bytes live on the host."""
    host_bytes = torch.ones(STAGED_BYTES, dtype=torch.uint8)
    return SimpleNamespace(
        device=SimpleNamespace(type="xpu"), contiguous=lambda: host_bytes
    )


@pytest.mark.parametrize("failing_call", ["current_stream", "Event"])
def test_a_send_takes_no_slots_when_its_stream_or_event_cannot_be_made(
    monkeypatch: pytest.MonkeyPatch, failing_call: str
) -> None:
    relay, allocator = staging_sender(monkeypatch)
    monkeypatch.setattr(
        torch.xpu,
        failing_call,
        Mock(side_effect=RuntimeError(f"{failing_call} failed")),
    )

    with pytest.raises(RuntimeError, match=f"{failing_call} failed"):
        asyncio.run(relay.put_async(xpu_payload(), request_id="r"))
    assert allocator.free_slots == allocator.slot_count
    assert relay.failure_reason is None
    relay.wait_executor.shutdown()


def test_slots_go_back_when_a_staged_transfer_cannot_be_published(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay, allocator = staging_sender(monkeypatch)
    monkeypatch.setattr(
        level_zero_ipc,
        "LevelZeroIpcPutOperation",
        Mock(side_effect=RuntimeError("publish failed")),
    )

    with pytest.raises(RuntimeError, match="publish failed"):
        asyncio.run(relay.put_async(xpu_payload(), request_id="r"))
    assert allocator.free_slots == allocator.slot_count
    assert relay.failure_reason is None
    relay.wait_executor.shutdown()


def test_a_staged_transfer_keeps_its_slots_until_the_receiver_is_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay, allocator = staging_sender(monkeypatch)

    async def stage_and_finish() -> tuple[int, int]:
        operation = await relay.put_async(xpu_payload(), request_id="r")
        held = allocator.free_slots
        operation.mark_receiver_done()
        await operation.wait_for_completion()
        return held, allocator.free_slots

    held, released = asyncio.run(stage_and_finish())
    assert held == allocator.slot_count - 1
    assert released == allocator.slot_count
    relay.wait_executor.shutdown()


def test_slots_stay_reserved_when_the_queued_copy_cannot_be_tracked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once the copy is queued it may still be writing the slots, and without its
    event nothing says when it stops, so handing them out again would let it
    overwrite a later payload."""
    relay, allocator = staging_sender(monkeypatch)

    def refuse_to_record(stream: None) -> None:
        raise RuntimeError("record failed")

    monkeypatch.setattr(
        torch.xpu, "Event", lambda: SimpleNamespace(record=refuse_to_record)
    )

    with pytest.raises(RuntimeError, match="record failed"):
        asyncio.run(relay.put_async(xpu_payload(), request_id="r"))
    assert allocator.free_slots == allocator.slot_count - 1
    assert relay.failure_reason == repr(RuntimeError("record failed"))
    relay.wait_executor.shutdown()


def test_a_failed_send_does_not_keep_its_payload_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The relay and the router keep the failure as text, since the exception's
    frames would hold the failed payload for the rest of the run."""
    relay, allocator = staging_sender(monkeypatch)
    router = CommRouter(
        stage_name="sender",
        gpu_id=0,
        same_process_targets=set(),
        gpu_stage_names=set(),
        comm_config={},
    )
    relay.on_failure = router.downgrade_level_zero_ipc

    def refuse_to_record(stream: None) -> None:
        raise RuntimeError("record failed")

    monkeypatch.setattr(
        torch.xpu, "Event", lambda: SimpleNamespace(record=refuse_to_record)
    )

    def send_and_fail() -> weakref.ref[torch.Tensor]:
        host_bytes = torch.ones(STAGED_BYTES, dtype=torch.uint8)
        payload = SimpleNamespace(
            device=SimpleNamespace(type="xpu"), contiguous=lambda: host_bytes
        )
        with pytest.raises(RuntimeError, match="record failed"):
            asyncio.run(relay.put_async(payload, request_id="r"))
        return weakref.ref(host_bytes)

    payload_bytes = send_and_fail()
    gc.collect()

    assert payload_bytes() is None
    assert "record failed" in relay.failure_reason
    assert "record failed" in router.level_zero_ipc_failure
    relay.wait_executor.shutdown()


@pytest.mark.parametrize(
    "failure", ["pool setup", "staging copy", "receiver ack", "receiver read"]
)
def test_the_first_relay_failure_reaches_the_router_once(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    relay, allocator = staging_sender(monkeypatch)
    reported: list[BaseException] = []
    relay.on_failure = reported.append
    if failure == "pool setup":
        relay.local_pool_state = Mock(side_effect=RuntimeError("pool setup failed"))
    elif failure == "staging copy":

        def refuse_to_record(stream: None) -> None:
            raise RuntimeError("staging copy failed")

        monkeypatch.setattr(
            torch.xpu, "Event", lambda: SimpleNamespace(record=refuse_to_record)
        )
    else:
        pass

    async def fail_then_send_again() -> None:
        if failure == "receiver ack":
            operation = await relay.put_async(xpu_payload(), request_id="r")
            operation.record_sender_cancellation(TimeoutError("receiver ack failed"))
        elif failure == "receiver read":
            operation = await relay.put_async(xpu_payload(), request_id="r")
            operation.mark_receiver_failed(RuntimeError("receiver read failed"))
            with pytest.raises(RuntimeError, match="receiver read failed"):
                await operation.wait_for_completion()
        else:
            with pytest.raises(RuntimeError, match=f"{failure} failed"):
                await relay.put_async(xpu_payload(), request_id="r")
        with pytest.raises(RuntimeError, match="level_zero_ipc relay failed"):
            await relay.put_async(xpu_payload(), request_id="r2")

    asyncio.run(fail_then_send_again())
    assert [str(error) for error in reported] == [f"{failure} failed"]
    relay.wait_executor.shutdown()


def test_a_pool_the_card_cannot_spare_is_refused_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pool is taken outside torch's allocator after KV sizing, so the card
    can be full by then; the driver would only report an allocation failure."""
    relay = unallocated_sender("sender", SimpleNamespace())
    monkeypatch.setattr(
        torch.xpu,
        "mem_get_info",
        lambda device_index: (relay.pool_size_bytes, 24 * 1024**3),
    )

    with pytest.raises(RuntimeError, match="level_zero_ipc_pool_size_mb"):
        relay.check_pool_fits_the_card()

    free_bytes = relay.pool_size_bytes + level_zero_ipc.POOL_SPARE_BYTES
    monkeypatch.setattr(
        torch.xpu, "mem_get_info", lambda device_index: (free_bytes, 24 * 1024**3)
    )
    relay.check_pool_fits_the_card()


def test_a_pool_is_not_allocated_when_the_card_is_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allocated: list[int] = []
    relay = unallocated_sender(
        "sender",
        SimpleNamespace(
            allocate_exportable=lambda device_index, num_bytes: allocated.append(
                num_bytes
            )
        ),
    )
    monkeypatch.setattr(
        torch.xpu, "mem_get_info", lambda device_index: (0, 24 * 1024**3)
    )

    with pytest.raises(RuntimeError, match="staging pool"):
        relay.local_pool_state()
    assert allocated == []
