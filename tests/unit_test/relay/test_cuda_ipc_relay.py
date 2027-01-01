# SPDX-License-Identifier: Apache-2.0
"""GPU-direct round-trip tests for the CUDA-IPC relay.

The relay shares a CUDA buffer across processes via an IPC handle; the receiver
opens it and copies into its own buffer (a peer/NVLink copy when the GPUs
differ). These run two real processes because a process cannot open its own CUDA
IPC handle.
"""
from __future__ import annotations

import asyncio
import multiprocessing as mp
import queue
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from multiprocessing.connection import Connection
from unittest.mock import MagicMock, Mock

import pytest
import torch

from sglang_omni.comm.kv_transfer import KVBufferRegion, KVPool
from sglang_omni.relay.cuda_ipc import (
    ContiguousSlotAllocator,
    CudaIpcGetOperation,
    CudaIpcPutOperation,
    CudaIpcRelay,
    SlotAllocation,
)
from tests.unit_test.fixtures.trace_capture import capture_comm_trace

N = 1024 * 1024  # 1 MiB payload
PAGED_PAGE_COUNT = 9
PAGED_SOURCE_INDICES = (7, 1, 5, 3)
PAGED_DESTINATION_INDICES = (2, 8, 0, 6)
PAGED_BUFFER_SPECS = (
    ("keys", torch.float16, 40, 4, 6),
    ("values", torch.float32, 72, 2, 3),
)
PAGED_OUTER_GUARD = 252
PAGED_DESTINATION_GUARD = 253
PAGED_MESSAGE_TIMEOUT_S = 120
PAGED_RESULT_TIMEOUT_S = 240


def make_expected(n: int) -> torch.Tensor:
    return (torch.arange(n, dtype=torch.int64) % 251).to(torch.uint8)


def test_cuda_ipc_put_timeout_fails_relay_without_releasing_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released = False
    failed: list[BaseException] = []

    def release() -> None:
        nonlocal released
        released = True

    async def run() -> None:
        op = CudaIpcPutOperation(
            metadata={},
            engine_id="sender",
            device="cuda:0",
            ready_event=object(),  # type: ignore[arg-type]
            source_tensor=object(),  # type: ignore[arg-type]
            slot_index=0,
            request_id="r",
            size=1,
            release_cb=release,
            fail_cb=failed.append,
            cancel_callback=failed.append,
        )
        with pytest.raises(TimeoutError):
            await op.wait_for_completion(timeout=0.0)

    with capture_comm_trace(monkeypatch) as events:
        asyncio.run(run())

    assert released is False
    assert len(failed) == 1
    assert isinstance(failed[0], TimeoutError)
    stranded = [
        event for event in events if event["event"] == "cuda_ipc_slots_stranded"
    ]
    assert len(stranded) == 1
    assert stranded[0]["engine_id"] == "sender"
    assert stranded[0]["device"] == "cuda:0"
    assert stranded[0]["request_id"] == "r"
    assert stranded[0]["slot_index"] == 0
    assert stranded[0]["num_slots"] == 1
    assert stranded[0]["bytes"] == 1
    assert stranded[0]["reason"] == "TimeoutError"


def test_cuda_ipc_put_cancellation_traces_slot_without_releasing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay = CudaIpcRelay(engine_id="sender", device="cuda:0")
    allocator = ContiguousSlotAllocator(slot_count=4, slot_size=8)
    ready_event = object()
    source_tensor = object()

    async def run() -> CudaIpcPutOperation:
        num_slots = 2
        allocation = await allocator.acquire_async(num_slots)
        operation = CudaIpcPutOperation(
            metadata={},
            engine_id="sender",
            device="cuda:0",
            ready_event=ready_event,  # type: ignore[arg-type]
            source_tensor=source_tensor,  # type: ignore[arg-type]
            slot_index=allocation.offset // allocator.slot_size,
            request_id="cancelled-request",
            size=num_slots * allocator.slot_size,
            release_cb=lambda: allocator.release(allocation.offset, num_slots),
            fail_cb=lambda error: relay.record_stranded_slots(
                allocator,
                num_slots,
                error,
            ),
            cancel_callback=lambda error: relay.record_stranded_slots(
                allocator,
                num_slots,
                error,
                mark_relay_failed=False,
            ),
            num_slots=num_slots,
        )
        wait_task = asyncio.create_task(operation.wait_for_completion())
        await asyncio.sleep(0)
        wait_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await wait_task
        with pytest.raises(asyncio.CancelledError):
            await operation.wait_for_completion()
        return operation

    with capture_comm_trace(monkeypatch) as events:
        operation = asyncio.run(run())

    layout = allocator.snapshot_layout()
    assert layout.free_slots == 2
    assert relay.stranded_slots_total == 2
    assert relay.failed_error is None
    assert operation.completed is False
    assert operation.has_traced_cancellation is True
    assert operation.ready_event is ready_event
    assert operation.source_tensor is source_tensor
    stranded = [
        event for event in events if event["event"] == "cuda_ipc_slots_stranded"
    ]
    assert len(stranded) == 1
    assert stranded[0]["engine_id"] == "sender"
    assert stranded[0]["device"] == "cuda:0"
    assert stranded[0]["request_id"] == "cancelled-request"
    assert stranded[0]["slot_index"] == 0
    assert stranded[0]["num_slots"] == 2
    assert stranded[0]["bytes"] == 16
    assert stranded[0]["reason"] == "CancelledError"
    pool_state = [event for event in events if event["event"] == "cuda_ipc_pool_state"]
    assert len(pool_state) == 1
    assert pool_state[0]["stranded_slots_total"] == 2


def test_cuda_ipc_relay_traces_pool_state_when_slots_are_stranded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        relay = CudaIpcRelay(engine_id="sender", device="cuda:0")
        allocator = ContiguousSlotAllocator(slot_count=4, slot_size=8)
        await allocator.acquire_async(2)
        relay.record_stranded_slots(allocator, 2, TimeoutError("ack timeout"))

    with capture_comm_trace(monkeypatch) as events:
        asyncio.run(run())

    pool_state = [event for event in events if event["event"] == "cuda_ipc_pool_state"]
    assert len(pool_state) == 1
    assert pool_state[0]["engine_id"] == "sender"
    assert pool_state[0]["device"] == "cuda:0"
    assert pool_state[0]["free_slots"] == 2
    assert pool_state[0]["largest_free_run"] == 2
    assert pool_state[0]["stranded_slots_total"] == 2


def test_cuda_ipc_relay_traces_final_pool_state_on_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay = CudaIpcRelay(engine_id="sender", device="cuda:0")
    allocator = ContiguousSlotAllocator(slot_count=4, slot_size=8)

    async def reserve_slots() -> None:
        await allocator.acquire_async(2)

    asyncio.run(reserve_slots())
    relay.allocator = allocator
    relay.stranded_slots_total = 2

    with capture_comm_trace(monkeypatch) as events:
        relay.close()

    pool_state = [event for event in events if event["event"] == "cuda_ipc_pool_state"]
    assert len(pool_state) == 1
    assert pool_state[0]["engine_id"] == "sender"
    assert pool_state[0]["device"] == "cuda:0"
    assert pool_state[0]["free_slots"] == 2
    assert pool_state[0]["largest_free_run"] == 2
    assert pool_state[0]["stranded_slots_total"] == 2


@pytest.mark.parametrize(("num_slots", "cancel_count"), [(1, 1), (2, 2)])
def test_cuda_ipc_cancel_after_slot_allocation(
    num_slots: int, cancel_count: int
) -> None:
    relay = CudaIpcRelay(engine_id="sender")
    allocator = ContiguousSlotAllocator(slot_count=num_slots, slot_size=8)
    acquire = allocator.acquire_async

    async def run() -> None:
        async def cancel_after_acquire(
            count: int, *, capture_layout: bool = False
        ) -> SlotAllocation:
            allocation = await acquire(count, capture_layout=capture_layout)
            assert allocator.free_slots == 0
            for _ in range(cancel_count):
                parent.cancel()
            return allocation

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(allocator, "acquire_async", cancel_after_acquire)
            parent = asyncio.create_task(relay.acquire_slots(allocator, num_slots))
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(parent, timeout=1.0)

        assert allocator.free_slots == allocator.slot_count
        following = await asyncio.wait_for(
            relay.acquire_slots(allocator, num_slots), timeout=1.0
        )
        assert following.wait_rounds == 0
        allocator.release(following.offset, num_slots)

    asyncio.run(run())


def test_cuda_ipc_cancel_while_waiting_for_slots() -> None:
    async def run() -> None:
        relay = CudaIpcRelay(engine_id="sender")
        allocator = ContiguousSlotAllocator(slot_count=1, slot_size=8)
        held = await asyncio.wait_for(allocator.acquire_async(1), timeout=1.0)
        parent = asyncio.create_task(relay.acquire_slots(allocator, 1))
        asyncio.get_running_loop().call_soon(parent.cancel)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(parent, timeout=1.0)

        assert allocator.free_slots == 0
        allocator.release(held.offset, 1)
        assert allocator.free_slots == allocator.slot_count
        following = await asyncio.wait_for(
            relay.acquire_slots(allocator, 1), timeout=1.0
        )
        allocator.release(following.offset, 1)

    asyncio.run(run())


def test_cuda_ipc_relay_failure_and_allocation_finish_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        relay = CudaIpcRelay(engine_id="sender")
        allocator = ContiguousSlotAllocator(slot_count=3, slot_size=8)
        held = await asyncio.wait_for(allocator.acquire_async(1), timeout=1.0)
        release = Mock(wraps=allocator.release)
        monkeypatch.setattr(allocator, "release", release)
        failure = TimeoutError("ack timeout")
        wait = asyncio.wait

        async def check_completed_tasks(
            tasks: set[asyncio.Task], *, return_when: str
        ) -> tuple[set[asyncio.Task], set[asyncio.Task]]:
            done, pending = await wait(tasks, return_when=return_when)
            assert len(done) == 2
            assert done == tasks
            return done, pending

        monkeypatch.setattr(asyncio, "wait", check_completed_tasks)

        parent = asyncio.create_task(relay.acquire_slots(allocator, 2))
        asyncio.get_running_loop().call_soon(relay.mark_failed, failure)
        with pytest.raises(RuntimeError, match="cuda_ipc relay failed") as error:
            await asyncio.wait_for(parent, timeout=1.0)

        assert error.value.__cause__ is failure
        release.assert_called_once_with(allocator.slot_size, 2)
        assert allocator.free_slots == 2
        allocator.release(held.offset, 1)
        assert allocator.free_slots == allocator.slot_count

    asyncio.run(run())


@pytest.mark.parametrize("cancel_parent", [False, True])
def test_cuda_ipc_slot_allocation_error(
    cancel_parent: bool, caplog: pytest.LogCaptureFixture
) -> None:
    async def run() -> None:
        relay = CudaIpcRelay(engine_id="sender")
        allocator = ContiguousSlotAllocator(slot_count=1, slot_size=8)
        parent = asyncio.create_task(relay.acquire_slots(allocator, 2))
        if cancel_parent:
            asyncio.get_running_loop().call_soon(parent.cancel)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(parent, timeout=1.0)
        else:
            with pytest.raises(ValueError, match="allocation requires 2 slots"):
                await asyncio.wait_for(parent, timeout=1.0)
        assert allocator.free_slots == allocator.slot_count

    asyncio.run(run())
    assert "Task exception was never retrieved" not in caplog.text


@pytest.mark.parametrize("cancel_wait", [False, True])
def test_cuda_ipc_put_owns_slots_until_ack(
    cancel_wait: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    relay = CudaIpcRelay(engine_id="sender", slot_size_kb=1)
    allocator = ContiguousSlotAllocator(slot_count=2, slot_size=relay.slot_size)
    pool = torch.empty(2 * relay.slot_size, dtype=torch.uint8, device="cpu")
    tensor = Mock(is_cuda=True)
    tensor.contiguous.return_value = torch.zeros_like(pool)
    monkeypatch.setattr(torch, "cuda", MagicMock())
    monkeypatch.setattr(relay, "local_pool_state", lambda: (pool, "pool", allocator))
    monkeypatch.setattr(
        relay, "pool_storage_handle_for", Mock(return_value=({}, False))
    )

    async def run() -> None:
        operation = await asyncio.wait_for(
            relay.put_async(tensor, receiver_id="receiver"), timeout=1.0
        )
        assert allocator.free_slots == 0
        if cancel_wait:
            waiter = asyncio.create_task(operation.wait_for_completion())
            asyncio.get_running_loop().call_soon(waiter.cancel)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(waiter, timeout=1.0)
            assert allocator.free_slots == 0
            assert relay.stranded_slots_total == 2
        else:
            operation.mark_receiver_done()
            assert allocator.free_slots == 0
            await asyncio.wait_for(operation.wait_for_completion(), timeout=1.0)
            assert allocator.free_slots == allocator.slot_count
            await asyncio.wait_for(operation.wait_for_completion(), timeout=1.0)
            assert allocator.free_slots == allocator.slot_count

    asyncio.run(run())


def test_cuda_ipc_relay_failure_wakes_blocked_slot_acquire() -> None:
    class BlockingAllocator:
        def __init__(self) -> None:
            self.released: list[tuple[int, int]] = []

        async def acquire_async(
            self, num_slots: int, *, capture_layout: bool = False
        ) -> int:
            await asyncio.Event().wait()
            return 0

        def release(self, offset: int, num_slots: int) -> None:
            self.released.append((offset, num_slots))

    async def run() -> BlockingAllocator:
        relay = CudaIpcRelay(engine_id="sender", device="cuda:0")
        allocator = BlockingAllocator()
        task = asyncio.create_task(relay.acquire_slots(allocator, 2))
        await asyncio.sleep(0)
        relay.mark_failed(TimeoutError("ack timeout"))
        with pytest.raises(RuntimeError, match="cuda_ipc relay failed"):
            _ = await task
        return allocator

    allocator = asyncio.run(run())
    assert allocator.released == []


def test_cuda_ipc_put_fails_fast_after_relay_failure() -> None:
    async def run() -> None:
        relay = CudaIpcRelay(engine_id="sender", device="cuda:0")
        relay.mark_failed(TimeoutError("ack timeout"))
        with pytest.raises(RuntimeError, match="cuda_ipc relay failed"):
            await relay.put_async(torch.zeros(1, dtype=torch.uint8))

    asyncio.run(run())


class GatedCopyEvent:
    """CPU stand-in for the CUDA event that marks a launched copy as finished."""

    def __init__(self) -> None:
        self.copy_done = threading.Event()

    def query(self) -> bool:
        return self.copy_done.is_set()

    def synchronize(self) -> None:
        self.copy_done.wait()


def make_copy_owning_get(
    event: GatedCopyEvent, executor: ThreadPoolExecutor
) -> CudaIpcGetOperation:
    # A negative device index makes torch.cuda.device a no-op, so this runs on CPU.
    return CudaIpcGetOperation(
        event,
        None,
        0,
        1,
        request_id="copy-owning-get",
        size=0,
        device_index=-1,
        wait_executor=executor,
        finish_on_interrupt=True,
    )


@pytest.mark.parametrize(
    "interruption", ["timeout", "timeout_then_cancel", "cancel_twice"]
)
def test_cuda_ipc_get_waits_for_launched_copy_through_interruptions(
    interruption: str,
) -> None:
    event = GatedCopyEvent()
    executor = ThreadPoolExecutor(max_workers=1)

    async def run() -> None:
        timeout = 0.01 if interruption.startswith("timeout") else 30.0
        task = asyncio.create_task(
            make_copy_owning_get(event, executor).wait_for_completion(timeout=timeout)
        )
        try:
            await asyncio.sleep(0.05)
            if interruption == "timeout_then_cancel":
                task.cancel()
            elif interruption == "cancel_twice":
                task.cancel()
                await asyncio.sleep(0.05)
                task.cancel()
            await asyncio.sleep(0.05)
            assert not task.done(), "receive returned while its GPU copy was running"
        finally:
            event.copy_done.set()

        expected = (
            asyncio.TimeoutError
            if interruption == "timeout"
            else asyncio.CancelledError
        )
        with pytest.raises(expected):
            await task

    try:
        asyncio.run(run())
    finally:
        executor.shutdown(wait=True)


def test_cuda_ipc_relay_close_keeps_queued_copy_waits(monkeypatch) -> None:
    monkeypatch.setenv("SGLANG_OMNI_CUDA_IPC_WAIT_THREADS", "1")
    relay = CudaIpcRelay(engine_id="receiver", device="cuda:0", pool_size_mb=1)
    event = GatedCopyEvent()

    async def run() -> None:
        tasks = [
            asyncio.create_task(
                make_copy_owning_get(event, relay.wait_executor).wait_for_completion()
            )
            for _ in range(2)
        ]
        try:
            await asyncio.sleep(0.05)
            relay.close()
            await asyncio.sleep(0.05)
            assert not any(task.done() for task in tasks), "close dropped a copy wait"
        finally:
            event.copy_done.set()

        assert await asyncio.gather(*tasks) == [None, None]

    try:
        asyncio.run(run())
    finally:
        relay.wait_executor.shutdown(wait=True)


def test_contiguous_slot_allocator_waits_for_contiguous_range() -> None:
    async def run() -> None:
        allocator = ContiguousSlotAllocator(slot_count=4, slot_size=8)
        first = (await allocator.acquire_async(1)).offset
        middle = (await allocator.acquire_async(1)).offset
        tail = (await allocator.acquire_async(1)).offset
        assert (first, middle, tail) == (0, 8, 16)

        allocator.release(middle, 1)
        blocked = asyncio.create_task(allocator.acquire_async(2, capture_layout=True))
        await asyncio.sleep(0)
        assert blocked.done() is False

        allocator.release(tail, 1)
        allocation = await asyncio.wait_for(blocked, timeout=1.0)
        assert allocation.offset == 8
        assert allocation.wait_rounds == 1
        assert allocation.last_failed_free_slots == 2
        assert allocation.last_failed_largest_free_run == 1
        allocator.release(first, 1)
        allocator.release(8, 2)

    asyncio.run(run())


def test_contiguous_slot_allocator_rejects_double_release() -> None:
    async def run() -> None:
        allocator = ContiguousSlotAllocator(slot_count=2, slot_size=8)
        offset = (await allocator.acquire_async(2)).offset
        allocator.release(offset, 2)
        with pytest.raises(RuntimeError, match="released twice"):
            allocator.release(offset, 2)

    asyncio.run(run())


def make_sender(
    src_gpu: int,
    meta_q: mp.Queue,
    ack_q: mp.Queue,
    result_q: mp.Queue,
) -> None:
    relay = None
    try:
        torch.cuda.set_device(src_gpu)
        relay = CudaIpcRelay(
            engine_id="sender",
            device=f"cuda:{src_gpu}",
            slot_size_mb=2,
        )
        buf = make_expected(N).to(f"cuda:{src_gpu}")

        async def run() -> None:
            op = await relay.put_async(
                buf,
                request_id="r",
                receiver_id="receiver",
            )
            meta_q.put(op.metadata)
            ack_status, ack_value = ack_q.get(timeout=60)
            if ack_status == "ok":
                op.mark_receiver_done()
            elif ack_status == "err":
                op.mark_receiver_failed(RuntimeError(ack_value))
            else:
                raise RuntimeError(
                    f"receiver returned invalid ACK status {ack_status!r}"
                )
            await op.wait_for_completion()

        asyncio.run(run())
        result_q.put(("sender", "ok", True))
    except Exception as exc:
        result_q.put(("sender", "err", repr(exc)))
    finally:
        if relay is not None:
            relay.close()


def make_receiver(
    dst_gpu: int, meta_q: mp.Queue, ack_q: mp.Queue, result_q: mp.Queue
) -> None:
    relay = None
    try:
        torch.cuda.set_device(dst_gpu)
        relay = CudaIpcRelay(engine_id="receiver", device=f"cuda:{dst_gpu}")
        metadata = meta_q.get(timeout=60)

        async def run() -> torch.Tensor:
            size = metadata["transfer_info"]["size"]
            dest = torch.zeros(size, dtype=torch.uint8, device=f"cuda:{dst_gpu}")
            op = await relay.get_async(metadata, dest, request_id="r")
            await op.wait_for_completion()
            return dest

        dest = asyncio.run(run())
        expected = make_expected(N).to(f"cuda:{dst_gpu}")
        matches = bool(torch.equal(dest, expected))
        if not matches:
            raise AssertionError("received CUDA IPC bytes do not match the source")
        ack_q.put(("ok", None))
        result_q.put(("receiver", "ok", True))
    except Exception as exc:
        error = repr(exc)
        ack_q.put(("err", error))
        result_q.put(("receiver", "err", error))
    finally:
        if relay is not None:
            relay.close()


def run_case(src_gpu: int, dst_gpu: int) -> None:
    ctx = mp.get_context("spawn")
    meta_q, ack_q, result_q = ctx.Queue(), ctx.Queue(), ctx.Queue()
    sender = ctx.Process(target=make_sender, args=(src_gpu, meta_q, ack_q, result_q))
    receiver = ctx.Process(
        target=make_receiver, args=(dst_gpu, meta_q, ack_q, result_q)
    )
    sender.start()
    receiver.start()
    results = {}
    try:
        for _ in range(2):
            process, status, value = result_q.get(timeout=120)
            results[process] = (status, value)
    finally:
        sender.join(timeout=30)
        receiver.join(timeout=30)
        for proc in (sender, receiver):
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=30)

    assert sender.exitcode == 0
    assert receiver.exitcode == 0
    assert results.keys() == {"sender", "receiver"}
    for process in ("sender", "receiver"):
        status, value = results[process]
        assert status == "ok", value
        assert value is True


def paged_pattern(
    buffer_index: int,
    bytes_per_page: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    byte_count = PAGED_PAGE_COUNT * bytes_per_page
    offsets = torch.arange(byte_count, dtype=torch.int64, device=device)
    page_indices = offsets // bytes_per_page
    byte_offsets = offsets % bytes_per_page
    return ((byte_offsets * 17 + page_indices * 43 + buffer_index * 67) % 251).to(
        torch.uint8
    )


def make_paged_pool(
    pool_id: str,
    *,
    device: torch.device,
    source: bool,
) -> tuple[KVPool, tuple[torch.Tensor, ...]]:
    buffers = []
    backings = []
    for buffer_index, (
        name,
        dtype,
        bytes_per_page,
        prefix_elements,
        suffix_elements,
    ) in enumerate(PAGED_BUFFER_SPECS):
        element_size = torch.empty((), dtype=dtype).element_size()
        region_bytes = PAGED_PAGE_COUNT * bytes_per_page
        assert region_bytes % element_size == 0
        region_elements = region_bytes // element_size
        backing = torch.empty(
            prefix_elements + region_elements + suffix_elements,
            dtype=dtype,
            device=device,
        )
        backing.view(torch.uint8).fill_(PAGED_OUTER_GUARD)
        tensor = backing.narrow(0, prefix_elements, region_elements)
        region = KVBufferRegion(
            name=name,
            tensor=tensor,
            bytes_per_page=bytes_per_page,
        )
        assert region.tensor.storage_offset() == prefix_elements
        assert region.byte_view().storage_offset() == prefix_elements * element_size
        if source:
            region.byte_view().copy_(
                paged_pattern(
                    buffer_index,
                    bytes_per_page,
                    device=device,
                )
            )
        else:
            region.byte_view().fill_(PAGED_DESTINATION_GUARD)
        buffers.append(region)
        backings.append(backing)
    return (
        KVPool(
            pool_id=pool_id,
            layout_id="paged-relay-test-v1",
            page_size=16,
            buffers=tuple(buffers),
        ),
        tuple(backings),
    )


def assert_bytes_equal(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    context: str,
) -> None:
    if torch.equal(actual, expected):
        return
    mismatch = int(torch.nonzero(actual != expected, as_tuple=False)[0].item())
    raise AssertionError(
        f"{context} differs at byte {mismatch}: "
        f"got {int(actual[mismatch].item())}, "
        f"expected {int(expected[mismatch].item())}"
    )


def assert_bytes_are(
    actual: torch.Tensor,
    expected: int,
    *,
    context: str,
) -> None:
    mismatches = torch.nonzero(actual != expected, as_tuple=False)
    if mismatches.numel() == 0:
        return
    mismatch = int(mismatches[0].item())
    raise AssertionError(
        f"{context} changed at byte {mismatch}: "
        f"got {int(actual[mismatch].item())}, expected {expected}"
    )


def assert_outer_guards(
    pool: KVPool,
    backings: tuple[torch.Tensor, ...],
) -> None:
    for region, backing in zip(pool.buffers, backings, strict=True):
        backing_bytes = backing.view(torch.uint8).view(-1)
        start = region.byte_view().storage_offset()
        end = start + region.byte_view().numel()
        assert_bytes_are(
            backing_bytes[:start],
            PAGED_OUTER_GUARD,
            context=f"{region.name} prefix guard",
        )
        assert_bytes_are(
            backing_bytes[end:],
            PAGED_OUTER_GUARD,
            context=f"{region.name} suffix guard",
        )


def assert_source_pool_unchanged(
    pool: KVPool,
    backings: tuple[torch.Tensor, ...],
) -> None:
    for buffer_index, region in enumerate(pool.buffers):
        assert_bytes_equal(
            region.byte_view(),
            paged_pattern(
                buffer_index,
                region.bytes_per_page,
                device=pool.device,
            ),
            context=f"source buffer {region.name}",
        )
    assert_outer_guards(pool, backings)


def assert_destination_mapping(
    pool: KVPool,
    backings: tuple[torch.Tensor, ...],
) -> None:
    source_for_destination = dict(
        zip(
            PAGED_DESTINATION_INDICES,
            PAGED_SOURCE_INDICES,
            strict=True,
        )
    )
    for buffer_index, region in enumerate(pool.buffers):
        actual_pages = region.byte_view().view(
            PAGED_PAGE_COUNT,
            region.bytes_per_page,
        )
        source_pages = paged_pattern(
            buffer_index,
            region.bytes_per_page,
            device=pool.device,
        ).view(PAGED_PAGE_COUNT, region.bytes_per_page)
        selected_source_pages = source_pages[list(PAGED_SOURCE_INDICES)]
        for index, page in enumerate(selected_source_pages):
            for other_page in selected_source_pages[index + 1 :]:
                assert not torch.equal(page, other_page)
        for destination_page in range(PAGED_PAGE_COUNT):
            source_page = source_for_destination.get(destination_page)
            if source_page is None:
                assert_bytes_are(
                    actual_pages[destination_page],
                    PAGED_DESTINATION_GUARD,
                    context=(
                        f"destination buffer {region.name} unmapped page "
                        f"{destination_page}"
                    ),
                )
                continue
            assert_bytes_equal(
                actual_pages[destination_page],
                source_pages[source_page],
                context=(
                    f"destination buffer {region.name} page {destination_page} "
                    f"mapped from source page {source_page}"
                ),
            )
    assert_outer_guards(pool, backings)


def recv_paged_message(connection: Connection, expected: str) -> object:
    if not connection.poll(PAGED_MESSAGE_TIMEOUT_S):
        raise TimeoutError(f"timed out waiting for paged IPC message {expected!r}")
    kind, value = connection.recv()
    if kind == "error":
        raise RuntimeError(f"paged IPC peer failed:\n{value}")
    if kind != expected:
        raise RuntimeError(
            f"expected paged IPC message {expected!r}, received {kind!r}"
        )
    return value


def wait_for_receiver_close(
    connection: Connection,
) -> tuple[str | None, str | None]:
    peer_error = None
    while True:
        if not connection.poll(PAGED_MESSAGE_TIMEOUT_S):
            raise TimeoutError("receiver did not close its imported CUDA handles")
        kind, value = connection.recv()
        if kind == "receiver_closed":
            return value, peer_error
        if kind == "error":
            peer_error = str(value)
            continue
        if kind == "ack":
            continue
        raise RuntimeError(f"expected receiver cleanup message, received {kind!r}")


def paged_sender(gpu: int, connection: Connection, result_q: mp.Queue) -> None:
    relay = None
    source_shared = False
    error: str | None = None
    try:
        torch.cuda.set_device(gpu)
        device = torch.device(f"cuda:{gpu}")
        relay = CudaIpcRelay(
            engine_id="paged-sender",
            device=str(device),
            pool_size_mb=1,
        )
        pool, backings = make_paged_pool(
            "source-pool",
            device=device,
            source=True,
        )
        relay.register_kv_pool(pool)
        destination_ref = recv_paged_message(connection, "destination")

        async def run() -> None:
            nonlocal source_shared
            op = await relay.put_kv_pages(
                source_pool_id=pool.pool_id,
                source_page_indices=PAGED_SOURCE_INDICES,
                destination_ref=destination_ref,
            )
            connection.send(("metadata", op.metadata))
            source_shared = True
            recv_paged_message(connection, "ack")
            op.mark_receiver_done()
            await op.wait_for_completion(timeout=PAGED_MESSAGE_TIMEOUT_S)

        asyncio.run(run())
        assert_source_pool_unchanged(pool, backings)
        connection.send(("sender_done", None))
    except Exception:
        error = traceback.format_exc()
        with suppress(Exception):
            connection.send(("error", error))
    finally:
        if source_shared:
            try:
                close_error, peer_error = wait_for_receiver_close(connection)
                if peer_error is not None and error is None:
                    error = f"receiver failed:\n{peer_error}"
                if close_error is not None and error is None:
                    error = f"receiver relay cleanup failed:\n{close_error}"
            except Exception:
                if error is None:
                    error = traceback.format_exc()
        if relay is not None:
            try:
                relay.close()
            except Exception:
                if error is None:
                    error = traceback.format_exc()
        connection.close()
        result_q.put(
            ("sender", "ok", True) if error is None else ("sender", "err", error)
        )


def paged_receiver(gpu: int, connection: Connection, result_q: mp.Queue) -> None:
    relay = None
    error: str | None = None
    try:
        torch.cuda.set_device(gpu)
        device = torch.device(f"cuda:{gpu}")
        relay = CudaIpcRelay(
            engine_id="paged-receiver",
            device=str(device),
            pool_size_mb=1,
        )
        pool, backings = make_paged_pool(
            "destination-pool",
            device=device,
            source=False,
        )
        relay.register_kv_pool(pool)
        connection.send(("destination", relay.prepare_kv_destination(pool.pool_id)))
        metadata = recv_paged_message(connection, "metadata")
        expected_size = len(PAGED_SOURCE_INDICES) * sum(
            bytes_per_page for _, _, bytes_per_page, _, _ in PAGED_BUFFER_SPECS
        )
        assert metadata["transfer_info"]["size"] == expected_size
        storages = metadata["cuda_ipc_kv"]["storages"]
        assert len(storages) == len(PAGED_BUFFER_SPECS)
        assert all(int(storage["tensor_offset"]) > 0 for storage in storages)

        async def run() -> None:
            op = await relay.get_kv_pages(
                metadata,
                destination_pool_id=pool.pool_id,
                source_page_indices=PAGED_SOURCE_INDICES,
                destination_page_indices=PAGED_DESTINATION_INDICES,
                request_id="paged-round-trip",
            )
            await op.wait_for_completion(timeout=PAGED_MESSAGE_TIMEOUT_S)

        asyncio.run(run())
        assert_destination_mapping(pool, backings)
        connection.send(("ack", None))
        recv_paged_message(connection, "sender_done")
    except Exception:
        error = traceback.format_exc()
        with suppress(Exception):
            connection.send(("error", error))
    finally:
        close_error = None
        if relay is not None:
            try:
                relay.close()
            except Exception:
                close_error = traceback.format_exc()
                if error is None:
                    error = close_error
        with suppress(Exception):
            connection.send(("receiver_closed", close_error))
        connection.close()
        result_q.put(
            ("receiver", "ok", True) if error is None else ("receiver", "err", error)
        )


def run_paged_case(gpu: int) -> None:
    assert PAGED_SOURCE_INDICES != PAGED_DESTINATION_INDICES
    assert len(PAGED_SOURCE_INDICES) == len(PAGED_DESTINATION_INDICES)
    assert len(set(PAGED_SOURCE_INDICES)) == len(PAGED_SOURCE_INDICES)
    assert len(set(PAGED_DESTINATION_INDICES)) == len(PAGED_DESTINATION_INDICES)
    assert all(0 <= index < PAGED_PAGE_COUNT for index in PAGED_SOURCE_INDICES)
    assert all(0 <= index < PAGED_PAGE_COUNT for index in PAGED_DESTINATION_INDICES)
    ctx = mp.get_context("spawn")
    sender_connection, receiver_connection = ctx.Pipe(duplex=True)
    result_q = ctx.Queue()
    sender = ctx.Process(
        target=paged_sender,
        args=(gpu, sender_connection, result_q),
    )
    receiver = ctx.Process(
        target=paged_receiver,
        args=(gpu, receiver_connection, result_q),
    )
    sender.start()
    receiver.start()
    sender_connection.close()
    receiver_connection.close()
    results: dict[str, tuple[str, object]] = {}
    try:
        try:
            for _ in range(2):
                process, status, value = result_q.get(timeout=PAGED_RESULT_TIMEOUT_S)
                assert process not in results, f"duplicate result from {process}"
                results[process] = (status, value)
        except queue.Empty as exc:
            raise AssertionError(
                "timed out waiting for paged CUDA IPC workers; "
                f"sender(exit={sender.exitcode}, alive={sender.is_alive()}), "
                f"receiver(exit={receiver.exitcode}, alive={receiver.is_alive()}), "
                f"results={results}"
            ) from exc
    finally:
        sender.join(timeout=30)
        receiver.join(timeout=30)
        for process in (sender, receiver):
            if process.is_alive():
                process.terminate()
                process.join(timeout=30)
        result_q.close()
        result_q.join_thread()

    assert sender.exitcode == 0
    assert receiver.exitcode == 0
    assert results.keys() == {"sender", "receiver"}
    for process in ("sender", "receiver"):
        status, value = results[process]
        assert status == "ok", value
        assert value is True


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_ipc_same_gpu_round_trip() -> None:
    run_case(0, 0)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_ipc_paged_multi_buffer_round_trip_with_storage_offsets() -> None:
    run_paged_case(0)


@pytest.mark.accelerator
@pytest.mark.multi_gpu
@pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires >= 2 GPUs for cross-GPU transfer"
)
def test_cuda_ipc_cross_gpu_round_trip() -> None:
    run_case(0, 1)
