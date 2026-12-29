# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch

from sglang_omni.comm.data_ref import DataRef, TransportKind
from sglang_omni.comm.engine import CommEngine, PendingTransfer, pending_transfer_bytes
from sglang_omni.comm.router import CommRouter
from sglang_omni.comm.stage_io import read_stream_chunk
from sglang_omni.config.schema import CommConfig, StageConfig
from sglang_omni.pipeline.runtime_config import build_comm_config
from sglang_omni.proto import DataAckMessage, DataReadyMessage
from sglang_omni.relay.cuda_ipc import (
    ContiguousSlotAllocator,
    CudaIpcPutOperation,
    CudaIpcRelay,
)
from tests.unit_test.fixtures.pipeline_fakes import (
    RecordingStageControlPlane,
    make_stage_payload,
)
from tests.unit_test.fixtures.trace_capture import capture_comm_trace


class AckedOp:
    def __init__(self, metadata: dict[str, Any]) -> None:
        self.metadata_value = metadata
        self.acked = False
        self.waited = False
        self.failed: BaseException | None = None

    @property
    def metadata(self) -> dict[str, Any]:
        return self.metadata_value

    def mark_receiver_done(self) -> None:
        self.acked = True

    def mark_receiver_failed(self, exc: BaseException) -> None:
        self.failed = exc

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        del timeout
        self.waited = True
        if self.failed is not None:
            raise self.failed
        if not self.acked:
            raise RuntimeError("waited before receiver ack")


@pytest.mark.parametrize(
    ("op_metadata", "expected"),
    [
        ([], 0),
        ([{"transfer_info": {"size": 3}}, {"transfer_info": {"size": 5}}], 8),
        ([{}], None),
        ([{"transfer_info": {}}], None),
        ([{"transfer_info": {"size": -1}}], None),
        ([{"transfer_info": {"size": True}}], None),
        ([{"transfer_info": {"size": 1.5}}], None),
    ],
)
def test_pending_transfer_bytes(
    op_metadata: list[dict[str, Any]],
    expected: int | None,
) -> None:
    pending = PendingTransfer(
        ops=[AckedOp(metadata) for metadata in op_metadata],
        ack=Mock(),
    )

    assert pending_transfer_bytes(pending) == expected


def test_retain_pending_skips_byte_aggregation_when_tracing_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aggregate_bytes = Mock(side_effect=AssertionError("unexpected byte aggregation"))
    monkeypatch.delenv("SGLANG_OMNI_COMM_TRACE", raising=False)
    monkeypatch.setattr(
        "sglang_omni.comm.engine.pending_transfer_bytes",
        aggregate_bytes,
    )

    async def run() -> None:
        engine = CommEngine(
            CommRouter(
                stage_name="sender",
                gpu_id=None,
                same_process_targets=set(),
                gpu_stage_names=set(),
            )
        )
        pending = PendingTransfer(
            ops=[AckedOp({"transfer_info": {"size": 1}})],
            ack=asyncio.get_running_loop().create_future(),
        )
        engine.pending["transfer"] = pending

        engine.retain_pending_kv_transfer(
            "transfer",
            pending,
            TimeoutError("ack timeout"),
        )

        assert "transfer" not in engine.pending
        assert engine.retained_pending_kv_transfers == [pending]

    asyncio.run(run())
    aggregate_bytes.assert_not_called()


def test_cancel_pending_before_ack_records_cuda_ipc_slots_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        engine = CommEngine(
            CommRouter(
                stage_name="sender",
                gpu_id=None,
                same_process_targets=set(),
                gpu_stage_names=set(),
            )
        )
        relay = CudaIpcRelay(engine_id="sender", device="cuda:0")
        allocator = ContiguousSlotAllocator(slot_count=4, slot_size=8)
        num_slots = 2
        allocation = await allocator.acquire_async(num_slots)
        ready_event = object()
        source_tensor = object()
        operation = CudaIpcPutOperation(
            metadata={},
            engine_id="sender",
            device="cuda:0",
            ready_event=ready_event,  # type: ignore[arg-type]
            source_tensor=source_tensor,  # type: ignore[arg-type]
            slot_index=allocation.offset // allocator.slot_size,
            request_id="transfer",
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
        engine.register_pending("transfer", [operation])
        pending = engine.pending["transfer"]
        pending_task = engine.arm_pending("transfer")
        await asyncio.sleep(0)
        assert not pending.ack.done()

        pending_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending_task

        layout = allocator.snapshot_layout()
        assert layout.free_slots == 2
        assert relay.stranded_slots_total == 2
        assert relay.failed_error is None
        assert operation.completed is False
        assert operation.has_traced_cancellation is True
        assert operation.ready_event is ready_event
        assert operation.source_tensor is source_tensor
        assert "transfer" not in engine.pending
        relay.close()

    with capture_comm_trace(monkeypatch) as events:
        asyncio.run(run())

    stranded = [
        event for event in events if event["event"] == "cuda_ipc_slots_stranded"
    ]
    assert len(stranded) == 1
    assert stranded[0]["engine_id"] == "sender"
    assert stranded[0]["device"] == "cuda:0"
    assert stranded[0]["request_id"] == "transfer"
    assert stranded[0]["slot_index"] == 0
    assert stranded[0]["num_slots"] == 2
    assert stranded[0]["bytes"] == 16
    assert stranded[0]["reason"] == "CancelledError"
    pool_state = [event for event in events if event["event"] == "cuda_ipc_pool_state"]
    assert len(pool_state) == 1
    assert pool_state[0]["stranded_slots_total"] == 2
    failed = [event for event in events if event["event"] == "comm_transfer_failed"]
    assert len(failed) == 1
    assert failed[0]["error"] == "CancelledError"


class AckedRelay:
    device = "cpu"

    def __init__(self) -> None:
        self.storage: dict[str, torch.Tensor] = {}
        self.ops: list[AckedOp] = []
        self.receiver_ids: list[str | None] = []

    async def put_async(
        self,
        tensor: torch.Tensor,
        request_id: str | None = None,
        dst_rank: int | None = None,
        receiver_id: str | None = None,
    ) -> AckedOp:
        del dst_rank
        self.receiver_ids.append(receiver_id)
        key = str(request_id)
        self.storage[key] = tensor.detach().clone()
        op = AckedOp({"transfer_info": {"size": int(tensor.numel())}, "key": key})
        self.ops.append(op)
        return op

    async def get_async(
        self,
        metadata: dict[str, Any],
        dest_tensor: torch.Tensor,
        request_id: str | None = None,
    ) -> AckedOp:
        key = str(metadata.get("key", request_id))
        stored = self.storage[key]
        dest_tensor.reshape(-1)[: stored.numel()].copy_(stored.reshape(-1))
        return AckedOp(metadata)

    def cleanup(self, request_id: str) -> None:
        del request_id

    def close(self) -> None:
        pass


async def wait_until(predicate, timeout: float = 1.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise TimeoutError("condition was not met")
        await asyncio.sleep(0)


def consume_task_exception(task: asyncio.Task, _label: str) -> None:
    if not task.cancelled():
        task.exception()


def stream_ack(
    *,
    request_id: str,
    object_id: str,
) -> DataAckMessage:
    return DataAckMessage(
        request_id=request_id,
        from_stage="consumer",
        to_stage="producer",
        object_id=object_id,
    )


async def send_stream_for_ack_test(
    engine: CommEngine,
    relay: AckedRelay,
    control_plane: RecordingStageControlPlane,
    *,
    request_id: str,
    metadata: dict[str, Any] | None = None,
) -> DataRef:
    await engine.send_stream_chunk(
        relay=relay,
        control_plane=control_plane,
        request_id=request_id,
        data=torch.ones(2),
        target_stage="consumer",
        target_endpoint="inproc://consumer",
        from_stage="producer",
        chunk_id=0,
        metadata=metadata,
        transport=TransportKind.SHM,
    )
    return DataRef.from_dict(control_plane.sent_to_stage[-1][2].data_ref)


@pytest.mark.parametrize("ack_success", [True, False])
def test_comm_engine_releases_sender_op_after_data_ack(ack_success: bool) -> None:
    async def run() -> None:
        relay = AckedRelay()
        control_plane = RecordingStageControlPlane()
        engine = CommEngine(
            CommRouter(
                stage_name="sender",
                gpu_id=None,
                same_process_targets=set(),
                gpu_stage_names=set(),
                comm_config={"ack_timeout_s": 1.0},
                injected_relay=relay,
            )
        )
        payload = make_stage_payload(request_id="req-1", data={"x": torch.ones(2)})

        data_ref = await engine.send_payload(
            relay=relay,
            control_plane=control_plane,
            request_id="req-1",
            payload=payload,
            transport=TransportKind.SHM,
            from_stage="sender",
            to_stage="receiver",
            target_endpoint="inproc://receiver",
        )

        op = relay.ops[0]
        assert not op.waited
        target, _, msg = control_plane.sent_to_stage[0]
        assert target == "receiver"
        assert relay.receiver_ids == ["receiver"]
        assert DataRef.from_dict(msg.data_ref).object_id == data_ref.object_id

        engine.ack_transfer(
            DataAckMessage(
                request_id="req-1",
                from_stage="receiver",
                to_stage="sender",
                object_id=data_ref.object_id,
                success=ack_success,
                error=None if ack_success else "payload read failed",
            )
        )
        await wait_until(lambda: op.waited)
        assert op.acked == ack_success
        if not ack_success:
            assert type(op.failed) is RuntimeError
            assert str(op.failed) == "payload read failed"

    asyncio.run(run())


def test_comm_engine_stream_sends_with_reused_semantics_coexist() -> None:
    async def run() -> None:
        relay = AckedRelay()
        control_plane = RecordingStageControlPlane()
        engine = CommEngine(
            CommRouter(
                stage_name="producer",
                gpu_id=None,
                same_process_targets=set(),
                gpu_stage_names=set(),
                comm_config={"ack_timeout_s": 1.0},
                injected_relay=relay,
            ),
            task_done_callback=consume_task_exception,
        )

        metadata = {"embedding": torch.ones(1)}
        data_ref_a = await send_stream_for_ack_test(
            engine,
            relay,
            control_plane,
            request_id="req-reused",
            metadata=metadata,
        )
        data_ref_b = await send_stream_for_ack_test(
            engine,
            relay,
            control_plane,
            request_id="req-reused",
            metadata=metadata,
        )

        assert data_ref_a.object_id != data_ref_b.object_id
        metadata_a = data_ref_a.metadata_tensors[0].ref.object_id
        metadata_b = data_ref_b.metadata_tensors[0].ref.object_id
        assert metadata_a != metadata_b
        assert metadata_a.startswith(f"{data_ref_a.object_id}:meta:0")
        assert metadata_b.startswith(f"{data_ref_b.object_id}:meta:0")
        assert set(engine.pending) == {
            data_ref_a.object_id,
            data_ref_b.object_id,
        }

        ops_a = relay.ops[:2]
        ops_b = relay.ops[2:]
        engine.ack_transfer(
            stream_ack(request_id="req-reused", object_id=data_ref_a.object_id)
        )
        await wait_until(
            lambda: data_ref_a.object_id not in engine.pending
            and all(op.waited for op in ops_a)
        )
        assert all(op.acked for op in ops_a)
        assert data_ref_b.object_id in engine.pending
        assert not any(op.acked or op.waited for op in ops_b)

        engine.ack_transfer(
            stream_ack(request_id="req-reused", object_id=data_ref_b.object_id)
        )
        await wait_until(
            lambda: data_ref_b.object_id not in engine.pending
            and all(op.waited for op in ops_b)
        )
        assert all(op.acked for op in ops_b)

    asyncio.run(run())


def test_stream_stale_ack_does_not_complete_reused_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        relay = AckedRelay()
        control_plane = RecordingStageControlPlane()
        engine = CommEngine(
            CommRouter(
                stage_name="producer",
                gpu_id=None,
                same_process_targets=set(),
                gpu_stage_names=set(),
                comm_config={"ack_timeout_s": 0.05},
                injected_relay=relay,
            ),
            task_done_callback=consume_task_exception,
        )

        data_ref_a = await send_stream_for_ack_test(
            engine,
            relay,
            control_plane,
            request_id="req-reused",
        )
        pending_a = engine.pending[data_ref_a.object_id]
        assert pending_a.task is not None

        await wait_until(
            lambda: data_ref_a.object_id not in engine.pending
            and pending_a.task.done(),
            timeout=5.0,
        )
        with pytest.raises(asyncio.TimeoutError):
            await pending_a.task
        assert relay.ops[0].failed is not None

        engine.ack_timeout_s = 1.0
        data_ref_b = await send_stream_for_ack_test(
            engine,
            relay,
            control_plane,
            request_id="req-reused",
        )
        assert data_ref_b.object_id in engine.pending
        pending_b = engine.pending[data_ref_b.object_id]
        op_b = relay.ops[1]

        engine.ack_transfer(
            stream_ack(request_id="req-reused", object_id=data_ref_a.object_id)
        )
        assert data_ref_b.object_id in engine.pending
        assert not pending_b.ack.done()
        assert not op_b.acked
        assert not op_b.waited
        assert data_ref_a.object_id != data_ref_b.object_id

        engine.ack_transfer(
            stream_ack(request_id="req-reused", object_id=data_ref_b.object_id)
        )
        await wait_until(
            lambda: data_ref_b.object_id not in engine.pending and op_b.waited
        )
        assert op_b.acked

    with capture_comm_trace(monkeypatch) as events:
        asyncio.run(run())

    failed = [event for event in events if event["event"] == "comm_transfer_failed"]
    assert len(failed) == 1
    assert failed[0]["num_ops"] == 1
    assert failed[0]["error"] == "TimeoutError"
    assert failed[0]["timeout_s"] == 0.05
    assert failed[0]["elapsed_ms"] >= 0.0


def test_comm_engine_ignores_duplicate_data_ack() -> None:
    async def run() -> None:
        relay = AckedRelay()
        control_plane = RecordingStageControlPlane()
        engine = CommEngine(
            CommRouter(
                stage_name="sender",
                gpu_id=None,
                same_process_targets=set(),
                gpu_stage_names=set(),
                comm_config={"ack_timeout_s": 1.0},
                injected_relay=relay,
            )
        )
        payload = make_stage_payload(request_id="req-1", data={"x": torch.ones(2)})
        data_ref = await engine.send_payload(
            relay=relay,
            control_plane=control_plane,
            request_id="req-1",
            payload=payload,
            transport=TransportKind.SHM,
            from_stage="sender",
            to_stage="receiver",
            target_endpoint="inproc://receiver",
        )
        ack = DataAckMessage(
            request_id="req-1",
            from_stage="receiver",
            to_stage="sender",
            object_id=data_ref.object_id,
        )

        engine.ack_transfer(ack)
        engine.ack_transfer(ack)
        await wait_until(lambda: relay.ops[0].waited)

    asyncio.run(run())


def test_data_messages_reject_missing_data_ref() -> None:
    with pytest.raises(TypeError, match="data_ref"):
        DataReadyMessage(
            request_id="req-1",
            from_stage="a",
            to_stage="b",
            data_ref=None,
        ).to_dict()

    with pytest.raises(TypeError, match="success"):
        DataAckMessage.from_dict(
            {
                "type": "data_ack",
                "request_id": "req-1",
                "from_stage": "b",
                "to_stage": "a",
                "object_id": "obj",
            }
        )

    with pytest.raises(TypeError, match="is_done"):
        DataReadyMessage.from_dict(
            {
                "type": "data_ready",
                "request_id": "req-1",
                "from_stage": "a",
                "to_stage": "b",
                "is_done": "false",
            }
        )

    with pytest.raises(TypeError, match="chunk_id"):
        DataReadyMessage.from_dict(
            {
                "type": "data_ready",
                "request_id": "req-1",
                "from_stage": "a",
                "to_stage": "b",
                "data_ref": {"version": 1},
                "chunk_id": True,
            }
        )

    with pytest.raises(ValueError, match="both done and error"):
        DataReadyMessage(
            request_id="req-1",
            from_stage="a",
            to_stage="b",
            data_ref=None,
            is_done=True,
            error="boom",
        ).to_dict()


def test_data_ref_rejects_bool_int_fields() -> None:
    data_ref = {
        "_type": "DataRef",
        "version": 1,
        "kind": "stream_chunk",
        "object_id": "obj",
        "transport": "shm",
        "layout": "raw_tensor",
        "buffer": {"transport": "shm", "info": {}, "length": 1},
        "tensors": [],
        "metadata_tensors": [],
        "shape": [1],
        "dtype": "torch.uint8",
        "offset": 0,
    }

    data_ref["version"] = True
    with pytest.raises(TypeError, match="version must be int"):
        DataRef.from_dict(data_ref)

    data_ref["version"] = 1
    data_ref["shape"] = [True]
    with pytest.raises(TypeError, match="shape must be list\\[int\\]"):
        DataRef.from_dict(data_ref)


def pooled_stream_engine() -> CommEngine:
    stage = StageConfig(
        name="producer",
        factory_path="test.producer",
        comm=CommConfig(credits=1, shm_stream_slot_mb=1),
    )
    return CommEngine(
        CommRouter(
            stage_name=stage.name,
            gpu_id=None,
            same_process_targets=set(),
            gpu_stage_names=set(),
            comm_config=build_comm_config(stage),
        )
    )


async def send_pooled_chunk(engine: CommEngine, value: int) -> tuple[DataRef, Path]:
    control = RecordingStageControlPlane()
    async with asyncio.timeout(5):
        await engine.send_stream_chunk(
            relay=engine.relay(TransportKind.SHM),
            control_plane=control,
            request_id="repeat",
            data=torch.full((65536,), value, dtype=torch.uint8),
            target_stage="consumer",
            target_endpoint="inproc://consumer",
            from_stage="producer",
            chunk_id=0,
            metadata={"modality": "audio", "sample_rate": 24000},
            transport=TransportKind.SHM,
        )
    reference = DataRef.from_dict(control.sent_to_stage[-1][2].data_ref)
    name = reference.buffer.info["transfer_info"]["slot_name"]
    return reference, Path("/dev/shm") / name


async def read_and_ack_chunk(engine: CommEngine, reference: DataRef) -> torch.Tensor:
    tensor, metadata = await read_stream_chunk(
        engine.relay(TransportKind.SHM), reference
    )
    assert metadata == {"modality": "audio", "sample_rate": 24000}
    engine.ack_transfer(stream_ack(request_id="repeat", object_id=reference.object_id))
    await wait_until(lambda: reference.object_id not in engine.pending)
    return tensor


@pytest.mark.skipif(sys.platform != "linux", reason="Checks Linux SHM slot lifetime")
def test_shm_stream_reuse_rejects_stale_reads_and_unrelated_acks() -> None:
    async def run() -> None:
        engine = pooled_stream_engine()
        try:
            first, slot = await send_pooled_chunk(engine, 11)
            original = await read_and_ack_chunk(engine, first)
            with pytest.raises(RuntimeError, match="stale"):
                await read_stream_chunk(engine.relay(TransportKind.SHM), first)

            second, reused = await send_pooled_chunk(engine, 22)
            assert slot == reused and slot.exists()
            assert first.object_id != second.object_id
            with pytest.raises(RuntimeError, match="stale"):
                await read_stream_chunk(engine.relay(TransportKind.SHM), first)
            current_id = second.object_id
            old_ack = stream_ack(request_id="repeat", object_id=first.object_id)
            engine.ack_transfer(old_ack)
            engine.ack_transfer(stream_ack(request_id="wrong", object_id=current_id))
            wrong_peer = stream_ack(request_id="repeat", object_id=current_id)
            wrong_peer.from_stage = "other"
            engine.ack_transfer(wrong_peer)
            assert not engine.pending[current_id].ack.done()

            current = await read_and_ack_chunk(engine, second)
            assert torch.all(current == 22) and torch.all(original == 11)
        finally:
            await engine.close()
        assert not slot.exists()

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "linux", reason="Checks Linux SHM slot lifetime")
@pytest.mark.parametrize("before_start", [True, False])
def test_cancelled_shm_watcher_retires_slot_and_returns_credit(
    before_start: bool,
) -> None:
    async def run() -> None:
        engine = pooled_stream_engine()
        arm = engine.arm_pending

        def cancel_watcher(object_id: str) -> asyncio.Task[bool]:
            watcher = arm(object_id)
            if before_start:
                watcher.cancel()
            else:
                asyncio.get_running_loop().call_soon(watcher.cancel)
            return watcher

        try:
            with patch.object(engine, "arm_pending", cancel_watcher):
                first, abandoned = await send_pooled_chunk(engine, 11)
            await wait_until(lambda: first.object_id not in engine.pending)
            assert not abandoned.exists()
            second, fresh = await send_pooled_chunk(engine, 22)
            assert fresh != abandoned and fresh.exists()
            current = await read_and_ack_chunk(engine, second)
            assert torch.all(current == 22)
        finally:
            await engine.close()
        assert not fresh.exists()

    asyncio.run(run())
