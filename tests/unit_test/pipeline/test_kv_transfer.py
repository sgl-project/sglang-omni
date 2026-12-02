# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
import torch

from sglang_omni.comm.engine import CommEngine, KVTransferCancelled, KVTransferRejected
from sglang_omni.comm.kv_transfer import (
    KVBufferRegion,
    KVPageDestination,
    KVPageTransfer,
    KVPool,
)
from sglang_omni.comm.router import CommRouter
from sglang_omni.config.schema import CommConfig, PipelineConfig, StageConfig
from sglang_omni.pipeline.control_plane import (
    deserialize_message,
    send_to_endpoint,
    serialize_message,
)
from sglang_omni.pipeline.mp_runner import resolve_comm_config
from sglang_omni.pipeline.runtime_config import build_comm_config
from sglang_omni.proto import (
    DataAckMessage,
    DataReadyMessage,
    KVBufferSpec,
    KVPoolLayout,
    KVTransferPrepareMessage,
    KVTransferReadyMessage,
)
from tests.unit_test.fixtures.pipeline_fakes import FakeOp, FakeRelay
from tests.unit_test.fixtures.trace_capture import capture_comm_trace
from tests.unit_test.pipeline.helpers import make_stage


@pytest.fixture(autouse=True)
def cuda_ipc_capable_platform(monkeypatch):
    """Paged KV transfer is cuda_ipc-only, so pin the transport policy that provides
    it; a platform without cuda_ipc rejects these edges instead.
    """
    import sglang_omni.platforms as platforms
    from sglang_omni.comm.data_ref import TransportKind

    monkeypatch.setattr(
        platforms.current_platform,
        "get_intra_node_transport",
        lambda: TransportKind.CUDA_IPC,
        raising=False,
    )


class PagedRelay(FakeRelay):
    def __init__(self, *, tp_rank: int = 0) -> None:
        super().__init__()
        self.tp_rank = tp_rank
        self.put_ops: list[FakeOp] = []
        self.get_calls: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
        self.received_source_tp_ranks: list[int] = []

    def register_kv_pool(self, pool: KVPool) -> None:
        del pool

    def prepare_kv_destination(self, pool_id: str) -> dict[str, Any]:
        return {"fake_kv": {"pool_id": pool_id}}

    async def put_kv_pages(
        self,
        *,
        source_pool_id: str,
        source_page_indices: tuple[int, ...],
        destination_ref: dict[str, Any],
        transfer_id: str | None = None,
    ) -> FakeOp:
        del source_pool_id, destination_ref, transfer_id
        op = FakeOp(
            {
                "transfer_info": {"size": len(source_page_indices)},
                "fake_kv": True,
                "key": "kv-put",
                "source_tp_rank": self.tp_rank,
            },
            self.log,
        )
        self.put_ops.append(op)
        return op

    async def get_kv_pages(
        self,
        metadata: dict[str, Any],
        *,
        destination_pool_id: str,
        source_page_indices: tuple[int, ...],
        destination_page_indices: tuple[int, ...],
        request_id: str,
        transfer_id: str | None = None,
    ) -> FakeOp:
        assert metadata["fake_kv"] is True
        self.received_source_tp_ranks.append(metadata["source_tp_rank"])
        self.get_calls.append(
            (destination_pool_id, source_page_indices, destination_page_indices)
        )
        return FakeOp(
            {"transfer_info": {"size": 0}, "key": f"{request_id}:get"},
            self.log,
        )

    async def put_async(self, *args: Any, **kwargs: Any) -> FakeOp:
        del args, kwargs
        raise AssertionError("paged KV transfer must not use staging put_async")


class Receiver:
    def __init__(self, page_indices: tuple[int, ...]) -> None:
        self.page_indices = page_indices
        self.committed: list[str] = []
        self.aborted: list[str] = []

    def reserve(
        self,
        request: KVTransferPrepareMessage,
        *,
        timeout_seconds: float | None = None,
    ) -> KVPageDestination:
        return KVPageDestination(request.target_pool_id, self.page_indices)

    def commit(
        self,
        request: KVTransferPrepareMessage,
        destination: KVPageDestination,
    ) -> None:
        self.committed.append(request.request_id)

    def abort(
        self,
        request: KVTransferPrepareMessage,
        destination: KVPageDestination | None,
        error: BaseException,
    ) -> None:
        self.aborted.append(request.request_id)


class FailingReceiver(Receiver):
    def reserve(
        self,
        request: KVTransferPrepareMessage,
        *,
        timeout_seconds: float | None = None,
    ) -> KVPageDestination:
        raise RuntimeError("rank-local reserve failed")


class BlockingOp(FakeOp):
    def __init__(self, request_id: str, started: asyncio.Queue[str]) -> None:
        super().__init__({"transfer_info": {"size": 0}, "key": "blocking-get"})
        self.request_id = request_id
        self.started = started

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        del timeout
        self.started.put_nowait(self.request_id)
        await asyncio.Future()


class BlockingPagedRelay(PagedRelay):
    def __init__(self) -> None:
        super().__init__()
        self.copy_started: asyncio.Queue[str] = asyncio.Queue()

    async def get_kv_pages(
        self,
        metadata: dict[str, Any],
        *,
        destination_pool_id: str,
        source_page_indices: tuple[int, ...],
        destination_page_indices: tuple[int, ...],
        request_id: str,
        transfer_id: str | None = None,
    ) -> FakeOp:
        del metadata
        self.get_calls.append(
            (destination_pool_id, source_page_indices, destination_page_indices)
        )
        return BlockingOp(request_id, self.copy_started)


def make_pool(pool_id: str, *, buffer_name: str = "layer.0.kv") -> KVPool:
    tensor = torch.zeros((6, 4), dtype=torch.uint8)
    return KVPool(
        pool_id=pool_id,
        layout_id="NHD",
        page_size=1,
        buffers=(KVBufferRegion(buffer_name, tensor, bytes_per_page=4),),
    )


def test_prepare_metadata_keeps_continuation_bytes() -> None:
    message = KVTransferPrepareMessage(
        request_id="request-1",
        transfer_id="transfer-1",
        from_stage="source",
        to_stage="destination",
        source_pool_id="source:kv",
        target_pool_id="destination:kv",
        source_page_indices=(1,),
        source_layout=make_pool("source:kv").layout,
        metadata={"decode_continuation": b"\x00\xff"},
    )

    decoded = deserialize_message(serialize_message(message))

    assert decoded.metadata["decode_continuation"] == b"\x00\xff"


def kv_endpoints(tp_size: int) -> dict[str, tuple[str, ...]]:
    namespace = uuid4().hex
    return {
        stage_name: tuple(
            f"inproc://{namespace}-{stage_name}-rank{tp_rank}"
            for tp_rank in range(tp_size)
        )
        for stage_name in ("source", "destination")
    }


def engine(
    stage_name: str,
    relay: PagedRelay,
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    rank_endpoints: dict[str, tuple[str, ...]] | None = None,
) -> CommEngine:
    return CommEngine(
        CommRouter(
            stage_name=stage_name,
            gpu_id=0,
            same_process_targets=set(),
            gpu_stage_names={"source", "destination"},
            injected_relay=relay,
            comm_config={"ack_timeout_s": 1.0},
        ),
        tp_rank=tp_rank,
        tp_size=tp_size,
        rank_endpoints=rank_endpoints,
    )


async def start_pair(
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    relay: PagedRelay | None = None,
    endpoints: dict[str, tuple[str, ...]] | None = None,
) -> tuple[PagedRelay, CommEngine, CommEngine]:
    relay = relay or PagedRelay(tp_rank=tp_rank)
    endpoints = endpoints or kv_endpoints(tp_size)
    source = engine(
        "source",
        relay,
        tp_rank=tp_rank,
        tp_size=tp_size,
        rank_endpoints=endpoints,
    )
    destination = engine(
        "destination",
        relay,
        tp_rank=tp_rank,
        tp_size=tp_size,
        rank_endpoints=endpoints,
    )
    await source.start()
    await destination.start()
    return relay, source, destination


def test_kv_control_messages_round_trip_without_rank_envelope() -> None:
    layout = KVPoolLayout(
        layout_id="NHD",
        page_size=1,
        buffers=(KVBufferSpec("layer.0.kv", bytes_per_page=8),),
    )
    messages = (
        KVTransferPrepareMessage(
            request_id="request",
            transfer_id="transfer",
            from_stage="prefill",
            to_stage="decode",
            source_pool_id="source",
            target_pool_id="destination",
            source_page_indices=(1, 4),
            source_layout=layout,
            metadata={"sequence_length": 2},
        ),
        KVTransferReadyMessage(
            request_id="request",
            transfer_id="transfer",
            from_stage="decode",
            to_stage="prefill",
            success=True,
            destination_pool_id="destination",
            destination_page_indices=(3, 5),
            destination_ref={
                "transport": "shm",
                "info": {"transfer_info": {"size": 16}},
                "length": 16,
            },
        ),
    )

    for message in messages:
        encoded = message.to_dict()
        assert "tp_rank" not in encoded
        assert "tp_size" not in encoded
        assert deserialize_message(serialize_message(message)) == message


def test_kv_transfer_requires_cuda_ipc_topology() -> None:
    async def run() -> None:
        relay = PagedRelay()
        source = CommEngine(
            CommRouter(
                stage_name="source",
                gpu_id=None,
                same_process_targets=set(),
                gpu_stage_names=set(),
                injected_relay=relay,
            )
        )
        source.register_kv_pool(make_pool("source_pool"))
        lease = Mock()

        with pytest.raises(NotImplementedError, match="only cuda_ipc"):
            await source.send_kv_pages(
                request_id="request",
                source_pool_id="source_pool",
                source_page_indices=(0,),
                target_pool_id="destination_pool",
                to_stage="destination",
                lease=lease,
            )
        lease.release.assert_called_once_with()

    asyncio.run(run())


def test_kv_transfer_requires_matching_tp_endpoint_counts() -> None:
    async def run() -> None:
        relay = PagedRelay()
        endpoints = kv_endpoints(2)
        endpoints["destination"] = tuple(
            f"inproc://destination-rank{rank}-{uuid4().hex}" for rank in range(4)
        )
        source = engine(
            "source",
            relay,
            tp_size=2,
            rank_endpoints=endpoints,
        )
        source.register_kv_pool(make_pool("source_pool"))

        with pytest.raises(
            NotImplementedError,
            match="source has tp_size=2, destination has tp_size=4",
        ):
            await source.send_kv_pages(
                request_id="request",
                source_pool_id="source_pool",
                source_page_indices=(0,),
                target_pool_id="destination_pool",
                to_stage="destination",
            )

    asyncio.run(run())


def test_kv_transfer_uses_rank_endpoint_for_full_lifecycle() -> None:
    async def run() -> None:
        relay, source, destination = await start_pair()
        try:
            source.register_kv_pool(make_pool("source_pool"))
            destination.register_kv_pool(make_pool("destination_pool"))
            receiver = Receiver((0, 3))
            destination.register_kv_receiver("destination_pool", receiver)
            lease = Mock()

            data_ref = await source.send_kv_pages(
                request_id="request",
                transfer_id="transfer",
                source_pool_id="source_pool",
                source_page_indices=(1, 4),
                target_pool_id="destination_pool",
                to_stage="destination",
                lease=lease,
            )

            assert data_ref.object_id == "transfer"
            assert relay.get_calls == [("destination_pool", (1, 4), (0, 3))]
            assert receiver.committed == ["request"]
            assert receiver.aborted == []
            lease.release.assert_called_once_with()
            assert relay.put_ops[0].waited
            assert ("op_ack", "kv-put") in relay.log.events
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_equal_tp_transfer_copies_each_shard_over_its_peer_endpoint() -> None:
    async def run() -> None:
        endpoints = kv_endpoints(2)
        rank_state: list[tuple[PagedRelay, CommEngine, CommEngine, Receiver, Mock]] = []

        try:
            for tp_rank in range(2):
                relay, source, destination = await start_pair(
                    tp_rank=tp_rank,
                    tp_size=2,
                    endpoints=endpoints,
                )
                source.register_kv_pool(make_pool("source_pool"))
                destination.register_kv_pool(make_pool("destination_pool"))
                receiver = Receiver((tp_rank, tp_rank + 2))
                destination.register_kv_receiver("destination_pool", receiver)
                lease = Mock()
                rank_state.append((relay, source, destination, receiver, lease))

            await asyncio.gather(
                *(
                    source.send_kv_pages(
                        request_id="request",
                        transfer_id="transfer",
                        source_pool_id="source_pool",
                        source_page_indices=(1, 4),
                        target_pool_id="destination_pool",
                        to_stage="destination",
                        lease=lease,
                    )
                    for _, source, _, _, lease in rank_state
                )
            )

            for tp_rank, (relay, source, destination, receiver, lease) in enumerate(
                rank_state
            ):
                assert source.rank_endpoints["destination"][source.tp_rank] == (
                    endpoints["destination"][tp_rank]
                )
                assert destination.rank_endpoints["source"][destination.tp_rank] == (
                    endpoints["source"][tp_rank]
                )
                assert relay.get_calls == [
                    ("destination_pool", (1, 4), (tp_rank, tp_rank + 2))
                ]
                assert relay.received_source_tp_ranks == [tp_rank]
                assert receiver.committed == ["request"]
                lease.release.assert_called_once_with()
        finally:
            for _, source, destination, _, _ in rank_state:
                await source.close()
                await destination.close()

    asyncio.run(run())


def test_rank_local_prepare_failure_returns_to_same_source_rank() -> None:
    async def run() -> None:
        _, source, destination = await start_pair(tp_rank=1, tp_size=2)
        try:
            source.register_kv_pool(make_pool("source_pool"))
            destination.register_kv_pool(make_pool("destination_pool"))
            destination.register_kv_receiver("destination_pool", FailingReceiver(()))
            lease = Mock()

            with pytest.raises(RuntimeError, match="rank-local reserve failed"):
                await source.send_kv_pages(
                    request_id="request",
                    transfer_id="transfer",
                    source_pool_id="source_pool",
                    source_page_indices=(1, 4),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=lease,
                )

            lease.release.assert_called_once_with()
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_kv_transfer_rejects_layout_mismatch() -> None:
    async def run() -> None:
        relay, source, destination = await start_pair()
        try:
            source.register_kv_pool(make_pool("source_pool"))
            destination.register_kv_pool(
                make_pool("destination_pool", buffer_name="different")
            )
            receiver = Receiver((0,))
            destination.register_kv_receiver("destination_pool", receiver)
            lease = Mock()

            with pytest.raises(RuntimeError, match="layouts do not match"):
                await source.send_kv_pages(
                    request_id="request",
                    transfer_id="transfer",
                    source_pool_id="source_pool",
                    source_page_indices=(1,),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=lease,
                )

            assert receiver.aborted == ["request"]
            lease.release.assert_called_once_with()
            assert not relay.put_ops
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_kv_ack_timeout_retains_pending_sender_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        relay, source, destination = await start_pair()
        stage = make_stage(name="source")
        stage.running = True
        source.task_done_callback = stage.on_background_task_done

        async def drop_data_ready(
            sockets: dict[str, Any], target_endpoint: str, message: Any
        ) -> None:
            if isinstance(message, DataReadyMessage):
                return
            await send_to_endpoint(sockets, target_endpoint, message)

        monkeypatch.setattr(
            "sglang_omni.comm.engine.send_to_endpoint",
            drop_data_ready,
        )
        source.ack_timeout_s = 0.1
        source.register_kv_pool(make_pool("source_pool"))
        destination.register_kv_pool(make_pool("destination_pool"))
        destination.register_kv_receiver("destination_pool", Receiver((0,)))
        lease = Mock()

        try:
            with pytest.raises(TimeoutError):
                await source.send_kv_pages(
                    request_id="request",
                    transfer_id="transfer",
                    source_pool_id="source_pool",
                    source_page_indices=(1,),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=lease,
                )

            lease.release.assert_not_called()
            assert not relay.put_ops[0].waited
            assert relay.put_ops[0].failed is None
            assert "transfer" not in source.pending
            assert len(source.retained_pending_kv_transfers) == 1
            assert isinstance(stage.background_task_error, TimeoutError)
            assert not stage.running
            assert stage.control_plane.closed
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_kv_cleanup_before_ready_cancels_only_the_transfer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async def accept_prepare(
            sockets: dict[str, Any], target_endpoint: str, message: Any
        ) -> None:
            del sockets, target_endpoint
            assert isinstance(message, KVTransferPrepareMessage)

        monkeypatch.setattr(
            "sglang_omni.comm.engine.send_to_endpoint",
            accept_prepare,
        )
        source = engine(
            "source",
            PagedRelay(),
            rank_endpoints=kv_endpoints(1),
        )
        source.register_kv_pool(make_pool("source_pool"))
        lease = Mock()
        task = asyncio.create_task(
            source.send_kv_pages(
                request_id="request",
                transfer_id="transfer",
                source_pool_id="source_pool",
                source_page_indices=(1,),
                target_pool_id="destination_pool",
                to_stage="destination",
                lease=lease,
            )
        )

        try:
            while "transfer" not in source.kv_ready:
                await asyncio.sleep(0)
            source.cleanup("request")

            with pytest.raises(KVTransferCancelled):
                await task
            lease.release.assert_called_once_with()
            assert "transfer" not in source.pending
            assert not source.retained_pending_kv_transfers
        finally:
            await source.close()

    asyncio.run(run())


@pytest.mark.parametrize("ack_success", [True, False])
@pytest.mark.parametrize("abort_first", [True, False])
def test_kv_abort_and_terminal_ack_order_does_not_kill_stage(
    ack_success: bool, abort_first: bool
) -> None:
    async def run() -> None:
        stage = make_stage(name="source")
        stage.running = True
        stage.active_requests.add("other-request")
        op = FakeOp({"transfer_info": {"size": 4}, "key": "kv-put"})
        lease = Mock()
        stage.comm.outbound_kv_requests["transfer"] = "request"
        stage.comm.register_pending(
            "transfer",
            [op],
            lease=lease,
            retain_pending_on_failure=True,
        )
        pending_task = stage.comm.arm_pending("transfer")
        await asyncio.sleep(0)

        try:
            if abort_first:
                stage.on_abort("request")
                assert stage.comm.pending["transfer"].cleanup_requested
                assert not pending_task.done()
                lease.release.assert_not_called()

            stage.comm.ack_transfer(
                DataAckMessage(
                    request_id="request",
                    from_stage="destination",
                    to_stage="source",
                    object_id="transfer",
                    success=ack_success,
                    error=None if ack_success else "request aborted",
                )
            )
            if not ack_success and not abort_first:
                with pytest.raises(KVTransferRejected, match="request aborted"):
                    await pending_task
            else:
                assert await pending_task == abort_first
            await asyncio.sleep(0)
            if not abort_first:
                stage.on_abort("request")

            assert not pending_task.cancelled()
            assert "transfer" not in stage.comm.pending
            assert not stage.comm.retained_pending_kv_transfers
            assert op.waited
            lease.release.assert_called_once_with()
            assert stage.background_task_error is None
            assert stage.running
            assert not stage.control_plane.closed
            assert stage.active_requests == {"other-request"}
        finally:
            await stage.comm.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "error",
    [KVTransferCancelled("request aborted"), KVTransferRejected("KV copy failed")],
    ids=["cancelled", "rejected"],
)
def test_stage_handles_request_scoped_kv_failure(error: RuntimeError) -> None:
    async def run() -> None:
        stage = make_stage(name="source")
        stage.running = True
        stage.active_requests.update({"request", "other-request"})
        stage.comm.send_kv_pages = AsyncMock(side_effect=error)
        transfer = KVPageTransfer(
            request_id="request",
            transfer_id="transfer",
            source_pool_id="source_pool",
            target_pool_id="destination_pool",
            source_page_indices=(1,),
            to_stage="destination",
        )

        await stage.send_kv_transfer(transfer)

        stage.comm.send_kv_pages.assert_awaited_once()
        if isinstance(error, KVTransferRejected):
            [completion] = stage.control_plane.completions
            assert completion.request_id == "request"
            assert not completion.success
            assert completion.error == "KV copy failed"
        else:
            assert not stage.control_plane.completions
        assert stage.active_requests == {"other-request"}
        assert stage.running
        assert stage.background_task_error is None
        assert not stage.control_plane.closed

    asyncio.run(run())


def test_rank_endpoint_dispatches_concurrent_kv_copies_and_aborts_once() -> None:
    async def run() -> None:
        relay = BlockingPagedRelay()
        _, source, destination = await start_pair(relay=relay)
        source.register_kv_pool(make_pool("source_pool"))
        destination.register_kv_pool(make_pool("destination_pool"))
        receiver = Receiver((0,))
        destination.register_kv_receiver("destination_pool", receiver)

        def start_transfer(index: int) -> asyncio.Task:
            return asyncio.create_task(
                source.send_kv_pages(
                    request_id=f"request-{index}",
                    transfer_id=f"transfer-{index}",
                    source_pool_id="source_pool",
                    source_page_indices=(index,),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=Mock(),
                )
            )

        transfers: list[asyncio.Task] = []
        try:
            transfers.append(start_transfer(1))
            assert await asyncio.wait_for(relay.copy_started.get(), 5.0) == "request-1"

            transfers.append(start_transfer(2))
            assert await asyncio.wait_for(relay.copy_started.get(), 5.0) == "request-2"

            await destination.close()
            assert sorted(receiver.aborted) == ["request-1", "request-2"]
        finally:
            await destination.close()
            await source.close()
            await asyncio.gather(*transfers, return_exceptions=True)

    asyncio.run(run())


def test_kv_cleanup_aborts_reserved_destination() -> None:
    async def run() -> None:
        relay = PagedRelay()
        destination = engine("destination", relay)
        destination_pool = make_pool("destination_pool")
        destination.register_kv_pool(destination_pool)
        receiver = Receiver((2,))
        destination.register_kv_receiver("destination_pool", receiver)
        prepare = KVTransferPrepareMessage(
            request_id="request",
            transfer_id="transfer",
            from_stage="source",
            to_stage="destination",
            source_pool_id="source_pool",
            target_pool_id="destination_pool",
            source_page_indices=(0,),
            source_layout=destination_pool.layout,
        )

        assert (await destination.prepare_kv_receive(prepare)).success
        destination.cleanup("request")

        assert receiver.aborted == ["request"]
        await destination.close()

    asyncio.run(run())


# --- trace events on the paged KV path -------------------------------------
#
# These tests use the fake relay, so they cover the engine-side events only.
# `cuda_ipc_kv_put` and `cuda_ipc_kv_get` live in CudaIpcRelay and need a GPU.


def kv_events(events: list[dict]) -> list[str]:
    return [
        event["event"]
        for event in events
        if event["event"].startswith(("comm_kv", "cuda_ipc_kv"))
    ]


def first(events: list[dict], name: str) -> dict:
    for event in events:
        if event["event"] == name:
            return event
    raise AssertionError(f"no {name} event in {[e['event'] for e in events]}")


def test_kv_transfer_traces_every_step_of_a_successful_transfer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with capture_comm_trace(monkeypatch) as events:

        async def run() -> None:
            relay, source, destination = await start_pair()
            try:
                source.register_kv_pool(make_pool("source_pool"))
                destination.register_kv_pool(make_pool("destination_pool"))
                destination.register_kv_receiver("destination_pool", Receiver((0, 3)))
                await source.send_kv_pages(
                    request_id="request",
                    transfer_id="transfer",
                    source_pool_id="source_pool",
                    source_page_indices=(1, 4),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=Mock(),
                )
            finally:
                await source.close()
                await destination.close()

        asyncio.run(run())

    assert kv_events(events) == [
        "comm_kv_send_start",
        "comm_kv_prepare_ready",
        "comm_kv_ready",
        "comm_kv_read_complete",
        "comm_kv_transfer_complete",
    ]

    start = first(events, "comm_kv_send_start")
    assert start["transfer_id"] == "transfer"
    assert start["from_stage"] == "source"
    assert start["to_stage"] == "destination"
    assert start["num_pages"] == 2

    ready = first(events, "comm_kv_ready")
    assert ready["success"] is True
    assert ready["error"] is None
    assert ready["wait_ms"] >= 0.0

    complete = first(events, "comm_kv_transfer_complete")
    assert complete["num_pages"] == 2
    assert complete["elapsed_ms"] >= 0.0


def test_kv_transfer_traces_a_transport_rejection_as_a_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with capture_comm_trace(monkeypatch) as events:

        async def run() -> None:
            source = CommEngine(
                CommRouter(
                    stage_name="source",
                    gpu_id=None,
                    same_process_targets=set(),
                    gpu_stage_names=set(),
                    injected_relay=PagedRelay(),
                )
            )
            source.register_kv_pool(make_pool("source_pool"))
            with pytest.raises(NotImplementedError, match="only cuda_ipc"):
                await source.send_kv_pages(
                    request_id="request",
                    source_pool_id="source_pool",
                    source_page_indices=(0,),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=Mock(),
                )

        asyncio.run(run())

    assert kv_events(events) == ["comm_kv_send_start", "comm_kv_transfer_failed"]
    failed = first(events, "comm_kv_transfer_failed")
    assert failed["error"] == "NotImplementedError"
    assert "only cuda_ipc" in failed["detail"]


def test_kv_transfer_traces_a_receiver_rejection_on_both_sides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with capture_comm_trace(monkeypatch) as events:

        async def run() -> None:
            relay, source, destination = await start_pair()
            try:
                source.register_kv_pool(make_pool("source_pool"))
                destination.register_kv_pool(make_pool("destination_pool"))
                destination.register_kv_receiver(
                    "destination_pool", FailingReceiver((0,))
                )
                with pytest.raises(RuntimeError, match="rank-local reserve failed"):
                    await source.send_kv_pages(
                        request_id="request",
                        transfer_id="transfer",
                        source_pool_id="source_pool",
                        source_page_indices=(1,),
                        target_pool_id="destination_pool",
                        to_stage="destination",
                        lease=Mock(),
                    )
            finally:
                await source.close()
                await destination.close()

        asyncio.run(run())

    assert kv_events(events) == [
        "comm_kv_send_start",
        "comm_kv_prepare_rejected",
        "comm_kv_ready",
        "comm_kv_transfer_failed",
    ]

    # The receiver names the reason, so the sender does not have to guess it.
    rejected = first(events, "comm_kv_prepare_rejected")
    assert rejected["transfer_id"] == "transfer"
    assert rejected["target_pool_id"] == "destination_pool"
    assert "rank-local reserve failed" in rejected["error"]

    ready = first(events, "comm_kv_ready")
    assert ready["success"] is False
    assert "rank-local reserve failed" in ready["error"]


def test_kv_ack_timeout_traces_the_retained_transfer_with_a_running_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with capture_comm_trace(monkeypatch) as events:

        async def run() -> None:
            relay, source, destination = await start_pair()

            async def drop_data_ready(
                sockets: dict[str, Any], target_endpoint: str, message: Any
            ) -> None:
                if isinstance(message, DataReadyMessage):
                    return
                await send_to_endpoint(sockets, target_endpoint, message)

            monkeypatch.setattr(
                "sglang_omni.comm.engine.send_to_endpoint",
                drop_data_ready,
            )
            source.ack_timeout_s = 0.1
            source.register_kv_pool(make_pool("source_pool"))
            destination.register_kv_pool(make_pool("destination_pool"))
            destination.register_kv_receiver("destination_pool", Receiver((0,)))
            try:
                with pytest.raises(TimeoutError):
                    await source.send_kv_pages(
                        request_id="request",
                        transfer_id="transfer",
                        source_pool_id="source_pool",
                        source_page_indices=(1,),
                        target_pool_id="destination_pool",
                        to_stage="destination",
                        lease=Mock(),
                    )
                assert len(source.retained_pending_kv_transfers) == 1
            finally:
                await source.close()
                await destination.close()

        asyncio.run(run())

    retained = first(events, "comm_kv_pending_retained")
    assert retained["object_id"] == "transfer"
    assert retained["retained_count"] == 1
    assert retained["num_ops"] == 1
    assert retained["bytes"] == 1
    failed = first(events, "comm_transfer_failed")
    assert failed["object_id"] == "transfer"
    assert failed["num_ops"] == 1
    assert failed["error"] == "TimeoutError"
    assert failed["timeout_s"] == 0.1
    assert failed["elapsed_ms"] >= 0.0
    assert "comm_kv_transfer_failed" in kv_events(events)


def test_kv_transfer_emits_nothing_when_the_env_gate_is_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with capture_comm_trace(monkeypatch, enable=False) as events:

        async def run() -> None:
            relay, source, destination = await start_pair()
            try:
                source.register_kv_pool(make_pool("source_pool"))
                destination.register_kv_pool(make_pool("destination_pool"))
                destination.register_kv_receiver("destination_pool", Receiver((0, 3)))
                await source.send_kv_pages(
                    request_id="request",
                    transfer_id="transfer",
                    source_pool_id="source_pool",
                    source_page_indices=(1, 4),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=Mock(),
                )
            finally:
                await source.close()
                await destination.close()

        asyncio.run(run())

    assert events == []


class BlockingAsyncReceiver(Receiver):
    def __init__(
        self,
        page_indices: tuple[int, ...],
        *,
        blocked_request_id: str,
    ) -> None:
        super().__init__(page_indices)
        self.blocked_request_id = blocked_request_id
        self.blocked_entered = asyncio.Event()
        self.release_blocked = asyncio.Event()
        self.received_timeouts: list[float | None] = []

    async def reserve(
        self,
        request: KVTransferPrepareMessage,
        *,
        timeout_seconds: float | None = None,
    ) -> KVPageDestination:
        self.received_timeouts.append(timeout_seconds)
        if request.request_id == self.blocked_request_id:
            self.blocked_entered.set()
            await self.release_blocked.wait()
        return KVPageDestination(request.target_pool_id, self.page_indices)


def test_async_prepare_does_not_block_concurrent_control_messages() -> None:
    """A queued KVTransferPrepare must not block concurrent transfers on run_rank_control."""

    async def run() -> None:
        _, source, destination = await start_pair()
        try:
            source.register_kv_pool(make_pool("source_pool"))
            destination.register_kv_pool(make_pool("destination_pool"))
            receiver = BlockingAsyncReceiver((0,), blocked_request_id="req-slow")
            destination.register_kv_receiver("destination_pool", receiver)

            slow_task = asyncio.create_task(
                source.send_kv_pages(
                    request_id="req-slow",
                    transfer_id="t-slow",
                    source_pool_id="source_pool",
                    source_page_indices=(1,),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=Mock(),
                )
            )
            await asyncio.wait_for(receiver.blocked_entered.wait(), timeout=5.0)

            # While req-slow is awaiting reserve(), req-fast must complete end-to-end.
            fast_lease = Mock()
            fast_ref = await asyncio.wait_for(
                source.send_kv_pages(
                    request_id="req-fast",
                    transfer_id="t-fast",
                    source_pool_id="source_pool",
                    source_page_indices=(2,),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=fast_lease,
                ),
                timeout=5.0,
            )
            assert fast_ref.object_id == "t-fast"
            assert receiver.committed == ["req-fast"]
            fast_lease.release.assert_called_once_with()
            assert not slow_task.done()

            receiver.release_blocked.set()
            slow_ref = await asyncio.wait_for(slow_task, timeout=5.0)
            assert slow_ref.object_id == "t-slow"
            assert receiver.committed == ["req-fast", "req-slow"]
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_ready_send_failure_rolls_back_inbound_kv_without_killing_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If sending KVTransferReady fails, inbound KV rolls back and Decode stays healthy."""

    async def run() -> None:
        _, source, destination = await start_pair()
        decode_stage = make_stage(name="destination")
        decode_stage.running = True
        destination.task_done_callback = decode_stage.on_background_task_done
        source.ack_timeout_s = 0.1
        source.register_kv_pool(make_pool("source_pool"))
        destination.register_kv_pool(make_pool("destination_pool"))
        receiver = Receiver((0,))
        destination.register_kv_receiver("destination_pool", receiver)

        ready_failed = asyncio.Event()

        async def fail_ready_send(
            sockets: dict[str, object], target_endpoint: str, message: object
        ) -> None:
            if isinstance(message, KVTransferReadyMessage):
                ready_failed.set()
                raise RuntimeError("peer socket disconnected")
            await send_to_endpoint(sockets, target_endpoint, message)

        monkeypatch.setattr("sglang_omni.comm.engine.send_to_endpoint", fail_ready_send)
        try:
            with pytest.raises(TimeoutError):
                await source.send_kv_pages(
                    request_id="request",
                    transfer_id="transfer",
                    source_pool_id="source_pool",
                    source_page_indices=(1,),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=Mock(),
                )
            await asyncio.wait_for(ready_failed.wait(), timeout=5.0)
            await asyncio.sleep(0)
            assert "transfer" not in destination.inbound_kv
            assert receiver.aborted == ["request"]
            assert decode_stage.background_task_error is None
            assert decode_stage.running
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_orphan_inbound_kv_timer_reclaims_unstarted_reservation_and_cancels_on_read() -> (
    None
):
    """Unstarted inbound reservations expire after ack_timeout_s; started copies cancel the timer."""

    class EventReceiver(Receiver):
        def __init__(self, page_indices: tuple[int, ...]) -> None:
            super().__init__(page_indices)
            self.aborted_event = asyncio.Event()

        def abort(
            self,
            request: KVTransferPrepareMessage,
            destination: KVPageDestination | None,
            error: BaseException,
        ) -> None:
            super().abort(request, destination, error)
            self.aborted_event.set()

    class GatedCopyOp(FakeOp):
        def __init__(self, started: asyncio.Event, allow_finish: asyncio.Event) -> None:
            super().__init__({"transfer_info": {"size": 0}, "key": "gated-get"})
            self.started = started
            self.allow_finish = allow_finish

        async def wait_for_completion(self, timeout: float = 30.0) -> None:
            self.started.set()
            await self.allow_finish.wait()

    class GatedRelay(PagedRelay):
        def __init__(self, started: asyncio.Event, allow_finish: asyncio.Event) -> None:
            super().__init__()
            self.started = started
            self.allow_finish = allow_finish

        async def get_kv_pages(
            self,
            metadata: dict[str, object],
            *,
            destination_pool_id: str,
            source_page_indices: tuple[int, ...],
            destination_page_indices: tuple[int, ...],
            request_id: str,
            transfer_id: str | None = None,
        ) -> FakeOp:
            return GatedCopyOp(self.started, self.allow_finish)

    async def run() -> None:
        # Case 1: unstarted transfer expires via orphan_timer.
        destination = engine("destination", PagedRelay())
        destination.ack_timeout_s = 0.05
        pool = make_pool("destination_pool")
        destination.register_kv_pool(pool)
        receiver = EventReceiver((0,))
        destination.register_kv_receiver("destination_pool", receiver)
        prepare = KVTransferPrepareMessage(
            request_id="orphan-req",
            transfer_id="orphan-transfer",
            from_stage="source",
            to_stage="destination",
            source_pool_id="source_pool",
            target_pool_id="destination_pool",
            source_page_indices=(1,),
            source_layout=pool.layout,
        )
        try:
            ready = await destination.prepare_kv_receive(prepare)
            assert ready.success
            assert "orphan-transfer" in destination.inbound_kv
            assert destination.inbound_kv["orphan-transfer"].orphan_timer is not None

            await asyncio.wait_for(receiver.aborted_event.wait(), timeout=2.0)
            assert "orphan-transfer" not in destination.inbound_kv
            assert receiver.aborted == ["orphan-req"]
        finally:
            await destination.close()

        # Case 2: once read_kv_pages starts, orphan_timer is cancelled and copy commits cleanly.
        copy_started = asyncio.Event()
        allow_finish = asyncio.Event()
        gated_relay = GatedRelay(copy_started, allow_finish)
        _, source, dest2 = await start_pair(relay=gated_relay)
        source.ack_timeout_s = 2.0
        dest2.ack_timeout_s = 0.05
        try:
            source.register_kv_pool(make_pool("source_pool"))
            dest2.register_kv_pool(make_pool("destination_pool"))
            receiver2 = EventReceiver((0,))
            dest2.register_kv_receiver("destination_pool", receiver2)
            send_task = asyncio.create_task(
                source.send_kv_pages(
                    request_id="active-req",
                    transfer_id="active-transfer",
                    source_pool_id="source_pool",
                    source_page_indices=(1,),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=Mock(),
                )
            )
            await asyncio.wait_for(copy_started.wait(), timeout=5.0)
            assert dest2.inbound_kv["active-transfer"].orphan_timer is None
            # Let the original 50ms orphan window pass; timer must stay cancelled.
            await asyncio.sleep(0.08)
            assert receiver2.aborted == []
            allow_finish.set()
            await asyncio.wait_for(send_task, timeout=5.0)
            assert receiver2.committed == ["active-req"]
            assert receiver2.aborted == []
        finally:
            await source.close()
            await dest2.close()

    asyncio.run(run())


def test_cleanup_cancels_pending_prepare_and_notifies_sender_fast() -> None:
    """Decode cleanup cancels a queued prepare task and fails the sender immediately."""

    async def run() -> None:
        _, source, destination = await start_pair()
        source.configured_prepare_timeout_seconds = 30.0
        try:
            source.register_kv_pool(make_pool("source_pool"))
            destination.register_kv_pool(make_pool("destination_pool"))
            receiver = BlockingAsyncReceiver((0,), blocked_request_id="req-abort")
            destination.register_kv_receiver("destination_pool", receiver)
            lease = Mock()

            send_task = asyncio.create_task(
                source.send_kv_pages(
                    request_id="req-abort",
                    transfer_id="t-abort",
                    source_pool_id="source_pool",
                    source_page_indices=(1,),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=lease,
                )
            )
            await asyncio.wait_for(receiver.blocked_entered.wait(), timeout=5.0)

            destination.cleanup("req-abort")
            with pytest.raises(RuntimeError, match="was aborted"):
                await asyncio.wait_for(send_task, timeout=5.0)
            lease.release.assert_called_once_with()
            assert "t-abort" not in destination.inbound_kv
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_resolve_comm_config_derives_prefill_prepare_timeout_from_downstream() -> None:
    """Single-source prealloc_timeout_seconds on Decode derives Prefill prepare_timeout_seconds."""
    for invalid_timeout in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            CommConfig(prealloc_timeout_seconds=invalid_timeout)

    decode_fast = StageConfig(
        name="decode_fast",
        factory_path="dummy.factory",
        process="decode_fast",
        terminal=True,
        comm=CommConfig(prealloc_timeout_seconds=45.0),
    )
    decode_slow = StageConfig(
        name="decode_slow",
        factory_path="dummy.factory",
        process="decode_slow",
        terminal=True,
        comm=CommConfig(prealloc_timeout_seconds=120.0),
    )
    prefill_str = StageConfig(
        name="prefill_str",
        factory_path="dummy.factory",
        process="prefill_str",
        next="decode_slow",
    )
    prefill_replica = StageConfig(
        name="prefill_str@r0",
        factory_path="dummy.factory",
        process="prefill_str",
        next="decode_slow@r1",
    )
    prefill_list = StageConfig(
        name="prefill_list",
        factory_path="dummy.factory",
        process="prefill_list",
        next=["decode_fast", "decode_slow"],
    )
    terminal = StageConfig(
        name="terminal",
        factory_path="dummy.factory",
        process="terminal",
        terminal=True,
    )
    pipeline_cfg = PipelineConfig(
        name="pd-timeout-test",
        model_path="dummy-model",
        entry_stage="prefill_str",
        stages=[prefill_str, prefill_list, decode_fast, decode_slow, terminal],
    )

    assert build_comm_config(decode_slow)["prealloc_timeout_seconds"] == 120.0
    resolved_str = resolve_comm_config(prefill_str, gpu_id=0, config=pipeline_cfg)
    assert resolved_str["prepare_timeout_seconds"] == 150.0
    resolved_replica = resolve_comm_config(
        prefill_replica, gpu_id=0, config=pipeline_cfg
    )
    assert resolved_replica["prepare_timeout_seconds"] == 150.0
    resolved_list = resolve_comm_config(prefill_list, gpu_id=0, config=pipeline_cfg)
    assert resolved_list["prepare_timeout_seconds"] == 150.0
    resolved_terminal = resolve_comm_config(terminal, gpu_id=0, config=pipeline_cfg)
    assert "prepare_timeout_seconds" not in resolved_terminal


def test_send_kv_pages_forwards_explicit_ready_event_when_provided() -> None:
    """CommEngine forwards a Prefill compute-stream ready_event to relay.put_kv_pages."""

    class EventCapturingRelay(PagedRelay):
        def __init__(self) -> None:
            super().__init__()
            self.received_events: list[Mock | None] = []

        async def put_kv_pages(
            self,
            *,
            source_pool_id: str,
            source_page_indices: tuple[int, ...],
            destination_ref: dict[str, dict[str, str]],
            transfer_id: str | None = None,
            ready_event: Mock | None = None,
        ) -> FakeOp:
            self.received_events.append(ready_event)
            return await super().put_kv_pages(
                source_pool_id=source_pool_id,
                source_page_indices=source_page_indices,
                destination_ref=destination_ref,
                transfer_id=transfer_id,
            )

    async def run() -> None:
        relay = EventCapturingRelay()
        _, source, destination = await start_pair(relay=relay)
        try:
            source.register_kv_pool(make_pool("source_pool"))
            destination.register_kv_pool(make_pool("destination_pool"))
            destination.register_kv_receiver("destination_pool", Receiver((0,)))
            sentinel_event = Mock(name="prefill_ready_event")
            await source.send_kv_pages(
                request_id="request",
                transfer_id="transfer",
                source_pool_id="source_pool",
                source_page_indices=(1,),
                target_pool_id="destination_pool",
                to_stage="destination",
                lease=Mock(),
                ready_event=sentinel_event,
            )
            assert relay.received_events == [sentinel_event]
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())
