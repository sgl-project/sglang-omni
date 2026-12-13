# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
import torch

from sglang_omni.admission import AdminDroppedRequestError
from sglang_omni.comm.engine import CommEngine, KVTransferCancelled, KVTransferRejected
from sglang_omni.comm.kv_transfer import (
    KVBufferRegion,
    KVPageDestination,
    KVPageTransfer,
    KVPool,
    KVReadUnconfirmed,
    KVReceiveResult,
    KVReservation,
)
from sglang_omni.comm.router import CommRouter
from sglang_omni.pipeline.control_plane import (
    deserialize_message,
    send_to_endpoint,
    serialize_message,
)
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
        self.requests: dict[str, str] = {}
        self.committed: list[str] = []
        self.aborted: list[str] = []

    def reserve(self, reservation: KVReservation) -> None:
        self.requests[reservation.request.transfer_id] = reservation.request.request_id
        reservation.reply(
            KVPageDestination(reservation.request.target_pool_id, self.page_indices)
        )

    def finish(self, result: KVReceiveResult) -> None:
        target = self.committed if result.committed else self.aborted
        target.append(self.requests.pop(result.transfer_id))


class FailingReceiver(Receiver):
    def reserve(self, reservation: KVReservation) -> None:
        self.requests[reservation.request.transfer_id] = reservation.request.request_id
        reservation.reply(RuntimeError("rank-local reserve failed"))


class BlockingOp(FakeOp):
    def __init__(
        self, request_id: str, started: asyncio.Queue[str], finished: asyncio.Event
    ) -> None:
        super().__init__({"transfer_info": {"size": 0}, "key": "blocking-get"})
        self.request_id = request_id
        self.started = started
        self.finished = finished

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        del timeout
        self.started.put_nowait(self.request_id)
        await self.finished.wait()


class BlockingPagedRelay(PagedRelay):
    def __init__(self) -> None:
        super().__init__()
        self.copy_started: asyncio.Queue[str] = asyncio.Queue()
        self.finished = asyncio.Event()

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
        return BlockingOp(request_id, self.copy_started, self.finished)


def make_pool(pool_id: str, *, buffer_name: str = "layer.0.kv") -> KVPool:
    tensor = torch.zeros((9, 4), dtype=torch.uint8)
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

            assert not receiver.requests and not receiver.aborted
            lease.release.assert_called_once_with()
            assert not relay.put_ops
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


@pytest.mark.asyncio
async def test_ack_before_send_error_preserves_reused_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, source, destination = await start_pair()
    stage = make_stage(name="source")
    stage.comm = source
    stage.active_requests.add("request")
    source.register_kv_pool(make_pool("source"))
    destination.register_kv_pool(make_pool("destination"))
    destination.register_kv_receiver("destination", Receiver((1,)))
    lease = Mock()
    transfer = KVPageTransfer(
        "request", "old", "source", "destination", (1,), "destination", lease=lease
    )

    async def publish(sockets, endpoint, message):
        await send_to_endpoint(sockets, endpoint, message)
        if isinstance(message, DataReadyMessage):
            assert "request" not in stage.active_requests
            stage.active_requests.add("request")
            stage.record_replica_bindings("request", {"next": 1})
            await asyncio.shield(source.pending["old"].ack)
            raise RuntimeError("late send failure")

    monkeypatch.setattr("sglang_omni.comm.engine.send_to_endpoint", publish)
    try:
        await asyncio.wait_for(stage.send_kv_transfer(transfer), 2)
        lease.release.assert_called_once()
        assert not stage.control_plane.completions
        assert "request" in stage.active_requests
        assert stage.replica_bindings["request"] == {"next": 1}
        assert not source.pending and not source.retained_pending_kv_transfers
    finally:
        await source.close()
        await destination.close()


@pytest.mark.asyncio
async def test_admin_revoke_after_ready_skips_late_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay, source, destination = await start_pair()
    stage = make_stage(name="source")
    stage.comm = source
    stage.active_requests.add("request")
    source.register_kv_pool(make_pool("source"))
    destination.register_kv_pool(make_pool("destination"))
    receiver = Receiver((1,))
    destination.register_kv_receiver("destination", receiver)
    lease = Mock()
    transfer = KVPageTransfer(
        "request", "transfer", "source", "destination", (1,), "destination", lease=lease
    )
    ready = []

    async def publish(sockets, endpoint, message):
        if isinstance(message, KVTransferReadyMessage):
            ready.append(message.success)
            state = destination.inbound_kv["transfer"]
            destination.resolve_kv(state, AdminDroppedRequestError())
            destination.cleanup("request")
        await send_to_endpoint(sockets, endpoint, message)

    monkeypatch.setattr("sglang_omni.comm.engine.send_to_endpoint", publish)
    try:
        await asyncio.wait_for(stage.send_kv_transfer(transfer), 2)
        assert ready == [True]
        assert not relay.get_calls
        assert receiver.aborted == ["request"]
        lease.release.assert_called_once()
        assert not stage.control_plane.completions
        assert not destination.revoked_kv_transfers
    finally:
        await source.close()
        await destination.close()


@pytest.mark.asyncio
async def test_expired_prepare_releases_without_publishing() -> None:
    relay, source, destination = await start_pair()
    source.register_kv_pool(make_pool("source"))
    lease = Mock()
    try:
        with pytest.raises(TimeoutError):
            await source.send_kv_pages(
                request_id="request",
                source_pool_id="source",
                source_page_indices=(1,),
                target_pool_id="destination",
                to_stage="destination",
                lease=lease,
                metadata={"prepare_deadline": time.monotonic()},
            )
        lease.release.assert_called_once()
        assert not relay.put_ops and not destination.inbound_kv
    finally:
        await source.close()
        await destination.close()


@pytest.mark.asyncio
async def test_unconfirmed_copy_retains_both_sides_and_sends_no_ack(
    monkeypatch,
) -> None:
    relay, source, destination = await start_pair()
    stage = make_stage(name="destination")
    stage.running = True
    destination.task_done_callback = stage.on_background_task_done
    source.ack_timeout_s = 0.1
    source.register_kv_pool(make_pool("source"))
    destination.register_kv_pool(make_pool("destination"))
    receiver = Receiver((1,))
    destination.register_kv_receiver("destination", receiver)
    relay.get_kv_pages = AsyncMock(side_effect=KVReadUnconfirmed("sync failed"))
    publish = AsyncMock(wraps=send_to_endpoint)
    monkeypatch.setattr("sglang_omni.comm.engine.send_to_endpoint", publish)
    lease = Mock()
    try:
        with pytest.raises(TimeoutError):
            await source.send_kv_pages(
                request_id="r",
                transfer_id="tx",
                source_pool_id="source",
                source_page_indices=(1,),
                target_pool_id="destination",
                to_stage="destination",
                lease=lease,
            )
        assert isinstance(stage.background_task_error, KVReadUnconfirmed)
        assert not any(
            isinstance(call.args[2], DataAckMessage) for call in publish.await_args_list
        )
        lease.release.assert_not_called()
        assert len(source.retained_pending_kv_transfers) == 1
        destination.cleanup("r")
        with pytest.raises(KVReadUnconfirmed):
            await destination.drain_kv()
        assert destination.inbound_kv["tx"].copy_started
        assert not receiver.aborted and not receiver.committed
    finally:
        # Simulate process exit only after verifying that shutdown kept the destination.
        destination.inbound_kv.clear()
        await source.close()
        await destination.close()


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

            closing = asyncio.create_task(destination.close())
            await asyncio.sleep(0)
            assert not closing.done() and not receiver.aborted
            destination.cleanup("request-1")
            destination.cleanup("request-2")
            relay.finished.set()
            await closing
            assert sorted(receiver.aborted) == ["request-1", "request-2"]
        finally:
            relay.finished.set()
            await destination.close()
            await source.close()
            await asyncio.gather(*transfers, return_exceptions=True)

    asyncio.run(run())


def test_pending_prepare_does_not_block_another_transfer() -> None:
    async def run() -> None:
        relay, source, destination = await start_pair()
        waiting = asyncio.Queue()

        class WaitingReceiver(Receiver):
            def reserve(self, reservation: KVReservation) -> None:
                request = reservation.request
                self.requests[request.transfer_id] = request.request_id
                waiting.put_nowait(reservation)

        pending = WaitingReceiver((1,))
        destination.register_kv_pool(make_pool("pending"))
        destination.register_kv_receiver("pending", pending)
        destination.register_kv_pool(make_pool("ready"))
        immediate = Receiver((2,))
        destination.register_kv_receiver("ready", immediate)
        source.register_kv_pool(make_pool("source"))

        async def send(name: str) -> None:
            await source.send_kv_pages(
                request_id=name,
                transfer_id=name,
                source_pool_id="source",
                source_page_indices=(1,),
                target_pool_id=name,
                to_stage="destination",
            )

        try:
            first = asyncio.create_task(send("pending"))
            reservation = await asyncio.wait_for(waiting.get(), 2)
            with pytest.raises(RuntimeError, match="duplicate KV transfer"):
                await send("pending")
            await send("ready")
            assert not first.done() and waiting.empty()
            assert immediate.committed == ["ready"]
            reservation.reply(KVPageDestination("pending", (1,)))
            await first
            assert pending.committed == ["pending"]
            assert len(relay.get_calls) == 2
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_kv_cleanup_aborts_reserved_destination() -> None:
    async def run() -> None:
        _, source, destination = await start_pair()
        receiver = Receiver((2,))
        destination.register_kv_pool(make_pool("destination_pool"))
        destination.register_kv_receiver("destination_pool", receiver)
        source.register_kv_pool(make_pool("source_pool"))
        try:
            transfer = asyncio.create_task(
                source.send_kv_pages(
                    request_id="request",
                    transfer_id="transfer",
                    source_pool_id="source_pool",
                    source_page_indices=(0,),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                )
            )
            async with asyncio.timeout(2):
                while "transfer" not in destination.inbound_kv:
                    await asyncio.sleep(0)
            destination.cleanup("request")
            with pytest.raises(KVTransferRejected):
                await transfer
            assert receiver.aborted == ["request"]
            assert not receiver.committed
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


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
