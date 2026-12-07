# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from sglang_omni.comm.engine import CommEngine, KVTransferCancelled, KVTransferRejected
from sglang_omni.comm.kv_transfer import KVPageDestination, KVPageTransfer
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
from tests.unit_test.fixtures.pd_fakes import (
    AsyncKVReceiver,
    BlockingPagedRelay,
    FailingAsyncKVReceiver,
    PagedRelay,
    kv_endpoints,
    make_comm_engine,
    make_pool,
    start_kv_pair,
)
from tests.unit_test.fixtures.pipeline_fakes import FakeOp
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


Receiver = AsyncKVReceiver
FailingReceiver = FailingAsyncKVReceiver
engine = make_comm_engine
start_pair = start_kv_pair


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
            sockets: dict[str, object], target_endpoint: str, message: object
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

    asyncio.run(run())


def test_async_prepare_does_not_block_rank_control_for_concurrent_transfers() -> None:
    class GatedReceiver(AsyncKVReceiver):
        def __init__(self) -> None:
            super().__init__((0,))
            self.first_entered = asyncio.Event()
            self.release_first = asyncio.Event()

        async def reserve(
            self,
            request: KVTransferPrepareMessage,
            *,
            timeout_s: float,
        ) -> KVPageDestination:
            self.reserve_timeouts.append(timeout_s)
            if request.request_id == "slow":
                self.first_entered.set()
                await self.release_first.wait()
                return KVPageDestination(request.target_pool_id, (1,))
            return KVPageDestination(request.target_pool_id, (2,))

    async def run() -> None:
        relay, source, destination = await start_pair()
        receiver = GatedReceiver()
        try:
            source.register_kv_pool(make_pool("source_pool"))
            destination.register_kv_pool(make_pool("destination_pool"))
            destination.register_kv_receiver("destination_pool", receiver)
            slow_task = asyncio.create_task(
                source.send_kv_pages(
                    request_id="slow",
                    transfer_id="transfer-slow",
                    source_pool_id="source_pool",
                    source_page_indices=(0,),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=Mock(),
                )
            )
            await asyncio.wait_for(receiver.first_entered.wait(), 5.0)

            fast_ref = await asyncio.wait_for(
                source.send_kv_pages(
                    request_id="fast",
                    transfer_id="transfer-fast",
                    source_pool_id="source_pool",
                    source_page_indices=(3,),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=Mock(),
                ),
                timeout=5.0,
            )
            assert fast_ref.object_id == "transfer-fast"
            assert receiver.committed == ["fast"]
            assert not slow_task.done()

            receiver.release_first.set()
            slow_ref = await asyncio.wait_for(slow_task, timeout=5.0)
            assert slow_ref.object_id == "transfer-slow"
            assert receiver.committed == ["fast", "slow"]
            assert len(relay.get_calls) == 2
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_same_tick_reserve_resolution_and_cleanup_aborts_receiver() -> None:
    class FutureReceiver(AsyncKVReceiver):
        def __init__(self) -> None:
            super().__init__((4,))
            self.future: asyncio.Future[KVPageDestination] | None = None
            self.entered = asyncio.Event()

        async def reserve(
            self,
            request: KVTransferPrepareMessage,
            *,
            timeout_s: float,
        ) -> KVPageDestination:
            assert timeout_s > 0
            self.future = asyncio.get_running_loop().create_future()
            self.entered.set()
            return await self.future

    async def run() -> None:
        _, source, destination = await start_pair()
        receiver = FutureReceiver()
        try:
            destination_pool = make_pool("destination_pool")
            destination.register_kv_pool(destination_pool)
            destination.register_kv_receiver("destination_pool", receiver)
            prepare = KVTransferPrepareMessage(
                request_id="req-race",
                transfer_id="transfer-race",
                from_stage="source",
                to_stage="destination",
                source_pool_id="source_pool",
                target_pool_id="destination_pool",
                source_page_indices=(0,),
                source_layout=destination_pool.layout,
            )
            destination.launch_kv_prepare(prepare)
            await asyncio.wait_for(receiver.entered.wait(), 5.0)
            assert receiver.future is not None

            resolved_dest = KVPageDestination("destination_pool", (4,))
            # Same-tick race: resolve future and immediately trigger cleanup.
            receiver.future.set_result(resolved_dest)
            destination.cleanup("req-race")

            await asyncio.gather(
                *tuple(destination.kv_prepare_tasks), return_exceptions=True
            )
            assert "transfer-race" not in destination.inbound_kv
            assert receiver.aborted == ["req-race"]
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_post_reserve_cancel_during_send_ready_aborts_with_destination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        _, source, destination = await start_pair()
        receiver = AsyncKVReceiver((4,))
        send_entered = asyncio.Event()
        release_send = asyncio.Event()

        async def blocked_send_ready(
            message: KVTransferPrepareMessage,
            ready: KVTransferReadyMessage,
        ) -> None:
            assert message.request_id == "req-send-cancel"
            assert ready.success
            send_entered.set()
            await release_send.wait()

        monkeypatch.setattr(destination, "send_kv_ready", blocked_send_ready)
        try:
            destination_pool = make_pool("destination_pool")
            destination.register_kv_pool(destination_pool)
            destination.register_kv_receiver("destination_pool", receiver)
            prepare = KVTransferPrepareMessage(
                request_id="req-send-cancel",
                transfer_id="transfer-send-cancel",
                from_stage="source",
                to_stage="destination",
                source_pool_id="source_pool",
                target_pool_id="destination_pool",
                source_page_indices=(0,),
                source_layout=destination_pool.layout,
            )
            destination.launch_kv_prepare(prepare)
            await asyncio.wait_for(send_entered.wait(), 5.0)

            for task in tuple(destination.kv_prepare_tasks):
                task.cancel()
            await asyncio.gather(
                *tuple(destination.kv_prepare_tasks), return_exceptions=True
            )
            assert "transfer-send-cancel" not in destination.inbound_kv
            assert receiver.aborted == ["req-send-cancel"]
            assert receiver.aborted_destinations == [
                KVPageDestination("destination_pool", (4,))
            ]
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_pre_start_prepare_cancel_clears_inbound_kv() -> None:
    async def run() -> None:
        _, source, destination = await start_pair()
        receiver = AsyncKVReceiver((2,))
        try:
            destination_pool = make_pool("destination_pool")
            destination.register_kv_pool(destination_pool)
            destination.register_kv_receiver("destination_pool", receiver)
            prepare = KVTransferPrepareMessage(
                request_id="req-prestart",
                transfer_id="transfer-prestart",
                from_stage="source",
                to_stage="destination",
                source_pool_id="source_pool",
                target_pool_id="destination_pool",
                source_page_indices=(0,),
                source_layout=destination_pool.layout,
            )
            destination.launch_kv_prepare(prepare)
            assert "transfer-prestart" in destination.inbound_kv
            # Cancel before the newly created task gets its first event-loop turn.
            destination.cleanup("req-prestart")
            await asyncio.gather(
                *tuple(destination.kv_prepare_tasks), return_exceptions=True
            )
            assert "transfer-prestart" not in destination.inbound_kv
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_orphan_timer_reclaims_destination_when_data_ready_never_arrives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        _, source, destination = await start_pair(ack_timeout_s=0.05)
        receiver = AsyncKVReceiver((2,))

        async def drop_data_ready(
            sockets: dict[str, object], target_endpoint: str, message: object
        ) -> None:
            if isinstance(message, DataReadyMessage):
                return
            await send_to_endpoint(sockets, target_endpoint, message)

        monkeypatch.setattr(
            "sglang_omni.comm.engine.send_to_endpoint",
            drop_data_ready,
        )
        try:
            source.register_kv_pool(make_pool("source_pool"))
            destination.register_kv_pool(make_pool("destination_pool"))
            destination.register_kv_receiver("destination_pool", receiver)
            with pytest.raises(TimeoutError):
                await source.send_kv_pages(
                    request_id="req-orphan",
                    transfer_id="transfer-orphan",
                    source_pool_id="source_pool",
                    source_page_indices=(0,),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=Mock(),
                )
            deadline = asyncio.get_running_loop().time() + 1.0
            while "transfer-orphan" in destination.inbound_kv:
                if asyncio.get_running_loop().time() > deadline:
                    raise AssertionError("orphan timer did not reclaim reservation")
                await asyncio.sleep(0.01)
            assert receiver.aborted == ["req-orphan"]
            assert receiver.aborted_destinations == [
                KVPageDestination("destination_pool", (2,))
            ]
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_close_kv_transfers_cancels_outbound_pending_without_stage_crash() -> None:
    async def run() -> None:
        stage = make_stage(name="source")
        stage.running = True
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

        await stage.comm.close_kv_transfers()

        assert pending_task.cancelled()
        assert "transfer" not in stage.comm.pending
        assert len(stage.comm.retained_pending_kv_transfers) == 1
        lease.release.assert_not_called()
        assert stage.background_task_error is None
        await stage.comm.close()

    asyncio.run(run())


def test_close_kv_transfers_retains_prestart_pending_and_send_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        # 1) Immediate close_kv_transfers right after arm_pending (no sleep(0)):
        # watch_pending has not entered its try/except block yet.
        stage = make_stage(name="source")
        stage.running = True
        op = FakeOp({"transfer_info": {"size": 4}, "key": "kv-put"})
        op.record_sender_cancellation = Mock()
        lease = Mock()
        stage.comm.outbound_kv_requests["transfer-prestart"] = "request"
        stage.comm.register_pending(
            "transfer-prestart",
            [op],
            lease=lease,
            retain_pending_on_failure=True,
        )
        pending_task = stage.comm.arm_pending("transfer-prestart")
        await stage.comm.close_kv_transfers()

        assert pending_task.cancelled()
        assert "transfer-prestart" not in stage.comm.pending
        assert len(stage.comm.retained_pending_kv_transfers) == 1
        op.record_sender_cancellation.assert_called_once()
        lease.release.assert_not_called()
        assert stage.background_task_error is None
        await stage.comm.close()

        # 2) Cancellation while suspended in send_to_endpoint(DataReadyMessage):
        # fail_pending creates a pre-start task immediately before close_kv_transfers.
        _, source, destination = await start_pair()
        stage2 = make_stage(name="source")
        stage2.running = True
        source.task_done_callback = stage2.on_background_task_done
        data_ready_entered = asyncio.Event()
        block_data_ready = asyncio.Event()

        async def blocked_send(
            sockets: dict[str, object], target_endpoint: str, message: object
        ) -> None:
            if isinstance(message, DataReadyMessage):
                data_ready_entered.set()
                await block_data_ready.wait()
                return
            await send_to_endpoint(sockets, target_endpoint, message)

        monkeypatch.setattr("sglang_omni.comm.engine.send_to_endpoint", blocked_send)
        try:
            source.register_kv_pool(make_pool("source_pool"))
            destination.register_kv_pool(make_pool("destination_pool"))
            destination.register_kv_receiver("destination_pool", Receiver((0,)))
            lease2 = Mock()
            send_task = asyncio.create_task(
                source.send_kv_pages(
                    request_id="req-send-cancel",
                    transfer_id="transfer-send-cancel",
                    source_pool_id="source_pool",
                    source_page_indices=(1,),
                    target_pool_id="destination_pool",
                    to_stage="destination",
                    lease=lease2,
                )
            )
            await asyncio.wait_for(data_ready_entered.wait(), 5.0)
            send_task.cancel()
            await asyncio.gather(send_task, return_exceptions=True)
            await source.close_kv_transfers()

            assert "transfer-send-cancel" not in source.pending
            assert len(source.retained_pending_kv_transfers) == 1
            lease2.release.assert_not_called()
            assert stage2.background_task_error is None
        finally:
            await source.close()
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
