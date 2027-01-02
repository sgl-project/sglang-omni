# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MooncakeRelay paged KV transfer."""

from __future__ import annotations

import asyncio
import ctypes
from itertools import count

import pytest
import torch

import sglang_omni.relay.mooncake as mooncake_mod
from sglang_omni.comm.data_ref import BackendRef, TransportKind
from sglang_omni.comm.kv_transfer import KVBufferRegion, KVPool
from sglang_omni.relay.mooncake import (
    MOONCAKE_AVAILABLE,
    MooncakeConnection,
    MooncakeRelay,
    coalesce_page_runs,
)

PORT_COUNTER = count(29100)


class FakeTransferEngine:
    """In-process fake Mooncake TransferEngine backed by ctypes.memmove."""

    instances: dict[str, FakeTransferEngine] = {}
    fail_register_on_call: int | None = None

    def __init__(self) -> None:
        self.rpc_port = next(PORT_COUNTER)
        self.session_id = ""
        self.registered: dict[int, int] = {}
        self.register_calls = 0
        self.unregister_calls: list[int] = []
        self.batch_read_calls: list[tuple[str, list[int], list[int], list[int]]] = []
        self.single_read_calls: list[tuple[str, int, int, int]] = []
        self.force_read_error: int | None = None

    def initialize(
        self,
        hostname: str,
        metadata_server: str,
        protocol: str,
        device_name: str,
    ) -> int:
        del metadata_server, protocol, device_name
        self.session_id = f"{hostname}:{self.rpc_port}"
        FakeTransferEngine.instances[self.session_id] = self
        return 0

    def get_rpc_port(self) -> int:
        return self.rpc_port

    def register_memory(self, ptr: int, size: int) -> int:
        self.register_calls += 1
        if (
            FakeTransferEngine.fail_register_on_call is not None
            and self.register_calls == FakeTransferEngine.fail_register_on_call
        ):
            return -1
        self.registered[ptr] = size
        return 0

    def unregister_memory(self, ptr: int) -> int:
        self.unregister_calls.append(ptr)
        self.registered.pop(ptr, None)
        return 0

    def assert_registered(self, ptr: int, length: int) -> None:
        for base, size in self.registered.items():
            if base <= ptr and ptr + length <= base + size:
                return
        raise AssertionError(
            f"Range [{hex(ptr)}, {hex(ptr + length)}) is not registered in {self.session_id}"
        )

    def transfer_sync_read(
        self,
        session_id: str,
        local_ptr: int,
        remote_ptr: int,
        size: int,
    ) -> int:
        self.single_read_calls.append((session_id, local_ptr, remote_ptr, size))
        if self.force_read_error is not None:
            return self.force_read_error
        remote = FakeTransferEngine.instances[session_id]
        self.assert_registered(local_ptr, size)
        remote.assert_registered(remote_ptr, size)
        ctypes.memmove(local_ptr, remote_ptr, size)
        return 0

    def batch_transfer_sync_read(
        self,
        session_id: str,
        local_ptrs: list[int],
        remote_ptrs: list[int],
        lengths: list[int],
    ) -> int:
        self.batch_read_calls.append(
            (session_id, list(local_ptrs), list(remote_ptrs), list(lengths))
        )
        if self.force_read_error is not None:
            return self.force_read_error
        remote = FakeTransferEngine.instances[session_id]
        for local_ptr, remote_ptr, length in zip(
            local_ptrs, remote_ptrs, lengths, strict=True
        ):
            self.assert_registered(local_ptr, length)
            remote.assert_registered(remote_ptr, length)
            ctypes.memmove(local_ptr, remote_ptr, length)
        return 0

    def get_notifies(self) -> list[object]:
        return []


class LegacyFakeTransferEngine(FakeTransferEngine):
    """Fake TransferEngine without batch_transfer_sync_read."""

    batch_transfer_sync_read = None  # type: ignore[assignment]


@pytest.fixture
def patched_mooncake(monkeypatch: pytest.MonkeyPatch):
    FakeTransferEngine.instances.clear()
    FakeTransferEngine.fail_register_on_call = None
    monkeypatch.setattr(mooncake_mod, "TransferEngine", FakeTransferEngine)
    monkeypatch.setattr(mooncake_mod, "MOONCAKE_AVAILABLE", True)
    yield FakeTransferEngine
    FakeTransferEngine.instances.clear()
    FakeTransferEngine.fail_register_on_call = None


def make_kv_pool(
    pool_id: str,
    *,
    num_pages: int = 10,
    device: str = "cpu",
    use_storage_offset: bool = False,
) -> tuple[KVPool, torch.Tensor, torch.Tensor]:
    k_tensor = torch.zeros((num_pages, 4, 8), dtype=torch.float32, device=device)
    if use_storage_offset:
        backing = torch.zeros((num_pages + 3, 2, 4), dtype=torch.int32, device=device)
        v_tensor = backing[2 : 2 + num_pages]
    else:
        v_tensor = torch.zeros((num_pages, 2, 4), dtype=torch.int32, device=device)
    pool = KVPool(
        pool_id=pool_id,
        layout_id="test_layout",
        page_size=4,
        buffers=(
            KVBufferRegion(
                name="k_layer0",
                tensor=k_tensor,
                bytes_per_page=4 * 8 * 4,
            ),
            KVBufferRegion(
                name="v_layer0",
                tensor=v_tensor,
                bytes_per_page=2 * 4 * 4,
            ),
        ),
    )
    return pool, k_tensor, v_tensor


def test_coalesce_page_runs() -> None:
    assert coalesce_page_runs((), ()) == []
    assert coalesce_page_runs((4, 5, 6, 1, 2), (0, 1, 2, 6, 7)) == [
        (4, 0, 3),
        (1, 6, 2),
    ]
    assert coalesce_page_runs((3, 2, 1), (0, 1, 2)) == [
        (3, 0, 1),
        (2, 1, 1),
        (1, 2, 1),
    ]
    with pytest.raises(ValueError, match="equal length"):
        coalesce_page_runs((0, 1), (0,))


def test_mooncake_connection_batch_read_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeTransferEngine.instances.clear()
    monkeypatch.setattr(mooncake_mod, "TransferEngine", LegacyFakeTransferEngine)
    src_conn = MooncakeConnection("src", "127.0.0.1", protocol="tcp")
    dst_conn = MooncakeConnection("dst", "127.0.0.1", protocol="tcp")
    try:
        src = torch.arange(16, dtype=torch.uint8)
        dst = torch.zeros(16, dtype=torch.uint8)
        src_conn.register_memory(src.data_ptr(), src.numel())
        dst_conn.register_memory(dst.data_ptr(), dst.numel())

        ret = dst_conn.batch_transfer_sync_read(
            src_conn.session_id,
            [dst.data_ptr(), dst.data_ptr() + 8],
            [src.data_ptr() + 8, src.data_ptr()],
            [8, 8],
        )
        assert ret == 0
        assert len(dst_conn.engine.single_read_calls) == 2
        assert torch.equal(dst[:8], src[8:])
        assert torch.equal(dst[8:], src[:8])

        dst_conn.engine.force_read_error = -5
        with pytest.raises(RuntimeError, match="Transfer failed"):
            dst_conn.batch_transfer_sync_read(
                src_conn.session_id, [dst.data_ptr()], [src.data_ptr()], [4]
            )
    finally:
        src_conn.close()
        dst_conn.close()
        FakeTransferEngine.instances.clear()


def test_mooncake_relay_paged_kv_round_trip_and_coalescing(
    patched_mooncake,
) -> None:
    del patched_mooncake

    async def run() -> None:
        sender = MooncakeRelay(
            engine_id="prefill_0",
            slot_size_mb=1,
            credits=1,
            device="cpu",
            hostname="127.0.0.1",
            protocol="tcp",
        )
        receiver = MooncakeRelay(
            engine_id="decode_0",
            slot_size_mb=1,
            credits=1,
            device="cpu",
            hostname="127.0.0.1",
            protocol="tcp",
        )
        try:
            src_pool, src_k, src_v = make_kv_pool(
                "prefill_kv", num_pages=10, use_storage_offset=True
            )
            dst_pool, dst_k, dst_v = make_kv_pool(
                "decode_kv", num_pages=10, use_storage_offset=True
            )
            src_k.copy_(torch.arange(src_k.numel(), dtype=torch.float32).view_as(src_k))
            src_v.copy_(
                (torch.arange(src_v.numel(), dtype=torch.int32) + 1000).view_as(src_v)
            )
            dst_k.fill_(-1.0)
            dst_v.fill_(-1)

            sender.register_kv_pool(src_pool)
            register_calls_after_first = sender.connection.engine.register_calls
            sender.register_kv_pool(src_pool)
            assert sender.connection.engine.register_calls == register_calls_after_first

            receiver.register_kv_pool(dst_pool)
            dest_ref = receiver.prepare_kv_destination("decode_kv")
            assert (
                dest_ref["mooncake_kv_destination"]["session_id"]
                == receiver.connection.session_id
            )

            source_pages = (4, 5, 6, 1, 2)
            destination_pages = (0, 1, 2, 6, 7)
            put_op = await sender.put_kv_pages(
                source_pool_id="prefill_kv",
                source_page_indices=source_pages,
                destination_ref=dest_ref,
                transfer_id="xfer-1",
            )
            backend_ref = BackendRef.from_relay_info(
                transport=TransportKind.MOONCAKE,
                relay_info=put_op.metadata,
            )
            expected_bytes = (4 * 8 * 4 + 2 * 4 * 4) * len(source_pages)
            assert backend_ref.length == expected_bytes

            get_op = await receiver.get_kv_pages(
                put_op.metadata,
                destination_pool_id="decode_kv",
                source_page_indices=source_pages,
                destination_page_indices=destination_pages,
                request_id="req-1",
                transfer_id="xfer-1",
            )
            await get_op.wait_for_completion(timeout=5.0)
            put_op.mark_receiver_done()
            await put_op.wait_for_completion(timeout=5.0)

            assert len(receiver.connection.engine.batch_read_calls) == 1
            _, local_ptrs, remote_ptrs, lengths = (
                receiver.connection.engine.batch_read_calls[0]
            )
            assert len(local_ptrs) == 4
            assert len(remote_ptrs) == 4
            assert lengths == [3 * 128, 2 * 128, 3 * 32, 2 * 32]

            for src_idx, dst_idx in zip(source_pages, destination_pages, strict=True):
                assert torch.equal(dst_k[dst_idx], src_k[src_idx])
                assert torch.equal(dst_v[dst_idx], src_v[src_idx])
            for untouched in (3, 4, 5, 8, 9):
                assert torch.all(dst_k[untouched] == -1.0)
                assert torch.all(dst_v[untouched] == -1)
        finally:
            sender.close()
            receiver.close()

    asyncio.run(run())


def test_mooncake_relay_kv_put_failure_and_close_deregisters(
    patched_mooncake,
) -> None:
    del patched_mooncake

    async def run() -> None:
        relay = MooncakeRelay(
            engine_id="prefill_fail",
            slot_size_mb=1,
            credits=1,
            device="cpu",
            hostname="127.0.0.1",
            protocol="tcp",
        )
        pool, _, _ = make_kv_pool("kv_pool", num_pages=4)
        relay.register_kv_pool(pool)
        kv_ptrs = [buf.byte_view().data_ptr() for buf in pool.buffers]
        for ptr in kv_ptrs:
            assert ptr in relay.connection.memory_handles

        put_op = await relay.put_kv_pages(
            source_pool_id="kv_pool",
            source_page_indices=(0, 1),
            destination_ref={
                "mooncake_kv_destination": {"registration_id": "dst-reg-1"}
            },
            transfer_id="xfer-fail",
        )
        put_op.mark_receiver_failed(RuntimeError("receiver aborted"))
        with pytest.raises(RuntimeError, match="receiver aborted"):
            await put_op.wait_for_completion(timeout=5.0)

        relay.close()
        for ptr in kv_ptrs:
            assert ptr not in relay.connection.memory_handles
            assert ptr in relay.connection.engine.unregister_calls

    asyncio.run(run())


def test_mooncake_relay_kv_validation_and_rollback(patched_mooncake) -> None:
    async def run() -> None:
        relay = MooncakeRelay(
            engine_id="validate_0",
            slot_size_mb=1,
            credits=1,
            device="cpu",
            hostname="127.0.0.1",
            protocol="tcp",
        )
        try:
            with pytest.raises(KeyError, match="unknown mooncake KV pool"):
                relay.prepare_kv_destination("missing")

            pool, _, _ = make_kv_pool("pool_a", num_pages=4)
            # Roll back first buffer handle when registering second buffer fails.
            patched_mooncake.fail_register_on_call = (
                relay.connection.engine.register_calls + 2
            )
            with pytest.raises(RuntimeError, match="Failed to register memory"):
                relay.register_kv_pool(pool)
            assert "pool_a" not in relay.kv_pools
            assert pool.buffers[0].byte_view().data_ptr() not in (
                relay.connection.memory_handles
            )
            patched_mooncake.fail_register_on_call = None

            relay.register_kv_pool(pool)
            with pytest.raises(ValueError, match="mooncake_kv_destination"):
                await relay.put_kv_pages(
                    source_pool_id="pool_a",
                    source_page_indices=(0,),
                    destination_ref={},
                )

            put_op = await relay.put_kv_pages(
                source_pool_id="pool_a",
                source_page_indices=(0, 1),
                destination_ref={
                    "mooncake_kv_destination": {"registration_id": "dst-1"}
                },
            )
            with pytest.raises(ValueError, match="equal length"):
                await relay.get_kv_pages(
                    put_op.metadata,
                    destination_pool_id="pool_a",
                    source_page_indices=(0, 1),
                    destination_page_indices=(0,),
                    request_id="req-bad",
                )

            bad_meta = dict(put_op.metadata)
            bad_meta["mooncake_kv"] = {
                "registration_id": "reg",
                "device_id": 0,
                "buffers": [put_op.metadata["mooncake_kv"]["buffers"][0]],
            }
            with pytest.raises(ValueError, match="buffer count mismatch"):
                await relay.get_kv_pages(
                    bad_meta,
                    destination_pool_id="pool_a",
                    source_page_indices=(0,),
                    destination_page_indices=(0,),
                    request_id="req-bad",
                )

            with pytest.raises(ValueError, match="exceeds source buffer size"):
                await relay.get_kv_pages(
                    put_op.metadata,
                    destination_pool_id="pool_a",
                    source_page_indices=(99,),
                    destination_page_indices=(0,),
                    request_id="req-bad",
                )
        finally:
            relay.close()

    asyncio.run(run())


@pytest.mark.skipif(
    not MOONCAKE_AVAILABLE,
    reason="mooncake-transfer-engine is not installed",
)
def test_mooncake_relay_real_tcp_paged_kv_round_trip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MC_FORCE_TCP", "1")

    async def run() -> None:
        sender = MooncakeRelay(
            engine_id="real_prefill",
            slot_size_mb=1,
            credits=1,
            device="cpu",
            hostname="127.0.0.1",
            protocol="tcp",
        )
        receiver = MooncakeRelay(
            engine_id="real_decode",
            slot_size_mb=1,
            credits=1,
            device="cpu",
            hostname="127.0.0.1",
            protocol="tcp",
        )
        try:
            src_pool, src_k, src_v = make_kv_pool("prefill_real", num_pages=8)
            dst_pool, dst_k, dst_v = make_kv_pool("decode_real", num_pages=8)
            src_k.copy_(torch.arange(src_k.numel(), dtype=torch.float32).view_as(src_k))
            src_v.copy_(
                (torch.arange(src_v.numel(), dtype=torch.int32) + 500).view_as(src_v)
            )
            dst_k.zero_()
            dst_v.zero_()

            sender.register_kv_pool(src_pool)
            receiver.register_kv_pool(dst_pool)
            dest_ref = receiver.prepare_kv_destination("decode_real")

            source_pages = (1, 2, 3, 6)
            destination_pages = (0, 1, 2, 5)
            put_op = await sender.put_kv_pages(
                source_pool_id="prefill_real",
                source_page_indices=source_pages,
                destination_ref=dest_ref,
                transfer_id="real-xfer-1",
            )
            get_op = await receiver.get_kv_pages(
                put_op.metadata,
                destination_pool_id="decode_real",
                source_page_indices=source_pages,
                destination_page_indices=destination_pages,
                request_id="real-req-1",
                transfer_id="real-xfer-1",
            )
            await get_op.wait_for_completion(timeout=10.0)
            put_op.mark_receiver_done()
            await put_op.wait_for_completion(timeout=5.0)

            for src_idx, dst_idx in zip(source_pages, destination_pages, strict=True):
                assert torch.equal(dst_k[dst_idx], src_k[src_idx])
                assert torch.equal(dst_v[dst_idx], src_v[src_idx])
        finally:
            sender.close()
            receiver.close()

    asyncio.run(run())


@pytest.mark.accelerator
@pytest.mark.skipif(
    not MOONCAKE_AVAILABLE or not torch.cuda.is_available(),
    reason="requires mooncake-transfer-engine and CUDA",
)
def test_mooncake_relay_real_cuda_paged_kv_round_trip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MC_FORCE_TCP", "1")
    dst_device = "cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0"

    async def run() -> None:
        sender = MooncakeRelay(
            engine_id="real_cuda_prefill",
            slot_size_mb=1,
            credits=1,
            device="cuda:0",
            hostname="127.0.0.1",
            protocol="tcp",
        )
        receiver = MooncakeRelay(
            engine_id="real_cuda_decode",
            slot_size_mb=1,
            credits=1,
            device=dst_device,
            hostname="127.0.0.1",
            protocol="tcp",
        )
        try:
            src_pool, src_k, src_v = make_kv_pool(
                "prefill_cuda", num_pages=8, device="cuda:0"
            )
            dst_pool, dst_k, dst_v = make_kv_pool(
                "decode_cuda", num_pages=8, device=dst_device
            )
            src_k.copy_(
                torch.arange(
                    src_k.numel(), dtype=torch.float32, device="cuda:0"
                ).view_as(src_k)
            )
            src_v.copy_(
                (
                    torch.arange(src_v.numel(), dtype=torch.int32, device="cuda:0")
                    + 500
                ).view_as(src_v)
            )
            dst_k.zero_()
            dst_v.zero_()

            sender.register_kv_pool(src_pool)
            receiver.register_kv_pool(dst_pool)
            dest_ref = receiver.prepare_kv_destination("decode_cuda")

            source_pages = (1, 2, 3, 6)
            destination_pages = (0, 1, 2, 5)
            put_op = await sender.put_kv_pages(
                source_pool_id="prefill_cuda",
                source_page_indices=source_pages,
                destination_ref=dest_ref,
                transfer_id="real-cuda-xfer-1",
            )
            get_op = await receiver.get_kv_pages(
                put_op.metadata,
                destination_pool_id="decode_cuda",
                source_page_indices=source_pages,
                destination_page_indices=destination_pages,
                request_id="real-cuda-req-1",
                transfer_id="real-cuda-xfer-1",
            )
            await get_op.wait_for_completion(timeout=15.0)
            put_op.mark_receiver_done()
            await put_op.wait_for_completion(timeout=5.0)

            for src_idx, dst_idx in zip(source_pages, destination_pages, strict=True):
                assert torch.equal(dst_k[dst_idx].cpu(), src_k[src_idx].cpu())
                assert torch.equal(dst_v[dst_idx].cpu(), src_v[src_idx].cpu())
        finally:
            sender.close()
            receiver.close()

    asyncio.run(run())
