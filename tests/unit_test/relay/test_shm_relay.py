# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import os
import sys
from multiprocessing import shared_memory
from pathlib import Path

import pytest
import torch

from sglang_omni.comm import stage_io
from sglang_omni.comm.data_ref import TransportKind
from sglang_omni.relay.shm import ShmRelay
from tests.unit_test.fixtures.pipeline_fakes import make_stage_payload


def test_shm_put_timeout_unlinks_block_and_releases_credit() -> None:
    async def run() -> None:
        relay = ShmRelay(engine_id="sender", device="cpu", credits=1)
        tensor = torch.arange(16, dtype=torch.uint8)
        op = await relay.put_async(tensor, request_id="r0")
        shm_name = op.metadata["transfer_info"]["shm_name"]
        shm_path = f"/dev/shm/{shm_name}"

        assert os.path.exists(shm_path)
        with pytest.raises(TimeoutError, match="was not consumed in time"):
            await op.wait_for_completion(timeout=0.0)
        assert not os.path.exists(shm_path)

        # The timeout path released the semaphore credit; another put should not
        # block even though the first transfer failed.
        op2 = await asyncio.wait_for(
            relay.put_async(tensor, request_id="r1"),
            timeout=1.0,
        )
        shm_name2 = op2.metadata["transfer_info"]["shm_name"]
        shm_path2 = f"/dev/shm/{shm_name2}"
        try:
            assert os.path.exists(shm_path2)
        finally:
            with pytest.raises(TimeoutError):
                await op2.wait_for_completion(timeout=0.0)
            assert not os.path.exists(shm_path2)

    asyncio.run(run())


@pytest.mark.parametrize("chunk_bytes", [(0,), (3, 5, 1), (40000, 1, 30000)])
def test_shm_put_chunks_round_trips_their_bytes_in_order(
    chunk_bytes: tuple[int, ...],
) -> None:
    async def scenario() -> None:
        relay = ShmRelay(engine_id="e", device="cpu")
        generator = torch.Generator().manual_seed(0)
        chunks = [
            torch.randint(0, 256, (byte_count,), dtype=torch.uint8, generator=generator)
            for byte_count in chunk_bytes
        ]
        put_operation = await relay.put_chunks_async(chunks, request_id="r0")
        destination = torch.empty(sum(chunk_bytes), dtype=torch.uint8)
        get_operation = await relay.get_async(put_operation.metadata, destination)
        await get_operation.wait_for_completion(timeout=1.0)
        assert torch.equal(destination, torch.cat(chunks))

    asyncio.run(scenario())


def test_shm_put_chunks_that_fail_to_copy_unlink_block_and_release_credit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_names: list[str] = []

    class RecordingSharedMemory(shared_memory.SharedMemory):
        def __init__(
            self, name: str | None = None, create: bool = False, size: int = 0
        ) -> None:
            super().__init__(name=name, create=create, size=size)
            created_names.append(self.name)

    def failing_cat(chunks: list[torch.Tensor], *, out: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("copy failed")

    async def scenario() -> None:
        relay = ShmRelay(engine_id="sender", device="cpu", credits=1)
        chunks = [torch.arange(16, dtype=torch.uint8)]
        with monkeypatch.context() as patch:
            patch.setattr(shared_memory, "SharedMemory", RecordingSharedMemory)
            patch.setattr(torch, "cat", failing_cat)
            with pytest.raises(RuntimeError, match="copy failed"):
                await relay.put_chunks_async(chunks, request_id="r0")
        assert created_names and not os.path.exists(f"/dev/shm/{created_names[0]}")
        put_operation = await asyncio.wait_for(
            relay.put_chunks_async(chunks, request_id="r1"), 1.0
        )
        with pytest.raises(TimeoutError):
            await put_operation.wait_for_completion(timeout=0.0)

    asyncio.run(scenario())


def test_shm_payload_round_trips_tensors_of_mixed_dtypes() -> None:
    async def scenario() -> None:
        relay = ShmRelay(engine_id="e", device="cpu")
        generator = torch.Generator().manual_seed(0)
        data = {
            "flags": torch.tensor([True, False, True]),
            "features": torch.randn(5, dtype=torch.float32, generator=generator),
            "ids": torch.arange(6, dtype=torch.int64).view(2, 3),
            "embeds": torch.randn(4, 7, dtype=torch.bfloat16, generator=generator).t(),
        }
        payload = make_stage_payload(data=data, request_id="r0")
        data_ref, put_operation = await stage_io.write_payload(
            relay, "r0", payload, transport=TransportKind.SHM
        )
        restored = await stage_io.read_payload(relay, "r0", data_ref)
        for name, tensor in data.items():
            assert torch.equal(restored.data[name], tensor)
        put_operation.mark_receiver_done()
        await put_operation.wait_for_completion(timeout=1.0)

    asyncio.run(scenario())


def test_shm_round_trips_zero_byte_tensor() -> None:
    async def scenario() -> None:
        relay = ShmRelay(engine_id="e", device="cpu")
        put = await relay.put_async(torch.empty(0, dtype=torch.long), request_id="r0")
        assert put.metadata["transfer_info"]["size"] == 0
        dest = torch.empty(0, dtype=torch.long)
        get = await relay.get_async(put.metadata, dest)
        await get.wait_for_completion(timeout=1.0)
        assert dest.numel() == 0

    asyncio.run(scenario())


@pytest.mark.skipif(sys.platform != "linux", reason="Linux SHM slots")
def test_stream_slot_allocation_failure_releases_credit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_reservation(descriptor: int, offset: int, length: int) -> None:
        nonlocal failed_path
        failed_path = Path(os.readlink(f"/proc/self/fd/{descriptor}"))
        raise OSError("shared memory full")

    failed_path: Path

    async def scenario() -> None:
        relay = ShmRelay(engine_id="sender", credits=1, shm_stream_slot_mb=1)
        tensor = torch.ones(64, dtype=torch.uint8)
        try:
            with monkeypatch.context() as patch:
                patch.setattr(os, "posix_fallocate", fail_reservation)
                with pytest.raises(OSError, match="shared memory full"):
                    await relay.put_stream_slot(tensor, "first")
            assert not failed_path.exists()
            await asyncio.wait_for(relay.put_stream_slot(tensor, "retry"), timeout=2)
        finally:
            relay.close()

    asyncio.run(scenario())


@pytest.mark.skipif(sys.platform != "linux", reason="Linux SHM slots")
def test_unconfirmed_stream_slots_are_retired_and_credits_are_bounded() -> None:
    async def scenario() -> None:
        relay = ShmRelay(engine_id="sender", credits=1, shm_stream_slot_mb=1)
        tensor = torch.arange(64, dtype=torch.uint8)
        try:
            first = await relay.put_stream_slot(tensor, "first")
            first_path = Path("/dev/shm") / first.metadata["transfer_info"]["slot_name"]
            queued = asyncio.create_task(relay.put_stream_slot(tensor, "second"))
            await asyncio.sleep(0)
            assert not queued.done()
            with pytest.raises(TimeoutError):
                await first.wait_for_completion(timeout=0)
            first.mark_receiver_done()
            second = await asyncio.wait_for(queued, timeout=2)
            second_path = (
                Path("/dev/shm") / second.metadata["transfer_info"]["slot_name"]
            )
            assert not first_path.exists() and second_path.exists()
            second.mark_receiver_failed(RuntimeError("copy failed"))
            with pytest.raises(RuntimeError, match="copy failed"):
                await second.wait_for_completion()
            assert not second_path.exists()
            last = await asyncio.wait_for(
                relay.put_stream_slot(tensor, "last"), timeout=2
            )
            last_path = Path("/dev/shm") / last.metadata["transfer_info"]["slot_name"]
            waiting = asyncio.create_task(last.wait_for_completion())
            await asyncio.sleep(0)
            relay.close()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(waiting, timeout=2)
            assert not last_path.exists()
        finally:
            relay.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("limit_mb", "size_bytes", "with_metadata"),
    [(0, 64, False), (1, 0, False), (1, 1024**2 + 1, False), (1, 64, True)],
)
def test_stream_slot_fallback_round_trips_one_shot_blocks(
    limit_mb: int, size_bytes: int, with_metadata: bool
) -> None:
    async def scenario() -> None:
        relay = ShmRelay(engine_id="sender", shm_stream_slot_mb=limit_mb)
        tensor = torch.ones(size_bytes, dtype=torch.uint8)
        metadata = {"step": torch.tensor([1])} if with_metadata else None
        try:
            reference, operations = await stage_io.write_stream_chunk(
                relay,
                request_id="request",
                data=tensor,
                target_stage="sink",
                from_stage="source",
                chunk_id=0,
                object_id="transfer",
                metadata=metadata,
                transport=TransportKind.SHM,
            )
            assert reference.object_id == "transfer"
            decoded, restored = await stage_io.read_stream_chunk(relay, reference)
            assert torch.equal(decoded, tensor)
            assert restored == metadata
            for operation in operations:
                assert "shm_name" in operation.metadata["transfer_info"]
                operation.mark_receiver_done()
                await operation.wait_for_completion()
        finally:
            relay.close()

    asyncio.run(scenario())
