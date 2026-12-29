# SPDX-License-Identifier: Apache-2.0
"""Host shared-memory relay.

This is the host-memory transport: it carries CPU tensors between same-node
processes. GPU-to-GPU edges go through the cuda_ipc relay (NVLink), so the
transport router only selects shm for host-resident data and always builds it
with device="cpu". Buffers therefore arrive here already on the host.
"""
from __future__ import annotations

import asyncio
import logging
import sys
import uuid
from collections.abc import Mapping
from multiprocessing import shared_memory as _shm
from typing import TypedDict

import numpy as np
import torch

from sglang_omni.relay.shm_slot import (
    EMPTY_LEASE,
    LEASE_BYTES,
    ShmStreamSlotInfo,
    acquire_slot,
    read_slot,
    retire_slot,
)

from .base import Relay, RelayOperation, register_relay

logger = logging.getLogger(__name__)


class ShmTransferInfo(TypedDict):
    shm_name: str
    size: int
    req_id: str


class ShmPutMetadata(TypedDict):
    engine_id: str
    transfer_info: ShmTransferInfo | ShmStreamSlotInfo


def shm_create_from_tensor(tensor: torch.Tensor) -> _shm.SharedMemory:
    t_np = tensor.numpy().reshape(-1)
    size = t_np.nbytes

    # note (Junnan Li): SharedMemory rejects size 0, and the receiver expects a block for every tensor.
    shm = _shm.SharedMemory(create=True, size=max(size, 1))
    shm_view = np.ndarray(t_np.shape, dtype=t_np.dtype, buffer=shm.buf)
    shm_view[:] = t_np[:]

    return shm


def shm_create_from_chunks(chunks: list[torch.Tensor]) -> _shm.SharedMemory:
    """A block holding the byte chunks in order, each copied into it once."""
    size_bytes = sum(chunk.numel() for chunk in chunks)
    shm = _shm.SharedMemory(create=True, size=max(size_bytes, 1))
    if size_bytes > 0:
        # note (ratish): the block exists before the copy and no operation owns it yet, so a failed copy closes and unlinks it here.
        try:
            torch.cat(
                chunks,
                out=torch.frombuffer(shm.buf, dtype=torch.uint8, count=size_bytes),
            )
        except BaseException:
            shm.close()
            shm.unlink()
            raise
    else:
        pass
    return shm


class ShmOperation(RelayOperation):
    """Base class implementation for SHM operations."""

    def __init__(self, metadata: Mapping[str, object] | ShmPutMetadata) -> None:
        self._metadata = metadata  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        self.completed = False

    @property
    def metadata(self) -> Mapping[str, object] | ShmPutMetadata:
        return (
            self._metadata
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken


class ShmPutOperation(ShmOperation):
    """Sender-side handle; completion means the receiver consumed the block."""

    def __init__(
        self,
        metadata: ShmPutMetadata,
        shm_obj: _shm.SharedMemory,
        *,
        relay: ShmRelay,
        reusable: bool = False,
    ) -> None:
        super().__init__(metadata)
        self.shm_name = shm_obj.name
        self.relay = relay
        self.slot = shm_obj if reusable else None
        self.receiver_done = asyncio.get_running_loop().create_future()
        if self.slot is None:
            shm_obj.close()
        else:
            relay.leased_slots.add(self)

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        if self.completed:
            return
        else:
            pass
        acknowledged = False
        try:
            await asyncio.wait_for(self.receiver_done, timeout=timeout)
            acknowledged = True
        except TimeoutError as exc:
            raise TimeoutError(
                f"SHM block {self.shm_name} was not consumed in time"
            ) from exc
        finally:
            self.finish(acknowledged)

    def finish(self, acknowledged: bool) -> None:
        if self.completed:
            return
        else:
            self.completed = True
        self.receiver_done.cancel()
        try:
            if self.slot is not None:
                self.relay.leased_slots.remove(self)
                self.slot.buf[:LEASE_BYTES] = EMPTY_LEASE
                if acknowledged:
                    self.relay.idle_slots.append(self.slot)
                else:
                    retire_slot(self.slot)
            elif not acknowledged:
                self.unlink_if_present()
            else:
                pass
        finally:
            self.relay.sem.release()

    def mark_receiver_done(self) -> None:
        if not self.receiver_done.done():
            self.receiver_done.set_result(None)
        else:
            pass

    def mark_receiver_failed(self, exc: BaseException) -> None:
        if not self.receiver_done.done():
            self.receiver_done.set_exception(exc)
        else:
            pass

    def unlink_if_present(self) -> None:
        try:
            shm = _shm.SharedMemory(name=self.shm_name)
        except FileNotFoundError:
            return
        try:
            shm.unlink()
        finally:
            shm.close()


class ShmGetOperation(ShmOperation):
    """Receiver-side copy from SHM to destination tensor."""

    def __init__(
        self, metadata: Mapping[str, object] | ShmPutMetadata, dest_tensor: torch.Tensor
    ) -> None:
        super().__init__(metadata)
        self.transfer_info = metadata["transfer_info"]
        self.dest_tensor = dest_tensor

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        if self.completed:
            return
        else:
            pass

        size = self.transfer_info["size"]

        try:
            if "slot_name" in self.transfer_info:
                read_slot(self.transfer_info, self.dest_tensor)
                return
            else:
                shm_name = self.transfer_info["shm_name"]
            try:
                existing_shm = _shm.SharedMemory(name=shm_name)
            except FileNotFoundError as exc:
                raise RuntimeError(f"SHM block {shm_name} not found.") from exc

            try:
                shm_array = np.ndarray((size,), dtype=np.uint8, buffer=existing_shm.buf)
                src_tensor = torch.from_numpy(shm_array)

                dest_view = self.dest_tensor.view(torch.uint8).reshape(-1)
                if dest_view.numel() < size:
                    raise ValueError(
                        f"SHM destination has {dest_view.numel()} bytes, "
                        f"but transfer requires {size} bytes"
                    )
                else:
                    pass
                dest_view[:size].copy_(src_tensor[:size])

            finally:
                existing_shm.close()
                try:
                    existing_shm.unlink()
                except FileNotFoundError:
                    logger.debug("SHM block %s was already unlinked", shm_name)

        finally:
            self.completed = True


@register_relay("shm")
class ShmRelay(Relay):
    def __init__(
        self,
        engine_id: str,
        slot_size_mb: int = 64,
        credits: int = 2,
        device: str = "cpu",
        shm_stream_slot_mb: int = 0,
    ):
        self.engine_id = engine_id
        self.device = device
        self.sem = asyncio.Semaphore(credits)
        self.slot_size_bytes = slot_size_mb * 1024 * 1024
        self.stream_slot_bytes = (
            shm_stream_slot_mb * 1024 * 1024 if sys.platform == "linux" else 0
        )
        self.idle_slots: list[_shm.SharedMemory] = []
        self.leased_slots: set[ShmPutOperation] = set()
        self.closed = False

    async def put_stream_slot(
        self, tensor: torch.Tensor, object_id: str
    ) -> ShmPutOperation:
        """Publish a packed CPU stream tensor under a fresh lease."""
        size = tensor.nbytes
        assert 0 < size <= self.stream_slot_bytes
        lease_id = uuid.uuid4().hex
        await self.sem.acquire()
        slot = None
        try:
            if self.closed:
                raise RuntimeError("SHM relay closed")
            else:
                pass
            slot = acquire_slot(self.idle_slots, size)
            slot.buf[LEASE_BYTES:] = tensor.numpy()
            slot.buf[:LEASE_BYTES] = bytes.fromhex(lease_id)
            metadata: ShmPutMetadata = {
                "engine_id": self.engine_id,
                "transfer_info": {
                    "slot_name": slot.name,
                    "lease_id": lease_id,
                    "size": size,
                    "req_id": f"{object_id}:{lease_id}",
                },
            }
            return ShmPutOperation(metadata, slot, relay=self, reusable=True)
        except BaseException:
            self.sem.release()
            if slot is not None:
                retire_slot(slot)
            else:
                pass
            raise

    async def put_async(
        self,
        tensor: torch.Tensor,
        request_id: str | None = None,
        dst_rank: int | None = None,
        receiver_id: str | None = None,
    ) -> ShmPutOperation:
        await self.sem.acquire()

        try:
            shm = shm_create_from_tensor(tensor)
            return self.put_operation(
                shm, tensor.numel() * tensor.element_size(), request_id
            )
        except Exception:
            self.sem.release()
            raise

    async def put_chunks_async(
        self, chunks: list[torch.Tensor], request_id: str | None = None
    ) -> ShmPutOperation:
        """Sends byte chunks as one block, copying each chunk into it once."""
        await self.sem.acquire()

        try:
            shm = shm_create_from_chunks(chunks)
            return self.put_operation(
                shm, sum(chunk.numel() for chunk in chunks), request_id
            )
        except Exception:
            self.sem.release()
            raise

    def put_operation(
        self, shm: _shm.SharedMemory, size_bytes: int, request_id: str | None
    ) -> ShmPutOperation:
        if request_id is None:
            request_id = str(uuid.uuid4())
        else:
            pass
        metadata: ShmPutMetadata = {
            "engine_id": self.engine_id,
            "transfer_info": {
                "shm_name": shm.name,
                "size": size_bytes,
                "req_id": request_id,
            },
        }
        return ShmPutOperation(metadata, shm, relay=self)

    async def get_async(
        self,
        metadata: Mapping[str, object] | ShmPutMetadata,
        dest_tensor: torch.Tensor,
        request_id: str | None = None,
    ) -> ShmGetOperation:
        # Note: metadata validation is implicit here based on usage in test
        return ShmGetOperation(metadata=metadata, dest_tensor=dest_tensor)

    def cleanup(self, request_id: str) -> None:
        pass

    def close(self) -> None:
        self.closed = True
        for operation in tuple(self.leased_slots):
            operation.finish(False)
        self.reset_pool()

    def reset_pool(self) -> None:
        while self.idle_slots:
            retire_slot(self.idle_slots.pop())
