# SPDX-License-Identifier: Apache-2.0
"""Sender-owned shared memory for single-reader Linux CPU streams."""

from __future__ import annotations

import os
import re
import stat
import uuid
from contextlib import suppress
from multiprocessing.shared_memory import SharedMemory
from typing import TypedDict

import torch

LEASE_BYTES = 16
EMPTY_LEASE = bytes(LEASE_BYTES)


class ShmStreamSlotInfo(TypedDict):
    slot_name: str
    lease_id: str
    size: int
    req_id: str


def retire_slot(slot: SharedMemory) -> None:
    slot.close()
    with suppress(FileNotFoundError):
        slot.unlink()


def acquire_slot(idle_slots: list[SharedMemory], size_bytes: int) -> SharedMemory:
    # note (Sh-Gao): Replacing an idle slot on a size change keeps the pool bounded by credits and never exposes a previous tensor's tail.
    slot_bytes = size_bytes + LEASE_BYTES
    for index, slot in enumerate(idle_slots):
        if slot.size == slot_bytes:
            return idle_slots.pop(index)
        else:
            pass
    if idle_slots:
        retire_slot(idle_slots.pop())
    else:
        pass
    slot = SharedMemory(name=f"omni_{uuid.uuid4().hex}", create=True, size=slot_bytes)
    # note (Sh-Gao): A sparse tmpfs mapping can SIGBUS on first write when other stages have exhausted the shared mount.
    try:
        with open(f"/dev/shm/{slot.name}", "r+b", buffering=0) as backing:
            os.posix_fallocate(backing.fileno(), 0, slot_bytes)
    except BaseException:
        retire_slot(slot)
        raise
    return slot


def read_slot(transfer: ShmStreamSlotInfo, dest_tensor: torch.Tensor) -> None:
    # note (Sh-Gao): Attaching with SharedMemory registers a second unlink owner in independently started Python 3.11 and 3.12 receivers.
    name = transfer["slot_name"]
    size = transfer["size"]
    lease = bytes.fromhex(transfer["lease_id"])
    if (
        not re.fullmatch(r"omni_[0-9a-f]{32}", name)
        or len(lease) != LEASE_BYTES
        or lease == EMPTY_LEASE
    ):
        raise ValueError("Invalid SHM stream slot")
    else:
        pass
    if not dest_tensor.is_contiguous() or size <= 0 or dest_tensor.nbytes < size:
        raise ValueError("Invalid SHM stream size")
    else:
        destination = dest_tensor.reshape(-1).view(torch.uint8)
    descriptor = os.open(
        f"/dev/shm/{name}", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    )
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode) or status.st_size != size + LEASE_BYTES:
            raise ValueError("SHM stream slot size mismatch")
        elif os.pread(descriptor, LEASE_BYTES, 0) != lease:
            raise RuntimeError("stale SHM stream reference")
        else:
            copied = 0
        while copied < size:
            count = os.preadv(
                descriptor, [destination[copied:size].numpy()], LEASE_BYTES + copied
            )
            if count == 0:
                raise RuntimeError("Incomplete SHM stream copy")
            else:
                copied += count
        if os.pread(descriptor, LEASE_BYTES, 0) != lease:
            raise RuntimeError("stale SHM stream reference after copy")
        else:
            pass
    finally:
        os.close(descriptor)
