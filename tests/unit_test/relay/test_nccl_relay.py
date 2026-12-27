# SPDX-License-Identifier: Apache-2.0
"""NCCL send admission tests without a GPU process group."""

import asyncio
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist

from sglang_omni.relay.base import CreditAllocator
from sglang_omni.relay.nccl import Connection, NcclRelay


def test_rejected_send_does_not_block_later_transfers() -> None:
    """A synchronous send error used to exhaust the only credit indefinitely."""
    relay = NcclRelay.__new__(NcclRelay)
    relay.engine_id = "sender"
    relay.device_id = 0
    relay.connection = Mock(spec=Connection)
    relay.connection.send_ranks = [1]
    relay.connection.group = Mock()
    relay.connection.get_agent_metadata.return_value = {
        "rank": 0,
        "engine_id": "sender",
    }
    relay.allocator = CreditAllocator(credits=1)
    tensor = torch.arange(4)
    completed_send = Mock()
    completed_send.is_completed.return_value = True

    async def run() -> None:
        with pytest.raises(RuntimeError, match="send rejected"):
            await relay.put_async(tensor)
        retry = asyncio.create_task(relay.put_async(tensor))
        await asyncio.sleep(0)
        assert retry.done()
        queued = asyncio.create_task(relay.put_async(tensor))
        await asyncio.sleep(0)
        assert not queued.done()
        await retry.result().wait_for_completion()
        await asyncio.sleep(0)
        assert queued.done()
        await queued.result().wait_for_completion()

    with patch.object(
        dist,
        "isend",
        side_effect=[RuntimeError("send rejected"), completed_send, completed_send],
    ):
        asyncio.run(run())
