# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

from sglang_omni.comm.data_ref import TransportKind
from sglang_omni.comm.router import CommRouter
from sglang_omni.comm.stage_io import (
    read_payload,
    read_stream_chunk,
    write_payload,
    write_stream_chunk,
)
from sglang_omni.proto import StagePayload
from sglang_omni.relay.base import create_relay
from sglang_omni.relay.mooncake import (
    MOONCAKE_AVAILABLE,
    MOONCAKE_CLASSIC_AVAILABLE,
    MOONCAKE_TENT_AVAILABLE,
    MooncakeConfig,
    MooncakeRelay,
)


def test_mooncake_config_auto_detects_ib_devices_and_rocev2_gid() -> None:
    ib_devices = MooncakeConfig.detect_ib_devices()
    assert isinstance(ib_devices, str)
    cfg = MooncakeConfig.from_env()
    assert cfg.protocol in ("rdma", "tcp")
    if ib_devices:
        gid_idx = MooncakeConfig.detect_rocev2_gid_index(ib_devices)
        assert gid_idx is None or gid_idx >= 0


@pytest.mark.asyncio
async def test_mooncake_relay_tent_gpu_to_gpu_and_put_chunks() -> None:
    assert MOONCAKE_AVAILABLE
    assert MOONCAKE_TENT_AVAILABLE
    assert torch.cuda.device_count() >= 2

    sender = create_relay(
        "mooncake",
        engine_id="tent_sender_gpu0",
        slot_size_mb=16,
        credits=2,
        device="cuda:0",
        use_tent=True,
    )
    receiver = create_relay(
        "mooncake",
        engine_id="tent_receiver_gpu1",
        slot_size_mb=16,
        credits=2,
        device="cuda:1",
        use_tent=True,
    )
    assert isinstance(sender, MooncakeRelay)
    assert isinstance(receiver, MooncakeRelay)
    assert sender.use_tent is True
    assert receiver.use_tent is True
    assert sender.health()["backend"] == "tent"

    try:
        for idx in range(4):
            src = torch.arange(
                256 * 1024, dtype=torch.float32, device="cuda:0"
            ) + float(idx)
            dst = torch.zeros_like(src, device="cuda:1")

            put_op = await sender.put_async(src, request_id=f"req_{idx}")
            get_op = await receiver.get_async(
                put_op.metadata, dst, request_id=f"req_{idx}"
            )
            await get_op.wait_for_completion(timeout=10.0)
            await put_op.wait_for_completion(timeout=10.0)

            assert torch.equal(src.cpu(), dst.cpu())

        # Verify put_chunks_async (used by StageCommunicator multi-tensor packing)
        chunk_a = torch.arange(1024, dtype=torch.uint8, device="cuda:0")
        chunk_b = torch.arange(2048, dtype=torch.uint8, device="cuda:0")
        expected = torch.cat([chunk_a, chunk_b], dim=0)
        dst_chunks = torch.zeros(expected.numel(), dtype=torch.uint8, device="cuda:1")

        put_chunk_op = await sender.put_chunks_async(
            [chunk_a, chunk_b], request_id="chunks_0"
        )
        get_chunk_op = await receiver.get_async(
            put_chunk_op.metadata, dst_chunks, request_id="chunks_0"
        )
        await get_chunk_op.wait_for_completion(timeout=10.0)
        await put_chunk_op.wait_for_completion(timeout=10.0)

        assert torch.equal(expected.cpu(), dst_chunks.cpu())
    finally:
        sender.close()
        receiver.close()


@pytest.mark.asyncio
async def test_mooncake_relay_classic_backend_fallback() -> None:
    assert MOONCAKE_CLASSIC_AVAILABLE

    sender = create_relay(
        "mooncake",
        engine_id="classic_sender",
        slot_size_mb=8,
        credits=2,
        device="cuda:0",
        protocol="tcp",
        use_tent=False,
    )
    receiver = create_relay(
        "mooncake",
        engine_id="classic_receiver",
        slot_size_mb=8,
        credits=2,
        device="cuda:1",
        protocol="tcp",
        use_tent=False,
    )
    assert isinstance(sender, MooncakeRelay)
    assert sender.use_tent is False
    assert sender.health()["backend"] == "classic"

    try:
        for idx in range(3):
            src = torch.arange(
                64 * 1024, dtype=torch.float32, device="cuda:0"
            ) + float(idx)
            dst = torch.zeros_like(src, device="cuda:1")

            put_op = await sender.put_async(src, request_id=f"classic_{idx}")
            get_op = await receiver.get_async(
                put_op.metadata, dst, request_id=f"classic_{idx}"
            )
            await get_op.wait_for_completion(timeout=10.0)
            await put_op.wait_for_completion(timeout=10.0)

            assert torch.equal(src.cpu(), dst.cpu())
    finally:
        sender.close()
        receiver.close()


@pytest.mark.asyncio
async def test_comm_router_and_stage_io_over_mooncake_tent() -> None:
    assert MOONCAKE_TENT_AVAILABLE
    assert torch.cuda.device_count() >= 4

    sender_router = CommRouter(
        stage_name="thinker",
        gpu_id=0,
        same_process_targets=set(),
        gpu_stage_names={"talker"},
        remote_stage_names={"talker"},
        comm_config={
            "mooncake": {
                "slot_size_mb": 32,
                "credits": 2,
                "protocol": "rdma",
            }
        },
    )
    receiver_router = CommRouter(
        stage_name="talker",
        gpu_id=3,
        same_process_targets=set(),
        gpu_stage_names={"thinker"},
        remote_stage_names={"thinker"},
        comm_config={
            "mooncake": {
                "slot_size_mb": 32,
                "credits": 2,
                "protocol": "rdma",
            }
        },
    )

    assert sender_router.outbound("talker") is TransportKind.MOONCAKE
    assert receiver_router.inbound("thinker") is TransportKind.MOONCAKE

    sender_relay = sender_router.relay(TransportKind.MOONCAKE)
    receiver_relay = receiver_router.relay(TransportKind.MOONCAKE)
    assert isinstance(sender_relay, MooncakeRelay)
    assert isinstance(receiver_relay, MooncakeRelay)
    assert sender_relay.use_tent is True
    assert receiver_relay.use_tent is True

    try:
        hidden = torch.randn((16, 1024), dtype=torch.bfloat16, device="cuda:0")
        token_ids = torch.arange(16, dtype=torch.int64, device="cuda:0")
        payload = StagePayload(
            request_id="stage_req_0",
            request=None,
            data={
                "hidden_states": hidden,
                "token_ids": token_ids,
                "step": 7,
            },
        )

        data_ref, put_op = await write_payload(
            sender_relay,
            "stage_req_0",
            payload,
            transport=TransportKind.MOONCAKE,
            from_stage="thinker",
            to_stage="talker",
        )
        received_payload = await read_payload(
            receiver_relay,
            "stage_req_0",
            data_ref,
            local_device="cuda:3",
        )
        await put_op.wait_for_completion(timeout=10.0)

        assert received_payload.request_id == "stage_req_0"
        assert received_payload.data["step"] == 7
        recv_hidden = received_payload.data["hidden_states"]
        recv_tokens = received_payload.data["token_ids"]
        assert str(recv_hidden.device) == "cuda:3"
        assert str(recv_tokens.device) == "cuda:3"
        assert torch.equal(hidden.cpu(), recv_hidden.cpu())
        assert torch.equal(token_ids.cpu(), recv_tokens.cpu())

        # Verify stream chunk + metadata tensor over Mooncake TENT
        chunk_tensor = torch.randn((4, 512), dtype=torch.float32, device="cuda:0")
        meta_tensor = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device="cuda:0")
        stream_ref, pending_ops = await write_stream_chunk(
            sender_relay,
            request_id="stream_req_0",
            data=chunk_tensor,
            target_stage="talker",
            from_stage="thinker",
            chunk_id=0,
            metadata={"scale": meta_tensor, "tag": "audio_latents"},
            transport=TransportKind.MOONCAKE,
        )
        recv_chunk, recv_meta = await read_stream_chunk(
            receiver_relay,
            stream_ref,
            local_device="cuda:3",
        )
        for op in pending_ops:
            await op.wait_for_completion(timeout=10.0)

        assert str(recv_chunk.device) == "cuda:3"
        assert torch.equal(chunk_tensor.cpu(), recv_chunk.cpu())
        assert recv_meta is not None
        assert recv_meta["tag"] == "audio_latents"
        assert torch.equal(meta_tensor.cpu(), recv_meta["scale"].cpu())
    finally:
        sender_router.close()
        receiver_router.close()

