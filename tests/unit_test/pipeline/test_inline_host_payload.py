# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from typing import Any

import pytest
import torch

from sglang_omni.comm import stage_io
from sglang_omni.comm.data_ref import DataLayout, DataRef, TransportKind
from sglang_omni.comm.engine import CommEngine
from sglang_omni.comm.router import CommRouter
from sglang_omni.pipeline.control_plane import deserialize_message, serialize_message
from sglang_omni.proto import DataAckMessage, DataReadyMessage, StagePayload
from sglang_omni.relay.shm import ShmRelay
from tests.unit_test.fixtures.pipeline_fakes import (
    FakeScheduler,
    RecordingStageControlPlane,
    make_stage_payload,
)
from tests.unit_test.fixtures.trace_capture import capture_comm_trace, events_named
from tests.unit_test.pipeline.helpers import make_stage


def assert_structures_equal(actual: object, expected: object) -> None:
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert actual.device == expected.device
        assert torch.equal(actual, expected)
        return
    else:
        pass
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_structures_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_structures_equal(left, right)
    else:
        assert actual == expected


def complex_host_payload(request_id: str = "req-inline") -> StagePayload:
    backing = torch.arange(100, dtype=torch.float64)
    matrix = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    strided = torch.arange(30, dtype=torch.int32).reshape(5, 6)[:, 1::2]
    payload = make_stage_payload(
        request_id=request_id,
        data={
            "scalar_float": torch.tensor(3.25, dtype=torch.float32),
            "scalar_view": backing[7],
            "one_elem_view": backing[50:51],
            "empty_1d": torch.empty((0,), dtype=torch.float16),
            "empty_3d": torch.empty((2, 0, 3), dtype=torch.bfloat16),
            "transposed": matrix.T,
            "nested": [
                {"flags": (torch.tensor(True), None, "ok", 7)},
                (strided, {"bytes": b"\x00\x01\xff", "empty_list": []}),
            ],
        },
    )
    payload.request.params = {"temperature": 0.7, "max_tokens": 25}
    payload.request.metadata = {"session_id": "s-1"}
    return payload


def test_inline_host_payload_round_trip_matches_shm_across_edge_cases() -> None:
    async def run() -> None:
        relay = ShmRelay(engine_id="inline-rt", device="cpu")
        try:
            payload = complex_host_payload()
            inline_ref = stage_io.try_pack_inline_host_payload(
                payload.request_id,
                payload,
                from_stage="talker",
                to_stage="speech",
            )
            assert inline_ref is not None
            assert inline_ref.layout is DataLayout.INLINE_BYTES

            wire_msg = deserialize_message(
                serialize_message(
                    DataReadyMessage(
                        request_id=payload.request_id,
                        from_stage="talker",
                        to_stage="speech",
                        data_ref=inline_ref.to_dict(),
                    )
                )
            )
            assert isinstance(wire_msg, DataReadyMessage)
            assert stage_io.is_inline_host_payload_ref(wire_msg.data_ref)
            inline_restored = stage_io.deserialize_inline_host_payload(
                wire_msg.data_ref
            )

            # note (0xtoward): The SHM packing views every tensor as bytes, which a zero-dim tensor of a wider dtype refuses, so the SHM arm carries the payload without those.
            shm_payload = complex_host_payload()
            wide_scalar_keys = [
                key
                for key, value in shm_payload.data.items()
                if isinstance(value, torch.Tensor)
                and value.dim() == 0
                and value.element_size() > 1
            ]
            assert wide_scalar_keys == ["scalar_float", "scalar_view"]
            for key in wide_scalar_keys:
                del shm_payload.data[key]
            shm_ref, shm_op = await stage_io.write_payload(
                relay,
                shm_payload.request_id,
                shm_payload,
                transport=TransportKind.SHM,
                from_stage="talker",
                to_stage="speech",
            )
            shm_restored = await stage_io.read_payload(
                relay, shm_payload.request_id, shm_ref
            )
            shm_op.mark_receiver_done()
            await shm_op.wait_for_completion()

            assert inline_restored.request_id == shm_restored.request_id
            assert inline_restored.request.params == shm_restored.request.params
            assert inline_restored.request.metadata == shm_restored.request.metadata
            assert_structures_equal(
                {
                    key: value
                    for key, value in inline_restored.data.items()
                    if key not in wide_scalar_keys
                },
                shm_restored.data,
            )
            assert_structures_equal(inline_restored.data, payload.data)
        finally:
            relay.close()

    asyncio.run(run())


def test_receiver_skips_ack_and_sender_leaves_no_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "sglang_omni.pipeline.stage.runtime._emit_event",
        lambda **kwargs: recorded_events.append(kwargs),
    )

    async def run() -> None:
        sender_relay = ShmRelay(engine_id="sender-inline", device="cpu")
        receiver_relay = ShmRelay(engine_id="receiver-inline", device="cpu")
        sender_cp = RecordingStageControlPlane("inproc://sender")
        receiver_cp = RecordingStageControlPlane("inproc://receiver")
        receiver_sched = FakeScheduler()
        sender = make_stage(
            name="talker",
            get_next=lambda request_id, output: "speech",
            endpoints={"speech": "inproc://receiver"},
            relay=sender_relay,
            control_plane=sender_cp,
        )
        receiver = make_stage(
            name="speech",
            endpoints={"talker": "inproc://sender"},
            relay=receiver_relay,
            control_plane=receiver_cp,
            scheduler=receiver_sched,
        )
        try:
            payload = complex_host_payload("req-e2e")
            await sender.send_to_stage("req-e2e", "speech", payload)

            assert sender.comm.pending == {}
            assert len(sender_cp.sent_to_stage) == 1
            _, _, sent_msg = sender_cp.sent_to_stage[0]
            wire_msg = deserialize_message(serialize_message(sent_msg))
            assert isinstance(wire_msg, DataReadyMessage)
            assert stage_io.is_inline_host_payload_ref(wire_msg.data_ref)

            await receiver.on_data_ready(wire_msg)
            assert receiver_cp.sent_to_stage == []
            delivered = receiver_sched.inbox.get_nowait()
            assert delivered.type == "new_request"
            assert_structures_equal(delivered.data.data, payload.data)

            # Aborted requests discard inline payloads without relay IO or ACK.
            receiver.aborted.add("req-aborted")
            aborted_payload = complex_host_payload("req-aborted")
            await sender.send_to_stage("req-aborted", "speech", aborted_payload)
            _, _, aborted_msg = sender_cp.sent_to_stage[1]
            await receiver.on_data_ready(
                deserialize_message(serialize_message(aborted_msg))
            )
            assert receiver_cp.sent_to_stage == []
            assert receiver_sched.inbox.empty()
        finally:
            await sender.comm.close()
            await receiver.comm.close()
            sender_relay.close()
            receiver_relay.close()

    with capture_comm_trace(monkeypatch) as trace_events:
        asyncio.run(run())

    send_traces = events_named(trace_events, "comm_payload_send")
    assert len(send_traces) == 2
    assert all(item["transport"] == "shm_inline" for item in send_traces)
    assert all(item["write_ms"] >= 0.0 for item in send_traces)
    hop_events = [
        item for item in recorded_events if item["event_name"] == "stage_hop_sent"
    ]
    assert len(hop_events) == 2
    assert all(item["metadata"]["transport"] == "shm_inline" for item in hop_events)


def test_oversized_and_disabled_payloads_fall_back_to_shm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        sender_relay = ShmRelay(engine_id="sender-fallback", device="cpu")
        receiver_relay = ShmRelay(engine_id="receiver-fallback", device="cpu")
        control_plane = RecordingStageControlPlane()
        engine = CommEngine(
            CommRouter(
                stage_name="talker",
                gpu_id=None,
                same_process_targets=set(),
                gpu_stage_names=set(),
                injected_relay=sender_relay,
            )
        )
        try:
            # 1) Exceeding 64 KiB uses normal SHM + PendingTransfer + ACK.
            large_payload = make_stage_payload(
                request_id="req-large",
                data={"big": torch.ones(20_000, dtype=torch.float32)},
            )
            large_ref = await engine.send_payload(
                relay=sender_relay,
                control_plane=control_plane,
                request_id="req-large",
                payload=large_payload,
                transport=TransportKind.SHM,
                from_stage="talker",
                to_stage="speech",
                target_endpoint="inproc://speech",
            )
            assert large_ref.layout is DataLayout.PACKED_TENSORS
            assert large_ref.object_id in engine.pending
            restored_large = await stage_io.read_payload(
                receiver_relay, "req-large", large_ref
            )
            assert torch.equal(restored_large.data["big"], large_payload.data["big"])
            engine.ack_transfer(
                DataAckMessage(
                    request_id="req-large",
                    from_stage="speech",
                    to_stage="talker",
                    object_id=large_ref.object_id,
                )
            )
            await asyncio.sleep(0)
            assert large_ref.object_id not in engine.pending

            # 2) Env switch SGLANG_OMNI_INLINE_HOST_PAYLOAD=0 disables inline on small payloads.
            monkeypatch.setenv("SGLANG_OMNI_INLINE_HOST_PAYLOAD", "0")
            small_payload = make_stage_payload(
                request_id="req-disabled-env",
                data={"x": torch.ones(4, dtype=torch.int64)},
            )
            env_ref = await engine.send_payload(
                relay=sender_relay,
                control_plane=control_plane,
                request_id="req-disabled-env",
                payload=small_payload,
                transport=TransportKind.SHM,
                from_stage="talker",
                to_stage="speech",
                target_endpoint="inproc://speech",
            )
            assert env_ref.layout is DataLayout.PACKED_TENSORS
            await stage_io.read_payload(receiver_relay, "req-disabled-env", env_ref)
            engine.ack_transfer(
                DataAckMessage(
                    request_id="req-disabled-env",
                    from_stage="speech",
                    to_stage="talker",
                    object_id=env_ref.object_id,
                )
            )
            await asyncio.sleep(0)

            # 3) CommConfig inline_host_payload=False also disables inline when env is unset.
            monkeypatch.delenv("SGLANG_OMNI_INLINE_HOST_PAYLOAD", raising=False)
            cfg_engine = CommEngine(
                CommRouter(
                    stage_name="talker",
                    gpu_id=None,
                    same_process_targets=set(),
                    gpu_stage_names=set(),
                    comm_config={"inline_host_payload": False},
                    injected_relay=sender_relay,
                )
            )
            try:
                cfg_ref = await cfg_engine.send_payload(
                    relay=sender_relay,
                    control_plane=control_plane,
                    request_id="req-disabled-cfg",
                    payload=small_payload,
                    transport=TransportKind.SHM,
                    from_stage="talker",
                    to_stage="speech",
                    target_endpoint="inproc://speech",
                )
                assert cfg_ref.layout is DataLayout.PACKED_TENSORS
                await stage_io.read_payload(receiver_relay, "req-disabled-cfg", cfg_ref)
                cfg_engine.ack_transfer(
                    DataAckMessage(
                        request_id="req-disabled-cfg",
                        from_stage="speech",
                        to_stage="talker",
                        object_id=cfg_ref.object_id,
                    )
                )
                await asyncio.sleep(0)
            finally:
                await cfg_engine.close()
        finally:
            await engine.close()
            sender_relay.close()
            receiver_relay.close()

    asyncio.run(run())


def test_inline_payload_preserves_fifo_order_with_stream_chunk() -> None:
    async def run() -> None:
        sender_relay = ShmRelay(engine_id="sender-order", device="cpu")
        receiver_relay = ShmRelay(engine_id="receiver-order", device="cpu")
        first_entered = asyncio.Event()
        release_first = asyncio.Event()
        delivered_kinds: list[tuple[str, int | None]] = []
        delivered_refs: list[DataRef] = []

        class GatedControlPlane(RecordingStageControlPlane):
            async def send_to_stage(
                self, target: str, endpoint: str, msg: Any
            ) -> None:
                if not first_entered.is_set():
                    first_entered.set()
                    await release_first.wait()
                else:
                    pass
                await super().send_to_stage(target, endpoint, msg)
                ref = DataRef.from_dict(msg.data_ref)
                delivered_kinds.append((ref.layout.value, msg.chunk_id))
                delivered_refs.append(ref)

        control_plane = GatedControlPlane()
        engine = CommEngine(
            CommRouter(
                stage_name="thinker",
                gpu_id=None,
                same_process_targets=set(),
                gpu_stage_names=set(),
                injected_relay=sender_relay,
            )
        )
        try:
            stream_task = asyncio.create_task(
                engine.send_stream_chunk(
                    relay=sender_relay,
                    control_plane=control_plane,
                    request_id="req-order",
                    data=torch.tensor([1, 2, 3], dtype=torch.int32),
                    target_stage="talker",
                    target_endpoint="inproc://talker",
                    from_stage="thinker",
                    chunk_id=0,
                    metadata=None,
                    transport=TransportKind.SHM,
                )
            )
            await first_entered.wait()

            payload = make_stage_payload(
                request_id="req-order",
                data={"tokens": torch.tensor([4, 5], dtype=torch.int32)},
            )
            payload_task = asyncio.create_task(
                engine.send_payload(
                    relay=sender_relay,
                    control_plane=control_plane,
                    request_id="req-order",
                    payload=payload,
                    transport=TransportKind.SHM,
                    from_stage="thinker",
                    to_stage="talker",
                    target_endpoint="inproc://talker",
                )
            )
            await asyncio.sleep(0.01)
            assert delivered_kinds == []
            assert not payload_task.done()

            release_first.set()
            await stream_task
            payload_ref = await payload_task
            stream_ref = delivered_refs[0]
            assert payload_ref.layout is DataLayout.INLINE_BYTES
            assert delivered_kinds == [
                (DataLayout.RAW_TENSOR.value, 0),
                (DataLayout.INLINE_BYTES.value, None),
            ]

            await stage_io.read_stream_chunk(receiver_relay, stream_ref)
            receiver_relay.cleanup(stream_ref.object_id)
            engine.ack_transfer(
                DataAckMessage(
                    request_id="req-order",
                    from_stage="talker",
                    to_stage="thinker",
                    object_id=stream_ref.object_id,
                )
            )
            await asyncio.sleep(0)
            assert engine.pending == {}
        finally:
            await engine.close()
            sender_relay.close()
            receiver_relay.close()

    asyncio.run(run())


def test_inline_host_payload_max_kb_allows_hundred_kb_payload() -> None:
    from sglang_omni.config.manager import ConfigManager
    from sglang_omni.models.minicpm_o.native_config import MiniCPMODuplexPipelineConfig
    from sglang_omni.pipeline.runtime_config import build_comm_config

    manager = ConfigManager(MiniCPMODuplexPipelineConfig(model_path="unused"))
    parsed = manager.parse_extra_args(
        [
            "--perception.comm.inline_host_payload_max_kb",
            "256",
            "--thinker.comm.inline_host_payload_max_kb",
            "256",
            "--talker.comm.inline_host_payload_max_kb",
            "256",
            "--speech.comm.inline_host_payload_max_kb",
            "256",
        ]
    )
    merged = manager.merge_config(parsed)
    for stage_name in ("perception", "thinker", "talker", "speech"):
        comm_dict = build_comm_config(merged.stage_named(stage_name))
        assert comm_dict["inline_host_payload_max_kb"] == 256

    async def run() -> None:
        sender_relay = ShmRelay(engine_id="sender-256k", device="cpu")
        receiver_relay = ShmRelay(engine_id="receiver-256k", device="cpu")
        control_plane = RecordingStageControlPlane()
        medium_payload = make_stage_payload(
            request_id="req-100kb",
            data={"hidden": torch.arange(25_000, dtype=torch.float32)},
        )
        default_engine = CommEngine(
            CommRouter(
                stage_name="thinker",
                gpu_id=None,
                same_process_targets=set(),
                gpu_stage_names=set(),
                injected_relay=sender_relay,
            )
        )
        wide_engine = CommEngine(
            CommRouter(
                stage_name="thinker",
                gpu_id=None,
                same_process_targets=set(),
                gpu_stage_names=set(),
                comm_config=build_comm_config(merged.stage_named("thinker")),
                injected_relay=sender_relay,
            )
        )
        try:
            shm_ref = await default_engine.send_payload(
                relay=sender_relay,
                control_plane=control_plane,
                request_id="req-100kb-default",
                payload=medium_payload,
                transport=TransportKind.SHM,
                from_stage="thinker",
                to_stage="talker",
                target_endpoint="inproc://talker",
            )
            assert shm_ref.layout is DataLayout.PACKED_TENSORS
            await stage_io.read_payload(receiver_relay, "req-100kb-default", shm_ref)
            default_engine.ack_transfer(
                DataAckMessage(
                    request_id="req-100kb-default",
                    from_stage="talker",
                    to_stage="thinker",
                    object_id=shm_ref.object_id,
                )
            )
            await asyncio.sleep(0)

            inline_ref = await wide_engine.send_payload(
                relay=sender_relay,
                control_plane=control_plane,
                request_id="req-100kb-inline",
                payload=medium_payload,
                transport=TransportKind.SHM,
                from_stage="thinker",
                to_stage="talker",
                target_endpoint="inproc://talker",
            )
            assert inline_ref.layout is DataLayout.INLINE_BYTES
            assert wide_engine.pending == {}
            restored = stage_io.deserialize_inline_host_payload(inline_ref)
            assert torch.equal(restored.data["hidden"], medium_payload.data["hidden"])
        finally:
            await default_engine.close()
            await wide_engine.close()
            sender_relay.close()
            receiver_relay.close()

    asyncio.run(run())
