# SPDX-License-Identifier: Apache-2.0
"""A stage's small CPU results for one remote target travel in one message."""

from __future__ import annotations

import asyncio
import pickle

import torch

from sglang_omni.pipeline.control_plane import (
    CoordinatorControlPlane,
    StageControlPlane,
    deserialize_message,
    serialize_message,
)
from sglang_omni.pipeline.stage.runtime import BATCHED_PAYLOAD_BYTES_LIMIT
from sglang_omni.proto.messages import (
    CompleteMessage,
    DataReadyMessage,
    MessageBatchMessage,
    PayloadBatchMessage,
    StreamMessage,
)
from tests.unit_test.fixtures.pipeline_fakes import (
    FakeScheduler,
    make_result_message,
    make_stage_payload,
)
from tests.unit_test.pipeline.helpers import make_stage


class RecordingSocket:
    def __init__(self, received=()):
        self.sent = []
        self.received = list(received)

    async def send(self, msg, on_submitted=None):
        self.sent.append(msg)
        if on_submitted is not None:
            on_submitted()
        else:
            pass

    async def recv(self):
        return self.received.pop(0)


def drain(results) -> list:
    control_plane = StageControlPlane(
        "encode", "inproc://encode", "inproc://coordinator", "inproc://abort"
    )
    control_plane.coordinator_socket = RecordingSocket()
    lm_socket = RecordingSocket()
    control_plane.next_stage_sockets["inproc://lm"] = lm_socket
    scheduler = FakeScheduler()
    stage_obj = make_stage(
        name="encode",
        get_next=lambda request_id, output: "lm",
        endpoints={"lm": "inproc://lm"},
        scheduler=scheduler,
        control_plane=control_plane,
    )

    async def run() -> None:
        for message in results:
            stage_obj.active_requests.add(message.request_id)
            scheduler.outbox.put(message)
        stage_obj.end_outbox_drain()
        await stage_obj.drain_outbox()

    asyncio.run(run())
    return lm_socket.sent


def small(request_id: str, value: int):
    return make_result_message(request_id, data={"codes": torch.full((1, 8), value)})


def large(request_id: str):
    return make_result_message(
        request_id,
        data={"embeddings": torch.zeros(BATCHED_PAYLOAD_BYTES_LIMIT // 4 + 1)},
    )


def test_small_cpu_results_for_one_target_share_one_message():
    sent = drain([small(f"req-{i}", i) for i in range(3)])
    assert len(sent) == 1
    batch = deserialize_message(serialize_message(sent[0]))
    assert batch.request_ids == ["req-0", "req-1", "req-2"]
    payloads = [pickle.loads(payload) for payload in batch.payloads]
    assert [int(payload.data["codes"][0, 0]) for payload in payloads] == [0, 1, 2]


def test_a_large_result_takes_the_relay_after_the_held_ones():
    sent = drain([small("req-0", 0), large("req-big"), small("req-2", 2)])
    assert [type(msg) for msg in sent] == [
        PayloadBatchMessage,
        DataReadyMessage,
        PayloadBatchMessage,
    ]
    assert [sent[0].request_ids, sent[1].request_id, sent[2].request_ids] == [
        ["req-0"],
        "req-big",
        ["req-2"],
    ]


def test_a_received_batch_reaches_the_scheduler_as_one_request_each_in_order():
    scheduler = FakeScheduler()
    stage_obj = make_stage(name="lm", scheduler=scheduler)
    (batch,) = drain([small(f"req-{i}", i) for i in range(3)])

    async def run() -> None:
        await stage_obj.handle_message(batch)
        await asyncio.gather(*list(stage_obj.receive_tasks))

    asyncio.run(run())
    received = []
    while not scheduler.inbox.empty():
        received.append(scheduler.inbox.get_nowait())
    assert [message.request_id for message in received] == ["req-0", "req-1", "req-2"]
    assert all(message.type == "new_request" for message in received)
    assert int(received[2].data.data["codes"][0, 0]) == 2


def test_a_payload_that_fails_to_unpickle_fails_only_its_request():
    scheduler = FakeScheduler()
    stage_obj = make_stage(name="lm", scheduler=scheduler)
    batch = PayloadBatchMessage(
        from_stage="encode",
        to_stage="lm",
        request_ids=["req-bad", "req-good"],
        payloads=[
            b"not a pickle",
            pickle.dumps(make_stage_payload(request_id="req-good")),
        ],
        replica_bindings={},
    )

    async def run() -> None:
        await stage_obj.handle_message(batch)
        await asyncio.gather(*list(stage_obj.receive_tasks))

    asyncio.run(run())
    assert scheduler.inbox.get_nowait().request_id == "req-good"
    assert scheduler.inbox.empty()
    assert [
        (msg.request_id, msg.success) for msg in stage_obj.control_plane.completions
    ] == [("req-bad", False)]


def test_held_completions_and_streams_reach_the_coordinator_in_one_message():
    stage_plane = StageControlPlane(
        "code2wav", "inproc://a", "inproc://b", "inproc://c"
    )
    stage_plane.coordinator_socket = RecordingSocket()
    submitted = []
    events = [
        StreamMessage(request_id="u1", from_stage="code2wav", chunk={"pcm": b"\0\1"}),
        CompleteMessage(request_id="u1", from_stage="code2wav", success=True),
        CompleteMessage(request_id="u2", from_stage="code2wav", success=True),
    ]

    async def send() -> None:
        stage_plane.hold_messages()
        await stage_plane.send_stream(events[0])
        await stage_plane.send_complete(
            events[1], on_submitted=lambda: submitted.append("u1")
        )
        await stage_plane.send_complete(events[2])
        assert stage_plane.coordinator_socket.sent == []
        await stage_plane.flush_messages()
        await stage_plane.send_complete(events[2])

    asyncio.run(send())
    batch, alone = stage_plane.coordinator_socket.sent
    assert isinstance(batch, MessageBatchMessage) and len(batch.messages) == 3
    assert submitted == ["u1"] and alone is events[2]

    coordinator_plane = CoordinatorControlPlane("inproc://d", "inproc://e")
    coordinator_plane.completion_socket = RecordingSocket(
        [deserialize_message(serialize_message(batch)), alone]
    )

    async def receive() -> list:
        return [await coordinator_plane.recv_event() for _ in range(4)]

    received = asyncio.run(receive())
    assert [type(msg).__name__ for msg in received] == [
        "StreamMessage",
        "CompleteMessage",
        "CompleteMessage",
        "CompleteMessage",
    ]
    assert received[0].chunk == {"pcm": b"\0\1"}
    assert [msg.request_id for msg in received] == ["u1", "u1", "u2", "u2"]
