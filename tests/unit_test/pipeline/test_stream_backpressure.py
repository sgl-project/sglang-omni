# SPDX-License-Identifier: Apache-2.0
"""What an inter-stage stream edge holds while its consumer is behind, and what records it."""

from __future__ import annotations

import asyncio
import queue
from collections import deque
from pathlib import Path

import pytest
import torch

import sglang_omni.platforms as platforms
from sglang_omni.pipeline.local_dispatch import LocalStageDispatcher
from sglang_omni.pipeline.stage.runtime import BATCHED_STREAM_CHUNK_BYTES_LIMIT, Stage
from sglang_omni.pipeline.stage.stream_queue import StreamQueue
from sglang_omni.proto import CompleteMessage
from sglang_omni.proto.messages import (
    DataAckMessage,
    DataReadyMessage,
    StreamChunkBatchMessage,
)
from sglang_omni.relay.shm import ShmRelay
from sglang_omni.scheduling.message import (
    IncomingMessage,
    OutgoingMessage,
    put_messages,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from tests.unit_test.fixtures.stream_backlog import (
    CONSUMER_STAGE,
    PRODUCER_STAGE,
    measure_stream_backlog,
    stream_backlog_pipeline,
)
from tests.unit_test.fixtures.trace_capture import capture_comm_trace, events_named
from tests.unit_test.pipeline.helpers import make_stage

CHUNK_BYTES = 1024
RELAY_CHUNK_BYTES = 2 * BATCHED_STREAM_CHUNK_BYTES_LIMIT
RELAY_CREDITS = 2
DELIVERY_TIMEOUT_S = 30.0


class LoopbackControlPlane:
    """Hands a stage-to-stage message to the peer stage, as the stage sockets do across processes."""

    recv_endpoint = "inproc://loopback"

    def __init__(self) -> None:
        self.peers: dict[str, Stage] = {}
        self.completions: list[CompleteMessage] = []

    async def start(self) -> None:
        pass

    def close(self) -> None:
        pass

    async def send_to_stage(
        self,
        target: str,
        endpoint: str,
        message: DataReadyMessage | DataAckMessage | StreamChunkBatchMessage,
    ) -> None:
        await self.peers[target].handle_message(message)

    async def send_complete(self, message: CompleteMessage) -> None:
        self.completions.append(message)


def make_stream_pair(*, is_same_process: bool) -> tuple[Stage, Stage]:
    """A producer stage streaming to a consumer stage whose scheduler never runs."""
    producer_plane = LoopbackControlPlane()
    consumer_plane = LoopbackControlPlane()
    dispatcher = LocalStageDispatcher()
    producer = make_stage(
        name=PRODUCER_STAGE,
        endpoints={CONSUMER_STAGE: f"inproc://{CONSUMER_STAGE}"},
        control_plane=producer_plane,
        relay=ShmRelay(engine_id=PRODUCER_STAGE, credits=RELAY_CREDITS),
        stream_targets=[CONSUMER_STAGE],
        same_process_targets={CONSUMER_STAGE} if is_same_process else set(),
        local_dispatcher=dispatcher,
    )
    consumer = make_stage(
        name=CONSUMER_STAGE,
        endpoints={PRODUCER_STAGE: f"inproc://{PRODUCER_STAGE}"},
        control_plane=consumer_plane,
        relay=ShmRelay(engine_id=CONSUMER_STAGE),
        can_accept_stream_before_payload=True,
    )
    consumer.stream_queue = StreamQueue()
    dispatcher.register_many([producer, consumer])
    producer_plane.peers[CONSUMER_STAGE] = consumer
    consumer_plane.peers[PRODUCER_STAGE] = producer
    return producer, consumer


def stream_messages(
    request_ids: list[str], chunks_per_request: int, chunk_bytes: int
) -> list[OutgoingMessage]:
    """One chunk per request each step, in the order a batched decode loop emits them."""
    return [
        OutgoingMessage(
            request_id=request_id,
            type="stream",
            data=torch.ones(chunk_bytes, dtype=torch.uint8),
            target=CONSUMER_STAGE,
        )
        for _ in range(chunks_per_request)
        for request_id in request_ids
    ]


async def deliver_stream(
    producer: Stage, consumer: Stage, messages: list[OutgoingMessage]
) -> None:
    """Route the producer's messages, then let the consumer stage finish receiving them.

    The timeout turns a producer left waiting on the consumer into a failure.
    """
    producer.active_requests.update(message.request_id for message in messages)
    put_messages(producer.scheduler.outbox, messages)
    producer.end_outbox_drain()
    async with asyncio.timeout(DELIVERY_TIMEOUT_S):
        await producer.drain_outbox_external()
        await asyncio.gather(*consumer.receive_tasks)
        await asyncio.gather(
            *(pending.task for pending in producer.comm.pending.values())
        )


def queued_chunk_bytes(inbox: queue.Queue[IncomingMessage]) -> int:
    return sum(message.data.data.nbytes for message in inbox.queue)


def unadmitted_omni_scheduler(inbox: queue.Queue[IncomingMessage]) -> OmniScheduler:
    """An OmniScheduler that has admitted no request, reading the given stage inbox."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.inbox = inbox
    scheduler.idle_wait_message = None
    scheduler.is_entry_rank = True
    scheduler.tp_size = 1
    scheduler.session_bridge = None
    scheduler.aborted_request_ids = set()
    scheduler.completed_request_ids = {}
    scheduler.result_queue = deque()
    scheduler.running_batch = None
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.async_pending = None
    scheduler.waiting_queue = []
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    return scheduler


@pytest.mark.parametrize(
    ("request_count", "chunks_per_request"), [(1, 64), (1, 256), (8, 64)]
)
def test_unadmitted_requests_keep_every_stream_chunk(
    request_count: int, chunks_per_request: int
) -> None:
    """A scheduler that has admitted none of the requests keeps all their chunks: held bytes are requests x chunks x chunk bytes, with no byte limit."""

    async def run() -> OmniScheduler:
        producer, consumer = make_stream_pair(is_same_process=True)
        scheduler = unadmitted_omni_scheduler(consumer.scheduler.inbox)
        request_ids = [f"request-{index}" for index in range(request_count)]
        await deliver_stream(
            producer,
            consumer,
            stream_messages(request_ids, chunks_per_request, CHUNK_BYTES),
        )
        assert scheduler.recv_requests() == []
        return scheduler

    scheduler = asyncio.run(run())

    ingress = scheduler.pending_stream_ingress
    assert scheduler.inbox.empty()
    assert [len(entry.chunks) for entry in ingress.values()] == (
        [chunks_per_request] * request_count
    )
    assert sum(
        chunk.data.nbytes for entry in ingress.values() for chunk in entry.chunks
    ) == (request_count * chunks_per_request * CHUNK_BYTES)


def test_relay_stream_chunks_are_acknowledged_before_the_scheduler_takes_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The consumer stage acknowledges a relayed chunk when it reads it, so a two-credit relay delivers every chunk to a scheduler that takes none."""
    monkeypatch.setattr(
        platforms.current_platform, "device_type", "cuda", raising=False
    )
    chunk_count = 16 * RELAY_CREDITS

    async def run() -> tuple[Stage, Stage]:
        producer, consumer = make_stream_pair(is_same_process=False)
        await deliver_stream(
            producer,
            consumer,
            stream_messages(["request-0"], chunk_count, RELAY_CHUNK_BYTES),
        )
        return producer, consumer

    with capture_comm_trace(monkeypatch) as events:
        producer, consumer = asyncio.run(run())

    assert {
        event["transport"] for event in events_named(events, "comm_stream_send")
    } == {"shm"}
    assert producer.scheduler.outbox.empty()
    assert producer.comm.pending == {}
    assert consumer.scheduler.inbox.qsize() == chunk_count
    assert queued_chunk_bytes(consumer.scheduler.inbox) == (
        chunk_count * RELAY_CHUNK_BYTES
    )


@pytest.mark.parametrize(
    ("is_same_process", "rows_kept_alive"),
    [(True, 8), (False, 1)],
    ids=["local_object", "inline"],
)
def test_storage_a_buffered_stream_chunk_keeps_alive(
    is_same_process: bool, rows_kept_alive: int
) -> None:
    """A chunk that is one row of a batched step keeps the whole step alive in the same process, and only its own bytes once it crosses a process."""
    step_rows = 8

    async def run() -> torch.Tensor:
        producer, consumer = make_stream_pair(is_same_process=is_same_process)
        step = torch.ones((step_rows, CHUNK_BYTES), dtype=torch.uint8)
        await deliver_stream(
            producer,
            consumer,
            [
                OutgoingMessage(
                    request_id=f"request-{row}",
                    type="stream",
                    data=step[row],
                    target=CONSUMER_STAGE,
                )
                for row in range(step_rows)
            ],
        )
        # The scheduler takes every row but the first, which stays buffered.
        return consumer.scheduler.inbox.get_nowait().data.data

    buffered_chunk = asyncio.run(run())

    assert buffered_chunk.nbytes == CHUNK_BYTES
    assert buffered_chunk.untyped_storage().nbytes() == rows_kept_alive * CHUNK_BYTES


@pytest.mark.parametrize(
    ("is_same_process", "traced_chunks"),
    [(True, 0), (False, 32)],
    ids=["local_object", "inline"],
)
def test_comm_trace_record_of_a_buffered_stream(
    monkeypatch: pytest.MonkeyPatch, is_same_process: bool, traced_chunks: int
) -> None:
    """The comm trace counts a cross-process chunk as sent and read while the consumer still holds it, and records no bytes for a same-process chunk."""
    chunk_count = 32

    async def run() -> Stage:
        producer, consumer = make_stream_pair(is_same_process=is_same_process)
        await deliver_stream(
            producer,
            consumer,
            stream_messages(["request-0"], chunk_count, CHUNK_BYTES),
        )
        return consumer

    with capture_comm_trace(monkeypatch) as events:
        consumer = asyncio.run(run())

    assert queued_chunk_bytes(consumer.scheduler.inbox) == chunk_count * CHUNK_BYTES
    for event_name in ("comm_stream_send", "comm_stream_read"):
        assert (
            sum(event["bytes"] for event in events_named(events, event_name))
            == traced_chunks * CHUNK_BYTES
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "is_same_process", [True, False], ids=["one_process", "two_processes"]
)
async def test_stalled_consumer_stage_is_sent_the_whole_stream(
    tmp_path: Path, is_same_process: bool
) -> None:
    """A consumer stage that takes nothing until every stream ends is still sent every chunk: nothing between the two schedulers makes the producer wait."""
    concurrent_requests = 4
    chunks_per_request = 128

    report = await measure_stream_backlog(
        stream_backlog_pipeline(
            base_path=str(tmp_path),
            is_same_process=is_same_process,
            concurrent_requests=concurrent_requests,
            chunk_bytes=CHUNK_BYTES,
            chunks_per_request=chunks_per_request,
            step_interval_s=0.0,
            chunk_service_s=0.0,
            should_consumer_await_stream_end=True,
        ),
        concurrent_requests=concurrent_requests,
        timeout_s=60.0,
    )

    assert report["peak_queued_chunks"] == concurrent_requests * chunks_per_request
    assert report["peak_queued_bytes"] == (
        concurrent_requests * chunks_per_request * CHUNK_BYTES
    )
