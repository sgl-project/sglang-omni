# SPDX-License-Identifier: Apache-2.0
"""What an inter-stage stream edge holds while its consumer is behind, what records it, and what limits it."""

from __future__ import annotations

import asyncio
import queue
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

import sglang_omni.platforms as platforms
from sglang_omni.config.schema import ProcessConfig
from sglang_omni.pipeline.local_dispatch import LocalStageDispatcher
from sglang_omni.pipeline.stage.runtime import (
    _OUTBOX_DRAIN_BATCH_SIZE,
    BATCHED_STREAM_CHUNK_BYTES_LIMIT,
    Stage,
)
from sglang_omni.pipeline.stage.stream_queue import StreamItem, StreamQueue
from sglang_omni.proto import CompleteMessage
from sglang_omni.proto.messages import (
    DataAckMessage,
    DataReadyMessage,
    StreamChunkBatchMessage,
    StreamConsumedMessage,
)
from sglang_omni.relay.shm import ShmRelay
from sglang_omni.scheduling.message import (
    IncomingMessage,
    OutgoingMessage,
    put_messages,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.stream_backlog import StreamBacklogLimit
from sglang_omni.scheduling.streaming_simple_scheduler import StreamingSimpleScheduler
from tests.unit_test.fixtures.pipeline_fakes import FakeScheduler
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
        message: (
            DataReadyMessage
            | DataAckMessage
            | StreamChunkBatchMessage
            | StreamConsumedMessage
        ),
    ) -> None:
        await self.peers[target].handle_message(message)

    async def send_complete(self, message: CompleteMessage) -> None:
        self.completions.append(message)


class WaitingProducerScheduler(FakeScheduler):
    """A producer scheduler that accepts its stage's stream backlog limit."""

    stream_backlog_limit: StreamBacklogLimit | None = None

    def limit_stream_backlog(self, backlog_limit: StreamBacklogLimit) -> None:
        self.stream_backlog_limit = backlog_limit


def make_stream_pair(
    *, is_same_process: bool, max_unconsumed_chunks: int = 0
) -> tuple[Stage, Stage]:
    """A producer stage streaming to a consumer stage whose scheduler never runs.

    With a limit, the consumer's scheduler is the real streaming base, which the test steps by hand.
    """
    producer_plane = LoopbackControlPlane()
    consumer_plane = LoopbackControlPlane()
    dispatcher = LocalStageDispatcher()
    is_limited = max_unconsumed_chunks > 0
    producer = make_stage(
        name=PRODUCER_STAGE,
        endpoints={CONSUMER_STAGE: f"inproc://{CONSUMER_STAGE}"},
        control_plane=producer_plane,
        relay=ShmRelay(engine_id=PRODUCER_STAGE, credits=RELAY_CREDITS),
        scheduler=WaitingProducerScheduler(),
        stream_targets=[CONSUMER_STAGE],
        max_unconsumed_stream_chunks=(
            {CONSUMER_STAGE: max_unconsumed_chunks} if is_limited else None
        ),
        same_process_targets={CONSUMER_STAGE} if is_same_process else set(),
        local_dispatcher=dispatcher,
    )
    consumer = make_stage(
        name=CONSUMER_STAGE,
        endpoints={PRODUCER_STAGE: f"inproc://{PRODUCER_STAGE}"},
        control_plane=consumer_plane,
        relay=ShmRelay(engine_id=CONSUMER_STAGE),
        scheduler=StreamingSimpleScheduler(None) if is_limited else FakeScheduler(),
        stream_consumption_sources={PRODUCER_STAGE} if is_limited else None,
        local_dispatcher=dispatcher if is_same_process else None,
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
    producer: Stage,
    consumer: Stage,
    messages: list[OutgoingMessage],
    after_routing: Callable[[], None] | None = None,
) -> None:
    """Route the producer's messages, then let the consumer stage finish receiving them.

    The timeout turns a producer left waiting on the consumer into a failure. The hook runs once the producer has routed every message, before the consumer's unfinished receive work.
    """
    producer.active_requests.update(message.request_id for message in messages)
    put_messages(producer.scheduler.outbox, messages)
    producer.end_outbox_drain()
    async with asyncio.timeout(DELIVERY_TIMEOUT_S):
        await producer.drain_outbox_external()
        if after_routing is not None:
            after_routing()
        else:
            pass
        await asyncio.gather(*consumer.receive_tasks)
        await asyncio.gather(
            *(pending.task for pending in producer.comm.pending.values())
        )


async def take_stream_chunks(consumer: Stage, chunk_count: int) -> None:
    """Step the consumer's scheduler through its next chunks, then route what it reported."""
    for _ in range(chunk_count):
        consumer.scheduler.handle_message(
            consumer.scheduler.inbox.get_nowait(), asyncio.get_running_loop()
        )
    consumer.end_outbox_drain()
    async with asyncio.timeout(DELIVERY_TIMEOUT_S):
        await consumer.drain_outbox_external()


async def run_consumer_scheduler(consumer: Stage) -> list[OutgoingMessage]:
    """Run the consumer's scheduler loop over its inbox, route what it reported, and return those reports."""
    scheduler = consumer.scheduler
    scheduler_thread = threading.Thread(target=scheduler.start)
    scheduler_thread.start()
    async with asyncio.timeout(DELIVERY_TIMEOUT_S):
        while not scheduler.inbox.empty():
            await asyncio.sleep(0.005)
    scheduler.stop()
    scheduler_thread.join()
    reports = list(scheduler.outbox.queue)
    consumer.end_outbox_drain()
    async with asyncio.timeout(DELIVERY_TIMEOUT_S):
        await consumer.drain_outbox_external()
    return reports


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


@pytest.mark.parametrize(
    ("is_same_process", "chunk_bytes"),
    [(True, CHUNK_BYTES), (False, CHUNK_BYTES), (False, RELAY_CHUNK_BYTES)],
    ids=["local_object", "inline", "shm"],
)
def test_producer_stage_counts_chunks_until_the_consumer_scheduler_takes_them(
    monkeypatch: pytest.MonkeyPatch, is_same_process: bool, chunk_bytes: int
) -> None:
    """A chunk counts against the producer's limit from the moment it is routed until the consumer's scheduler takes it, on every transport."""
    monkeypatch.setattr(
        platforms.current_platform, "device_type", "cuda", raising=False
    )

    async def run() -> None:
        producer, consumer = make_stream_pair(
            is_same_process=is_same_process, max_unconsumed_chunks=4
        )
        backlog_limit = producer.stream_backlog_limit
        await deliver_stream(
            producer,
            consumer,
            stream_messages(["request-0", "request-1"], 3, chunk_bytes),
        )
        assert backlog_limit.unconsumed_chunks == {CONSUMER_STAGE: 6}
        assert backlog_limit.is_reached(0)

        await take_stream_chunks(consumer, 3)

        assert backlog_limit.unconsumed_chunks == {CONSUMER_STAGE: 3}
        assert not backlog_limit.is_reached(0)
        # The scheduler's own unrouted output counts too.
        assert backlog_limit.is_reached(1)

    asyncio.run(run())


def test_producer_stage_uncounts_an_ended_request() -> None:
    """An aborted request stops counting at once, also when the producer had finished it and the consumer drops its chunks unreported; a finished request counts until its chunks are taken; a late chunk or report of an aborted request changes nothing."""

    async def run() -> None:
        producer, consumer = make_stream_pair(
            is_same_process=True, max_unconsumed_chunks=4
        )
        backlog_limit = producer.stream_backlog_limit
        await deliver_stream(
            producer,
            consumer,
            stream_messages(
                ["request-aborted", "request-finished", "request-cancelled"],
                3,
                CHUNK_BYTES,
            ),
        )

        # The consumer has not seen this abort yet, so it still takes and reports the chunks.
        producer.on_abort("request-aborted")
        # A send scheduled before the abort numbers its chunk after it.
        producer.number_stream_chunk("request-aborted", CONSUMER_STAGE, None)
        producer.clear_request_state("request-finished")
        # The producer has finished this request when its client cancels, and the abort reaches both stages.
        producer.clear_request_state("request-cancelled")
        producer.on_abort("request-cancelled")
        consumer.on_abort("request-cancelled")

        assert backlog_limit.unconsumed_chunks == {CONSUMER_STAGE: 3}

        reports = await run_consumer_scheduler(consumer)

        assert sorted(report.request_id for report in reports) == (
            ["request-aborted"] * 3 + ["request-finished"] * 3
        )
        assert backlog_limit.unconsumed_chunks == {CONSUMER_STAGE: 0}
        assert backlog_limit.unconsumed_chunks_by_request == {CONSUMER_STAGE: {}}

    asyncio.run(run())


@pytest.mark.parametrize(
    ("is_same_process", "chunk_bytes", "is_completed_in_receive_lane"),
    [
        (True, CHUNK_BYTES, False),
        (False, CHUNK_BYTES, False),
        (False, RELAY_CHUNK_BYTES, False),
        (False, CHUNK_BYTES, True),
        (False, RELAY_CHUNK_BYTES, True),
    ],
    ids=["local_object", "inline", "shm", "inline_in_lane", "shm_in_lane"],
)
def test_producer_stage_uncounts_the_chunks_a_consumer_stage_drops(
    monkeypatch: pytest.MonkeyPatch,
    is_same_process: bool,
    chunk_bytes: int,
    is_completed_in_receive_lane: bool,
) -> None:
    """A consumer stage drops the chunks of a request it has completed before its scheduler sees them, on arrival or after they waited behind its receive work, and reports each as taken; left counted, they would hold the producer for good."""
    monkeypatch.setattr(
        platforms.current_platform, "device_type", "cuda", raising=False
    )

    async def run() -> None:
        producer, consumer = make_stream_pair(
            is_same_process=is_same_process, max_unconsumed_chunks=4
        )
        backlog_limit = producer.stream_backlog_limit
        lane_released = asyncio.Event()

        async def hold_receive_lane(predecessor: asyncio.Future[None] | None) -> None:
            await lane_released.wait()

        def complete_request() -> None:
            consumer.record_completed_request_id("request-completed")
            lane_released.set()

        if is_completed_in_receive_lane:
            consumer.schedule_lane_task(
                ("request-completed", PRODUCER_STAGE),
                "held receive lane",
                hold_receive_lane,
            )
        else:
            complete_request()
        await deliver_stream(
            producer,
            consumer,
            stream_messages(["request-completed", "request-running"], 3, chunk_bytes),
            after_routing=complete_request,
        )
        assert backlog_limit.unconsumed_chunks == {CONSUMER_STAGE: 6}

        await take_stream_chunks(consumer, 0)

        assert consumer.scheduler.inbox.qsize() == 3
        assert backlog_limit.unconsumed_chunks_by_request == {
            CONSUMER_STAGE: {"request-running": 3}
        }

    asyncio.run(run())


@pytest.mark.parametrize(
    "can_batch_stream_chunks", [False, True], ids=["one_at_a_time", "coalesced"]
)
def test_consumer_scheduler_reports_each_chunk_it_takes_once(
    can_batch_stream_chunks: bool,
) -> None:
    """Each chunk the consumer's scheduler takes is reported to its source once, also when coalesced chunks fall back to the one-chunk handler; a second report would release the producer early."""
    scheduler = StreamingSimpleScheduler(None)
    scheduler.can_batch_stream_chunks = can_batch_stream_chunks
    scheduler.stream_chunk_batch_max = 4
    scheduler.stream_consumption_sources = frozenset({PRODUCER_STAGE})
    chunk_count = 6
    for chunk_id in range(chunk_count):
        scheduler.inbox.put(
            IncomingMessage(
                request_id=f"request-{chunk_id % 2}",
                type="stream_chunk",
                data=StreamItem(
                    chunk_id=chunk_id, data=None, from_stage=PRODUCER_STAGE
                ),
            )
        )
    scheduler.inbox.put(
        IncomingMessage(
            request_id="request-0",
            type="stream_chunk",
            data=StreamItem(chunk_id=0, data=None, from_stage="unlimited_stage"),
        )
    )

    loop = asyncio.new_event_loop()
    try:
        while not scheduler.inbox.empty():
            scheduler.handle_message(scheduler.get_batch_message(), loop)
    finally:
        loop.close()

    reports = list(scheduler.outbox.queue)
    assert [report.type for report in reports] == ["stream_consumed"] * chunk_count
    assert {report.target for report in reports} == {PRODUCER_STAGE}
    assert sum(report.data for report in reports) == chunk_count


@pytest.mark.parametrize(
    "stage_arguments",
    [
        {"max_unconsumed_stream_chunks": {CONSUMER_STAGE: 4}},
        {"stream_consumption_sources": {PRODUCER_STAGE}},
    ],
    ids=["producer_cannot_wait", "consumer_cannot_report"],
)
def test_stage_refuses_a_stream_limit_its_scheduler_cannot_honour(
    stage_arguments: dict[str, dict[str, int] | set[str]],
) -> None:
    """A limit whose producer cannot wait, or whose consumer cannot report, fails at startup; started, it would stall the producer or bound nothing."""
    with pytest.raises(TypeError, match="scheduler"):
        make_stage(scheduler=FakeScheduler(), **stage_arguments)


def test_stage_refuses_a_stream_limit_under_overlap_scheduling() -> None:
    """The overlap loop never waits for stream consumers, so a limit on a stage that runs it fails at startup instead of bounding nothing."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.inbox = queue.Queue()
    scheduler.outbox = queue.Queue()
    scheduler.enable_overlap = True

    with pytest.raises(ValueError, match="overlap scheduling"):
        make_stage(
            scheduler=scheduler, max_unconsumed_stream_chunks={CONSUMER_STAGE: 4}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "is_same_process", [True, False], ids=["one_process", "two_processes"]
)
async def test_limited_producer_stage_waits_for_a_slow_consumer(
    tmp_path: Path, is_same_process: bool
) -> None:
    """With a limit, a consumer far slower than its producer still takes every chunk, and never has more waiting than the limit plus one step and one outbox drain batch."""
    concurrent_requests = 4
    chunks_per_request = 128
    max_unconsumed_chunks = 32

    report = await measure_stream_backlog(
        stream_backlog_pipeline(
            base_path=str(tmp_path),
            is_same_process=is_same_process,
            concurrent_requests=concurrent_requests,
            chunk_bytes=CHUNK_BYTES,
            chunks_per_request=chunks_per_request,
            step_interval_s=0.0,
            chunk_service_s=0.001,
            should_consumer_await_stream_end=False,
            max_unconsumed_chunks=max_unconsumed_chunks,
        ),
        concurrent_requests=concurrent_requests,
        timeout_s=60.0,
    )

    assert report["consumed_chunks"] == concurrent_requests * chunks_per_request
    assert report["peak_queued_chunks"] <= (
        max_unconsumed_chunks + concurrent_requests + _OUTBOX_DRAIN_BATCH_SIZE
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("replicated_stage", "requests_a_producer_awaits", "chunks_a_consumer_takes"),
    [(PRODUCER_STAGE, 2, 4 * 64), (CONSUMER_STAGE, 4, 2 * 64)],
    ids=["replicated_producer", "replicated_consumer"],
)
async def test_pipeline_with_a_stream_limit_serves_every_request_when_a_stage_is_replicated(
    tmp_path: Path,
    replicated_stage: str,
    requests_a_producer_awaits: int,
    chunks_a_consumer_takes: int,
) -> None:
    """A pipeline that ships a limit starts and serves every request with either stage replicated, where the limit is not applied; refused, the launch fails, and applied to a replicated producer, the limit is never released."""
    config = stream_backlog_pipeline(
        base_path=str(tmp_path),
        is_same_process=False,
        concurrent_requests=requests_a_producer_awaits,
        chunk_bytes=CHUNK_BYTES,
        chunks_per_request=64,
        step_interval_s=0.0,
        chunk_service_s=0.001,
        should_consumer_await_stream_end=False,
        max_unconsumed_chunks=8,
    )
    config = config.model_copy(
        update={"processes": {replicated_stage: ProcessConfig(num_replicas=2)}}
    )

    # Four requests are bound round robin, two to each replica.
    report = await measure_stream_backlog(config, concurrent_requests=4, timeout_s=60.0)

    assert report["consumed_chunks"] == chunks_a_consumer_takes
