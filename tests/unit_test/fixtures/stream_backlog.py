# SPDX-License-Identifier: Apache-2.0
"""A paced stream producer, a stream consumer that reports what its inbox held, and the two-stage pipeline joining them."""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time

import psutil
import torch
from typing_extensions import TypedDict

from sglang_omni.config.schema import (
    EndpointsConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.profiler import comm_trace
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.message import (
    IncomingMessage,
    OutgoingMessage,
    put_messages,
)
from sglang_omni.scheduling.stream_backlog import StreamBacklogLimit
from sglang_omni.scheduling.streaming_simple_scheduler import StreamingSimpleScheduler

PRODUCER_STAGE = "producer"
CONSUMER_STAGE = "consumer"
FIXTURE_MODULE = "tests.unit_test.fixtures.stream_backlog"
COMM_TRACE_PREFIX = "COMM_TRACE "
RESIDENT_SAMPLE_INTERVAL_CHUNKS = 64
IDLE_POLL_S = 0.05
PIPELINE_START_TIMEOUT_S = 60.0


class StreamBacklogReport(TypedDict):
    """What one run's consumer held, and how fast each side ran."""

    received_chunks: int
    consumed_chunks: int
    peak_queued_chunks: int
    peak_queued_bytes: int
    resident_growth_bytes: int
    service_seconds: float
    emit_seconds: float
    producer_peak_outbox_messages: int
    traced_read_chunks: int
    traced_read_bytes: int
    traced_read_transports: str


class CommTraceTally(logging.Handler):
    """Counts one comm trace event by transport."""

    def __init__(self, event_name: str) -> None:
        super().__init__(level=logging.INFO)
        self.event_name = event_name
        self.chunks_by_transport: dict[str, int] = {}
        self.traced_bytes = 0
        trace_logger = logging.getLogger("sglang_omni.comm_trace")
        trace_logger.addHandler(self)
        trace_logger.setLevel(logging.INFO)
        # The stage process prints what reaches its root logger: one line per chunk.
        trace_logger.propagate = False

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if not message.startswith(COMM_TRACE_PREFIX):
            return
        else:
            pass
        event = json.loads(message[len(COMM_TRACE_PREFIX) :])
        if event["event"] != self.event_name:
            return
        else:
            pass
        transport = event["transport"]
        self.chunks_by_transport[transport] = (
            self.chunks_by_transport.get(transport, 0) + 1
        )
        self.traced_bytes += int(event["bytes"])


class CountingStreamInbox(queue.Queue[IncomingMessage]):
    """Scheduler inbox that counts the stream chunks waiting in it."""

    def __init__(self, streams_to_await: int) -> None:
        super().__init__()
        self.count_lock = threading.Lock()
        self.process = psutil.Process()
        self.streams_to_await = streams_to_await
        self.ended_streams = 0
        self.all_streams_ended = threading.Event()
        if streams_to_await == 0:
            self.all_streams_ended.set()
        else:
            pass
        self.received_chunks = 0
        self.queued_chunks = 0
        self.queued_bytes = 0
        self.peak_queued_chunks = 0
        self.peak_queued_bytes = 0
        self.resident_bytes_at_first_chunk = 0
        self.peak_resident_bytes = 0

    def sample_resident_bytes(self) -> None:
        self.peak_resident_bytes = max(
            self.peak_resident_bytes, self.process.memory_info().rss
        )

    def put(
        self, item: IncomingMessage, block: bool = True, timeout: float | None = None
    ) -> None:
        with self.count_lock:
            if item.type == "stream_chunk":
                if self.received_chunks == 0:
                    self.resident_bytes_at_first_chunk = self.process.memory_info().rss
                else:
                    pass
                self.received_chunks += 1
                self.queued_chunks += 1
                self.queued_bytes += item.data.data.nbytes
                if self.queued_chunks > self.peak_queued_chunks:
                    self.peak_queued_chunks = self.queued_chunks
                    self.peak_queued_bytes = self.queued_bytes
                    if self.queued_chunks % RESIDENT_SAMPLE_INTERVAL_CHUNKS == 0:
                        self.sample_resident_bytes()
                    else:
                        pass
                else:
                    pass
            elif item.type == "stream_done":
                self.ended_streams += 1
                if self.ended_streams >= self.streams_to_await:
                    self.sample_resident_bytes()
                    self.all_streams_ended.set()
                else:
                    pass
            else:
                pass
        super().put(item, block, timeout)

    def get(self, block: bool = True, timeout: float | None = None) -> IncomingMessage:
        item = super().get(block, timeout)
        if item.type == "stream_chunk":
            with self.count_lock:
                self.queued_chunks -= 1
                self.queued_bytes -= item.data.data.nbytes
        else:
            pass
        return item


class ReportingStreamConsumer(StreamingSimpleScheduler):
    """Serves one stream chunk per service interval and returns what its inbox held."""

    def __init__(self, *, chunk_service_s: float, streams_to_await: int) -> None:
        super().__init__(None)
        self.inbox = CountingStreamInbox(streams_to_await)
        self.chunk_service_s = chunk_service_s
        self.consumed_chunks = 0
        self.service_seconds = 0.0
        self.is_stop_requested = False
        self.read_tally = (
            CommTraceTally("comm_stream_read") if comm_trace.enabled() else None
        )

    def is_streaming_payload(self, payload: StagePayload) -> bool:
        return True

    def start(self) -> None:
        self.inbox.all_streams_ended.wait()
        if self.is_stop_requested:
            return
        else:
            pass
        super().start()

    def stop(self) -> None:
        self.is_stop_requested = True
        self.inbox.all_streams_ended.set()
        super().stop()

    def on_stream_chunk(
        self, request_id: str, item: StreamItem
    ) -> list[OutgoingMessage]:
        service_started_s = time.perf_counter()
        if self.chunk_service_s > 0:
            time.sleep(self.chunk_service_s)
        else:
            pass
        self.consumed_chunks += 1
        self.service_seconds += time.perf_counter() - service_started_s
        return []

    def on_stream_done(self, request_id: str) -> list[OutgoingMessage]:
        payload = self.stream_payloads[request_id]
        inbox = self.inbox
        tally = self.read_tally
        report = StreamBacklogReport(
            received_chunks=inbox.received_chunks,
            consumed_chunks=self.consumed_chunks,
            peak_queued_chunks=inbox.peak_queued_chunks,
            peak_queued_bytes=inbox.peak_queued_bytes,
            resident_growth_bytes=(
                inbox.peak_resident_bytes - inbox.resident_bytes_at_first_chunk
            ),
            service_seconds=self.service_seconds,
            emit_seconds=payload.data["emit_seconds"],
            producer_peak_outbox_messages=payload.data["peak_outbox_messages"],
            traced_read_chunks=(
                0 if tally is None else sum(tally.chunks_by_transport.values())
            ),
            traced_read_bytes=0 if tally is None else tally.traced_bytes,
            traced_read_transports=(
                "" if tally is None else ",".join(sorted(tally.chunks_by_transport))
            ),
        )
        return [
            OutgoingMessage(
                request_id=request_id,
                type="result",
                data=StagePayload(
                    request_id=request_id, request=payload.request, data=dict(report)
                ),
            )
        ]


class PacedStreamProducer:
    """Emits one stream chunk per running request each step, as a batched decode loop does.

    It starts no step while its stage's stream target holds its limit of unconsumed chunks.
    """

    stream_backlog_limit: StreamBacklogLimit | None = None

    def __init__(
        self,
        *,
        chunk_bytes: int,
        chunks_per_request: int,
        step_interval_s: float,
        requests_to_await: int,
        is_step_storage_shared: bool,
    ) -> None:
        self.inbox: queue.Queue[IncomingMessage] = queue.Queue()
        self.outbox: queue.Queue[OutgoingMessage] = queue.Queue()
        self.chunk_bytes = chunk_bytes
        self.chunks_per_request = chunks_per_request
        self.step_interval_s = step_interval_s
        self.requests_to_await = requests_to_await
        self.is_step_storage_shared = is_step_storage_shared
        self.is_running = False
        self.is_emitting = False
        self.payloads: dict[str, StagePayload] = {}
        self.remaining_chunks: dict[str, int] = {}
        self.emit_started_s = 0.0
        self.peak_outbox_messages = 0

    def limit_stream_backlog(self, backlog_limit: StreamBacklogLimit) -> None:
        self.stream_backlog_limit = backlog_limit

    def warm_up_serving_thread(self) -> None:
        pass

    def start(self) -> None:
        self.is_running = True
        while self.is_running:
            self.admit_requests()
            backlog_limit = self.stream_backlog_limit
            if not self.is_emitting:
                continue
            elif backlog_limit is not None and backlog_limit.is_reached(
                self.outbox.qsize()
            ):
                backlog_limit.wait_for_consumption(IDLE_POLL_S)
                continue
            else:
                pass
            step_started_s = time.perf_counter()
            self.emit_step()
            remaining_s = self.step_interval_s - (time.perf_counter() - step_started_s)
            if remaining_s > 0:
                time.sleep(remaining_s)
            else:
                pass

    def stop(self) -> None:
        self.is_running = False

    def abort(self, request_id: str) -> None:
        self.payloads.pop(request_id, None)
        self.remaining_chunks.pop(request_id, None)

    def admit_requests(self) -> None:
        while True:
            try:
                if self.is_emitting:
                    message = self.inbox.get_nowait()
                else:
                    message = self.inbox.get(timeout=IDLE_POLL_S)
            except queue.Empty:
                break
            if message.type == "new_request":
                self.payloads[message.request_id] = message.data
                self.remaining_chunks[message.request_id] = self.chunks_per_request
            else:
                pass
            if (
                not self.is_emitting
                and len(self.remaining_chunks) >= self.requests_to_await
            ):
                self.is_emitting = True
                self.emit_started_s = time.perf_counter()
            else:
                pass

    def emit_step(self) -> None:
        request_ids = list(self.remaining_chunks)
        if self.is_step_storage_shared:
            # One allocation per step, a row per request: what a batched forward returns.
            chunks = list(
                torch.ones(
                    (len(request_ids), self.chunk_bytes), dtype=torch.uint8
                ).unbind(0)
            )
        else:
            chunks = [
                torch.ones(self.chunk_bytes, dtype=torch.uint8) for _ in request_ids
            ]
        messages = [
            OutgoingMessage(
                request_id=request_id, type="stream", data=chunk, target=CONSUMER_STAGE
            )
            for request_id, chunk in zip(request_ids, chunks, strict=True)
        ]
        self.peak_outbox_messages = max(
            self.peak_outbox_messages, self.outbox.qsize() + len(messages)
        )
        for request_id in request_ids:
            self.remaining_chunks[request_id] -= 1
            if self.remaining_chunks[request_id] == 0:
                self.remaining_chunks.pop(request_id)
                payload = self.payloads.pop(request_id)
                messages.append(
                    OutgoingMessage(
                        request_id=request_id,
                        type="result",
                        data=StagePayload(
                            request_id=request_id,
                            request=payload.request,
                            data={
                                "emit_seconds": (
                                    time.perf_counter() - self.emit_started_s
                                ),
                                "peak_outbox_messages": self.peak_outbox_messages,
                            },
                        ),
                    )
                )
            else:
                pass
        put_messages(self.outbox, messages)
        if not self.remaining_chunks:
            self.is_emitting = False
        else:
            pass


def stream_backlog_pipeline(
    *,
    base_path: str,
    is_same_process: bool,
    concurrent_requests: int,
    chunk_bytes: int,
    chunks_per_request: int,
    step_interval_s: float,
    chunk_service_s: float,
    should_consumer_await_stream_end: bool,
    is_step_storage_shared: bool = False,
    max_unconsumed_chunks: int = 0,
) -> PipelineConfig:
    """A producer stage streaming to a consumer stage, in one process or two."""
    return PipelineConfig(
        model_path="model",
        entry_stage=PRODUCER_STAGE,
        stages=[
            StageConfig(
                name=PRODUCER_STAGE,
                process="pair" if is_same_process else PRODUCER_STAGE,
                factory_path=f"{FIXTURE_MODULE}.PacedStreamProducer",
                factory=FactoryArgs(
                    chunk_bytes=chunk_bytes,
                    chunks_per_request=chunks_per_request,
                    step_interval_s=step_interval_s,
                    requests_to_await=concurrent_requests,
                    is_step_storage_shared=is_step_storage_shared,
                ),
                next=CONSUMER_STAGE,
                stream_to=[CONSUMER_STAGE],
                max_unconsumed_stream_chunks={CONSUMER_STAGE: max_unconsumed_chunks},
            ),
            StageConfig(
                name=CONSUMER_STAGE,
                process="pair" if is_same_process else CONSUMER_STAGE,
                factory_path=f"{FIXTURE_MODULE}.ReportingStreamConsumer",
                factory=FactoryArgs(
                    chunk_service_s=chunk_service_s,
                    streams_to_await=(
                        concurrent_requests if should_consumer_await_stream_end else 0
                    ),
                ),
                terminal=True,
                can_accept_stream_before_payload=True,
            ),
        ],
        endpoints=EndpointsConfig(base_path=base_path),
    )


async def measure_stream_backlog(
    config: PipelineConfig, *, concurrent_requests: int, timeout_s: float
) -> StreamBacklogReport:
    """Run the requests through real stage processes; return the consumer's last report."""
    runner = MultiProcessPipelineRunner(config)
    await runner.start(timeout=PIPELINE_START_TIMEOUT_S)
    try:
        reports = await asyncio.wait_for(
            asyncio.gather(
                *(
                    runner.coordinator.submit(f"request-{index}", "")
                    for index in range(concurrent_requests)
                )
            ),
            timeout=timeout_s,
        )
    finally:
        await runner.stop()
    # Each report is the consumer's counters when that request ended, so the one with the most consumed chunks is the last.
    return max(reports, key=lambda report: report["consumed_chunks"])
