# SPDX-License-Identifier: Apache-2.0
"""Unit tests for host/device stream ingress byte accounting and bounded budgets."""

from __future__ import annotations

import asyncio
import queue
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang_omni.pipeline.stage.stream_queue import StreamItem, StreamQueue
from sglang_omni.scheduling.omni_scheduler import OmniScheduler, PendingStreamIngress
from sglang_omni.scheduling.stream_ingress_budget import (
    StreamIngressByteBudget,
    StreamPayloadBytes,
    measure_payload_bytes,
    measure_stream_item_bytes,
)


def make_stub_scheduler(
    *,
    max_host_bytes: int | None = None,
    max_device_bytes: int | None = None,
) -> OmniScheduler:
    scheduler = OmniScheduler.__new__(OmniScheduler)
    scheduler.completed_request_ids = {}
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.outbox = queue.Queue()
    scheduler.find_request_data = lambda request_id: None
    scheduler.should_recheck_deferred_request_on_stream_chunk = (
        lambda request_id, chunk: False
    )
    scheduler.set_pending_stream_byte_budget(
        max_host_bytes=max_host_bytes,
        max_device_bytes=max_device_bytes,
    )
    return scheduler


def test_measure_payload_bytes_deduplicates_shared_tensors_and_cycles() -> None:
    cpu_tensor = torch.zeros(1024, dtype=torch.float32)  # 4096 bytes
    alias_view = cpu_tensor.view(32, 32)
    raw_bytes = b"a" * 512
    array = np.zeros(128, dtype=np.int16)  # 256 bytes

    nested: dict[str, object] = {
        "tensor": cpu_tensor,
        "alias": alias_view,
        "raw": raw_bytes,
        "array": array,
        "meta": [1, 2, "ignored", None],
    }
    nested["self"] = nested

    measured = measure_payload_bytes(nested)
    assert measured.host_bytes == 4096 + 512 + 256
    assert measured.device_bytes == 0
    assert measured.total_bytes == 4864


def test_measure_stream_item_bytes_includes_metadata_payload() -> None:
    item = StreamItem(
        chunk_id=0,
        data=torch.zeros(64, dtype=torch.float16),  # 128 host bytes
        from_stage="thinker",
        metadata={"aux": bytearray(64)},
    )
    measured = measure_stream_item_bytes(item)
    assert measured == StreamPayloadBytes(host_bytes=192, device_bytes=0)


def test_stream_ingress_byte_budget_validation_and_watermarks() -> None:
    with pytest.raises(ValueError, match="max_host_bytes"):
        StreamIngressByteBudget(max_host_bytes=0)
    with pytest.raises(ValueError, match="max_device_bytes"):
        StreamIngressByteBudget(max_device_bytes=-1)

    budget = StreamIngressByteBudget(max_host_bytes=1000, max_device_bytes=500)
    assert budget.has_limit()
    assert not budget.is_over_budget()
    assert not budget.is_over_high_watermark(0.8)

    budget.record("r1", StreamPayloadBytes(host_bytes=800, device_bytes=100))
    assert budget.is_over_high_watermark(0.8)
    assert not budget.is_over_budget()

    budget.record("r2", StreamPayloadBytes(host_bytes=100, device_bytes=450))
    assert budget.is_over_budget()

    released = budget.release_request("r2", evicted=True)
    assert released == StreamPayloadBytes(host_bytes=100, device_bytes=450)
    assert not budget.is_over_budget()

    stats = budget.snapshot()
    assert stats.request_count == 1
    assert stats.chunk_count == 1
    assert stats.host_bytes == 800
    assert stats.device_bytes == 100
    assert stats.peak_host_bytes == 900
    assert stats.peak_device_bytes == 550
    assert stats.evicted_request_count == 1
    assert stats.evicted_bytes == 550


def test_stream_queue_tracks_bytes_on_put_get_and_close() -> None:
    async def run() -> None:
        sq = StreamQueue(max_host_bytes=1024)
        sq.open("r1")
        sq.open("r2")

        sq.put("r1", StreamItem(chunk_id=0, data=b"x" * 600, from_stage="ar"))
        sq.put("r2", StreamItem(chunk_id=0, data=b"y" * 600, from_stage="ar"))
        assert sq.is_over_budget()
        assert sq.stats().host_bytes == 1200
        assert sq.stats().chunk_count == 2

        got = await sq.get("r1")
        assert got is not None
        assert sq.stats().host_bytes == 600
        assert not sq.is_over_budget()

        # Closing r2 with an unconsumed chunk must release its accounted bytes.
        sq.close("r2")
        assert sq.stats().host_bytes == 0
        assert sq.stats().chunk_count == 0
        assert sq.stats().peak_host_bytes == 1200

    asyncio.run(run())


def test_omni_scheduler_evicts_oldest_pending_request_on_byte_budget() -> None:
    scheduler = make_stub_scheduler(max_host_bytes=1000)
    deferred_r1 = SimpleNamespace(prefetched_chunks=[StreamItem(0, b"z" * 16, "ar")])
    scheduler.deferred_request_payloads["r1"] = deferred_r1

    scheduler.on_stream_chunk("r1", StreamItem(0, b"a" * 600, "ar"))
    assert scheduler.pending_stream_ingress_stats().host_bytes == 600

    # Adding r2 pushes total to 1200 > 1000, evicting oldest request r1.
    scheduler.on_stream_chunk("r2", StreamItem(0, b"b" * 600, "ar"))
    assert "r1" not in scheduler.pending_stream_ingress
    assert "r1" not in scheduler.deferred_request_payloads
    assert deferred_r1.prefetched_chunks == []
    assert "r1" in scheduler.completed_request_ids
    assert "r2" in scheduler.pending_stream_ingress

    stats = scheduler.pending_stream_ingress_stats()
    assert stats.host_bytes == 600
    assert stats.evicted_request_count == 1
    assert stats.evicted_bytes == 600

    err_msg = scheduler.outbox.get_nowait()
    assert err_msg.request_id == "r1"
    assert err_msg.type == "error"
    assert isinstance(err_msg.data, RuntimeError)


def test_omni_scheduler_evicts_single_runaway_request_and_drops_followups() -> None:
    scheduler = make_stub_scheduler(max_host_bytes=1000)

    scheduler.on_stream_chunk("runaway", StreamItem(0, b"a" * 600, "ar"))
    scheduler.on_stream_chunk("runaway", StreamItem(1, b"a" * 600, "ar"))

    assert "runaway" not in scheduler.pending_stream_ingress
    assert "runaway" in scheduler.completed_request_ids
    assert scheduler.pending_stream_ingress_stats().host_bytes == 0
    assert scheduler.pending_stream_ingress_stats().evicted_request_count == 1

    err_msg = scheduler.outbox.get_nowait()
    assert err_msg.request_id == "runaway"
    assert err_msg.type == "error"

    # Follow-up chunks from the evicted runaway request must be ignored.
    scheduler.on_stream_chunk("runaway", StreamItem(2, b"a" * 600, "ar"))
    assert "runaway" not in scheduler.pending_stream_ingress
    assert scheduler.pending_stream_ingress_stats().host_bytes == 0


def test_omni_scheduler_drain_and_pop_release_accounted_bytes() -> None:
    scheduler = make_stub_scheduler(max_host_bytes=4096)
    scheduler.on_stream_chunk("r1", StreamItem(0, b"a" * 500, "ar"))
    scheduler.on_stream_chunk("r1", StreamItem(1, b"b" * 300, "ar"))
    assert scheduler.pending_stream_ingress_stats().host_bytes == 800

    ingress = scheduler.pending_stream_ingress["r1"]
    assert isinstance(ingress, PendingStreamIngress)
    drained = scheduler.drain_pending_stream_chunks("r1", ingress)
    assert len(drained) == 2
    assert ingress.chunks == []
    assert ingress.host_bytes == 0
    assert scheduler.pending_stream_ingress_stats().host_bytes == 0

    scheduler.on_stream_chunk("r1", StreamItem(2, b"c" * 200, "ar"))
    assert scheduler.pending_stream_ingress_stats().host_bytes == 200
    scheduler.pop_pending_stream_ingress("r1")
    assert scheduler.pending_stream_ingress_stats().host_bytes == 0


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_tensor_device_bytes_enforced_independently_of_host_bytes() -> None:
    device = torch.device("cuda", 0)
    # Each chunk holds 1 MiB of CUDA memory.
    chunk_bytes = 1024 * 1024
    scheduler = make_stub_scheduler(max_device_bytes=int(1.5 * chunk_bytes))

    t1 = torch.zeros(chunk_bytes // 4, dtype=torch.float32, device=device)
    t2 = torch.zeros(chunk_bytes // 4, dtype=torch.float32, device=device)
    scheduler.on_stream_chunk("r1", StreamItem(0, t1, "ar"))
    stats1 = scheduler.pending_stream_ingress_stats()
    assert stats1.device_bytes == chunk_bytes
    assert stats1.host_bytes == 0

    # Adding r2 pushes device bytes to 2 MiB > 1.5 MiB, evicting r1.
    scheduler.on_stream_chunk("r2", StreamItem(0, t2, "ar"))
    assert "r1" not in scheduler.pending_stream_ingress
    assert "r2" in scheduler.pending_stream_ingress
    stats2 = scheduler.pending_stream_ingress_stats()
    assert stats2.device_bytes == chunk_bytes
    assert stats2.peak_device_bytes == 2 * chunk_bytes
    assert stats2.evicted_request_count == 1
