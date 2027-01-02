# SPDX-License-Identifier: Apache-2.0
"""Symmetric TP2 handoff at the Stage, CommEngine and scheduler boundaries."""

from __future__ import annotations

import asyncio
import os
import queue
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from sglang.srt.runtime_context import get_context

from sglang_omni.comm.data_ref import TransportKind
from sglang_omni.comm.kv_transfer import KVBufferRegion, KVPool
from sglang_omni.platforms import current_platform
from sglang_omni.proto import DataAckMessage
from sglang_omni.relay.cuda_ipc import CudaIpcRelay
from sglang_omni.scheduling.pd_scheduler import OmniDecodeScheduler, validate_pd_runtime
from sglang_omni.scheduling.pd_tp import DecodeBarrier, validate_pair
from sglang_omni.scheduling.pd_utils import DecodeKVReceiver
from sglang_omni.utils.connection import find_available_port
from tests.unit_test.pipeline.helpers import make_stage
from tests.unit_test.pipeline.test_kv_transfer import PagedRelay
from tests.unit_test.pipeline.test_pd_lifecycle import (
    bind_real_kv_pools,
    bind_request_lists,
    configure_prebuilt_decode,
    decode_scheduler,
)
from tests.unit_test.pipeline.test_pd_lifecycle import (
    kv_release_server_args as kv_release_server_args,
)
from tests.unit_test.pipeline.test_pd_lifecycle import (
    prefill_handoff_batch,
    prefill_scheduler_for_handoff,
)
from tests.unit_test.pipeline.test_pd_utils import make_continuation, make_message


def decoder(rank: int) -> OmniDecodeScheduler:
    scheduler = decode_scheduler()
    bind_real_kv_pools(scheduler)
    scheduler.tp_rank = rank
    scheduler.tp_size = 2
    scheduler.is_entry_rank = rank == 0
    scheduler.pd_stage_name = "decode"
    scheduler.pd_tp_partner = "prefill"
    scheduler.pd_copied = {}
    scheduler.pd_prepared = {}
    scheduler.pd_barrier = DecodeBarrier("decode", "prefill", rank)
    scheduler.pd_barrier.timeout_seconds = 60
    scheduler.pd_receiver = DecodeKVReceiver(
        pool_id="decode:kv",
        allocator=scheduler.token_to_kv_pool_allocator,
        admissions=scheduler.pd_admissions,
        resume_schema="test-v1",
        lifecycle_lock=scheduler.pd_lifecycle_lock,
        barrier=scheduler.pd_barrier,
    )
    return scheduler


def reserve(scheduler, request_id="a", generation=3, token=42):
    rank = scheduler.tp_rank
    handoff = f"batch-{request_id}-{generation}"
    transfer_id = f"{handoff}:{rank}"
    continuation = make_continuation()
    continuation = replace(
        continuation,
        request_id=request_id,
        transfer_id=transfer_id,
        output_ids=[token],
        stage_payload={**continuation.stage_payload, "request_id": request_id},
    )
    message = replace(
        make_message(
            transfer_id=transfer_id,
            pd_handoff=handoff,
            pd_rank=rank,
            generation=generation,
            replica_bindings={"post": 1},
            decode_continuation=continuation.encode(),
        ),
        request_id=request_id,
    )
    return message, scheduler.pd_receiver.reserve(message)


def tick(pair):
    snapshots = [
        deepcopy(
            s.pd_barrier.snapshot(
                s.req_to_token_pool.available_size(),
                s.token_to_kv_pool_allocator.available_size(),
                s.aborted_request_ids,
            )
        )
        for s in pair
    ]
    for scheduler in pair:
        with patch.object(
            scheduler, "tp_all_gather_objects", return_value=snapshots
        ) as exchange:
            scheduler.synchronize_decode()
            exchange.assert_called_once()


def test_out_of_order_shards_use_one_decision_per_tick():
    pair = [decoder(rank) for rank in range(2)]
    for rank, scheduler in enumerate(pair):
        for request_id in ("a", "b") if rank == 0 else ("b", "a"):
            scheduler.pd_receiver.commit(*reserve(scheduler, request_id))
    tick(pair)
    for scheduler in pair:
        assert not scheduler.waiting_queue and scheduler.pd_holds_kv()
    tick(pair)
    tick(pair)
    for scheduler in pair:
        assert [request.rid for request in scheduler.waiting_queue] == ["a", "b"]
        assert [scheduler.outbox.get_nowait().metadata for _ in range(2)] == [
            {"generation": 3, "replica_bindings": {"post": 1}}
        ] * 2
        assert scheduler.outbox.empty() and not scheduler.pd_holds_kv()
        with pytest.raises(ValueError, match="stale"):
            reserve(scheduler, "a", generation=2)


def test_delayed_shard_does_not_block_another_request():
    pair = [decoder(rank) for rank in range(2)]
    first = [reserve(scheduler) for scheduler in pair]
    pair[0].pd_receiver.commit(*first[0])
    for scheduler in pair:
        scheduler.pd_receiver.commit(*reserve(scheduler, "b"))
    tick(pair)
    tick(pair)
    for scheduler in pair:
        assert [request.rid for request in scheduler.waiting_queue] == ["b"]
    pair[1].pd_receiver.commit(*first[1])
    tick(pair)
    tick(pair)
    for scheduler in pair:
        assert [request.rid for request in scheduler.waiting_queue] == ["b", "a"]


@pytest.mark.usefixtures("kv_release_server_args")
@pytest.mark.parametrize(
    "reason",
    ["timeout", "cancel", "copy", "restore", "identity", "generation", "late_cancel"],
)
def test_terminal_failure_never_admits_half_a_request(reason):
    pair = [decoder(rank) for rank in range(2)]
    first = reserve(pair[0])
    pair[0].pd_receiver.commit(*first)
    with pytest.raises(RuntimeError):
        pair[0].pd_receiver.commit(*first)
    pair[0].pd_receiver.abort(*first, RuntimeError("duplicate abort"))
    if reason == "timeout":
        pair[0].pd_barrier.deadlines["a"] = 0
    else:
        second = reserve(
            pair[1],
            generation=4 if reason == "generation" else 3,
            token=43 if reason == "identity" else 42,
        )
        if reason == "copy":
            pair[1].pd_receiver.abort(*second, RuntimeError("rank one copy"))
            pair[1].pd_receiver.abort(*second, RuntimeError("duplicate"))
        elif reason == "cancel":
            bind_request_lists(pair[0])
            configure_prebuilt_decode(pair[0])
            pair[0].tp_size = 2
            pair[0].abort("a")
        else:
            pair[1].pd_receiver.commit(*second)
    if reason == "restore":

        def fail_restore(request, data, resume):
            raise ValueError("rank one restore")

        pair[1].pd_state_restorer = fail_restore
    tick(pair)
    if reason == "cancel":
        with pytest.raises(RuntimeError, match="stale"):
            pair[1].pd_receiver.commit(*second)
        pair[1].pd_receiver.abort(
            *second, RuntimeError("finished read after cancellation")
        )
    elif reason == "late_cancel":
        pair[1].aborted_request_ids.add("a")
    tick(pair)
    tick(pair)
    for scheduler in pair:
        assert scheduler.outbox.get_nowait().type == "pd_failure"
        assert scheduler.outbox.empty() and not scheduler.waiting_queue
        assert not scheduler.pd_holds_kv()
        assert scheduler.req_to_token_pool.available_size() == 2
        assert sorted(scheduler.token_to_kv_pool_allocator.alloc(8).tolist()) == list(
            range(1, 9)
        )
        assert scheduler.token_to_kv_pool_allocator.available_size() == 0
        with pytest.raises(ValueError, match="stale"):
            reserve(scheduler, generation=2)


def test_stale_callback_cannot_release_live_reservation():
    scheduler = decoder(1)
    message, destination = reserve(scheduler)
    stale = replace(message, metadata={**message.metadata, "generation": 1})
    scheduler.pd_receiver.abort(stale, destination, RuntimeError("late failure"))
    with pytest.raises(RuntimeError, match="stale"):
        scheduler.pd_receiver.commit(stale, destination)
    assert scheduler.token_to_kv_pool_allocator.available_size() == 5
    scheduler.pd_receiver.commit(message, destination)
    assert scheduler.pd_admissions.get_nowait().generation == 3
    assert not scheduler.pd_receiver.tp_prepares


@pytest.mark.usefixtures("kv_release_server_args")
def test_shutdown_releases_prepared_rows_once_and_waits_for_inflight_copy():
    pair = [decoder(rank) for rank in range(2)]
    for scheduler in pair:
        bind_request_lists(scheduler)
        configure_prebuilt_decode(scheduler)
        scheduler.tp_size = 2
        scheduler.pd_receiver.commit(*reserve(scheduler))
    held = pair[1].req_to_token_pool.alloc_rows(2)
    tick(pair)
    assert not pair[0].pd_prepared
    pair[1].req_to_token_pool.free_rows(held)
    tick(pair)
    for scheduler in pair:
        assert len(scheduler.pd_prepared) == 1
        pending = reserve(scheduler, "b")
        scheduler.discard_pending_request_admissions()
        scheduler.discard_pending_request_admissions()
        assert scheduler.req_to_token_pool.available_size() == 2
        assert scheduler.token_to_kv_pool_allocator.available_size() == 5
        scheduler.pd_receiver.abort(*pending, RuntimeError("copy drained"))
        assert scheduler.token_to_kv_pool_allocator.available_size() == 8
        assert not scheduler.pd_holds_kv()


def test_duplicate_send_cannot_remove_live_ready_callback():
    async def run():
        comm = make_stage(name="prefill").comm
        ready = asyncio.get_running_loop().create_future()
        comm.kv_ready["batch:1"] = ready
        comm.outbound_kv_requests["batch:1"] = "a"
        comm.kv_peers["batch:1"] = "decode"
        tensor = torch.zeros((2, 256), dtype=torch.uint8)
        comm.kv_pools["prefill:kv"] = KVPool(
            "prefill:kv", "NHD", 1, (KVBufferRegion("kv", tensor, 256),)
        )
        with pytest.raises(RuntimeError, match="duplicate KV transfer"):
            await comm.send_kv_pages(
                request_id="b",
                source_pool_id="prefill:kv",
                source_page_indices=(1,),
                target_pool_id="decode:kv",
                to_stage="decode",
                transfer_id="batch:1",
            )
        assert comm.kv_ready["batch:1"] is ready and not ready.done()
        assert comm.outbound_kv_requests["batch:1"] == "a"
        assert comm.kv_peers["batch:1"] == "decode"
        await comm.close()

    asyncio.run(run())


def test_wrong_ack_cannot_release_source():
    async def run():
        comm = make_stage(name="prefill").comm
        comm.register_pending("batch:1", [], retain_pending_on_failure=True)
        pending = comm.pending["batch:1"]
        pending.kv_identity = ("a", "decode")
        ack = DataAckMessage(
            request_id="a",
            object_id="batch:1",
            from_stage="decode",
            to_stage="prefill",
            success=True,
        )
        comm.ack_transfer(msgspec.structs.replace(ack, request_id="b"))
        comm.ack_transfer(msgspec.structs.replace(ack, from_stage="other"))
        assert not pending.receiver_terminal and not pending.ack.done()
        comm.ack_transfer(ack)
        assert pending.receiver_terminal and pending.ack.done()
        await comm.arm_pending("batch:1")
        await comm.close()

    asyncio.run(run())


def test_configuration_and_peer_rank(monkeypatch):
    scheduler = decoder(1)
    scheduler.session_adapter = None
    scheduler.tp_cpu_group = True
    scheduler.attn_cp_size = 1
    scheduler.enable_async_decode = False
    scheduler.attn_tp_size = 2
    scheduler.attn_tp_rank = 1
    scheduler.pp_size = scheduler.attn_dp_size = scheduler.page_size = 1
    scheduler.server_args = SimpleNamespace(disable_radix_cache=True)
    scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    validate_pd_runtime(scheduler)
    scheduler.page_size = 64
    with pytest.raises(NotImplementedError, match="page_size"):
        validate_pd_runtime(scheduler)
    scheduler.tp_size = 4
    with pytest.raises(NotImplementedError, match="TP2"):
        validate_pd_runtime(scheduler)
    monkeypatch.setattr(
        current_platform, "get_intra_node_transport", lambda: TransportKind.CUDA_IPC
    )
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(
        torch.cuda, "can_device_access_peer", lambda dst, src: (dst, src) == (3, 1)
    )
    comm = make_stage(
        name="prefill",
        role="follower",
        tp_size=2,
        tp_rank=1,
        gpu_id=1,
        stage_gpu_ids={"prefill": (0, 1), "decode": (2, 3)},
        gpu_stage_names={"prefill", "decode"},
        rank_endpoints={"prefill": ("p0", "p1"), "decode": ("d0", "d1")},
    ).comm
    validate_pair(comm, "prefill", "decode", 1)
    comm.rank_endpoints["decode"] = ("d0",)
    with pytest.raises(ValueError, match="TP2"):
        validate_pair(comm, "prefill", "decode", 1)


class CpuPageRelay(PagedRelay):
    """Use a per-rank memory mapping in place of CUDA IPC storage handles."""

    def __init__(self, rank: int, source: torch.Tensor, destination: torch.Tensor):
        super().__init__(tp_rank=rank)
        self.source = source
        self.destination = destination

    async def get_kv_pages(self, metadata, **options):
        operation = await super().get_kv_pages(metadata, **options)
        self.destination[list(options["destination_page_indices"])] = self.source[
            list(options["source_page_indices"])
        ]
        return operation


async def run_stage(process, group, endpoints, cuda, directory):
    rank = process % 2
    producing = process < 2
    name = "prefill" if producing else "decode"
    device = f"cuda:{process}" if cuda else "cpu"
    if cuda:
        torch.cuda.set_device(process)
    tensor = torch.zeros((9, 256), device=device, dtype=torch.uint8)
    if cuda:
        relay = CudaIpcRelay(f"pd-{process}", device=device, pool_size_mb=1)
    else:
        source = torch.from_file(
            str(directory / f"pages-{rank}"),
            shared=True,
            size=tensor.numel(),
            dtype=tensor.dtype,
        ).view_as(tensor)
        if producing:
            tensor = source
        relay = CpuPageRelay(rank, source, tensor)
    if producing:
        for page in (1, 2, 3):
            tensor[page].fill_(10 * rank + page)
        scheduler = prefill_scheduler_for_handoff()
        scheduler.pd_tp_partner = "decode"
        scheduler.pd_stage_name = name
        scheduler.pd_routes = {}
        scheduler.pd_acks = queue.SimpleQueue()
        scheduler.pd_local_releases = {}
        scheduler.pd_source_errors = queue.SimpleQueue()
        scheduler.inbox = queue.Queue()
        scheduler.idle_wait_message = None
        scheduler.early_request_builds = False
        scheduler.tp_group = SimpleNamespace(rank=rank, ranks=[0, 1])
    else:
        scheduler = decoder(rank)
        bind_request_lists(scheduler)
        streamed = configure_prebuilt_decode(scheduler)
    scheduler.device = device
    scheduler.tp_rank = rank
    scheduler.tp_size = 2
    scheduler.tp_cpu_group = group
    scheduler.is_entry_rank = rank == 0
    pool = KVPool(f"{name}:kv", "NHD", 1, (KVBufferRegion("kv", tensor, 256),))
    scheduler.kv_registrations = ((pool, None if producing else scheduler.pd_receiver),)
    stage = make_stage(
        name=name,
        role="leader" if rank == 0 else "follower",
        tp_rank=rank,
        tp_size=2,
        gpu_id=process,
        scheduler=scheduler,
        relay=relay,
        rank_endpoints=endpoints,
        stage_gpu_ids={"prefill": (0, 1), "decode": (2, 3)},
        gpu_stage_names={"prefill", "decode"},
    )
    await stage.comm.start()
    try:
        await asyncio.to_thread(dist.barrier)
        if producing:
            request, batch = prefill_handoff_batch(scheduler)
            request.sampling_params.max_new_tokens = 1
            if rank == 0:
                stage.active_requests.add(request.rid)
                stage.record_request_generation(request.rid, 7)
                stage.record_replica_bindings(request.rid, {"post": 1})
                await stage.execute(request.omni_data.stage_payload)
            scheduler.recv_scheduler_messages()
            scheduler.handoff_prefilled_requests(batch, {id(request)})
        # The first barrier leaves exactly one copy committed and its peer unsent.
        for sending_rank in (0, 1):
            if producing and sending_rank == rank:
                stage.end_outbox_drain()
                await stage.drain_outbox()
                await asyncio.gather(*tuple(stage.receive_tasks))
                assert scheduler.pd_source_errors.empty()
            await asyncio.to_thread(dist.barrier)
            if producing:
                scheduler.synchronize_prefill()
                scheduler.drain_due_releases()
                assert scheduler.token_to_kv_pool_allocator.available_size() == (
                    5 if sending_rank == 0 else 8
                )
            else:
                assert scheduler.get_next_batch_to_run() is None
                assert not scheduler.waiting_queue and not streamed
            await asyncio.to_thread(dist.barrier)
        if not producing:
            assert scheduler.get_next_batch_to_run() is None
            [request] = streamed
            assert request.rid == "request-1" and list(request.output_ids) == [42]
            assert scheduler.outbox.get_nowait().metadata == {
                "generation": 7,
                "replica_bindings": {"post": 1},
            }
            for page in (1, 2, 3):
                assert torch.all(tensor[page] == 10 * rank + page)
            assert not tensor[0].any() and not tensor[4:].any()
            if not cuda:
                assert relay.received_source_tp_ranks == [rank]
            assert scheduler.req_to_token_pool.available_size() == 2
            assert scheduler.token_to_kv_pool_allocator.available_size() == 8
        await asyncio.to_thread(dist.barrier)
    finally:
        await stage.comm.close()


def run_rank(process, directory, endpoints, cuda):
    dist.init_process_group(
        "gloo",
        init_method=(directory / "group").as_uri(),
        world_size=4,
        rank=process,
        timeout=timedelta(seconds=60),
    )
    try:
        groups = [
            dist.new_group(ranks, backend="gloo", timeout=timedelta(seconds=45))
            for ranks in ([0, 1], [2, 3])
        ]
        with ExitStack() as stack:
            stack.enter_context(
                get_context().override_server_args(
                    speculative_algorithm=None,
                    strip_thinking_cache=False,
                    disable_overlap_schedule=True,
                    disaggregation_mode="prefill" if process < 2 else "decode",
                    disaggregation_decode_retraction_backup="none",
                )
            )
            if not cuda:
                stack.enter_context(
                    patch.object(
                        current_platform,
                        "get_intra_node_transport",
                        return_value=TransportKind.CUDA_IPC,
                    )
                )
                stack.enter_context(
                    patch.object(torch.cuda, "device_count", return_value=4)
                )
                stack.enter_context(
                    patch.object(
                        torch.cuda, "can_device_access_peer", return_value=True
                    )
                )
            asyncio.run(
                run_stage(process, groups[process // 2], endpoints, cuda, directory)
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "cuda",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                os.getenv("OMNI_PD_TP2_CUDA") != "1",
                reason="opt in on four peer-accessible CUDA devices",
            ),
        ),
    ],
    ids=["cpu", "cuda"],
)
def test_rank_local_handoff(tmp_path: Path, cuda: bool):
    endpoints = {
        stage: tuple(
            f"tcp://127.0.0.1:{find_available_port('127.0.0.1')}" for _ in range(2)
        )
        for stage in ("prefill", "decode")
    }
    mp.spawn(run_rank, args=(tmp_path, endpoints, cuda), nprocs=4)
