# SPDX-License-Identifier: Apache-2.0

from array import array
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.managers import scheduler as upstream_scheduler
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import SessionController
from sglang.srt.session.streaming_session import SessionSlot
from sglang.test.tree_slots import tree_slots_of

from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionBridge,
    SessionPrefillAdder,
    SessionUnit,
)

CONTEXT_LENGTH = 64
RETAINED_TOKEN_COUNT = 8
UNIT_TOKEN_IDS = list(range(1, RETAINED_TOKEN_COUNT + 4))
PAGE_SIZE = 16


class KVAllocator:
    device = "cpu"
    free_token_count = 1 << 20

    def __init__(self, page_size: int) -> None:
        self.page_size = page_size

    def free(self, free_index: torch.Tensor) -> None:
        pass

    def available_size(self) -> int:
        return self.free_token_count


class AdmissionScheduler:
    enable_plain_fallback = False
    get_num_allocatable_reqs = OmniScheduler.get_num_allocatable_reqs
    get_admission_cap = upstream_scheduler.Scheduler.get_admission_cap
    get_max_running_requests = upstream_scheduler.Scheduler.get_max_running_requests

    def __init__(
        self,
        *,
        request_rows: int,
        continuation_aware_admission: bool = True,
        page_size: int = 1,
    ) -> None:
        self.continuation_aware_admission = continuation_aware_admission
        self.req_to_token_pool = ReqToTokenPool(
            size=request_rows,
            row_width=CONTEXT_LENGTH,
            device="cpu",
            enable_memory_saver=False,
        )
        self.token_to_kv_pool_allocator = KVAllocator(page_size)
        self.tree_cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                page_size=page_size,
                enable_kv_cache_events=False,
                eviction_policy="lru",
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        self.session_controller = SessionController(self.tree_cache)
        self.max_running_requests = request_rows
        self.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        self.running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
        self.waiting_queue: list[Req] = []
        self.session_bridge = ARSessionBridge(self, adapter=None)

    def open_session(
        self,
        session_id: str,
        *,
        holds_row: bool,
        retained_tokens: int = RETAINED_TOKEN_COUNT,
    ) -> None:
        assert self.session_bridge.open_streaming_session(session_id)
        if holds_row:
            (row,) = self.req_to_token_pool.alloc_rows(1)
            self.tree_cache.session.slots[session_id] = SessionSlot(
                kv=ReqKvInfo(
                    req_pool_idx=row,
                    kv_committed_len=retained_tokens,
                    kv_allocated_len=retained_tokens,
                )
            )
        else:
            pass

    def queue_request(
        self,
        request_id: str,
        session_id: str | None = None,
        token_ids: list[int] | None = None,
    ) -> Req:
        request = Req(
            rid=request_id,
            origin_input_text="",
            origin_input_ids=UNIT_TOKEN_IDS if token_ids is None else token_ids,
            sampling_params=SamplingParams(max_new_tokens=1),
        )
        if session_id is not None:
            request.session = self.session_controller.get(session_id)
        else:
            pass
        self.waiting_queue.append(request)
        return request

    def admit_prefill_batch(self) -> list[str]:
        admitted_requests: list[Req] = []
        for request in self.waiting_queue:
            if len(admitted_requests) >= self.get_num_allocatable_reqs(
                0,
                None,
                running_batch=self.running_batch,
                num_held_rows=sum(
                    admitted.kv.holds_kv for admitted in admitted_requests
                ),
                admitted_reqs=admitted_requests,
            ):
                break
            else:
                self.tree_cache.match_prefix(
                    MatchPrefixParams(
                        key=RadixKey(array("q", request.origin_input_ids[:-1])),
                        req=request,
                    )
                )
                admitted_requests.append(request)
        assert self.req_to_token_pool.alloc(admitted_requests) is not None
        return [request.rid for request in admitted_requests]

    def free_rows(self) -> int:
        return self.req_to_token_pool.available_size()


@pytest.fixture(autouse=True)
def admission_limits(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    limits = SimpleNamespace(
        pp_max_micro_batch_size=64, attn_dp_size=1, max_running_requests_cap=None
    )
    monkeypatch.setattr(upstream_scheduler, "get_parallel", lambda: limits)
    monkeypatch.setattr(upstream_scheduler, "get_schedule", lambda: limits)
    return limits


@pytest.mark.parametrize("continuation_aware_admission", [True, False])
def test_every_open_session_unit_is_admitted_in_one_batch_with_one_free_row(
    continuation_aware_admission: bool,
) -> None:
    session_count = 6
    scheduler = AdmissionScheduler(
        request_rows=session_count + 1,
        continuation_aware_admission=continuation_aware_admission,
    )
    held_rows: dict[str, int] = {}
    for index in range(session_count):
        scheduler.open_session(f"session-{index}", holds_row=True)
        held_rows[f"unit-{index}"] = scheduler.tree_cache.session.slots[
            f"session-{index}"
        ].kv.req_pool_idx
    units = [
        scheduler.queue_request(f"unit-{index}", f"session-{index}")
        for index in range(session_count)
    ]
    assert scheduler.free_rows() == 1

    assert scheduler.admit_prefill_batch() == [unit.rid for unit in units]
    assert {unit.rid: unit.kv.req_pool_idx for unit in units} == held_rows
    assert scheduler.free_rows() == 1


def test_continuation_aware_admission_admits_every_unit_with_no_free_row() -> None:
    session_count = 6
    scheduler = AdmissionScheduler(request_rows=session_count)
    held_rows: dict[str, int] = {}
    for index in range(session_count):
        scheduler.open_session(f"session-{index}", holds_row=True)
        held_rows[f"unit-{index}"] = scheduler.tree_cache.session.slots[
            f"session-{index}"
        ].kv.req_pool_idx
    units = [
        scheduler.queue_request(f"unit-{index}", f"session-{index}")
        for index in range(session_count)
    ]
    assert scheduler.free_rows() == 0

    assert scheduler.admit_prefill_batch() == [unit.rid for unit in units]
    assert {unit.rid: unit.kv.req_pool_idx for unit in units} == held_rows
    assert scheduler.free_rows() == 0


def test_without_continuation_aware_admission_no_free_row_admits_nothing() -> None:
    session_count = 6
    scheduler = AdmissionScheduler(
        request_rows=session_count, continuation_aware_admission=False
    )
    for index in range(session_count):
        scheduler.open_session(f"session-{index}", holds_row=True)
    units = [
        scheduler.queue_request(f"unit-{index}", f"session-{index}")
        for index in range(session_count)
    ]
    assert scheduler.free_rows() == 0

    assert scheduler.admit_prefill_batch() == []
    assert scheduler.waiting_queue == units
    assert scheduler.free_rows() == 0


def test_first_units_and_plain_requests_are_limited_by_free_rows() -> None:
    scheduler = AdmissionScheduler(request_rows=5)
    for session_id in ("held-a", "held-b", "held-c"):
        scheduler.open_session(session_id, holds_row=True)
    scheduler.open_session("new", holds_row=False)
    scheduler.queue_request("unit-a", "held-a")
    scheduler.queue_request("first-unit", "new")
    scheduler.queue_request("unit-b", "held-b")
    scheduler.queue_request("plain-0")
    scheduler.queue_request("plain-1")
    scheduler.queue_request("unit-c", "held-c")
    assert scheduler.free_rows() == 2

    assert scheduler.admit_prefill_batch() == [
        "unit-a",
        "first-unit",
        "unit-b",
        "plain-0",
    ]
    assert scheduler.free_rows() == 0


@pytest.mark.parametrize(
    "limit_name", ["pp_max_micro_batch_size", "max_running_requests_cap"]
)
def test_session_units_stay_within_the_admission_cap(
    monkeypatch: pytest.MonkeyPatch, admission_limits: SimpleNamespace, limit_name: str
) -> None:
    """A unit of a session that holds a row skips the free-row count and must still respect the cap on running requests."""
    monkeypatch.setattr(admission_limits, limit_name, 6)
    scheduler = AdmissionScheduler(request_rows=9)
    for index in range(8):
        scheduler.open_session(f"session-{index}", holds_row=True)
        scheduler.queue_request(f"unit-{index}", f"session-{index}")

    assert (
        scheduler.get_num_allocatable_reqs(
            2, None, running_batch=scheduler.running_batch
        )
        == 4
    )


def open_pending_units(
    scheduler: AdmissionScheduler, *, retained_tokens: int, token_ids: list[int]
) -> ARSessionBridge:
    """Create two pending units with retained session KV."""
    bridge = scheduler.session_bridge
    for session_id in ("session-a", "session-b"):
        scheduler.open_session(
            session_id, holds_row=True, retained_tokens=retained_tokens
        )
        bridge.units_by_request_id[f"unit-{session_id}"] = SessionUnit(
            request_id=f"unit-{session_id}",
            session_identity=SessionIdentity(session_id),
            stages=("thinker",),
            chunk=TimedChunk("audio", 0, 20, 0, b"x"),
            session_request=scheduler.queue_request(
                f"unit-{session_id}", session_id, token_ids
            ),
        )
    return bridge


@pytest.mark.parametrize(
    "restore_other_unit", [False, True], ids=["pending", "restored"]
)
@pytest.mark.parametrize(
    ("spare_tokens", "capacity_message"),
    [(0, None), (-1, "session KV capacity exhausted")],
    ids=["fits", "one-token-short"],
)
def test_kv_check_counts_retained_history_once_before_and_after_restore(
    spare_tokens: int, capacity_message: str | None, restore_other_unit: bool
) -> None:
    scheduler = AdmissionScheduler(request_rows=4)
    bridge = open_pending_units(
        scheduler, retained_tokens=RETAINED_TOKEN_COUNT, token_ids=UNIT_TOKEN_IDS
    )
    tokens_past_history = len(UNIT_TOKEN_IDS) + 1 - RETAINED_TOKEN_COUNT
    scheduler.token_to_kv_pool_allocator.free_token_count = (
        2 * tokens_past_history + spare_tokens
    )
    if restore_other_unit:
        other_request = bridge.units_by_request_id["unit-session-b"].session_request
        assert other_request is not None
        scheduler.tree_cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(array("q", other_request.origin_input_ids[:-1])),
                req=other_request,
            )
        )
    else:
        pass

    message = bridge.check_session_capacity("unit-session-a")

    assert message == capacity_message, "the other unit's retained history counts once"


@pytest.mark.parametrize(
    ("retained_tokens", "unit_token_count", "free_pages", "capacity_message"),
    [
        (PAGE_SIZE, PAGE_SIZE + 1, 1, "session KV capacity exhausted"),
        (PAGE_SIZE - 4, PAGE_SIZE - 3, 0, None),
    ],
    ids=["each-unit-needs-a-new-page", "units-stay-in-their-pages"],
)
def test_kv_check_reserves_whole_pages_past_the_pages_a_unit_holds(
    retained_tokens: int,
    unit_token_count: int,
    free_pages: int,
    capacity_message: str | None,
) -> None:
    scheduler = AdmissionScheduler(request_rows=4, page_size=PAGE_SIZE)
    bridge = open_pending_units(
        scheduler,
        retained_tokens=retained_tokens,
        token_ids=list(range(1, unit_token_count + 1)),
    )
    scheduler.token_to_kv_pool_allocator.free_token_count = free_pages * PAGE_SIZE

    message = bridge.check_session_capacity("unit-session-a")

    assert (
        message == capacity_message
    ), "each unit reserves the pages past those it holds"


@pytest.mark.parametrize(
    ("result", "admitted_requests", "running_requests", "refused"),
    [
        (AddReqResult.NO_TOKEN, 0, 0, True),
        (AddReqResult.NO_TOKEN, 1, 0, False),
        (AddReqResult.NO_TOKEN, 0, 1, False),
        (AddReqResult.OTHER, 0, 0, False),
        (AddReqResult.CONTINUE, 0, 0, False),
    ],
    ids=[
        "no-kv-and-nothing-running",
        "no-kv-behind-an-admitted-request",
        "no-kv-behind-a-running-request",
        "held-back-for-another-reason",
        "admitted",
    ],
)
def test_session_prefill_adder_marks_a_unit_refused_for_kv_with_nothing_running(
    monkeypatch: pytest.MonkeyPatch,
    result: AddReqResult,
    admitted_requests: int,
    running_requests: int,
    refused: bool,
) -> None:
    monkeypatch.setattr(
        PrefillAdder,
        "add_one_req",
        lambda self, req, has_chunked_req, truncation_align_size: result,
    )
    adder = object.__new__(SessionPrefillAdder)
    adder.can_run_list = [SimpleNamespace()] * admitted_requests
    adder.running_batch = ScheduleBatch(
        reqs=[SimpleNamespace()] * running_requests, batch_is_full=False
    )
    session_unit = SimpleNamespace(
        session=SimpleNamespace(streaming=True),
        omni_data=SimpleNamespace(kv_admission_refused=not refused),
    )
    plain_request = SimpleNamespace(
        session=None, omni_data=SimpleNamespace(kv_admission_refused=False)
    )

    assert adder.add_one_req(session_unit, False, None) == result
    assert adder.add_one_req(plain_request, False, None) == result

    assert (
        session_unit.omni_data.kv_admission_refused is refused
    ), "every admission attempt rewrites the mark"
    assert not plain_request.omni_data.kv_admission_refused
