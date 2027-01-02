# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the async-decode (one-step lookahead) state machine.

The heavy sub-steps (_build_forward_batch / _prepare_and_forward / _finalize)
and the model-specific hooks are stubbed, and torch.cuda.Event is patched, so
these run CPU-only. The pinned ping-pong test is CUDA-guarded.

Pending ownership lives with the CALLER (execute_launch returns a handle,
execute_resolve takes it) because launch-first scheduling has two steps
momentarily in flight.
"""

from __future__ import annotations

import queue
import threading
import time
import types
import weakref
from collections.abc import Iterator
from concurrent.futures import Future
from unittest import mock

import pytest
import sglang.srt.managers.scheduler as upstream_scheduler
import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
)
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.state_check import FailureReporter

from sglang_omni.model_runner.base import ModelRunner, PendingStep
from sglang_omni.model_runner.sglang_execution import SGLangExecutionBridge
from sglang_omni.models.fishaudio_s2_pro.engine_builder import FishS2ProEngineBuilder
from sglang_omni.scheduling import omni_scheduler
from sglang_omni.scheduling.omni_scheduler import OmniScheduler, PendingDecode
from sglang_omni.scheduling.types import (
    ModelRunnerOutput,
    RequestOutput,
    SchedulerOutput,
)
from tests.unit_test.fakes import FakeExecutionBridge

STUB_DEVICE = torch.device("cpu")


@pytest.fixture(autouse=True)
def observability_bag(monkeypatch):
    observability = types.SimpleNamespace(enable_metrics=False)
    monkeypatch.setattr(
        "sglang.srt.managers.scheduler.get_observability", lambda: observability
    )


class StubRunner(ModelRunner):
    """ModelRunner with mocked sub-steps; exercises only execute_launch/resolve."""

    def __init__(self):
        self.device = STUB_DEVICE
        self.async_enabled = True
        self.execution_bridge = FakeExecutionBridge(STUB_DEVICE)
        self.staging_slot = 0
        self.host_staging_buffers = []
        self.async_query_hit = 0
        self.async_query_miss = 0
        self.launch_calls = 0
        self.resolve_calls = 0
        self.finalize_calls = 0
        self.last_resolved_buf = None
        self.last_prepare_is_lookahead = None
        self.last_skip_rids = None

    def build_forward_batch(self, scheduler_output):
        sb = types.SimpleNamespace(is_prefill_only=False, input_ids=None)
        sb.copy = lambda: sb
        self.last_schedule_batch = sb
        return types.SimpleNamespace(), sb, False  # decode

    def prepare_and_forward(
        self,
        forward_batch,
        schedule_batch,
        requests,
        is_prefill,
        *,
        is_lookahead=False,
    ):
        self.last_prepare_is_lookahead = is_lookahead
        return types.SimpleNamespace(
            next_token_ids=torch.tensor([17], dtype=torch.long),
            logits_output=types.SimpleNamespace(next_token_logits=None),
            can_run_cuda_graph=False,
        )

    def post_decode_launch(self, result, forward_batch, requests):
        self.launch_calls += 1
        return f"hostbuf-{self.launch_calls}"

    def post_decode_resolve(
        self, launch_buf, result, forward_batch, schedule_batch, requests
    ):
        self.resolve_calls += 1
        self.last_resolved_buf = launch_buf

    def finalize(
        self,
        batch_result,
        forward_batch,
        schedule_batch,
        scheduler_output,
        skip_rids=None,
    ):
        self.finalize_calls += 1
        self.last_skip_rids = skip_rids or set()
        return ModelRunnerOutput(outputs={}, req_ids=[], req_id_to_index={})


def patch_event(ready: bool):
    class FakeEvent:
        def __init__(self):
            self.synced = False

        def record(self):
            pass

        def query(self):
            return ready

        def synchronize(self):
            self.synced = True

    return mock.patch.object(torch.get_device_module(STUB_DEVICE), "Event", FakeEvent)


def test_launch_event_comes_from_the_runners_device_module():
    """execute_launch's completion event must come from the runner's own device backend.

    Guards against a regression to a hardcoded backend (e.g. torch.cuda.Event or
    torch.cpu.Event): a fixed-backend call would not construct the patched class.
    The device is this host's live backend rather than a literal, because an
    uncompiled backend's Event can be referenced but not instantiated ("dummy
    base class Event"), so a hardcoded one would fail on other builds' CI.
    """
    from sglang_omni.platforms import current_platform

    accel = torch.device(current_platform.device_type)
    runner = StubRunner()
    runner.device = accel
    fake_bridge = FakeExecutionBridge(accel)

    seen = []
    real_event = torch.get_device_module(accel).Event

    class RecordingEvent(real_event):  # type: ignore[misc,valid-type]
        def __new__(cls, *a, **k):
            seen.append(cls)
            return super().__new__(cls)

    with mock.patch.object(torch.get_device_module(accel), "Event", RecordingEvent):
        bridge = SGLangExecutionBridge(
            device=accel,
            worker=types.SimpleNamespace(model_runner=runner),
            future_map=None,
        )
        bridge.forward_context = fake_bridge.forward_context
        bridge.publish_next_tokens = fake_bridge.publish_next_tokens
        runner.execution_bridge = bridge
        pending = runner.execute_launch(make_sched_output(1))

    assert seen, "no event built from the runner's device module"
    assert pending is not None
    assert isinstance(pending.event, real_event)


def make_sched_output(n):
    req_stub = types.SimpleNamespace(finished=lambda: False, is_retracted=False)
    return SchedulerOutput(
        requests=[
            types.SimpleNamespace(
                request_id=f"r{i}",
                data=types.SimpleNamespace(req=req_stub),
            )
            for i in range(n)
        ],
        batch_data=types.SimpleNamespace(
            forward_mode=types.SimpleNamespace(is_extend=lambda: False)
        ),
    )


def test_launch_returns_handle_resolve_consumes_it():
    r = StubRunner()
    with patch_event(ready=True):
        step = r.execute_launch(make_sched_output(2))
        assert step is not None
        out = r.execute_resolve(step)
    assert out is not None
    assert (r.launch_calls, r.resolve_calls, r.finalize_calls) == (1, 1, 1)
    assert (r.async_query_hit, r.async_query_miss) == (1, 0)
    assert r.last_prepare_is_lookahead is True
    assert len(r.execution_bridge.published) == 1
    published_batch, published_ids = r.execution_bridge.published[0]
    assert published_batch is r.last_schedule_batch
    assert torch.equal(published_ids, torch.tensor([17]))
    # resolve must NOT re-publish the token rail: under launch-first it runs
    # one step behind on the LIVE running batch, whose rail the current launch
    # already published at the right length. Re-stamping the lagged step's
    # tokens leaves a stale-length rail -> input_ids/seq_lens mismatch once a
    # req finishes mid-batch (the bs>1 replay crash). The launch publishes it.


def test_two_launches_return_distinct_handles():
    # launch-first keeps two steps in flight; both must be independent handles
    r = StubRunner()
    with patch_event(ready=True):
        s1 = r.execute_launch(make_sched_output(1))
        s2 = r.execute_launch(make_sched_output(1))
        assert s1 is not s2 and s1.launch_buf != s2.launch_buf
        # resolve in order N-1 then N
        r.execute_resolve(s1)
        assert r.last_resolved_buf == s1.launch_buf
        r.execute_resolve(s2)
        assert r.last_resolved_buf == s2.launch_buf


def test_resolve_none_returns_none():
    # Warmup / drained: nothing to resolve.
    r = StubRunner()
    assert r.execute_resolve(None) is None
    assert r.finalize_calls == 0


def test_query_miss_falls_back_to_synchronize():
    r = StubRunner()
    with patch_event(ready=False):
        step = r.execute_launch(make_sched_output(1))
        r.execute_resolve(step)
    assert step.event.synced is True
    assert (r.async_query_hit, r.async_query_miss) == (0, 1)


@pytest.mark.parametrize(
    "states_before",
    [("running", "finished"), ("finished", "finished"), ("running", "retracted")],
)
def test_a_lagged_step_is_processed_with_the_requests_it_was_launched_with(
    states_before: tuple[str, str],
) -> None:
    """A lagged step processed without a request that left one step earlier fails the step check, one with no request left is never processed, and a request that left emits nothing."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.session_bridge = None
    scheduler.async_prefill = False
    processed: list[tuple[ScheduleBatch, list[int]]] = []
    scheduler.process_batch_result = lambda batch, result: processed.append(
        (batch, result.next_token_ids.tolist())
    )
    skipped: list[set[str]] = []

    def resolve(batch, sched_output, pending_step, *, skip_rids):
        skipped.append(skip_rids)
        return types.SimpleNamespace(next_token_ids=torch.tensor([7, 8]))

    scheduler.run_batch_resolve = resolve
    requests = [
        types.SimpleNamespace(
            rid=f"request-{index}",
            finished=lambda state=state: state == "finished",
            is_retracted=state == "retracted",
            inflight_steps=0,
        )
        for index, state in enumerate(states_before)
    ]
    running = ScheduleBatch(reqs=list(requests))
    running.add_inflight_step()

    scheduler.resolve_and_process(running.copy(), "sched_output", "pending_step")

    ((batch, token_ids),) = processed
    SchedulerInvariantChecker._check_batch_consistency(  # noqa: leading-underscore  # upstream name
        types.SimpleNamespace(reporter=FailureReporter()), batch
    )
    assert batch.reqs == requests
    assert token_ids == [7, 8]
    assert skipped == [
        {
            request.rid
            for request, state in zip(requests, states_before)
            if state != "running"
        }
    ]


def test_resolve_recomputes_finished_overrun_skip_rids():
    r = StubRunner()
    keep_req = types.SimpleNamespace(finished=lambda: False, is_retracted=False)
    skip_req = types.SimpleNamespace(finished=lambda: True, is_retracted=False)
    sched_output = SchedulerOutput(
        requests=[
            types.SimpleNamespace(
                request_id="keep",
                data=types.SimpleNamespace(req=keep_req),
            ),
            types.SimpleNamespace(
                request_id="skip",
                data=types.SimpleNamespace(req=skip_req),
            ),
        ],
        batch_data=types.SimpleNamespace(
            forward_mode=types.SimpleNamespace(is_extend=lambda: False)
        ),
    )
    with patch_event(ready=True):
        step = r.execute_launch(sched_output)
        r.execute_resolve(step)
    assert r.last_skip_rids == {"skip"}


def test_resolve_skips_retracted_row():
    """A request retracted (KV freed, returned to waiting) while its lagged step
    was in flight must be skipped at resolve, exactly like a prior-step finish.

    This guards the shared async-resolve path (Higgs and MOSS-TTS-Local both use
    base ModelRunner.execute_resolve): without overlap, upstream would otherwise
    append + check_finished the retracted req and re-free its already-freed KV
    (a double-free assertion). Crash-fix only; faithful frame accounting for a
    retracted req is out of scope here.
    """
    r = StubRunner()
    keep_req = types.SimpleNamespace(finished=lambda: False, is_retracted=False)
    retracted_req = types.SimpleNamespace(finished=lambda: False, is_retracted=True)
    sched_output = SchedulerOutput(
        requests=[
            types.SimpleNamespace(
                request_id="keep",
                data=types.SimpleNamespace(req=keep_req),
            ),
            types.SimpleNamespace(
                request_id="retracted",
                data=types.SimpleNamespace(req=retracted_req),
            ),
        ],
        batch_data=types.SimpleNamespace(
            forward_mode=types.SimpleNamespace(is_extend=lambda: False)
        ),
    )
    with patch_event(ready=True):
        step = r.execute_launch(sched_output)
        r.execute_resolve(step)
    assert r.last_skip_rids == {"retracted"}


def test_base_lookahead_eligible_gates_output_history_sampling():
    """The base default launch samples with host req.output_ids one step
    stale (and before the sglang penalizer state is cumulated), so any
    output-history-dependent sampling term — repetition / frequency / presence
    penalty, or min_new_tokens EOS suppression — would systematically
    diverge from the sync path. Those batches must route synchronously. The
    scheduler's async gate consults this alongside the min-batch-size /
    is-decode checks.
    """

    def sp(**overrides):
        params = dict(
            repetition_penalty=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            min_new_tokens=0,
        )
        params.update(overrides)
        return types.SimpleNamespace(**params)

    def req(*, custom_logit_processor=None, beam_group=None, **sampling_overrides):
        return types.SimpleNamespace(
            sampling_params=sp(**sampling_overrides),
            custom_logit_processor=custom_logit_processor,
            beam_group=beam_group,
        )

    def batch(*reqs):
        return types.SimpleNamespace(reqs=list(reqs))

    runner = StubRunner()
    history_free = req(custom_logit_processor=None)
    history_dependent = req(custom_logit_processor="processor")

    # Empty batch and all-history-free rows are eligible.
    assert runner.lookahead_eligible(batch()) is True
    assert runner.lookahead_eligible(batch(history_free)) is True
    # Any output-history-dependent term on any row forces sync.
    assert runner.lookahead_eligible(batch(req(repetition_penalty=1.05))) is False
    assert runner.lookahead_eligible(batch(req(frequency_penalty=0.5))) is False
    assert runner.lookahead_eligible(batch(req(presence_penalty=0.5))) is False
    assert runner.lookahead_eligible(batch(req(min_new_tokens=4))) is False
    assert runner.lookahead_eligible(batch(history_dependent)) is False
    # A beam leader's own sample is discarded and its group commits after the step resolves.
    assert runner.lookahead_eligible(batch(req(beam_group="group"))) is True
    # A single tainted row taints the whole batch.
    assert runner.lookahead_eligible(batch(req(), req(frequency_penalty=0.1))) is False
    assert runner.lookahead_eligible(batch(history_free, history_dependent)) is False


def test_finalize_skips_overrun_bookkeeping_and_extras():
    class OutputProcessor:
        def process(self, batch_result, scheduler_output):
            del batch_result
            return {
                req.request_id: RequestOutput(
                    request_id=req.request_id, extra={"seen": req.request_id}
                )
                for req in scheduler_output.requests
            }

    runner = ModelRunner.__new__(ModelRunner)
    runner.output_processor = OutputProcessor()
    batch_result = types.SimpleNamespace(
        next_token_ids=torch.tensor([1, 2]),
        logits_output=None,
        can_run_cuda_graph=False,
    )
    schedule_batch = types.SimpleNamespace(is_prefill_only=False, output_ids=None)
    keep_data = types.SimpleNamespace(generation_steps=0, extra_model_outputs={})
    skip_data = types.SimpleNamespace(generation_steps=0, extra_model_outputs={})
    scheduler_output = types.SimpleNamespace(
        requests=[
            types.SimpleNamespace(request_id="keep", data=keep_data),
            types.SimpleNamespace(request_id="skip", data=skip_data),
        ]
    )

    runner.finalize(
        batch_result,
        types.SimpleNamespace(),
        schedule_batch,
        scheduler_output,
        skip_rids={"skip"},
    )

    assert keep_data.generation_steps == 1
    assert keep_data.extra_model_outputs == {"seen": "keep"}
    assert skip_data.generation_steps == 0
    assert skip_data.extra_model_outputs == {}


def test_finalize_unions_finalize_skip_rids_hook():
    # finalize_skip_rids() (default empty on base) is unioned into skip_rids
    # inside _finalize, so a model can suppress generation_steps for rows it
    # sampled but must not count (e.g. non-final chunked prefill) even when the
    # caller passes no skip_rids.
    class OutputProcessor:
        def process(self, batch_result, scheduler_output):
            del batch_result
            return {
                req.request_id: RequestOutput(request_id=req.request_id, extra={})
                for req in scheduler_output.requests
            }

    runner = ModelRunner.__new__(ModelRunner)
    runner.output_processor = OutputProcessor()
    runner.finalize_skip_rids = lambda scheduler_output: {"chunk"}
    batch_result = types.SimpleNamespace(
        next_token_ids=torch.tensor([1, 2]),
        logits_output=None,
        can_run_cuda_graph=False,
    )
    schedule_batch = types.SimpleNamespace(is_prefill_only=False, output_ids=None)
    normal_data = types.SimpleNamespace(generation_steps=0, extra_model_outputs={})
    chunk_data = types.SimpleNamespace(generation_steps=0, extra_model_outputs={})
    scheduler_output = types.SimpleNamespace(
        requests=[
            types.SimpleNamespace(request_id="normal", data=normal_data),
            types.SimpleNamespace(request_id="chunk", data=chunk_data),
        ]
    )

    runner.finalize(
        batch_result,
        types.SimpleNamespace(),
        schedule_batch,
        scheduler_output,
    )

    # The hook rid is skipped with no skip_rids arg; the normal row advances.
    assert normal_data.generation_steps == 1
    assert chunk_data.generation_steps == 0


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned memory requires CUDA")
def test_host_staging_pingpong():
    r = StubRunner()
    b0 = r.next_host_staging((8, 18), torch.float32)
    b1 = r.next_host_staging((8, 18), torch.float32)
    b2 = r.next_host_staging((8, 18), torch.float32)
    assert len(r.host_staging_buffers) == 2
    assert b0 is b2 and b0 is not b1  # ping-pong between exactly 2 buffers
    assert b0.is_pinned() and tuple(b0.shape) == (8, 18) and b0.dtype == torch.float32


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned memory requires CUDA")
def test_default_launch_resolve_pinned_snapshot_pingpong():
    """Base (plain-LM) launch/resolve: launch snapshots the sampled ids into a
    pinned buffer, resolve points result.next_token_ids at that snapshot,
    and the ping-pong depth matches the "at most one in-flight step" invariant
    — launch(N+1) must not write the buffer resolve(N) will read, and
    launch(N+2) may reuse it only after resolve(N) consumed it.
    """
    r = ModelRunner.__new__(ModelRunner)
    r.staging_slot = 0
    r.host_staging_buffers = []
    reqs = [object(), object()]

    def result(vals):
        return types.SimpleNamespace(
            next_token_ids=torch.tensor(vals, device="cuda"), logits_output=None
        )

    r1, r2 = result([11, 12]), result([21, 22])
    buf1 = r.post_decode_launch(r1, None, reqs)
    buf2 = r.post_decode_launch(r2, None, reqs)
    assert buf1 is not buf2
    torch.cuda.synchronize()  # stands in for the recorded launch event wait
    r.post_decode_resolve(buf1, r1, None, None, reqs)
    r.post_decode_resolve(buf2, r2, None, None, reqs)
    assert r1.next_token_ids.tolist() == [11, 12]
    assert r2.next_token_ids.tolist() == [21, 22]
    # resolve hands downstream a pinned host view, so the output processor's
    # .tolist() cannot trigger a GPU sync
    assert r1.next_token_ids.device.type == "cpu" and r1.next_token_ids.is_pinned()
    buf3 = r.post_decode_launch(result([31, 32]), None, reqs)
    assert buf3 is buf1


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned memory requires CUDA")
def test_default_launch_staging_grows_then_slices_to_smaller_batch():
    r = ModelRunner.__new__(ModelRunner)
    r.staging_slot = 0
    r.host_staging_buffers = []
    big = types.SimpleNamespace(
        next_token_ids=torch.tensor([1, 2, 3, 4], device="cuda"), logits_output=None
    )
    r.post_decode_launch(big, None, [object()] * 4)
    small = types.SimpleNamespace(
        next_token_ids=torch.tensor([7, 8], device="cuda"), logits_output=None
    )
    buf_small = r.post_decode_launch(small, None, [object()] * 2)
    assert buf_small.numel() == 4  # capacity retained; no realloc on shrink
    torch.cuda.synchronize()
    r.post_decode_resolve(buf_small, small, None, None, [object()] * 2)
    assert small.next_token_ids.tolist() == [7, 8]


def real_radix_pools(size=64):
    from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
    from sglang.srt.mem_cache.radix_cache import RadixCache

    kv = MHATokenToKVPool(
        size=size,
        page_size=1,
        dtype=torch.float16,
        head_num=1,
        head_dim=8,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
    )
    allocator = TokenToKVPoolAllocator(
        size=size, dtype=torch.float16, device="cpu", kvcache=kv, need_sort=False
    )
    req_to_token_pool = ReqToTokenPool(
        size=4, row_width=64, device="cpu", enable_memory_saver=False
    )
    cache = RadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
        )
    )
    return allocator, req_to_token_pool, cache


def decoding_req(allocator, req_to_token_pool, rid, prompt, outputs):
    from sglang.srt.managers.req import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    req = Req(rid, "", list(prompt), SamplingParams(max_new_tokens=8))
    req_to_token_pool.alloc([req])
    n = len(prompt)
    slots = allocator.alloc(n)
    req_to_token_pool.write((req.kv.req_pool_idx, slice(0, n)), slots.to(torch.int32))
    req.kv.kv_allocated_len = n
    req.kv.kv_committed_len = n
    req.output_ids = [outputs[0]]
    for tok in outputs[1:]:
        commit_step_slot(allocator, req_to_token_pool, req)
        req.output_ids.append(tok)
    return req


def commit_step_slot(allocator, req_to_token_pool, req):
    slot = allocator.alloc(1)
    pos = req.kv.kv_allocated_len
    req_to_token_pool.write(
        (req.kv.req_pool_idx, slice(pos, pos + 1)), slot.to(torch.int32)
    )
    req.kv.kv_allocated_len += 1
    req.kv.kv_committed_len += 1
    return int(slot[0])


def test_prompt_only_radix_reuses_prompt_without_caching_tail():
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
    from sglang.srt.mem_cache.radix_cache import MatchPrefixParams, RadixKey
    from sglang.srt.runtime_context import get_context
    from sglang.srt.sampling.sampling_params import SamplingParams

    with get_context().override_server_args(page_size=1):
        allocator, req_to_token_pool, cache = real_radix_pools()
        total = allocator.available_size()
        prompt = [1, 2, 3]
        first = decoding_req(allocator, req_to_token_pool, "first", prompt, [20])
        first.extra_key = "qwen3_tts:prompt:v1"
        first.init_next_round_input(cache)
        first.extend_end = len(prompt)
        checkpoint_kv_cache(first, cache)

        first.skip_radix_cache_insert = True
        commit_step_slot(allocator, req_to_token_pool, first)
        first.output_ids.append(21)
        release_kv_cache(first, cache, checkpoint=True)

        second = Req(
            "second",
            "",
            prompt,
            SamplingParams(max_new_tokens=8),
            extra_key="qwen3_tts:prompt:v1",
        )
        second.output_ids = []
        second.init_next_round_input(cache)
        tail_match = cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(prompt + [20], extra_key="qwen3_tts:prompt:v1")
            )
        )

        assert second.prefix_len == len(prompt) - 1
        assert tail_match.device_prefix_len == cache.total_size() == len(prompt)
        assert allocator.available_size() + cache.evictable_size() == total


class StaleDecodeBatch:
    def __init__(self, reqs, out_cache_loc):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        self.reqs = list(reqs)
        self.out_cache_loc = out_cache_loc
        self.forward_mode = ForwardMode.DECODE
        self.beam_tail = None
        self.decoding_reqs = None

    def filter_batch(self, keep_indices=None):
        self.reqs = [self.reqs[i] for i in keep_indices]
        self.out_cache_loc = None


def test_drop_stale_overrun_leaves_drained_rows_single_owned():
    from sglang.srt.managers.req_types import FINISH_MATCHED_TOKEN
    from sglang.srt.mem_cache.common import release_kv_cache
    from sglang.srt.mem_cache.radix_cache import MatchPrefixParams, RadixKey
    from sglang.srt.runtime_context import get_context

    with get_context().override_server_args(page_size=1):
        allocator, req_to_token_pool, cache = real_radix_pools()
        total = allocator.available_size()
        survivor = decoding_req(allocator, req_to_token_pool, "s", [1, 2], [20])
        finished = decoding_req(allocator, req_to_token_pool, "f", [3, 4], [30, 31])
        retracted = decoding_req(allocator, req_to_token_pool, "r", [5, 6], [40])
        step_slots = [
            commit_step_slot(allocator, req_to_token_pool, req)
            for req in (survivor, finished, retracted)
        ]

        finished.finished_reason = FINISH_MATCHED_TOKEN(matched=31)
        release_kv_cache(finished, cache, checkpoint=True)
        retracted.is_retracted = True
        release_kv_cache(retracted, cache, checkpoint=False)

        s = OmniScheduler.__new__(OmniScheduler)
        s.page_size = 1
        s.server_args = types.SimpleNamespace(disable_radix_cache=False)
        s.token_to_kv_pool_allocator = allocator
        batch = StaleDecodeBatch(
            [survivor, finished, retracted], torch.tensor(step_slots)
        )
        out = s.drop_stale_overrun(batch)

        assert out is batch
        assert [req.rid for req in out.reqs] == ["s"]
        assert out.out_cache_loc.tolist() == [step_slots[0]]

        survivor_slots = survivor.kv.kv_allocated_len
        assert (
            allocator.available_size() + cache.evictable_size()
            == total - survivor_slots
        )
        free = allocator.free_pages.tolist()
        match = cache.match_prefix(MatchPrefixParams(key=RadixKey([3, 4, 30, 31])))
        cached = cache.path_device_indices(match.last_device_node).tolist()
        assert step_slots[0] not in free and step_slots[0] not in cached
        assert free.count(step_slots[1]) == 0 and cached.count(step_slots[1]) == 1
        assert free.count(step_slots[2]) == 1 and step_slots[2] not in cached

        assert (
            s.drop_stale_overrun(
                StaleDecodeBatch([finished, retracted], torch.tensor(step_slots[1:]))
            )
            is None
        )
        assert (
            allocator.available_size() + cache.evictable_size()
            == total - survivor_slots
        )
        clean = StaleDecodeBatch([survivor], torch.tensor(step_slots[:1]))
        assert s.drop_stale_overrun(clean) is clean


def test_batch_is_decode():
    decode = types.SimpleNamespace(
        forward_mode=types.SimpleNamespace(
            is_decode=lambda: True, is_extend=lambda: False
        )
    )
    extend = types.SimpleNamespace(
        forward_mode=types.SimpleNamespace(
            is_decode=lambda: False, is_extend=lambda: True
        )
    )
    assert OmniScheduler.batch_is_decode(decode) is True
    assert OmniScheduler.batch_is_decode(extend) is False
    assert (
        OmniScheduler.batch_is_decode(types.SimpleNamespace(forward_mode=None)) is False
    )
    idle = types.SimpleNamespace(
        forward_mode=types.SimpleNamespace(
            is_decode=lambda: False, is_extend=lambda: False
        )
    )
    assert OmniScheduler.batch_is_decode(idle) is True


# ---------------------------------------------------------------------------
# Fast path: bs < async_decode_min_batch_size bypasses the lookahead and runs a
# plain synchronous step (avoids the bs=1 overhead regression). Drives the real
# _event_loop_async_decode with stubbed deps over a scripted batch-size sequence
# that exercises the 1 -> 2 -> 2 -> 1 -> 1 transitions, incl. the bs>=2 -> bs=1
# drain.
# ---------------------------------------------------------------------------


class FakeBatch:
    def __init__(self, n):
        # real ScheduleBatch.reqs are Reqs with .finished(); none finish here
        self.reqs = [
            types.SimpleNamespace(
                finished=lambda: False,
                is_retracted=False,
                sampling_params=types.SimpleNamespace(
                    repetition_penalty=1.0,
                    frequency_penalty=0.0,
                    presence_penalty=0.0,
                    min_new_tokens=0,
                ),
                custom_logit_processor=None,
                beam_group=None,
            )
            for _ in range(n)
        ]
        self.out_cache_loc = torch.arange(n)
        self.beam_tail = None

    def copy(self):
        return self

    def filter_batch(self, keep_indices):
        self.reqs = [self.reqs[i] for i in keep_indices]
        self.out_cache_loc = None


def new_scheduler_for_async_loop():
    s = OmniScheduler.__new__(OmniScheduler)
    s.enable_overlap = False
    s.sleep_during_idle = lambda: None
    s.admin_lock = threading.Lock()
    s.admin_queue = queue.Queue()
    s.request_admission_lock = threading.RLock()
    s.pending_request_builds = {}
    s.pending_request_admissions = {}
    s.model_runner = None
    s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    s.is_mixed_chunk = False
    s.page_size = 1
    s.running_batch = types.SimpleNamespace(batch_is_full=False)
    s.server_args = types.SimpleNamespace(disable_radix_cache=False)
    s.token_to_kv_pool_allocator = types.SimpleNamespace(free=lambda _: None)
    s.waiting_queue = []
    return s


def drive_loop(seq, min_bs=2):
    """Run the real event loop over seq (each item = bs int, or None for idle)
    and return the ordered list of path events taken."""
    events = []
    s = new_scheduler_for_async_loop()
    s.running = True
    s.pause_state = PauseState()
    s.async_pending = None
    s.async_decode_min_batch_size = min_bs
    s.cur_batch = None
    s.last_batch = None
    s.recv_requests = lambda: []
    s.take_deferred_request_payloads = lambda: []
    s.process_input_requests = lambda r: None
    s.batch_is_decode = lambda b: True
    s.self_check_during_idle = lambda: events.append("idle")
    s.self_check_during_busy = lambda: None

    def launch(b):
        events.append("launch")
        return ("sched_output", "pending_step")

    s.run_batch_launch = launch
    s.resolve_and_process = lambda pb, ps, pstep: events.append("resolve")
    # use the REAL drain helper so the bs>=2 -> bs=1 transition is exercised
    s.resolve_pending_async = OmniScheduler.resolve_pending_async.__get__(s)

    def run_batch(b):
        events.append("sync")
        return object()  # not _FAILED_BATCH_RESULT

    s.run_batch = run_batch
    s.process_batch_result = lambda b, r: None

    batches = [None if n is None else FakeBatch(n) for n in seq]
    state = {"i": 0}

    def gnb():
        i = state["i"]
        state["i"] += 1
        if i >= len(batches) - 1:
            s.running = False  # stop after the final scripted item
        return batches[i] if i < len(batches) else None

    s.get_next_batch_to_run = gnb
    s.event_loop_async_decode()
    return events, s


def test_fast_path_bs1_bypasses_lookahead_and_drains_on_transition():
    # bs sequence: 1, 2, 2, 1, 1, idle
    events, s = drive_loop([1, 2, 2, 1, 1, None], min_bs=2)
    assert events == [
        "sync",  # bs1: fast path (no pending to drain)
        "launch",  # bs2: lookahead, no prev pending
        "launch",
        "resolve",  # bs2: lookahead launch + resolve prev
        "resolve",
        "sync",  # bs1: DRAIN the in-flight bs2 step, then sync
        "sync",  # bs1: fast path, nothing to drain
        "idle",  # empty
    ]
    # the in-flight step was drained -> no pending left stranded
    assert s.async_pending is None


def test_fast_path_threshold_one_keeps_all_decode_on_lookahead():
    # min_bs=1 -> even bs=1 uses lookahead (fast path disabled). The trailing
    # empty step drains the last in-flight launch before going idle.
    events, _ = drive_loop([1, 1, None], min_bs=1)
    assert events == ["launch", "launch", "resolve", "resolve", "idle"]


def test_fast_path_threshold_four_routes_bs1_to_3_sync():
    # min_bs=4 -> bs=3 still bypasses (sync); bs=4 uses lookahead; the trailing
    # empty step drains the bs=4 launch.
    events, _ = drive_loop([3, 4, None], min_bs=4)
    assert events == ["sync", "launch", "resolve", "idle"]


def test_custom_logit_processor_transitions_async_sync_async():
    events = []
    s = scaffold_async_loop()
    s.model_runner = StubRunner()
    launch_events = iter(("launch async N", "launch async N+2"))

    def launch_async(batch):
        events.append(next(launch_events))
        return "sched_output", "pending_step"

    s.run_batch_launch = launch_async
    s.resolve_and_process = lambda *args: events.append("resolve N")
    s.run_batch = lambda batch: events.append("run sync N+1") or object()
    s.process_batch_result = lambda batch, result: None

    timestamp_batch = FakeBatch(2)
    timestamp_batch.reqs[1].custom_logit_processor = "processor"
    batches = [FakeBatch(2), timestamp_batch, FakeBatch(2)]
    state = {"i": 0}

    def get_next_batch_to_run():
        i = state["i"]
        state["i"] += 1
        if i == len(batches) - 1:
            s.running = False
        return batches[i]

    s.get_next_batch_to_run = get_next_batch_to_run
    s.event_loop_async_decode()

    assert events == [
        "launch async N",
        "resolve N",
        "run sync N+1",
        "launch async N+2",
    ]


@pytest.mark.parametrize(
    (
        "is_mixed_chunk",
        "batch_is_full",
        "prefill_source",
        "has_pending_at_schedule",
    ),
    [
        pytest.param(True, False, "waiting", False, id="mixed-waiting-prefill"),
        pytest.param(False, False, "waiting", True, id="non-mixed-prefill"),
        pytest.param(True, True, "chunked", False, id="mixed-chunked-prefill"),
    ],
)
def test_pending_decode_drain_order_for_prefill(
    is_mixed_chunk,
    batch_is_full,
    prefill_source,
    has_pending_at_schedule,
):
    events = []
    pending_during_schedule = []
    pending_batch = FakeBatch(2)
    pending = PendingDecode(
        batch=pending_batch, scheduler_output="prev_sched", device_step="prev_step"
    )
    s = scaffold_async_loop(async_pending=pending)
    s.is_mixed_chunk = is_mixed_chunk
    s.running_batch.batch_is_full = batch_is_full
    s.waiting_queue = [object()] if prefill_source == "waiting" else []
    s.chunked_reqs = (
        chunked_request_list(DFReq("chunked"))
        if prefill_source == "chunked"
        else chunked_request_list()
    )
    s.batch_is_decode = lambda batch: False
    s.resolve_and_process = lambda *args: events.append("resolve")
    s.process_batch_result = lambda batch, result: None

    def run_batch(batch):
        events.append("prefill")
        return object()

    s.run_batch = run_batch

    def get_next_batch_to_run():
        events.append("schedule")
        pending_during_schedule.append(s.async_pending)
        s.running = False
        return FakeBatch(1)

    s.get_next_batch_to_run = get_next_batch_to_run
    s.event_loop_async_decode()

    expected_events = (
        ["schedule", "resolve", "prefill"]
        if has_pending_at_schedule
        else ["resolve", "schedule", "prefill"]
    )
    assert events == expected_events
    expected_pending = pending if has_pending_at_schedule else None
    assert pending_during_schedule[0] is expected_pending


def test_full_running_batch_keeps_lookahead_with_waiting_requests():
    events = []
    pending_batch = FakeBatch(2)
    pending = PendingDecode(
        batch=pending_batch, scheduler_output="prev_sched", device_step="prev_step"
    )
    s = scaffold_async_loop(async_pending=pending)
    s.is_mixed_chunk = True
    s.running_batch = RunningBatch(2, batch_is_full=True)
    s.waiting_queue = [object()]
    s.resolve_and_process = lambda *args: events.append("resolve")

    def launch(batch):
        events.append("launch")
        return "sched_output", "pending_step"

    s.run_batch_launch = launch

    def get_next_batch_to_run():
        events.append(("schedule", s.async_pending is pending))
        s.running = False
        return FakeBatch(2)

    s.get_next_batch_to_run = get_next_batch_to_run
    s.event_loop_async_decode()

    assert events == [("schedule", True), "launch", "resolve"]


def test_full_running_batch_with_a_finished_request_drains_before_the_mixed_prefill():
    """The batch builder drops finished requests and clears the full flag on every pass, so the
    loop drains the pending step before the mixed prefill that pass admits."""
    events = []
    pending = PendingDecode(
        batch=FakeBatch(2), scheduler_output="prev_sched", device_step="prev_step"
    )
    s = scaffold_async_loop(async_pending=pending)
    s.is_mixed_chunk = True
    s.running_batch = RunningBatch(2, batch_is_full=True, finished=1)
    s.waiting_queue = [object()]
    s.batch_is_decode = lambda batch: False
    s.resolve_and_process = lambda *args: events.append("resolve")
    s.process_batch_result = lambda batch, result: None

    def run_batch(batch):
        events.append("prefill")
        return object()

    s.run_batch = run_batch

    def get_next_batch_to_run():
        events.append(("schedule", s.async_pending))
        s.running = False
        return FakeBatch(1)

    s.get_next_batch_to_run = get_next_batch_to_run
    s.event_loop_async_decode()

    assert events == ["resolve", ("schedule", None), "prefill"]


# ---------------------------------------------------------------------------
# Stale-batch overrun regression: the fast-path batch is built (get_next_batch
# _to_run, top of loop) BEFORE the in-flight lookahead step is drained. If the
# drain finishes a req that is also present in that batch, running the batch
# again re-frees its KV cache (process_batch_result_decode -> release_kv_cache
# -> pop_committed_kv_cache asserts "Committed KV cache already freed"). This is
# the talker async-ON crash at bs>=2; the talker is hit because it marks no
# early (sampler) finish, so every finish is detected only in the resolve half.
# ---------------------------------------------------------------------------


class DFReq:
    owner_list = None

    def __init__(self, name):
        self.name = name
        self.done = False
        self.is_retracted = False

    def finished(self):
        return self.done


def chunked_request_list(*requests: DFReq) -> IndexedReqList:
    chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    move(list(requests), chunked_reqs)
    return chunked_reqs


class DFBatch:
    """ScheduleBatch stand-in: shares Req objects on copy() (as the real
    .copy() does) and drops finished reqs on filter_batch() (as the real one
    does when keep_indices is None)."""

    def __init__(self, reqs):
        self.reqs = list(reqs)
        self.beam_tail = None
        self.forward_mode = types.SimpleNamespace(
            is_decode=lambda: True, is_extend=lambda: False
        )
        self.out_cache_loc = torch.arange(100, 100 + len(reqs))
        self.decoding_reqs = None

    def copy(self):
        return DFBatch(self.reqs)

    def filter_batch(self, keep_indices=None):
        if keep_indices is None:
            keep_indices = [i for i, r in enumerate(self.reqs) if not r.finished()]
        self.reqs = [self.reqs[i] for i in keep_indices]
        self.out_cache_loc = None

    def is_empty(self):
        return not self.reqs


def test_fast_path_does_not_double_free_req_finished_by_drain():
    victim = DFReq("victim")
    other = DFReq("other")
    running = [victim, other]  # both in flight at the start
    freed = set()
    double_freed = []

    def release_kv(req):
        if req.name in freed:
            double_freed.append(req.name)
        freed.add(req.name)

    s = new_scheduler_for_async_loop()
    s.running = True
    s.pause_state = PauseState()
    s.async_pending = None
    s.async_decode_min_batch_size = 2
    s.cur_batch = None
    s.last_batch = None
    s.recv_requests = lambda: []
    s.take_deferred_request_payloads = lambda: []
    s.process_input_requests = lambda r: None
    s.batch_is_decode = lambda b: True
    s.self_check_during_idle = lambda: None
    s.self_check_during_busy = lambda: None
    s.run_batch_launch = lambda b: ("sched_output", "pending_step")
    # real drain helper -> exercises the real fast-path ordering under test
    s.resolve_pending_async = OmniScheduler.resolve_pending_async.__get__(s)

    # Resolving a step finishes the next scheduled req and frees its KV (mirrors
    # process_batch_result_decode -> release_kv_cache). other finishes first
    # (bs 2 -> 1), then victim finishes in the bs=1 fast-path drain.
    finish_order = [other, victim]

    def resolve_and_process(pb, ps, pstep):
        if finish_order:
            r = finish_order.pop(0)
            r.done = True
            release_kv(r)
            if r in running:
                running.remove(r)

    s.resolve_and_process = resolve_and_process

    s.run_batch = lambda b: object()  # not _FAILED_BATCH_RESULT

    def process_batch_result(b, r):
        # process_batch_result_decode frees any req that is finished() at this
        # step. For a stale batch carrying a req the drain already finished,
        # this is the double free.
        for req in b.reqs:
            if req.finished():
                release_kv(req)

    s.process_batch_result = process_batch_result

    state = {"i": 0}

    def gnb():
        state["i"] += 1
        if not running:
            s.running = False
            return None
        return DFBatch(list(running))

    s.get_next_batch_to_run = gnb
    s.event_loop_async_decode()

    assert not double_freed, f"KV double-freed (stale fast-path batch): {double_freed}"


def scaffold_async_loop(*, async_pending=None):
    s = new_scheduler_for_async_loop()
    s.running = True
    s.pause_state = PauseState()
    s.async_pending = async_pending
    s.async_decode_min_batch_size = 2
    s.cur_batch = None
    s.last_batch = None
    s.recv_requests = lambda: []
    s.take_deferred_request_payloads = lambda: []
    s.process_input_requests = lambda r: None
    s.batch_is_decode = lambda b: True
    s.self_check_during_idle = lambda: None
    s.self_check_during_busy = lambda: None
    s.resolve_pending_async = OmniScheduler.resolve_pending_async.__get__(s)
    return s


def test_resolved_steps_are_released_before_the_next_launch_or_idle() -> None:
    """Resolved decode steps and their request payloads stayed alive while the scheduler waited for work."""
    scheduler = scaffold_async_loop()
    runner = StubRunner()
    steps: list[weakref.ReferenceType[PendingStep]] = []
    outputs: list[weakref.ReferenceType[SchedulerOutput]] = []

    def launch(batch: FakeBatch) -> tuple[SchedulerOutput, PendingStep]:
        output = make_sched_output(len(batch.reqs))
        step = runner.execute_launch(output)
        assert step is not None
        steps.append(weakref.ref(step))
        outputs.append(weakref.ref(output))
        return output, step

    def batches() -> Iterator[FakeBatch | None]:
        yield FakeBatch(2)
        yield FakeBatch(2)
        assert steps[0]() is None and outputs[0]() is None
        assert steps[1]() is scheduler.async_pending.device_step
        yield None

    def idle() -> None:
        assert runner.resolve_calls == 2
        assert steps[1]() is None and outputs[1]() is None
        scheduler.running = False

    scheduler.model_runner = runner
    scheduler.stream_output_builder = None
    scheduler.run_batch_launch = launch
    scheduler.process_batch_result = lambda batch, result: None
    scheduler.get_next_batch_to_run = batches().__next__
    scheduler.sleep_during_idle = idle
    scheduler.event_loop_async_decode()


def test_a_small_beam_batch_launches_behind_the_pending_step():
    """Draining first could finish a row of the prepared batch, and a batch with beam member rows cannot drop one."""
    greedy = DFReq("greedy")
    beam_leader = DFReq("beam_leader")
    running = [greedy, beam_leader]
    # The greedy request finishes first and leaves the batch under the minimum; the beam leader then finishes in the step still pending.
    finish_order = [greedy, beam_leader]
    launched = []

    def get_next_batch_to_run():
        if not running:
            s.running = False
            return None
        else:
            batch = DFBatch(running)
            batch.beam_tail = object()
            return batch

    def run_batch_launch(batch):
        launched.append([request.name for request in batch.reqs])
        return ("sched_output", "pending_step")

    def resolve_and_process(batch, scheduler_output, device_step):
        if finish_order:
            request = finish_order.pop(0)
            request.done = True
            running.remove(request)
        else:
            pass

    s = scaffold_async_loop()
    s.get_next_batch_to_run = get_next_batch_to_run
    s.run_batch_launch = run_batch_launch
    s.resolve_and_process = resolve_and_process

    s.event_loop_async_decode()

    assert launched == [
        ["greedy", "beam_leader"],
        ["greedy", "beam_leader"],
        ["beam_leader"],
    ]
    assert s.async_pending is None


def test_async_path_launch_failure_calls_handle_batch_failure():
    failures = []
    s = scaffold_async_loop()

    def launch(b):
        raise RuntimeError("launch boom")

    s.run_batch_launch = launch
    s.resolve_and_process = lambda *a, **kw: None
    s.handle_batch_failure = lambda b, exc: failures.append((b, type(exc), str(exc)))

    batch = FakeBatch(2)
    batches = [batch]
    state = {"i": 0}

    def gnb():
        i = state["i"]
        state["i"] += 1
        if i >= 0:
            s.running = False
        return batches[i] if i < len(batches) else None

    s.get_next_batch_to_run = gnb
    s.event_loop_async_decode()

    assert failures == [(batch, RuntimeError, "launch boom")]
    # launch failed before async_pending was set; prev state preserved.
    assert s.async_pending is None


def test_async_path_resolve_failure_calls_handle_batch_failure():
    failures = []
    prev_batch = FakeBatch(2)
    s = scaffold_async_loop(
        async_pending=PendingDecode(
            batch=prev_batch, scheduler_output="prev_sched", device_step="prev_step"
        ),
    )

    s.run_batch_launch = lambda b: ("sched_output", "pending_step")

    def resolve(pb, ps, pstep):
        raise RuntimeError("resolve boom")

    s.resolve_and_process = resolve
    s.handle_batch_failure = lambda b, exc: failures.append((b, type(exc), str(exc)))

    new_batch = FakeBatch(2)
    batches = [new_batch]
    state = {"i": 0}

    def gnb():
        i = state["i"]
        state["i"] += 1
        if i >= 0:
            s.running = False
        return batches[i] if i < len(batches) else None

    s.get_next_batch_to_run = gnb
    s.event_loop_async_decode()

    assert failures == [(prev_batch, RuntimeError, "resolve boom")]
    # launch succeeded; async_pending was rotated to the new batch.
    assert s.async_pending is not None
    assert s.async_pending.batch is new_batch


def test_drain_resolve_failure_calls_handle_batch_failure():
    failures = []
    stranded_batch = FakeBatch(2)
    s = OmniScheduler.__new__(OmniScheduler)
    s.enable_overlap = False
    s.async_pending = PendingDecode(
        batch=stranded_batch, scheduler_output="sched", device_step="step"
    )

    def resolve(pb, ps, pstep):
        raise RuntimeError("drain boom")

    s.resolve_and_process = resolve
    s.handle_batch_failure = lambda b, exc: failures.append((b, type(exc), str(exc)))

    OmniScheduler.resolve_pending_async(s)

    assert failures == [(stranded_batch, RuntimeError, "drain boom")]
    assert s.async_pending is None


class MixedBatch:
    def __init__(self, lens, done, lp_start_lens=None, logprob=None):
        self.beam_tail = None
        self.forward_mode = types.SimpleNamespace(
            is_decode=lambda: False, is_extend=lambda: True
        )
        logprob = logprob or [False] * len(lens)
        self.reqs = [
            types.SimpleNamespace(
                finished=lambda d=d: d,
                return_logprob=lp,
                is_retracted=False,
            )
            for d, lp in zip(done, logprob)
        ]
        self.extend_lens = list(lens)
        self.extend_num_tokens = sum(lens)
        self.prefix_lens = [10 * (i + 1) for i in range(len(lens))]
        self.extend_logprob_start_lens = (
            list(lp_start_lens) if lp_start_lens else [0] * len(lens)
        )
        self.out_cache_loc = torch.arange(100, 100 + sum(lens))
        self.input_ids = torch.arange(sum(lens))
        self.input_embeds = None
        self.replace_embeds = None
        self.mix_running_indices = None
        self.prefill_input_ids_cpu = None
        self.decoding_reqs = None
        self.return_logprob = any(logprob)
        if self.return_logprob:
            self.extend_input_logprob_token_ids = torch.tensor(
                [
                    100 * (i + 1) + k
                    for i, (length, start) in enumerate(
                        zip(self.extend_lens, self.extend_logprob_start_lens)
                    )
                    for k in range(length - start)
                ]
            )
        else:
            self.extend_input_logprob_token_ids = None

    def filter_batch(self, keep_indices):
        self.reqs = [self.reqs[i] for i in keep_indices]
        self.out_cache_loc = None
        self.return_logprob = any(r.return_logprob for r in self.reqs)


def drop_stale_scheduler():
    return OmniScheduler.__new__(OmniScheduler)


def test_drop_stale_overrun_mixed_reslices_per_token():
    s = drop_stale_scheduler()
    batch = MixedBatch(lens=[3, 1, 1], done=[False, True, False])
    out = s.drop_stale_overrun(batch)
    assert out is batch
    assert out.out_cache_loc.tolist() == [100, 101, 102, 104]
    assert out.input_ids.tolist() == [0, 1, 2, 4]
    assert out.extend_lens == [3, 1]
    assert out.extend_num_tokens == 4
    assert out.prefix_lens == [10, 30]
    assert out.extend_input_logprob_token_ids is None


def test_drop_stale_overrun_extend_multitoken_drop():
    s = drop_stale_scheduler()
    batch = MixedBatch(lens=[2, 3], done=[True, False])
    out = s.drop_stale_overrun(batch)
    assert out.out_cache_loc.tolist() == [102, 103, 104]
    assert out.input_ids.tolist() == [2, 3, 4]
    assert out.extend_lens == [3]
    assert out.extend_num_tokens == 3
    assert out.prefix_lens == [20]


def test_drop_stale_overrun_reslices_deferred_prefill_tokens():
    s = drop_stale_scheduler()
    batch = MixedBatch(lens=[2, 3], done=[True, False])
    batch.prefill_input_ids_cpu = batch.input_ids
    batch.input_ids = None

    out = s.drop_stale_overrun(batch)

    assert out.input_ids is None
    assert out.prefill_input_ids_cpu.tolist() == [2, 3, 4]


def test_drop_stale_overrun_rejects_mixed_deferred_prefill():
    s = drop_stale_scheduler()
    batch = MixedBatch(lens=[2, 3], done=[True, False])
    batch.mix_running_indices = torch.tensor([1])

    with pytest.raises(RuntimeError, match="mixed chunked-prefill"):
        s.drop_stale_overrun(batch)


def test_drop_stale_overrun_reslices_logprob_token_ids():
    s = drop_stale_scheduler()
    batch = MixedBatch(
        lens=[3, 2, 2],
        done=[False, True, False],
        lp_start_lens=[1, 0, 2],
        logprob=[True, True, True],
    )
    assert batch.extend_input_logprob_token_ids.tolist() == [100, 101, 200, 201]
    out = s.drop_stale_overrun(batch)
    assert out.extend_input_logprob_token_ids.tolist() == [100, 101]
    assert out.extend_lens == [3, 2]
    assert out.extend_logprob_start_lens == [1, 2]


def test_drop_stale_overrun_drops_last_logprob_req():
    s = drop_stale_scheduler()
    batch = MixedBatch(lens=[2, 2], done=[True, False], logprob=[True, False])
    out = s.drop_stale_overrun(batch)
    assert out.return_logprob is False
    assert out.extend_input_logprob_token_ids is None


def test_drop_stale_overrun_filters_decoding_reqs():
    # dropped folded-decode row must also be removed from decoding_reqs
    s = drop_stale_scheduler()
    batch = MixedBatch(lens=[3, 1, 1], done=[False, True, False])
    batch.decoding_reqs = [batch.reqs[1], batch.reqs[2]]
    live_decode = batch.reqs[2]
    out = s.drop_stale_overrun(batch)
    assert out.decoding_reqs == [live_decode]


class RunningBatch:
    def __init__(
        self, request_count: int, *, batch_is_full: bool = False, finished: int = 0
    ) -> None:
        self.reqs = [DFReq(f"running-{index}") for index in range(request_count)]
        for req in self.reqs[:finished]:
            req.done = True
        self.batch_is_full = batch_is_full
        self.is_prefill_only = False

    def is_empty(self) -> bool:
        return not self.reqs

    def batch_size(self) -> int:
        return len(self.reqs)


def scaffold_resolve_before_prefill(
    events: list[str], *, async_pending: PendingDecode | None
) -> OmniScheduler:
    s = scaffold_async_loop(async_pending=async_pending)
    s.async_decode_resolve_before_prefill = True
    s.dllm_config = None
    s._prefill_decode_interval_remaining = (
        0  # noqa: leading-underscore  # production name
    )
    s.enable_priority_preemption = False
    s.is_hybrid_swa = False
    s.enable_hisparse = False
    s.min_free_slots_delayer = None
    s.prefill_coalesce_requests = 0
    s.running_batch = RunningBatch(2)
    s.get_num_allocatable_reqs = lambda running_bs, running_batch: 4
    s.waiting_queue = [object()]
    s.process_admin_requests = lambda: events.append("admin")
    s.resolve_and_process = lambda *args: events.append("resolve")
    s.process_batch_result = lambda batch, result: None

    def launch(batch: FakeBatch) -> tuple[str, str]:
        events.append("launch")
        return "sched_output", "pending_step"

    def run_batch(batch: FakeBatch) -> object:
        events.append("prefill")
        return object()

    s.run_batch_launch = launch
    s.run_batch = run_batch
    return s


def in_flight_step() -> PendingDecode:
    return PendingDecode(
        batch=FakeBatch(2), scheduler_output="prev_sched", device_step="prev_step"
    )


def schedule_once(
    s: OmniScheduler, events: list[str], batch: FakeBatch, *, is_decode: bool
) -> None:
    s.batch_is_decode = lambda selected: is_decode

    def get_next_batch_to_run() -> FakeBatch:
        events.append("schedule")
        s.running = False
        return batch

    s.get_next_batch_to_run = get_next_batch_to_run


@pytest.mark.parametrize("use_fish_builder", [False, True])
def test_a_predicted_prefill_resolves_first_then_receives_again_before_selecting(
    use_fish_builder: bool,
) -> None:
    events: list[str] = []
    s = scaffold_resolve_before_prefill(events, async_pending=in_flight_step())
    if use_fish_builder:
        s.async_decode_resolve_before_prefill = False
        builder = FishS2ProEngineBuilder(
            max_new_tokens=32, ras_window=4, enable_async_decode=True
        )
        builder.stream_output_builder = None
        for name, value in builder.extra_scheduler_kwargs().items():
            setattr(s, name, value)
    else:
        pass
    late_request = object()
    receives = iter(([], [late_request]))
    s.recv_requests = lambda: events.append("receive") or next(receives)
    s.process_input_requests = lambda requests: s.waiting_queue.extend(requests)
    selected_waiting: list[list[object]] = []

    def get_next_batch_to_run() -> FakeBatch:
        events.append("schedule")
        selected_waiting.append(list(s.waiting_queue))
        s.running = False
        return FakeBatch(1)

    s.batch_is_decode = lambda batch: False
    s.get_next_batch_to_run = get_next_batch_to_run
    s.event_loop_async_decode()

    assert events == [
        "admin",
        "receive",
        "resolve",
        "admin",
        "receive",
        "schedule",
        "prefill",
    ]
    assert late_request in selected_waiting[0]
    assert s.async_pending is None


@pytest.mark.parametrize(
    ("interval_remaining", "batch_is_full", "has_waiting", "has_chunked_request"),
    [
        pytest.param(1, False, True, False, id="interval-not-reached"),
        pytest.param(0, True, True, False, id="running-batch-full"),
        pytest.param(0, False, False, False, id="nothing-waiting"),
    ],
)
def test_lookahead_continues_when_no_prefill_is_expected(
    interval_remaining: int,
    batch_is_full: bool,
    has_waiting: bool,
    has_chunked_request: bool,
) -> None:
    events: list[str] = []
    s = scaffold_resolve_before_prefill(events, async_pending=in_flight_step())
    s._prefill_decode_interval_remaining = (
        interval_remaining  # noqa: leading-underscore  # production name
    )
    s.running_batch = RunningBatch(2, batch_is_full=batch_is_full)
    s.waiting_queue = [object()] if has_waiting else []
    s.chunked_reqs = (
        chunked_request_list(DFReq("chunked"))
        if has_chunked_request
        else chunked_request_list()
    )
    schedule_once(s, events, FakeBatch(2), is_decode=True)

    s.event_loop_async_decode()

    assert events == ["admin", "schedule", "launch", "resolve"]


def test_a_full_running_batch_with_a_finished_request_expects_a_prefill() -> None:
    events: list[str] = []
    s = scaffold_resolve_before_prefill(events, async_pending=in_flight_step())
    s.running_batch = RunningBatch(2, batch_is_full=True, finished=1)
    s.waiting_queue = [object()]
    schedule_once(s, events, FakeBatch(1), is_decode=False)

    s.event_loop_async_decode()

    assert events == ["admin", "resolve", "admin", "schedule", "prefill"]


def test_a_chunked_request_resolves_first_even_with_nothing_waiting() -> None:
    events: list[str] = []
    s = scaffold_resolve_before_prefill(events, async_pending=in_flight_step())
    s.waiting_queue = []
    s.chunked_reqs = chunked_request_list(DFReq("chunked"))
    schedule_once(s, events, FakeBatch(1), is_decode=False)

    s.event_loop_async_decode()

    assert events == ["admin", "resolve", "admin", "schedule", "prefill"]


def test_a_coalescing_hold_keeps_the_lookahead() -> None:
    events: list[str] = []
    s = scaffold_resolve_before_prefill(events, async_pending=in_flight_step())
    s.prefill_coalesce_requests = 8
    s.prefill_coalesce_when_idle = False
    s.prefill_coalesce_requires_pending_builds = False
    s.prefill_coalesce_wait_s = 60.0
    s.waiting_queue = [types.SimpleNamespace(_coalesce_enqueue_t=time.perf_counter())]
    schedule_once(s, events, FakeBatch(2), is_decode=True)

    s.event_loop_async_decode()

    assert events == ["admin", "schedule", "launch", "resolve"]


def test_a_wrong_prefill_guess_launches_the_decode_without_a_step_in_flight() -> None:
    events: list[str] = []
    s = scaffold_resolve_before_prefill(events, async_pending=in_flight_step())
    schedule_once(s, events, FakeBatch(2), is_decode=True)

    s.event_loop_async_decode()

    assert events == ["admin", "resolve", "admin", "schedule", "launch"]
    assert s.async_pending is not None


def test_a_missed_prefill_falls_back_to_resolving_after_selection() -> None:
    events: list[str] = []
    s = scaffold_resolve_before_prefill(events, async_pending=in_flight_step())
    s._prefill_decode_interval_remaining = (
        2  # noqa: leading-underscore  # production name
    )

    def drop_stale_overrun(batch: FakeBatch) -> FakeBatch:
        events.append("drop stale")
        return batch

    s.drop_stale_overrun = drop_stale_overrun
    schedule_once(s, events, FakeBatch(1), is_decode=False)

    s.event_loop_async_decode()

    assert events == ["admin", "schedule", "resolve", "drop stale", "prefill"]


def test_both_session_steps_in_flight_resolve_in_launch_order() -> None:
    events: list[str] = []
    older, newer = in_flight_step(), in_flight_step()
    s = scaffold_resolve_before_prefill(events, async_pending=newer)
    s.session_bridge = object()
    s.previous_pending_decode = older
    names = {id(older): "older", id(newer): "newer"}
    s.wait_async_device = lambda batch, step: events.append("wait")
    s.process_owned_async = lambda pending: events.append(names[id(pending)])
    schedule_once(s, events, FakeBatch(1), is_decode=False)

    s.event_loop_async_decode()

    assert events == [
        "admin",
        "wait",
        "older",
        "wait",
        "newer",
        "admin",
        "schedule",
        "prefill",
    ]
    assert s.previous_pending_decode is None
    assert s.async_pending is None


def test_a_failing_early_resolve_is_handled_and_the_loop_goes_on() -> None:
    events: list[str] = []
    pending = in_flight_step()
    s = scaffold_resolve_before_prefill(events, async_pending=pending)
    failures: list[object] = []

    def resolve_and_process(*args: object) -> None:
        events.append("resolve")
        raise RuntimeError("device error")

    s.resolve_and_process = resolve_and_process
    s.handle_batch_failure = lambda batch, exc: failures.append(batch)
    schedule_once(s, events, FakeBatch(1), is_decode=False)

    s.event_loop_async_decode()

    assert events == ["admin", "resolve", "admin", "schedule", "prefill"]
    assert failures == [pending.batch]


def test_requests_finished_by_the_early_resolve_stay_out_of_the_next_batch() -> None:
    events: list[str] = []
    s = scaffold_resolve_before_prefill(events, async_pending=in_flight_step())
    requests = [DFReq("finishing"), DFReq("running")]

    def resolve_and_process(*args: object) -> None:
        events.append("resolve")
        requests[0].done = True

    s.resolve_and_process = resolve_and_process
    selected: list[list[str]] = []

    def get_next_batch_to_run() -> FakeBatch:
        events.append("schedule")
        selected.append([req.name for req in requests if not req.finished()])
        s.running = False
        return FakeBatch(1)

    s.batch_is_decode = lambda batch: False
    s.get_next_batch_to_run = get_next_batch_to_run

    s.event_loop_async_decode()

    assert events == ["admin", "resolve", "admin", "schedule", "prefill"]
    assert selected == [["running"]]


def test_a_pause_during_the_early_resolve_skips_selection() -> None:
    events: list[str] = []
    s = scaffold_resolve_before_prefill(events, async_pending=in_flight_step())

    def resolve_and_process(*args: object) -> None:
        events.append("resolve")
        s.pause_state.pause()

    def process_admin_requests() -> None:
        events.append("admin")
        if events.count("admin") == 3:
            s.running = False
        else:
            pass

    s.resolve_and_process = resolve_and_process
    s.process_admin_requests = process_admin_requests
    schedule_once(s, events, FakeBatch(1), is_decode=False)

    s.event_loop_async_decode()

    assert events == ["admin", "resolve", "admin", "admin"]


def test_with_the_parameter_off_the_prediction_is_never_consulted() -> None:
    events: list[str] = []
    s = scaffold_resolve_before_prefill(events, async_pending=in_flight_step())
    s.async_decode_resolve_before_prefill = False

    def is_prefill_expected() -> bool:
        raise AssertionError("predicted with the parameter off")

    s.is_prefill_expected = is_prefill_expected
    schedule_once(s, events, FakeBatch(2), is_decode=True)

    s.event_loop_async_decode()

    assert events == ["admin", "schedule", "launch", "resolve"]


@pytest.mark.parametrize("interval_remaining", [0, 1, 4])
def test_the_prediction_defers_exactly_when_upstream_defers(
    interval_remaining: int,
) -> None:
    s = scaffold_resolve_before_prefill([], async_pending=in_flight_step())
    s._prefill_decode_interval_remaining = (
        interval_remaining  # noqa: leading-underscore  # production name
    )
    upstream_state = types.SimpleNamespace(
        _prefill_decode_interval_remaining=interval_remaining,  # noqa: leading-underscore  # production name
        prefill_decode_interval_min_bs=0,
    )

    expected = not Scheduler._should_defer_prefill(  # noqa: leading-underscore  # production name
        upstream_state, s.running_batch
    )

    assert s.is_prefill_expected() is expected
    assert (
        s._prefill_decode_interval_remaining  # noqa: leading-underscore  # production name
        == interval_remaining
    )


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        pytest.param({}, True, id="all-gates-open"),
        pytest.param({"is_mixed_chunk": True}, False, id="mixed-chunk"),
        pytest.param({"dllm_config": object()}, False, id="dllm"),
        pytest.param({"waiting_queue": []}, False, id="nothing-waiting"),
        pytest.param(
            {"running_batch": RunningBatch(2, batch_is_full=True)}, False, id="full"
        ),
        pytest.param(
            {
                "running_batch": RunningBatch(2, batch_is_full=True),
                "enable_priority_preemption": True,
            },
            True,
            id="full-with-preemption",
        ),
        pytest.param(
            {
                "running_batch": RunningBatch(2, batch_is_full=True),
                "is_hybrid_swa": True,
            },
            True,
            id="full-with-hybrid-swa",
        ),
        pytest.param(
            {
                "running_batch": RunningBatch(2, batch_is_full=True),
                "enable_hisparse": True,
            },
            True,
            id="full-with-hisparse",
        ),
        pytest.param(
            {"running_batch": RunningBatch(0, batch_is_full=True)},
            True,
            id="stale-full-flag-on-an-empty-batch",
        ),
        pytest.param(
            {"get_num_allocatable_reqs": lambda running_bs, running_batch: 0},
            False,
            id="no-request-slot",
        ),
        pytest.param(
            {
                "get_num_allocatable_reqs": lambda running_bs, running_batch: 0,
                "enable_priority_preemption": True,
            },
            True,
            id="no-request-slot-with-preemption",
        ),
        pytest.param(
            {
                "min_free_slots_delayer": types.SimpleNamespace(
                    should_delay=lambda running_bs, num_allocatable_reqs: True
                )
            },
            False,
            id="min-free-slots-delay",
        ),
        pytest.param(
            {
                "chunked_reqs": chunked_request_list(DFReq("chunked")),
                "waiting_queue": [],
            },
            True,
            id="chunked",
        ),
    ],
)
def test_the_prediction_follows_each_upstream_gate(
    change: dict[str, object], expected: bool
) -> None:
    s = scaffold_resolve_before_prefill([], async_pending=in_flight_step())
    for name, value in change.items():
        setattr(s, name, value)

    assert s.is_prefill_expected() is expected


def test_the_prediction_follows_the_retract_test_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = scaffold_resolve_before_prefill([], async_pending=in_flight_step())
    monkeypatch.setattr(omni_scheduler, "TEST_RETRACT", True)
    monkeypatch.setattr(omni_scheduler, "TEST_RETRACT_NO_PREFILL_BS", 1)

    assert s.is_prefill_expected() is False

    monkeypatch.setattr(omni_scheduler, "TEST_RETRACT_NO_PREFILL_BS", 2)

    assert s.is_prefill_expected() is True


@pytest.mark.parametrize(
    "unsupported_state",
    ["chunked_req", "decoding_reqs", "is_prefill_only", "return_logprob"],
)
def test_async_prefill_rejects_partial_or_special_batches(unsupported_state):
    scheduler = object.__new__(OmniScheduler)
    scheduler.async_prefill = True
    scheduler.mixed_prefill_decode = False
    scheduler.session_bridge = None
    scheduler.chunked_reqs = chunked_request_list()
    batch = types.SimpleNamespace(
        forward_mode=types.SimpleNamespace(is_extend=lambda: True),
        chunked_req=None,
        decoding_reqs=[],
        is_prefill_only=False,
        return_logprob=False,
        reqs=[types.SimpleNamespace(beam_group=None)],
    )
    assert scheduler.is_async_prefill_batch(batch)
    setattr(batch, unsupported_state, True)
    assert not scheduler.is_async_prefill_batch(batch)


@pytest.mark.parametrize("has_chunked_request", [False, True])
def test_async_prefill_carries_running_rows_only_with_whole_prompts(
    has_chunked_request: bool,
) -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.async_prefill = True
    scheduler.mixed_prefill_decode = True
    scheduler.session_bridge = None
    scheduler.chunked_reqs = chunked_request_list()
    request = types.SimpleNamespace(beam_group=None)
    batch = types.SimpleNamespace(
        forward_mode=types.SimpleNamespace(is_extend=lambda: True),
        chunked_req=request if has_chunked_request else None,
        decoding_reqs=[request],
        is_prefill_only=False,
        return_logprob=False,
        reqs=[request, request],
    )

    assert scheduler.is_async_prefill_batch(batch) is not has_chunked_request


def test_async_prefill_runs_a_beam_leader_synchronously():
    """A beam leader's first selection spawns its member rows, which the next forward must already see."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.async_prefill = True
    scheduler.session_bridge = None
    scheduler.chunked_reqs = chunked_request_list()
    batch = types.SimpleNamespace(
        forward_mode=types.SimpleNamespace(is_extend=lambda: True),
        chunked_req=None,
        decoding_reqs=[],
        is_prefill_only=False,
        return_logprob=False,
        reqs=[
            types.SimpleNamespace(beam_group=None),
            types.SimpleNamespace(beam_group="group"),
        ],
    )
    assert not scheduler.is_async_prefill_batch(batch)


@pytest.mark.parametrize(
    (
        "available_tokens",
        "finish_on_resolve",
        "forced",
        "expected_drain",
        "expected_retract",
        "already_finished",
    ),
    [
        (16, False, False, False, False, False),
        (0, False, False, True, True, False),
        (0, True, False, True, False, False),
        (16, False, True, True, True, False),
        (16, False, False, False, False, True),
    ],
)
def test_retract_commits_pending_outputs_and_rechecks_capacity(
    monkeypatch: pytest.MonkeyPatch,
    available_tokens: int,
    finish_on_resolve: bool,
    forced: bool,
    expected_drain: bool,
    expected_retract: bool,
    already_finished: bool,
) -> None:
    monkeypatch.setattr(upstream_scheduler, "TEST_RETRACT", forced)
    monkeypatch.setattr(upstream_scheduler, "TEST_RETRACT_INTERVAL", 1)
    monkeypatch.setattr(omni_scheduler, "TEST_RETRACT", forced)
    monkeypatch.setattr(omni_scheduler, "TEST_RETRACT_INTERVAL", 1)
    requests = [
        types.SimpleNamespace(
            rid=f"request-{index}",
            origin_input_ids=[1],
            output_ids=[2],
            codes=[[2, 3]],
            done=False,
            is_retracted=False,
            inflight_steps=0,
            beam_group=None,
            next_output_finishes_by_length=lambda: False,
        )
        for index in range(2)
    ]
    requests[0].done = already_finished
    capacity = [available_tokens]
    retracted = []
    prepared = []
    batch = types.SimpleNamespace(reqs=list(requests), batch_is_full=True)
    batch.filter_batch = lambda reqs_to_exclude=None: setattr(
        batch,
        "reqs",
        [
            request
            for request in batch.reqs
            if not request.done
            and (reqs_to_exclude is None or request not in reqs_to_exclude)
        ],
    )
    batch.batch_size = lambda: len(batch.reqs)
    batch.is_empty = lambda: not batch.reqs
    batch.new_tokens_required_next_decode = lambda selected_indices=None: len(
        batch.reqs
    )
    allocator = types.SimpleNamespace(
        pools_share_memory=False,
        check_decode_capacity=lambda **arguments: (
            capacity[0] >= arguments["num_tokens"]
        ),
        available_size=lambda: capacity[0],
        state_slots=None,
    )
    batch.tree_cache = types.SimpleNamespace(
        req_to_token_pool=types.SimpleNamespace(),
        token_to_kv_pool_allocator=allocator,
    )
    batch.spec_algorithm = None
    batch.token_to_kv_pool_allocator = allocator
    batch.check_decode_mem = types.MethodType(ScheduleBatch.check_decode_mem, batch)
    batch.prepare_for_decode = lambda: prepared.extend(batch.reqs)

    def retract_decode(
        *,
        batch: types.SimpleNamespace,
        request_retirer: object,
    ) -> tuple[list[types.SimpleNamespace], float, list[types.SimpleNamespace]]:
        assert request_retirer is scheduler.request_retirer
        victim = batch.reqs.pop()
        # note (0xtoward): both rails include the completed launch before KV is freed.
        assert victim.output_ids == [2, 5]
        assert victim.codes == [[2, 3], [5, 7]]
        victim.is_retracted = True
        retracted.append(victim)
        capacity[0] += 8
        return [victim], 0.5, []

    monkeypatch.setattr(upstream_scheduler, "retract_decode", retract_decode)
    scheduler = OmniScheduler.__new__(OmniScheduler)
    scheduler.async_pending = PendingDecode(
        batch=batch, scheduler_output=None, device_step=None
    )
    scheduler.forward_ct = 1
    scheduler.enable_skip_finishing_decode = False
    scheduler.uocr_runtime = None
    scheduler.decode_offload_manager = None
    scheduler.request_retirer = object()
    scheduler.token_to_kv_pool_allocator = allocator
    scheduler.tree_cache = batch.tree_cache
    scheduler.metrics_reporter = types.SimpleNamespace(
        num_retracted_reqs=0,
        enable_metrics=False,
    )
    scheduler.new_token_ratio_tracker = types.SimpleNamespace(
        current=0.8, decay_step=lambda: None
    )
    queued = []
    scheduler._add_request_to_queue = lambda request, is_retracted: queued.append(  # noqa: leading-underscore  # upstream contract
        request
    )
    drained = []

    def resolve_pending_async() -> None:
        drained.append(True)
        scheduler.async_pending = None
        for request in requests:
            request.output_ids.append(5)
            request.codes.append([5, 7])
        if finish_on_resolve:
            requests[0].done = True
            capacity[0] += 8
        else:
            pass

    scheduler.resolve_pending_async = resolve_pending_async
    result = scheduler.update_running_batch(batch)

    assert result is batch
    assert bool(drained) is expected_drain
    assert bool(retracted) is expected_retract
    assert queued == retracted
    assert prepared == batch.reqs
    assert all(not request.done for request in prepared)
    assert batch.batch_is_full is not (
        finish_on_resolve or already_finished or expected_retract
    )
    if expected_drain:
        assert all(request.output_ids == [2, 5] for request in requests)
    else:
        assert scheduler.async_pending is not None
        assert all(request.output_ids == [2] for request in requests)


def test_async_prefill_runs_prefill_hook_before_publishing_tokens():
    runner = StubRunner()
    build_forward_batch = runner.build_forward_batch
    events = []

    def build_prefill(scheduler_output):
        forward_batch, schedule_batch, _ = build_forward_batch(scheduler_output)
        return forward_batch, schedule_batch, True

    def finish_prefill(*arguments):
        events.append("prefill")

    publish_next_tokens = runner.publish_next_tokens

    def publish(*arguments):
        events.append("publish")
        return publish_next_tokens(*arguments)

    runner.build_forward_batch = build_prefill
    runner.post_prefill = finish_prefill
    runner.publish_next_tokens = publish
    with patch_event(ready=True):
        step = runner.execute_launch(make_sched_output(1))
        assert step is not None
        assert events == ["prefill", "publish"]
        runner.execute_resolve(step)
    assert events == ["prefill", "publish"]


def test_zero_admission_wait_does_not_block_prefill_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model's zero wait must release its ready prefill without waiting on unfinished builds."""
    scheduler = new_scheduler_for_async_loop()
    scheduler.async_prefill = True
    scheduler.aborted_request_ids = set()
    scheduler.admit_or_defer_built_request = mock.Mock()
    completed = Future()
    completed.set_result("built-request")
    unfinished = Future()
    ready_admission = Future()
    ready_admission.set_result(None)
    deferred = types.SimpleNamespace(ready=ready_admission)
    scheduler.pending_request_builds = {
        "unfinished": ("unfinished-payload", False, unfinished),
        "completed": ("completed-payload", False, completed),
    }
    scheduler.pending_request_admissions = {"ready": ("ready-payload", False, deferred)}
    scheduler.request_build_admission_wait_s = 0.0
    scheduler.waiting_queue = [mock.Mock()]
    wait = mock.Mock(side_effect=AssertionError("prefill release waited on a build"))
    monkeypatch.setattr(omni_scheduler, "wait_futures", wait)
    scheduler.admit_imminent_request_builds()
    wait.assert_not_called()
    assert len(scheduler.waiting_queue) == 1

    assert [
        call.args[0] for call in scheduler.admit_or_defer_built_request.call_args_list
    ] == ["completed-payload", "ready-payload"]
    assert list(scheduler.pending_request_builds) == ["unfinished"]
    assert not scheduler.pending_request_admissions
