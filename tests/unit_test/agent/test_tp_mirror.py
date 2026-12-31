# SPDX-License-Identifier: Apache-2.0
"""CPU tests for TP rank mirroring over a pipe."""

from __future__ import annotations

import multiprocessing
import threading
from dataclasses import dataclass, field
from types import SimpleNamespace

from sglang_omni.agent.adapters.tp_mirror import (
    TpMirrorMaster,
    recv_frame,
    run_mirror_loop,
)


@dataclass
class FakeBlock:
    token_ids: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class FakeSamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0


class FakeScheduler:
    def __init__(self) -> None:
        self.prefill_q: list[tuple] = []
        self.decode_q: list[tuple] = []
        self.batch_log: list[tuple] = []
        self.merged_count = 0

    def create_block(self) -> FakeBlock:
        return FakeBlock()

    def submit_prefill(
        self,
        token_ids,
        *,
        write_to,
        cache_view=None,
        return_logits=False,
        pixel_values=None,
        image_grid_thw=None,
        mm_token_type_ids=None,
        mrope_rel=None,
        input_embeds=None,
    ):
        item = (list(token_ids), write_to, list(cache_view or []), return_logits)
        self.prefill_q.append(item)
        return ("fut", len(self.prefill_q))

    def submit_decode(
        self,
        context,
        input_id,
        *,
        forbid_ids=(),
        sampling_params=None,
        return_logits=False,
    ):
        item = (context, int(input_id), sampling_params)
        self.decode_q.append(item)
        return ("fut_dec", input_id)

    def tick(self):
        if self.prefill_q:
            batch_sig = ("prefill", [(p[0], p[3]) for p in self.prefill_q])
            for ids, blk, _view, _rl in self.prefill_q:
                blk.token_ids.extend(ids)
            self.prefill_q.clear()
        elif self.decode_q:
            batch_sig = ("decode", [d[1] for d in self.decode_q])
            for ctx, inp, _sp in self.decode_q:
                ctx.output_block.token_ids.append(inp)
            self.decode_q.clear()
        else:
            batch_sig = ("empty", [])
        self.batch_log.append(batch_sig)
        return batch_sig

    def free_block(self, block) -> None:
        block.token_ids = []

    def merge_blocks(self, left, right) -> FakeBlock:
        self.merged_count += 1
        return FakeBlock(token_ids=[*left.token_ids, *right.token_ids])

    def append_block(self, left, right):
        left.token_ids.extend(right.token_ids)
        return left


def make_context(*, cache_view, output_block):
    return SimpleNamespace(cache_view=list(cache_view), output_block=output_block)


def run_slave_in_thread(slave_sched, child_pipe):
    holder = {}

    def target():
        holder["ticks"] = run_mirror_loop(
            slave_sched,
            child_pipe,
            make_context,
            lambda **kw: FakeSamplingParams(**kw),
        )

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, holder


def test_mirror_prefill_decode_merge_append_free_and_shutdown():
    parent_pipe, child_pipe = multiprocessing.Pipe(duplex=True)
    master_sched = FakeScheduler()
    slave_sched = FakeScheduler()
    thread, holder = run_slave_in_thread(slave_sched, child_pipe)
    master = TpMirrorMaster(master_sched, parent_pipe)

    blk_a = master_sched.create_block()
    fut = master.submit_prefill([10, 11, 12], write_to=blk_a, return_logits=True)
    assert fut[0] == "fut"
    master.tick()

    blk_b = master_sched.create_block()
    master.submit_prefill([20], write_to=blk_b, cache_view=[blk_a])
    master.tick()

    ctx = make_context(cache_view=[blk_a, blk_b], output_block=blk_a)
    master.submit_decode(
        ctx,
        30,
        sampling_params=FakeSamplingParams(temperature=0.7, top_p=0.9),
    )
    ctx_b = make_context(cache_view=[blk_b], output_block=blk_b)
    master.submit_decode(
        ctx_b,
        31,
        forbid_ids=[99],
    )
    master.tick()

    assert master_sched.batch_log == slave_sched.batch_log
    assert holder is not None

    # Find slave blocks via decode output chain check: merge and append mirror cleanly.
    merged = master.merge_block(blk_a, blk_b)
    assert merged.token_ids == [10, 11, 12, 30, 20, 31]
    appended = master.append_block(blk_a, blk_b)
    assert appended is blk_a
    assert blk_a.token_ids == [10, 11, 12, 30, 20, 31]
    master.tick()

    master.free_block(blk_b)
    # Verify both schedulers still agree on subsequent decode after free and merge.
    master.tick()
    assert master_sched.batch_log == slave_sched.batch_log

    master.shutdown()
    thread.join(timeout=3.0)
    assert not thread.is_alive(), "Mirror slave thread did not exit after shutdown"
    assert holder["ticks"] >= 4
    assert recv_frame(parent_pipe) is None
    parent_pipe.close()


def test_mirror_skips_never_used_block_on_free():
    parent_pipe, child_pipe = multiprocessing.Pipe(duplex=True)
    master_sched = FakeScheduler()
    slave_sched = FakeScheduler()
    thread, holder = run_slave_in_thread(slave_sched, child_pipe)
    master = TpMirrorMaster(master_sched, parent_pipe)

    unused = master_sched.create_block()
    master.free_block(unused)
    blk = master_sched.create_block()
    master.submit_prefill([5, 6], write_to=blk)
    master.tick()

    assert slave_sched.batch_log == master_sched.batch_log
    master.shutdown()
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert holder["ticks"] == 1
