# SPDX-License-Identifier: Apache-2.0
"""An answering session on a hybrid model's pools, and checks of what every request reads there and what is free."""

from collections.abc import Iterator
from contextlib import contextmanager
from operator import add
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.shared_session_history import (
    install_shared_session_history,
)
from sglang_omni.scheduling.types import (
    ModelRunnerOutput,
    RequestOutput,
    SchedulerOutput,
)
from tests.unit_test.fixtures.answering_session import AnsweringAdapter
from tests.unit_test.fixtures.hybrid_session_pools import (
    HybridSessionPools,
    hybrid_session_pools,
    recurrent_state,
)
from tests.unit_test.fixtures.session_scheduler import session_scheduler_over_pools


class HybridModelRunner:
    """Runs every batch on the pools' stand-in model, and samples the next token each request's script names; a request without a script fails its batch."""

    blocking_completion = True
    do_nothing = staticmethod(lambda *arguments: None)
    bind_execution_bridge = on_request_finished = on_request_retracted = do_nothing

    def __init__(self, pools: HybridSessionPools) -> None:
        self.pools = pools
        self.token_ids_by_request_id: dict[str, list[int]] = {}
        self.batches: list[list[str]] = []
        # note (Yanchuan): how many tokens each prefill of a request found in the cache and how many it ran.
        self.prefills_by_request_id: dict[str, list[tuple[int, int]]] = {}

    def execute(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        batch = scheduler_output.batch_data
        for request in batch.reqs if batch.forward_mode.is_extend() else ():
            self.prefills_by_request_id.setdefault(request.rid, []).append(
                (request.prefix_len, request.extend_len)
            )
        self.pools.forward(batch)
        rids = scheduler_output.request_ids
        self.batches.append(rids)
        tokens = [self.token_ids_by_request_id[rid].pop(0) for rid in rids]
        outputs = {rid: RequestOutput(rid, token) for rid, token in zip(rids, tokens)}
        return ModelRunnerOutput(outputs, next_token_ids=torch.tensor(tokens))


@contextmanager
def hybrid_answering_scheduler(
    monkeypatch: pytest.MonkeyPatch, answer_history: str
) -> Iterator[OmniScheduler]:
    """A scheduler with four rows and state slots, which one session and three answers fill; everything has to be free once the sessions close."""
    with hybrid_session_pools(
        kv_slot_count=256, state_slot_count=4, request_row_count=4, context_length=128
    ) as pools:
        if answer_history == "shared":
            install_shared_session_history(pools.tree_cache)
        else:
            pass
        with session_scheduler_over_pools(
            monkeypatch,
            AnsweringAdapter(target_kv=Mock()),
            request_pool=pools.request_rows,
            allocator=pools.allocator,
            tree_cache=pools.tree_cache,
            vocab_size=32,
            model_runner=HybridModelRunner(pools),
        ) as scheduler:
            yield scheduler
            scheduler.session_bridge.close_open_sessions()
            assert pools.free_counts() == pools.initial_free_counts


def assert_every_history_is_intact(scheduler: OmniScheduler) -> None:
    """Every session and every answer that holds memory reads exactly its own tokens, also once free memory is used for something else, and its recurrent state comes from exactly those."""
    pools = scheduler.model_runner.pools
    pools.overwrite_free_memory()
    bridge = scheduler.session_bridge
    holders = [
        (answer.request_data.req.kv, answer.request_data.req)
        for answer in bridge.answers_by_request_id.values()
        if answer.request_data.req.kv.holds_kv
    ]
    for session_id, record in pools.tree_cache.session_records().items():
        [last_request] = scheduler.session_controller.get(session_id).turns.values()
        unit = bridge.sessions[session_id].unit
        is_running = unit is not None and unit.session_request.kv is record
        holders.append((record, unit.session_request if is_running else last_request))
    for record, request in holders:
        token_ids = [*request.origin_input_ids, *request.output_ids]
        held_token_ids = token_ids[: record.kv_allocated_len]
        row = pools.request_rows.req_to_token[record.req_pool_idx]
        keys = pools.keys[row[: record.kv_allocated_len].long(), 0, 0]
        assert keys.tolist() == held_token_ids
        assert pools.state_of(record) == recurrent_state(held_token_ids)


def assert_only_live_histories_hold_memory(scheduler: OmniScheduler) -> None:
    pools = scheduler.model_runner.pools
    records = pools.tree_cache.session_records().values()
    held = [sum(record.kv_allocated_len for record in records), *[len(records)] * 2]
    assert [*map(add, pools.free_counts(), held)] == pools.initial_free_counts
