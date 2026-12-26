# SPDX-License-Identifier: Apache-2.0
"""Lend a streaming session's KV history to background answers without copying it, for models that mix full attention with a recurrent state."""

from __future__ import annotations

from dataclasses import dataclass

from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams, MatchResult
from sglang.srt.mem_cache.kv.state_storage import StateSlotsExhausted
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.session.streaming_session import SessionSlot, StreamingSession


@dataclass(kw_only=True, frozen=True)
class HistoryLoan:
    """The history one answer reads, and the session it was taken from."""

    session_id: str
    slot: SessionSlot
    history_length: int


class SharedSessionHistory(StreamingSession):
    """Streaming sessions whose history other requests can read in place. A history its session lets go of is archived: it stays allocated until its last borrower ends.

    This module exists until the engine itself can fork a hybrid session; delete it then.
    """

    def __init__(self, cache: UnifiedRadixCache) -> None:
        super().__init__(cache)
        self.loans_by_request_id: dict[str, HistoryLoan] = {}

    def lend(self, session_id: str, answer_request: Req) -> bool:
        """Start an answer on the session's history as its last step left it; False, with nothing taken, when no request row or state slot is free."""
        slot = self.slots[session_id]
        history_length = slot.kv.kv_committed_len
        assert (
            slot.kv.kv_allocated_len == history_length
        ), f"session {session_id} holds KV slots past its committed history"
        assert (
            len(answer_request.origin_input_ids) == history_length + 1
        ), f"answer {answer_request.rid} is not the history and one sampled token"
        storage = self.cache.kv_storage()
        try:
            acquired_rows = storage.acquire([answer_request])
        except StateSlotsExhausted:
            return False
        if acquired_rows is None:
            return False
        else:
            pass
        [answer_row] = acquired_rows
        request_table = self.cache.req_to_token_pool
        state_sub_pool = self.cache.token_to_kv_pool_allocator.state.sub_pool
        try:
            request_table.write(
                (answer_row, slice(history_length)),
                request_table.req_to_token[slot.kv.req_pool_idx, :history_length],
            )
            # note (Yanchuan): the session's next step rewrites its state in place. The copy is queued on the current stream, and without overlap scheduling every forward runs on that stream too, so it lands after the last step and before the next one.
            storage.copy_state(
                state_sub_pool,
                slot.kv.mamba_pool_idx.unsqueeze(0),
                answer_request.kv.mamba_pool_idx.unsqueeze(0),
            )
        except Exception:
            # note (Yanchuan): the copy allocates device memory and can run out of it; without a loan nothing else would give these back.
            storage.release_state(state_sub_pool, answer_request)
            storage.release_row(answer_request)
            raise
        answer_request.kv.set_row_len(history_length)
        answer_request.kv.protect_prefix(history_length)
        answer_request.kv.mamba_needs_clear = False
        answer_request.skip_radix_cache_insert = True
        self.loans_by_request_id[answer_request.rid] = HistoryLoan(
            session_id=session_id, slot=slot, history_length=history_length
        )
        return True

    def is_borrowing(self, request_id: str) -> bool:
        return request_id in self.loans_by_request_id

    def borrowers_of_archived_history(self, session_id: str) -> list[str]:
        """The answers that read a history the session has let go of, oldest first."""
        return [
            request_id
            for request_id, loan in self.loans_by_request_id.items()
            if loan.session_id == session_id and self.is_archived(loan)
        ]

    def is_archived(self, loan: HistoryLoan) -> bool:
        return self.slots.get(loan.session_id) is not loan.slot

    def is_lent(self, slot: SessionSlot) -> bool:
        return any(loan.slot is slot for loan in self.loans_by_request_id.values())

    def any_holding_kv(self) -> bool:
        return super().any_holding_kv() or bool(self.loans_by_request_id)

    def try_match_prefix(self, params: MatchPrefixParams) -> MatchResult | None:
        request = params.req
        loan = None if request is None else self.loans_by_request_id.get(request.rid)
        if loan is not None:
            # note (Yanchuan): the scheduler frees the state slot of a matched request it does not admit, unless the request belongs to a session. An answer belongs to none, and by then the session's state has moved on, so it cannot be copied again.
            assert (
                request.kv.holds_mamba
            ), f"answer {request.rid} lost its recurrent state before it ran"
            return MatchResult(
                device_prefix_len=loan.history_length,
                last_device_node=loan.slot.virtual_node,
                last_host_node=loan.slot.virtual_node,
                best_match_node=loan.slot.virtual_node,
                cache_protected_len=loan.history_length,
            )
        elif self.will_lend_record(request):
            session_id = request.session.session_id
            session_slot = self.slots[session_id]
            kept_length = min(session_slot.kv.kv_committed_len, len(params.key))
            longest_loan = max(
                (
                    other_loan.history_length
                    for other_loan in self.loans_by_request_id.values()
                    if other_loan.slot is session_slot
                ),
                default=0,
            )
            # note (Yanchuan): the parent class frees the session's slots past what the step keeps, borrowed or not.
            assert (
                kept_length >= longest_loan
            ), f"session {session_id} keeps {kept_length} tokens of its history, but an answer reads {longest_loan}"
            return super().try_match_prefix(params)
        else:
            return super().try_match_prefix(params)

    def try_cache_finished_req(self, req: Req) -> bool:
        ended_loan = self.loans_by_request_id.pop(req.rid, None)
        step_slot = self.borrowed_slot(req)
        if ended_loan is not None:
            if self.is_archived(ended_loan) and not self.is_lent(ended_loan.slot):
                # note (Yanchuan): the session may have a new history under its id by now, so the archived one is released through a holder of its own.
                last_holder = StreamingSession(self.cache)
                last_holder.slots[ended_loan.session_id] = ended_loan.slot
                last_holder.release_session(ended_loan.session_id)
            else:
                pass
            return False
        elif (
            step_slot is not None
            and isinstance(req.finished_reason, FINISH_ABORT)
            and self.is_lent(step_slot)
        ):
            # note (Yanchuan): the parent class would hand the row back to the failed step, whose release frees the lent slots at once.
            self.slots.pop(req.session.session_id)
            req.detach_kv()
            req.release_mm_inputs_on_abort()
            req.session.abort_req()
            return True
        else:
            return super().try_cache_finished_req(req)

    def release_session(self, session_id: str) -> None:
        slot = self.slots.get(session_id)
        if slot is not None and self.is_lent(slot):
            self.slots.pop(session_id)
        else:
            super().release_session(session_id)


def install_shared_session_history(
    tree_cache: UnifiedRadixCache,
) -> SharedSessionHistory:
    """Make the cache's streaming sessions able to lend their history."""
    if tree_cache.page_size != 1:
        raise ValueError(
            f"shared session history needs page_size=1, got {tree_cache.page_size}: a session and its answers would write into one page"
        )
    elif not tree_cache.supports_mamba():
        raise ValueError(
            "shared session history needs a cache that holds recurrent state"
        )
    elif tree_cache.session.slots:
        raise ValueError(
            "shared session history must be installed before the first session opens"
        )
    else:
        state_pool = tree_cache.token_to_kv_pool_allocator.state.pool
        if (
            state_pool.enable_linear_replayssm
            or state_pool.enable_linear_replayssm_spec
        ):
            raise ValueError(
                "shared session history does not support ReplaySSM, whose buffers the state copy leaves out"
            )
        else:
            shared_history = SharedSessionHistory(tree_cache)
            tree_cache.session = shared_history
            return shared_history
