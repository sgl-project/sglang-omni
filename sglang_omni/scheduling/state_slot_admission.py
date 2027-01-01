# SPDX-License-Identifier: Apache-2.0
"""State-slot-aware prefill admission for hybrid (Mamba/linear-attention) models.

SGLang's fixed-pool PrefillBudget has has_state_slots = False, so it admits
requests without checking free recurrent state slots. Once a request's prefill
runs, StateStorage.acquire raises StateSlotsExhausted out of
prepare_for_extend and ends the scheduler process. Gate admission here
instead: a candidate that does not fit returns AddReqResult.NO_TOKEN and
stays queued until slots free up (or UNSCHEDULABLE when the pool can never
hold it).
"""

from __future__ import annotations

from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)

from sglang_omni.scheduling.hybrid_state_slots import (
    available_state_slots,
    beam_request_state_slots_needed,
    request_state_slots_needed,
    state_slot_capacity,
    state_storage_of_table,
)
from sglang_omni.scheduling.sglang_backend.ar_session import SessionPrefillAdder


class StateSlotAdmissionMixin:
    """Extend PrefillAdder with recurrent state-slot accounting.

    The free count is captured when the adder is constructed, before SGLang's
    prefill pass pre-reserves slots for the queue (MambaSlotAllocator
    alloc_group_begin), and each request admitted in this pass charges its own
    state-slot need. Live beam groups that have not spawned yet are counted
    through the coordinator so their member and scratch slots stay reserved
    across passes.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.omni_init_state_slot_admission()

    def omni_init_state_slot_admission(self) -> None:
        self.omni_state_slot_free = self.omni_state_slot_free_at_pass_start()
        self.omni_state_slot_pending = 0

    def omni_req_to_token_pool(self) -> object | None:
        table = getattr(getattr(self, "tree_cache", None), "req_to_token_pool", None)
        if table is not None:
            return table
        else:
            return getattr(self, "req_to_token_pool", None)

    def omni_state_storage(self) -> object | None:
        state = state_storage_of_table(self.omni_req_to_token_pool())
        if state is not None:
            return state
        else:
            pass
        allocator = getattr(self, "token_to_kv_pool_allocator", None)
        candidate = getattr(allocator, "state", None)
        if candidate is not None and getattr(candidate, "slots", None) is not None:
            return candidate
        else:
            return None

    def omni_state_slot_free_at_pass_start(self) -> int | None:
        state = self.omni_state_storage()
        if state is None:
            return None
        else:
            return available_state_slots(state)

    def omni_beam_coordinator(self) -> object | None:
        retirer = getattr(self, "request_retirer", None)
        coordinator = getattr(retirer, "beam_coordinator", None)
        if coordinator is not None:
            return coordinator
        else:
            return None

    def omni_state_slots_for(self, req: object) -> int:
        table = self.omni_req_to_token_pool()
        group = getattr(req, "beam_group", None)
        if group is not None:
            return beam_request_state_slots_needed(table, req, group.beam_width)
        else:
            return request_state_slots_needed(table, req)

    def omni_state_slot_admission(self, req: object) -> AddReqResult:
        free = getattr(self, "omni_state_slot_free", None)
        if free is None:
            return AddReqResult.CONTINUE
        else:
            pass
        state = self.omni_state_storage()
        need = self.omni_state_slots_for(req)
        capacity = state_slot_capacity(state)
        if capacity is not None and need > capacity:
            return AddReqResult.UNSCHEDULABLE
        else:
            pass
        if need <= 0:
            return AddReqResult.CONTINUE
        else:
            pass
        coordinator = self.omni_beam_coordinator()
        if coordinator is not None:
            counted = {id(candidate) for candidate in getattr(self, "can_run_list", ())}
            counted.add(id(req))
            other_pending = coordinator.pending_state_slots(exclude_ids=counted)
        else:
            other_pending = 0
        pending = getattr(self, "omni_state_slot_pending", 0)
        # note (Jiaxuan Huang): SGLang evicts cached states when it allocates the batch, so they count as free.
        free += self.tree_cache.mamba_evictable_size()
        if need > free - pending - other_pending:
            return AddReqResult.NO_TOKEN
        else:
            return AddReqResult.CONTINUE

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        verdict = self.omni_state_slot_admission(req)
        if verdict is not AddReqResult.CONTINUE:
            mark_refused = getattr(self, "mark_kv_admission_refused", None)
            if mark_refused is not None:
                mark_refused(req, verdict)
            else:
                pass
            return verdict
        else:
            pass
        need = self.omni_state_slots_for(req)
        result = super().add_one_req(req, has_chunked_req, truncation_align_size)
        if any(candidate is req for candidate in self.can_run_list):
            self.omni_state_slot_pending = getattr(
                self, "omni_state_slot_pending", 0
            ) + max(need, 0)
        else:
            pass
        return result


class StateSlotPrefillAdder(StateSlotAdmissionMixin, PrefillAdder):
    """PrefillAdder that defers candidates until their state slots fit."""


class StateSlotSessionPrefillAdder(StateSlotAdmissionMixin, SessionPrefillAdder):
    """SessionPrefillAdder that also defers candidates until state slots fit."""
