# SPDX-License-Identifier: Apache-2.0
"""Accounting helpers for per-request recurrent state slots on hybrid models.

A hybrid (linear-attention/Mamba) request keeps one recurrent state slot per
working row. Beam search needs slots for its member rows and scratch state
beyond the leader's own slot. SGLang's fixed-pool prefill budget does not price
these slots, so admission must account for them here.
"""

from __future__ import annotations


def state_storage_of_table(table: object) -> object | None:
    """The request table's state storage when the pool holds state slots."""
    if table is None or not getattr(table, "holds_state_slots", False):
        return None
    else:
        return getattr(table, "state", None)


def state_slot_capacity(state: object) -> int | None:
    """The total number of recurrent state slots in the pool, if known."""
    slots = getattr(state, "slots", None)
    if slots is None:
        return None
    else:
        pass
    size = getattr(slots, "size", None)
    if size is None:
        return None
    else:
        return int(size)


def available_state_slots(state: object) -> int:
    """The number of free recurrent state slots right now."""
    slots = getattr(state, "slots", None)
    if slots is None:
        return 0
    else:
        return int(slots.available_size())


def request_state_slots_needed(table: object, req: object) -> int:
    """State slots a request still needs when it is admitted.

    This is StateStorage.pending_request_slots: the working slot and any
    initial tracking slots for a request that holds no state yet, or zero for
    a continuation that keeps its slot.
    """
    state = state_storage_of_table(table)
    if state is None:
        return 0
    else:
        pass
    pending = getattr(state, "pending_request_slots", None)
    if pending is not None:
        try:
            return int(pending(table, req))
        except AttributeError:
            # A test double request or table may not carry the state fields.
            pass
        else:
            pass
    else:
        pass
    kv = getattr(req, "kv", None)
    if kv is not None and getattr(kv, "holds_mamba", False):
        return 0
    else:
        return 1


def beam_group_state_slots(beam_width: int) -> int:
    """Slots a beam group needs beyond an already allocated leader slot.

    beam_width minus one member rows, plus beam_width scratch state slots,
    which hold the copied frontier state while a selection gathers from it.
    """
    return (beam_width - 1) + beam_width


def beam_request_state_slots_needed(table: object, req: object, beam_width: int) -> int:
    """State slots a beam request needs from the current free pool.

    The leader's own pending slots (including a member-spawned group's leader
    if it still needs one) plus the group's member and scratch slots until
    the group owns them.
    """
    leader_slots = request_state_slots_needed(table, req)
    group = getattr(req, "beam_group", None)
    if group is not None and getattr(group, "owned_state_slots", None) is not None:
        return leader_slots
    else:
        return leader_slots + beam_group_state_slots(beam_width)
