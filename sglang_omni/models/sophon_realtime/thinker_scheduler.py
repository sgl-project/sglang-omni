# SPDX-License-Identifier: Apache-2.0
"""The thinker's scheduler when one weight answers the turn question, speaks and thinks (Sophon-Realtime v2).

When the user stops speaking, three requests reach the thinker together: the turn question, the speaker's first clause and the thought. Admitted at once they share one long prefill, and the turn question that decides when the reply may speak waits for the whole of it. With thought_yield_s > 0 the waiting requests are admitted in that order, and the thought's prefill waits, at most thought_yield_s, while a turn question or the reply's first clause is waiting or running; so the reply speaks first and the thought follows. Later clauses do not hold the thought back.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable

from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from typing_extensions import Unpack

from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler, OmniSchedulerArguments

TURN_QUESTION, SPEAKER, THOUGHT = 0, 1, 2


def request_rank(request: object) -> int:
    """TURN_QUESTION, SPEAKER (the first clause of a reply) or THOUGHT (every other request, later clauses included)."""
    data = getattr(request, "omni_data", None)
    if data is None:
        return THOUGHT
    elif getattr(data, "is_turn_question", False):
        return TURN_QUESTION
    elif getattr(data, "opens_reply", False):
        return SPEAKER
    else:
        return THOUGHT


def thought_waits(
    request: object,
    others: Iterable[object],
    yield_s: float,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """The thought's prefill waits while a turn question or a reply's first clause is among others, for at most yield_s after it was first offered."""
    if yield_s <= 0 or request_rank(request) != THOUGHT:
        return False
    else:
        pass
    now = clock()
    first_offered = getattr(request, "sophon_first_offered", None)
    if first_offered is None:
        request.sophon_first_offered = first_offered = now
    else:
        pass
    if now - first_offered >= yield_s:
        return False
    else:
        return any(request_rank(other) < THOUGHT for other in others)


class SophonThinkerScheduler(OmniScheduler):
    """OmniScheduler with the thinker's admission order (see the module docstring)."""

    def __init__(
        self,
        *args: object,
        thought_yield_s: float = 0.0,
        **kwargs: Unpack[OmniSchedulerArguments],
    ) -> None:
        super().__init__(*args, **kwargs)
        self.thought_yield_s = thought_yield_s
        self.admission_time_s = 0.0
        self.adder_classes: dict[type[PrefillAdder], type[PrefillAdder]] = {}

    def drain_local_inbox(self) -> list[IncomingMessage]:
        messages = super().drain_local_inbox()
        if self.thought_yield_s > 0 and (
            self.tp_size == 1 or messages or len(self.waiting_queue) > 0
        ):
            # Only the first rank drains its inbox. Its clock travels with the messages, so every rank holds or admits the thought in the same pass. With nothing to admit it is left out: an empty inbox then costs one broadcast instead of two. A single GPU broadcasts nothing and always reads it, since a request built on a worker is queued after its message's pass.
            messages.append(
                IncomingMessage(request_id="", type="wakeup", data=time.monotonic())
            )
        else:
            pass
        return messages

    def recv_scheduler_messages(self) -> list[IncomingMessage]:
        messages = super().recv_scheduler_messages()
        if self.thought_yield_s > 0 and messages:
            self.admission_time_s = messages.pop().data
        else:
            pass
        return messages

    def get_new_batch_prefill(self, running_batch):
        if self.thought_yield_s > 0 and len(self.waiting_queue) > 1:
            # A stable sort: arrival order within each rank. The first-come policy of a cache-less thinker keeps this order.
            queue = self.waiting_queue
            queue.reorder(
                sorted(queue.items(), key=lambda item: request_rank(queue.req_of(item)))
            )
        else:
            pass
        return super().get_new_batch_prefill(running_batch)

    def get_prefill_adder_class(self) -> type[PrefillAdder]:
        base = super().get_prefill_adder_class()
        if self.thought_yield_s <= 0:
            return base
        elif base not in self.adder_classes:
            scheduler = self

            class ThoughtYieldingAdder(base):
                def add_one_req(self, req, *args, **kwargs):
                    others = [
                        *(getattr(self.running_batch, "reqs", None) or []),
                        *scheduler.waiting_queue,
                    ]
                    if thought_waits(
                        req,
                        others,
                        scheduler.thought_yield_s,
                        clock=lambda: scheduler.admission_time_s,
                    ):
                        # Not admitted in this pass; it stays in the waiting queue.
                        return AddReqResult.CONTINUE
                    else:
                        return super().add_one_req(req, *args, **kwargs)

            self.adder_classes[base] = ThoughtYieldingAdder
        else:
            pass
        return self.adder_classes[base]
