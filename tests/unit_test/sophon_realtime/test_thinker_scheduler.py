# SPDX-License-Identifier: Apache-2.0
"""The Sophon-Realtime thinker's scheduler applies an abort from another thread on its own thread."""

import queue
import threading

from sglang_omni.models.sophon_realtime.stages import SophonThinkerScheduler
from sglang_omni.scheduling.omni_scheduler import OmniScheduler


def scheduler(applied: list[str]) -> SophonThinkerScheduler:
    instance = object.__new__(SophonThinkerScheduler)
    instance.scheduler_thread_id = threading.get_ident()
    instance.is_entry_rank = True
    instance.inbox = queue.Queue()
    instance.applied = applied
    return instance


def test_an_abort_from_another_thread_waits_for_the_scheduler_thread(
    monkeypatch,
) -> None:
    applied: list[str] = []
    monkeypatch.setattr(
        OmniScheduler, "abort", lambda self, request_id, **_: applied.append(request_id)
    )
    thinker = scheduler(applied)
    worker = threading.Thread(target=thinker.abort, args=("req-1",))
    worker.start()
    worker.join(timeout=1)
    # Not applied on the stage thread: queued for the scheduler thread.
    assert applied == []
    message = thinker.inbox.get_nowait()
    assert (message.request_id, message.type) == ("req-1", "abort")
    # On the scheduler thread it is applied at once.
    thinker.abort("req-2")
    assert applied == ["req-2"]
