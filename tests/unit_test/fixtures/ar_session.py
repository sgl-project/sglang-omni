# SPDX-License-Identifier: Apache-2.0
"""CPU scheduler state for AR session routing and cleanup."""

import queue
import threading
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)

from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData


def ar_session_scheduler() -> OmniScheduler[SGLangARRequestData]:
    scheduler = object.__new__(OmniScheduler)
    scheduler.max_queued_requests = None
    scheduler.early_request_builds = False
    scheduler.enable_overlap = False
    scheduler.scheduler_thread_id = None
    scheduler.is_entry_rank = True
    scheduler.inbox = queue.Queue()
    scheduler.outbox = queue.Queue()
    scheduler.request_admission_lock = threading.RLock()
    scheduler.deferred_request_payloads = {}
    scheduler.pending_request_builds = {}
    scheduler.pending_request_admissions = {}
    scheduler.pending_stream_ingress = {}
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.backlogged_request_build_payloads = deque()
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.running_batch = SimpleNamespace(reqs=[], batch_is_full=False)
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.decode_batch_states = {}
    scheduler.previous_pending_decode = None
    scheduler.async_pending = None
    scheduler.result_queue = deque()
    scheduler.request_finished_callback = None
    scheduler.abort_callback = None
    scheduler.completed_request_ids = {}
    scheduler.stream_output_builder = None
    scheduler.session_controller = Mock()
    scheduler.session_controller.get.return_value = None
    scheduler.tree_cache = SimpleNamespace(session_records=lambda: {})
    return scheduler
