# SPDX-License-Identifier: Apache-2.0
"""Limit on the stream chunks a stage has sent that their consumers have not taken."""

from __future__ import annotations

import threading


class StreamBacklogLimit:
    """Counts unconsumed stream chunks per target stage, for the producing scheduler to wait on.

    The stage counts a chunk when it routes it and uncounts it when the target
    reports that its scheduler took it. The scheduler reads the count from its
    own thread, so every method takes the lock.
    """

    def __init__(self, max_unconsumed_chunks: dict[str, int]) -> None:
        assert all(
            max_chunks > 0 for max_chunks in max_unconsumed_chunks.values()
        ), f"A limit below one chunk would hold the producer for good: {max_unconsumed_chunks}"
        self.max_unconsumed_chunks = dict(max_unconsumed_chunks)
        self.lock = threading.Lock()
        self.chunks_uncounted = threading.Condition(self.lock)
        self.unconsumed_chunks_by_request: dict[str, dict[str, int]] = {
            target_stage: {} for target_stage in max_unconsumed_chunks
        }
        self.unconsumed_chunks: dict[str, int] = dict.fromkeys(max_unconsumed_chunks, 0)
        self.peak_unconsumed_chunks: dict[str, int] = dict.fromkeys(
            max_unconsumed_chunks, 0
        )

    def chunk_sent(self, target_stage: str, request_id: str) -> None:
        with self.lock:
            if target_stage not in self.max_unconsumed_chunks:
                return
            else:
                pass
            by_request = self.unconsumed_chunks_by_request[target_stage]
            by_request[request_id] = by_request.get(request_id, 0) + 1
            self.unconsumed_chunks[target_stage] += 1
            self.peak_unconsumed_chunks[target_stage] = max(
                self.peak_unconsumed_chunks[target_stage],
                self.unconsumed_chunks[target_stage],
            )

    def chunks_consumed(
        self, target_stage: str, request_id: str, chunk_count: int
    ) -> None:
        """Uncount chunks the target took; a request already forgotten has none left to uncount."""
        with self.lock:
            if target_stage not in self.max_unconsumed_chunks:
                return
            else:
                pass
            by_request = self.unconsumed_chunks_by_request[target_stage]
            uncounted_chunks = min(chunk_count, by_request.get(request_id, 0))
            if uncounted_chunks == by_request.get(request_id, 0):
                by_request.pop(request_id, None)
            else:
                by_request[request_id] -= uncounted_chunks
            self.unconsumed_chunks[target_stage] -= uncounted_chunks
            self.chunks_uncounted.notify_all()

    def forget_request(self, request_id: str) -> None:
        """Uncount every chunk of a request no target will take, as after an abort."""
        with self.lock:
            for target_stage, by_request in self.unconsumed_chunks_by_request.items():
                self.unconsumed_chunks[target_stage] -= by_request.pop(request_id, 0)
            self.chunks_uncounted.notify_all()

    def is_reached(self, unrouted_message_count: int) -> bool:
        """Whether a target holds its limit, counting what the stage has not routed yet as unconsumed."""
        with self.lock:
            return any(
                self.unconsumed_chunks[target_stage] + unrouted_message_count
                >= max_chunks
                for target_stage, max_chunks in self.max_unconsumed_chunks.items()
            )

    def wait_for_consumption(self, timeout_s: float) -> None:
        with self.chunks_uncounted:
            self.chunks_uncounted.wait(timeout_s)
