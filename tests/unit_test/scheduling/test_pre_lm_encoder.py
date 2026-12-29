# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import queue
import threading
from collections.abc import Iterator

import pytest

from sglang_omni.scheduling.pre_lm_encoder import (
    PreLMEncoderService,
    QueueEntry,
    QueueSignal,
)


class Service(PreLMEncoderService[int, list[int], int]):
    def __init__(self, *, controlled_drain: bool = False) -> None:
        self.attachments: list[tuple[int, int]] = []
        self.cached: list[tuple[int, int, object | None]] = []
        self.context_events: list[str] = []
        self.stage_host_copies = False
        self.fail_multi = False
        self.fail_items: set[int] = set()
        self.retry = False
        self.retry_hook_error = False
        self.start_hook_error = False
        self.split_mode = "exact"
        self.drain_gate = threading.Event() if controlled_drain else None
        super().__init__(worker_name="test-pre-lm-encoder")

    def close(self) -> None:
        if self.thread.is_alive():
            self.queue.put(QueueSignal.SHUTDOWN)
            self.thread.join(timeout=2)

    def next_batch(self) -> tuple[list[QueueEntry[int, int]], bool]:
        first = self.queue.get()
        if first is QueueSignal.SHUTDOWN:
            return [], True
        if self.drain_gate is not None:
            assert self.drain_gate.wait(timeout=2)
        batch = [first]
        while True:
            try:
                queued = self.queue.get_nowait()
            except queue.Empty:
                break
            assert isinstance(queued, QueueEntry)
            batch.append(queued)
        return batch, False

    @contextlib.contextmanager
    def batch_context(self) -> Iterator[None]:
        self.context_events.append("enter")
        try:
            yield
        finally:
            self.context_events.append("exit")

    def encode_batch(self, items: list[int]) -> list[int]:
        if self.fail_multi and len(items) > 1:
            raise RuntimeError("batch encode failed")
        if any(item in self.fail_items for item in items):
            raise RuntimeError("item encode failed")
        return [item * 2 for item in items]

    def split_embeddings(self, items: list[int], encoded: list[int]) -> list[int]:
        if self.split_mode == "too_few":
            return encoded[:-1]
        if self.split_mode == "too_many":
            return [*encoded, -1]
        return encoded

    def attach_embedding(self, item: int, embedding: int) -> None:
        self.attachments.append((item, embedding))

    def stage_host_copy(self, item: int, embedding: int) -> object | None:
        if not self.stage_host_copies:
            return None
        self.context_events.append("stage")
        return ("host", embedding)

    def cache_embedding(
        self, item: int, embedding: int, host_copy: object | None = None
    ) -> None:
        self.cached.append((item, embedding, host_copy))

    def retry_batch(self, batch, exc):  # noqa: ANN001, ANN202
        if self.retry_hook_error:
            raise RuntimeError("retry policy failed")
        return self.retry

    def on_batch_start(self, batch):  # noqa: ANN001, ANN202
        if self.start_hook_error:
            raise RuntimeError("start hook failed")


def test_successful_dispatch_attaches_and_caches() -> None:
    service = Service()
    try:
        future = service.submit(3)

        assert future.result(timeout=2) == 6
        assert service.attachments == [(3, 6)]
        assert service.cached == [(3, 6, None)]
    finally:
        service.close()


def test_stage_host_copy_runs_in_batch_context_and_reaches_cache() -> None:
    service = Service()
    service.stage_host_copies = True
    try:
        future = service.submit(4)

        assert future.result(timeout=2) == 8
        # note (Jeffro): staged inside the batch context (before its exit), delivered to
        # cache_embedding after the barrier.
        assert service.context_events == ["enter", "stage", "exit"]
        assert service.cached == [(4, 8, ("host", 8))]
    finally:
        service.close()


def test_batch_failure_recovers_each_item() -> None:
    service = Service(controlled_drain=True)
    service.fail_multi = True
    service.retry = True
    try:
        first = service.submit(1)
        second = service.submit(2)
        service.drain_gate.set()

        assert first.result(timeout=2) == 2
        assert second.result(timeout=2) == 4
    finally:
        service.close()


@pytest.mark.parametrize("split_mode", ["too_few", "too_many"])
def test_wrong_embedding_cardinality_fails_future(split_mode: str) -> None:
    service = Service()
    service.split_mode = split_mode
    try:
        future = service.submit(1)

        with pytest.raises(RuntimeError, match="split_embeddings returned"):
            future.result(timeout=2)
        assert service.context_events == ["enter", "exit"]
    finally:
        service.close()


def test_statistics_hook_failure_does_not_kill_worker() -> None:
    service = Service()
    service.start_hook_error = True
    try:
        assert service.submit(1).result(timeout=2) == 2
        service.start_hook_error = False
        assert service.submit(2).result(timeout=2) == 4
    finally:
        service.close()


def test_fatal_policy_failure_completes_current_future_and_rejects_submits() -> None:
    service = Service(controlled_drain=True)
    service.fail_items.add(1)
    service.retry_hook_error = True
    first = service.submit(1)
    second = service.submit(2)
    service.drain_gate.set()

    with pytest.raises(RuntimeError, match="retry policy failed"):
        first.result(timeout=2)
    with pytest.raises(RuntimeError, match="retry policy failed"):
        second.result(timeout=2)
    with pytest.raises(RuntimeError, match="worker has failed"):
        service.submit(3)

    assert service.can_clear_cache() is True
    service.close()


def test_can_clear_cache_stays_false_after_waiter_timeout_until_worker_caches() -> None:
    from sglang_omni.scheduling.stage_cache import (
        StageCacheRegistry,
        StageOutputCache,
        stage_cache_scope,
    )

    started = threading.Event()
    release = threading.Event()

    class BlockingCacheService(Service):
        def __init__(self, registry: StageCacheRegistry) -> None:
            with stage_cache_scope(registry):
                self.cache = StageOutputCache(
                    name="pre_lm_audio_embeddings",
                    can_clear=self.can_clear_cache,
                )
            super().__init__()

        def encode_batch(self, items: list[int]) -> list[int]:
            started.set()
            assert release.wait(timeout=5)
            return super().encode_batch(items)

        def cache_embedding(
            self, item: int, embedding: int, host_copy: object | None = None
        ) -> None:
            super().cache_embedding(item, embedding, host_copy)
            self.cache.put(str(item), embedding)

    registry = StageCacheRegistry()
    service = BlockingCacheService(registry)
    try:
        assert service.can_clear_cache() is True
        future = service.submit(7)
        assert started.wait(timeout=2)

        with pytest.raises(TimeoutError):
            future.result(timeout=0.01)

        assert service.can_clear_cache() is False
        assert registry.busy_cache_ids() == ["pre_lm_audio_embeddings:1"]
        assert registry.clear() == ([], ["pre_lm_audio_embeddings:1"])

        release.set()
        assert future.result(timeout=2) == 14
        assert service.can_clear_cache() is True
        assert service.cache.get("7") == 14
        assert registry.busy_cache_ids() == []
        assert registry.clear() == (["pre_lm_audio_embeddings:1"], [])
        assert service.cache.get("7") is None

        def fail_enqueue(_item: int, _future: object) -> None:
            raise RuntimeError("encoder closed")

        service.enqueue = fail_enqueue  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="encoder closed"):
            service.submit(8)
        assert service.can_clear_cache() is True
    finally:
        release.set()
        service.close()
