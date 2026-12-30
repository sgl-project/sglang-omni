# SPDX-License-Identifier: Apache-2.0
"""M4b different-key batch coalescing in ReferenceEncodeService."""

from __future__ import annotations

import concurrent.futures
import threading
import time
import weakref
from typing import Any

import pytest
import torch

from sglang_omni.scheduling.reference_encoder import (
    ReferenceEncodeService,
    TensorReferenceEncodeHook,
)
from sglang_omni.scheduling.stage_cache import StageCacheRegistry, stage_cache_scope


class BatchHook(TensorReferenceEncodeHook[str]):
    model_id = "test"
    model_revision = "rev"
    encoder_id = "encoder"
    encoder_config_hash = "cfg"
    artifact_kind = "codes"
    storage_dtype = torch.long
    output_dtype = torch.long

    def __init__(self, *, batch_enabled: bool = True) -> None:
        self.batch_enabled = batch_enabled
        self.batch_sizes: list[int] = []
        self.single_calls: list[str] = []
        self.lock = threading.Lock()
        self.fail_batch = False
        self.fail_items: set[str] = set()
        self.gate: threading.Event | None = None
        self.batch_entered = threading.Event()

    def input_key(self, item: str) -> str | None:
        if item.startswith("uncacheable"):
            return None
        return item

    def can_encode_batch(self) -> bool:
        return self.batch_enabled

    @staticmethod
    def encode(item: str) -> torch.Tensor:
        return torch.tensor([len(item), ord(item[-1])], dtype=torch.long)

    def encode_one(self, item: str) -> torch.Tensor:
        with self.lock:
            self.single_calls.append(item)
        if item in self.fail_items:
            raise ValueError(f"bad reference: {item}")
        return self.encode(item)

    def encode_batch(self, items: list[str]) -> list[torch.Tensor]:
        self.batch_entered.set()
        if self.gate is not None:
            self.gate.wait(timeout=5)
        with self.lock:
            self.batch_sizes.append(len(items))
        if self.fail_batch:
            raise RuntimeError("batch encode exploded")
        return [self.encode(item) for item in items]


def make_service(
    hook: BatchHook, **kwargs: Any
) -> ReferenceEncodeService[Any, Any, Any]:
    params: dict[str, Any] = {"max_batch_size": 8, "max_batch_wait_ms": 50.0}
    params.update(kwargs)
    return ReferenceEncodeService(hook, **params)


def parallel(
    service: ReferenceEncodeService[Any, Any, Any], items: list[str]
) -> list[Any]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(items)) as pool:
        futures = [pool.submit(service.get_or_encode, item) for item in items]
        return [future.result(timeout=10) for future in futures]


def test_distinct_keys_coalesce_into_one_batch() -> None:
    hook = BatchHook()
    hook.gate = threading.Event()
    service = make_service(hook)
    try:
        items = ["a", "bb", "ccc", "dddd"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(service.get_or_encode, item) for item in items]
            # Let all four threads reach the queue before the worker proceeds.
            time.sleep(0.2)
            hook.gate.set()
            results = [future.result(timeout=10) for future in futures]

        assert [tuple(r.tolist()) for r in results] == [
            (1, ord("a")),
            (2, ord("b")),
            (3, ord("c")),
            (4, ord("d")),
        ]
        assert sum(hook.batch_sizes) == 4
        assert max(hook.batch_sizes) > 1, "expected real coalescing"
        assert hook.single_calls == []
        stats = service.stats()
        assert stats["batched_items"] == 4
        assert stats["misses"] == 4
    finally:
        service.close()


def test_same_key_followers_merge_before_batching() -> None:
    hook = BatchHook()
    hook.gate = threading.Event()
    service = make_service(hook)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(service.get_or_encode, "same") for _ in range(4)]
            time.sleep(0.2)
            hook.gate.set()
            results = [future.result(timeout=10) for future in futures]

        assert all(tuple(r.tolist()) == (4, ord("e")) for r in results)
        # Single-flight collapses the four callers to one encoded item.
        assert sum(hook.batch_sizes) == 1
        assert service.stats()["merged"] == 3
    finally:
        service.close()


def test_timed_out_references_are_skipped_before_batch_encoding() -> None:
    """Queued references used to reach the encoder after their callers timed out."""
    hook = BatchHook()
    hook.gate = threading.Event()
    service = make_service(hook, max_batch_size=2, max_batch_wait_ms=0)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            active = pool.submit(service.get_or_encode, "active")
            try:
                assert hook.batch_entered.wait(timeout=5)
                service.timeout_s = 0
                for reference in ("retry", "uncacheable"):
                    with pytest.raises(concurrent.futures.TimeoutError):
                        service.get_or_encode(reference)
            finally:
                hook.gate.set()
            assert torch.equal(active.result(timeout=5), hook.encode("active"))

        service.timeout_s = 5
        assert torch.equal(service.get_or_encode("retry"), hook.encode("retry"))
        assert hook.batch_sizes == [1, 1]
    finally:
        service.close()


def test_batch_failure_retries_per_item() -> None:
    hook = BatchHook()
    hook.fail_batch = True
    service = make_service(hook)
    try:
        results = parallel(service, ["a", "bb", "ccc"])
        assert [tuple(r.tolist()) for r in results] == [
            (1, ord("a")),
            (2, ord("b")),
            (3, ord("c")),
        ]
        assert sorted(hook.single_calls) == ["a", "bb", "ccc"]
    finally:
        service.close()


def test_one_bad_reference_does_not_fail_its_batch_peers() -> None:
    hook = BatchHook()
    hook.fail_batch = True
    hook.fail_items = {"bad"}
    service = make_service(hook)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            good = pool.submit(service.get_or_encode, "good")
            bad = pool.submit(service.get_or_encode, "bad")
            other = pool.submit(service.get_or_encode, "other")
            assert tuple(good.result(timeout=10).tolist()) == (4, ord("d"))
            assert tuple(other.result(timeout=10).tolist()) == (5, ord("r"))
            with pytest.raises(ValueError, match="bad reference"):
                bad.result(timeout=10)
        # A failed reference must not poison the key for later requests.
        hook.fail_items = set()
        hook.fail_batch = False
        assert tuple(service.get_or_encode("bad").tolist()) == (3, ord("d"))
    finally:
        service.close()


def test_failed_reference_releases_tensors_before_retrying_its_peer() -> None:
    """A failed per-item encode kept its temporary tensor alive during the next encode."""
    failed_tensors: weakref.WeakSet[torch.Tensor] = weakref.WeakSet()

    class TrackingHook(BatchHook):
        def encode_one(self, item: str) -> torch.Tensor:
            if item == "bad":
                tensor = self.encode(item)
                failed_tensors.add(tensor)
                raise ValueError("bad reference")
            else:
                assert not failed_tensors
                return self.encode(item)

    hook = TrackingHook()
    hook.fail_batch = True
    service = make_service(hook)
    failed: concurrent.futures.Future[torch.Tensor] = concurrent.futures.Future()
    peer: concurrent.futures.Future[torch.Tensor] = concurrent.futures.Future()
    try:
        service.complete_batch([("bad", failed), ("good", peer)])
        with pytest.raises(ValueError, match="bad reference"):
            failed.result()
        assert torch.equal(peer.result(), hook.encode("good"))
    finally:
        service.close()


def test_max_batch_size_caps_the_forward() -> None:
    hook = BatchHook()
    hook.gate = threading.Event()
    service = make_service(hook, max_batch_size=2)
    try:
        items = [f"item-{index}" for index in range(6)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(service.get_or_encode, item) for item in items]
            time.sleep(0.2)
            hook.gate.set()
            for future in futures:
                future.result(timeout=10)
        assert max(hook.batch_sizes) <= 2
        assert sum(hook.batch_sizes) == 6
    finally:
        service.close()


def test_idle_worker_releases_completed_reference_batch() -> None:
    """An idle encoder must not retain the previous input or raw output behind the cache."""
    input_released = threading.Event()
    output_released = threading.Event()

    class Reference(str):
        pass

    class TrackingHook(BatchHook):
        def encode_batch(self, items: list[str]) -> list[torch.Tensor]:
            artifacts = super().encode_batch(items)
            weakref.finalize(items[0], input_released.set)
            weakref.finalize(artifacts[0], output_released.set)
            return artifacts

    service = make_service(TrackingHook(), max_batch_wait_ms=0)
    try:
        result = service.get_or_encode(Reference("voice"))
        assert input_released.wait(timeout=2)
        assert output_released.wait(timeout=2)
        assert torch.equal(service.get_or_encode("voice"), result)
        assert service.stats()["hits"] == 1
    finally:
        service.close()


def test_close_stops_the_batch_worker() -> None:
    hook = BatchHook()
    service = make_service(hook)
    service.get_or_encode("a")
    service.close()
    assert service.batch_thread is not None
    assert not service.batch_thread.is_alive()


def test_shutdown_fails_queued_waiters_instead_of_hanging() -> None:
    hook = BatchHook()
    hook.gate = threading.Event()
    service = make_service(hook, max_batch_size=2, timeout_s=30.0)
    queued_entries: list[object] = []
    queue_grew = threading.Condition()
    original_put = service.batch_queue.put

    def recording_put(entry: object) -> None:
        original_put(entry)
        with queue_grew:
            queued_entries.append(entry)
            queue_grew.notify_all()

    service.batch_queue.put = recording_put
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            early = [
                pool.submit(service.get_or_encode, f"item-{index}")
                for index in range(2)
            ]
            assert hook.batch_entered.wait(timeout=5)
            close_thread = threading.Thread(target=service.close)
            close_thread.start()
            with queue_grew:
                assert queue_grew.wait_for(lambda: None in queued_entries, timeout=5)
            late = pool.submit(service.get_or_encode, "item-late")
            with queue_grew:
                assert queue_grew.wait_for(
                    lambda: isinstance(queued_entries[-1], tuple)
                    and queued_entries[-1][0] == "item-late",
                    timeout=5,
                )
            hook.gate.set()

            with pytest.raises(RuntimeError, match="shutting down"):
                late.result(timeout=5)
            assert [tuple(future.result(timeout=5).tolist()) for future in early] == [
                (6, ord("0")),
                (6, ord("1")),
            ]
        close_thread.join(timeout=5)
        assert not close_thread.is_alive()
    finally:
        service.close()


def test_invalid_batch_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="max_batch_size"):
        ReferenceEncodeService(BatchHook(), max_batch_size=0)
    with pytest.raises(ValueError, match="max_batch_wait_ms"):
        ReferenceEncodeService(BatchHook(), max_batch_wait_ms=-1)


def test_cache_clear_waits_for_batch_after_caller_timeout() -> None:
    """A timed-out caller could leave its encoder running while cache flush reported success."""
    hook = BatchHook()
    hook.gate = threading.Event()
    registry = StageCacheRegistry()
    with stage_cache_scope(registry):
        service = make_service(hook, max_batch_wait_ms=0, timeout_s=0.5)
    try:
        with pytest.raises(concurrent.futures.TimeoutError):
            service.get_or_encode("speaker")
        assert hook.batch_entered.wait(timeout=5)
        assert registry.clear() == ([], ["reference_encodings:1"])
    finally:
        hook.gate.set()
        service.close()
    assert registry.clear() == (["reference_encodings:1"], [])


def test_cache_clear_after_worker_stops_before_enqueue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request submitted to an exited worker kept the cache busy forever."""
    service = make_service(BatchHook(), timeout_s=0)
    encode_leader = service.encode_leader

    def close_before_enqueue(reference: str) -> torch.Tensor:
        service.close()
        return encode_leader(reference)

    monkeypatch.setattr(service, "encode_leader", close_before_enqueue)
    with pytest.raises(RuntimeError, match="shutting down"):
        service.get_or_encode("speaker")
    assert service.can_clear_cache()


def test_uncacheable_batch_failure_raises_and_counts_failed() -> None:
    hook = BatchHook()
    hook.fail_batch = True
    hook.fail_items = {"uncacheable-bad"}
    service = make_service(hook)
    try:
        with pytest.raises(ValueError, match="bad reference: uncacheable-bad"):
            service.get_or_encode("uncacheable-bad")
        stats = service.stats()
        assert stats["uncacheable"] == 1
        assert stats["failed"] == 1
    finally:
        service.close()
