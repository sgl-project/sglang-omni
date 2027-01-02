# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import concurrent.futures
import errno
import threading
import time
import traceback
from collections import Counter
from typing import Any

import pytest
import torch

from sglang_omni.scheduling.reference_encoder import (
    ReferenceEncodeKey,
    ReferenceEncodeService,
    TensorReferenceEncodeHook,
    fresh_exception,
)
from sglang_omni.scheduling.stage_cache import StageCacheRegistry, stage_cache_scope


class FirstWaveGate:
    def __init__(self, count: int) -> None:
        self.barrier = threading.Barrier(count)
        self.done = threading.Event()

    def wait(self) -> None:
        if self.done.is_set():
            return
        self.barrier.wait(timeout=5)
        self.done.set()


def wait_for_merged(
    service: ReferenceEncodeService[Any, Any, Any],
    expected: int,
    timeout_s: float = 5.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if service.stats()["merged"] >= expected:
            return
        time.sleep(0.001)
    assert service.stats()["merged"] >= expected


class TensorHook(TensorReferenceEncodeHook[str]):
    model_id = "test"
    model_revision = "rev"
    encoder_id = "encoder"
    encoder_config_hash = "cfg"
    artifact_kind = "codes"
    storage_dtype = torch.long
    output_dtype = torch.long

    def __init__(self) -> None:
        self.calls: Counter[str] = Counter()
        self.lock = threading.Lock()

    def input_key(self, item: str) -> str | None:
        if item.startswith("uncacheable"):
            return None
        return item

    def encode_one(self, item: str) -> torch.Tensor:
        with self.lock:
            self.calls[item] += 1
        value = sum(ord(ch) for ch in item) % 127
        return torch.full((2,), value, dtype=torch.long)


def test_service_close_delegates_to_hook() -> None:
    class ClosableHook(TensorHook):
        closed = False

        def close(self) -> None:
            self.closed = True

    hook = ClosableHook()
    service = ReferenceEncodeService(hook)

    service.close()

    assert hook.closed


def test_tensor_hook_builds_key_and_owns_stored_and_loaded_tensors() -> None:
    class CompressedHook(TensorHook):
        storage_dtype = torch.int32
        option = "v1"

        def options_key(self, item: str) -> str:
            return self.option

    hook = CompressedHook()
    key = hook.cache_key("stable")
    assert key is not None
    assert key == ReferenceEncodeKey(
        model_id="test",
        model_revision="rev",
        encoder_id="encoder",
        encoder_config_hash="cfg",
        artifact_kind="codes",
        input_key="stable",
        options_key="v1",
    )
    assert hook.revalidate("stable", key)
    assert not hook.revalidate("changed", key)
    hook.option = "v2"
    assert not hook.revalidate("stable", key)

    artifact = torch.tensor([1, 2], dtype=torch.long)
    stored = hook.store_artifact(artifact)
    loaded = hook.load_artifact(stored)
    artifact.fill_(9)
    stored.fill_(8)

    assert stored.dtype == torch.int32
    assert loaded.dtype == torch.long
    assert torch.equal(loaded, torch.tensor([1, 2], dtype=torch.long))

    class PreservingHook(TensorHook):
        storage_dtype = None
        output_dtype = None

    preserving_hook = PreservingHook()
    source = torch.tensor([1.5], dtype=torch.float32)
    preserved = preserving_hook.load_artifact(preserving_hook.store_artifact(source))
    assert preserved.dtype == torch.float32
    assert preserved.data_ptr() != source.data_ptr()


def test_same_key_concurrent_single_flight() -> None:
    release = threading.Event()
    entered = threading.Event()
    worker_count = 8
    gate = FirstWaveGate(worker_count)

    class GatedHook(TensorHook):
        def normalize_input(self, raw_input: Any) -> str:
            item = super().normalize_input(raw_input)
            gate.wait()
            return item

        def encode_one(self, item: str) -> torch.Tensor:
            entered.set()
            assert release.wait(timeout=5)
            return super().encode_one(item)

    hook = GatedHook()
    registry = StageCacheRegistry()
    with stage_cache_scope(registry):
        service = ReferenceEncodeService(hook, max_items=16, max_bytes=1024)
    results: list[torch.Tensor | None] = [None] * worker_count
    errors: list[Exception] = []

    def worker(index: int) -> None:
        try:
            results[index] = service.get_or_encode("same")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(results))]
    for thread in threads:
        thread.start()
    assert entered.wait(timeout=5)
    wait_for_merged(service, worker_count - 1)
    release.set()
    for thread in threads:
        thread.join(timeout=5)

    assert not errors
    assert hook.calls["same"] == 1
    assert all(result is not None for result in results)
    first = results[0]
    assert first is not None
    assert all(torch.equal(first, result) for result in results if result is not None)
    assert len({result.data_ptr() for result in results if result is not None}) == 8
    stats = service.stats()
    assert stats["misses"] == 1
    assert stats["merged"] == 7
    assert stats["hits"] == 0
    assert stats["entries"] == 1
    (counters,) = registry.cache_stats().values()
    assert counters == {
        name: stats[name]
        for name in ("hits", "misses", "merged", "evictions", "entries", "bytes")
    }


def test_cache_hit_returns_loaded_artifact() -> None:
    hook = TensorHook()
    service = ReferenceEncodeService(hook, max_items=16, max_bytes=1024)

    first = service.get_or_encode("hit")
    first.fill_(-1)
    second = service.get_or_encode("hit")

    assert hook.calls["hit"] == 1
    assert torch.all(second >= 0)
    assert first.data_ptr() != second.data_ptr()
    assert service.stats()["hits"] == 1


def test_key_none_bypasses_cache() -> None:
    hook = TensorHook()
    service = ReferenceEncodeService(hook, max_items=16, max_bytes=1024)

    service.get_or_encode("uncacheable-a")
    service.get_or_encode("uncacheable-a")

    assert hook.calls["uncacheable-a"] == 2
    stats = service.stats()
    assert stats["uncacheable"] == 2
    assert stats["misses"] == 0
    assert stats["entries"] == 0


@pytest.mark.parametrize(
    ("failure_type", "chain_kind"),
    [
        (ValueError, "none"),
        (TimeoutError, "none"),
        (ValueError, "explicit"),
        (ValueError, "implicit"),
        (ValueError, "suppressed"),
    ],
)
def test_exception_propagates_to_all_waiters_and_does_not_poison(
    failure_type: type[Exception],
    chain_kind: str,
) -> None:
    """Shared failures should retain their cause and isolate caller diagnostics."""
    release = threading.Event()
    entered = threading.Event()
    worker_count = 4

    class FlakyHook(TensorHook):
        def encode_one(self, item: str) -> torch.Tensor:
            with self.lock:
                self.calls[item] += 1
                call = self.calls[item]
            entered.set()
            assert release.wait(timeout=5)
            if call != 1:
                return torch.tensor([9], dtype=torch.long)

            failure = failure_type("boom")
            failure.add_note("encoder failure")
            if chain_kind == "none":
                raise failure

            try:
                raise PermissionError(
                    errno.EACCES, "permission denied", "reference.wav"
                )
            except PermissionError as source_error:
                source_error.add_note("reference read failed")
                if chain_kind == "explicit":
                    raise failure from source_error
                if chain_kind == "suppressed":
                    raise failure from None
                raise failure

    hook = FlakyHook()
    service = ReferenceEncodeService(hook, max_items=16, max_bytes=1024)
    errors: dict[int, Exception] = {}

    def worker(index: int) -> None:
        try:
            if chain_kind == "implicit" and index == 1:
                try:
                    raise LookupError("earlier waiter failure")
                except LookupError:
                    service.get_or_encode("flaky", desc=f"caller-{index}")
            else:
                service.get_or_encode("flaky", desc=f"caller-{index}")
        except Exception as exc:
            errors[index] = exc

    threads = [
        threading.Thread(target=worker, args=(index,)) for index in range(worker_count)
    ]
    threads[0].start()
    assert entered.wait(timeout=5)
    for thread in threads[1:]:
        thread.start()
    wait_for_merged(service, worker_count - 1)
    release.set()
    for thread in threads:
        thread.join(timeout=5)

    assert len(errors) == 4
    assert all(isinstance(error, failure_type) for error in errors.values())
    assert all(str(error) == "boom" for error in errors.values())
    source_errors = []
    for index, error in errors.items():
        assert error.__notes__ == [
            "encoder failure",
            f"Reference encode context: caller-{index}",
        ]
        frame_names = [
            frame.name for frame in traceback.extract_tb(error.__traceback__)
        ]
        assert frame_names.count("worker") == 1
        assert ("encode_one" in frame_names) == (index == 0)
        if chain_kind == "none":
            assert error.__cause__ is None
            assert error.__context__ is None
            continue

        source_error = error.__context__
        assert isinstance(source_error, PermissionError)
        assert source_error.filename == "reference.wav"
        assert source_error.__notes__ == ["reference read failed"]
        assert (source_error.__traceback__ is not None) == (index == 0)
        assert error.__cause__ is (source_error if chain_kind == "explicit" else None)
        assert error.__suppress_context__ is (chain_kind != "implicit")
        formatted_error = "".join(traceback.format_exception(error))
        assert ("reference read failed" in formatted_error) == (
            chain_kind != "suppressed"
        )
        assert "earlier waiter failure" not in formatted_error
        source_errors.append(source_error)
    assert len({id(error) for error in errors.values()}) == len(errors)
    assert len({id(error.__notes__) for error in errors.values()}) == len(errors)
    assert len({id(error) for error in source_errors}) == len(source_errors)
    assert len({id(error.__notes__) for error in source_errors}) == len(source_errors)
    assert service.stats()["entries"] == 0
    result = service.get_or_encode("flaky")
    assert torch.equal(result, torch.tensor([9], dtype=torch.long))
    assert hook.calls["flaky"] == 2


def test_grouped_failure_copies_isolate_nested_diagnostics() -> None:
    """Nested encoder failures keep their notes isolated between caller copies."""
    with pytest.raises(PermissionError) as raised:
        raise PermissionError("reference could not be read")
    source_error = raised.value
    source_error.add_note("decoder failed")
    group = ExceptionGroup("all decode attempts failed", [source_error])
    outer_error = ValueError("reference encode failed")
    outer_error.__cause__ = ExceptionGroup("reference failures", [group])

    first, second = fresh_exception(outer_error), fresh_exception(outer_error)
    assert isinstance(first.__cause__, ExceptionGroup)
    assert isinstance(second.__cause__, ExceptionGroup)
    first_nested, second_nested = (
        first.__cause__.exceptions[0],
        second.__cause__.exceptions[0],
    )
    assert isinstance(first_nested, ExceptionGroup)
    assert isinstance(second_nested, ExceptionGroup)
    first_error, second_error = first_nested.exceptions[0], second_nested.exceptions[0]
    assert isinstance(second_error, PermissionError)
    first_error.add_note("first request")
    assert second_error.__notes__ == ["decoder failed"]
    assert source_error.__notes__ == ["decoder failed"]
    assert first_error.__traceback__ is second_error.__traceback__ is None


def test_lru_eviction_respects_max_bytes() -> None:
    hook = TensorHook()
    registry = StageCacheRegistry()
    with stage_cache_scope(registry):
        service = ReferenceEncodeService(hook, max_items=16, max_bytes=16)

    service.get_or_encode("a")
    service.get_or_encode("b")
    service.get_or_encode("b")
    service.get_or_encode("a")

    assert hook.calls["b"] == 1
    assert hook.calls["a"] == 2
    assert service.stats()["evictions"] >= 1
    [(cache_id, counters)] = registry.cache_stats().items()
    assert counters["hits"] == 1
    assert counters["misses"] == 3
    assert counters["evictions"] == 2
    assert registry.clear() == ([cache_id], [])
    assert registry.cache_stats() == {cache_id: {**counters, "entries": 0, "bytes": 0}}


def test_constructor_rejects_nonpositive_capacity() -> None:
    with pytest.raises(ValueError, match="max_items"):
        ReferenceEncodeService(TensorHook(), max_items=0)
    with pytest.raises(ValueError, match="max_items"):
        ReferenceEncodeService(TensorHook(), max_items=-1)
    with pytest.raises(ValueError, match="max_bytes"):
        ReferenceEncodeService(TensorHook(), max_items=16, max_bytes=0)


def test_revalidate_false_returns_but_does_not_cache() -> None:
    class NoCacheHook(TensorHook):
        def revalidate(self, item: str, key: ReferenceEncodeKey) -> bool:
            return False

    hook = NoCacheHook()
    service = ReferenceEncodeService(hook, max_items=16, max_bytes=1024)

    service.get_or_encode("changed")
    service.get_or_encode("changed")

    assert hook.calls["changed"] == 2
    assert service.stats()["entries"] == 0


def test_follower_timeout_does_not_remove_leader_inflight() -> None:
    release = threading.Event()
    entered = threading.Event()

    class SlowHook(TensorHook):
        def encode_one(self, item: str) -> torch.Tensor:
            entered.set()
            assert release.wait(timeout=5)
            return super().encode_one(item)

    hook = SlowHook()
    service = ReferenceEncodeService(hook, max_items=16, max_bytes=1024, timeout_s=0.01)
    leader_result: list[torch.Tensor] = []

    leader = threading.Thread(
        target=lambda: leader_result.append(service.get_or_encode("slow"))
    )
    leader.start()
    assert entered.wait(timeout=5)
    with pytest.raises(concurrent.futures.TimeoutError):
        service.get_or_encode("slow")
    release.set()
    leader.join(timeout=5)

    assert len(leader_result) == 1
    assert hook.calls["slow"] == 1
    assert torch.equal(service.get_or_encode("slow"), leader_result[0])


def test_revalidate_exception_clears_inflight_and_does_not_poison() -> None:
    # A hook whose revalidate() raises (e.g. reference file mutated mid-encode)
    # must not strand the in-flight entry: the leader has to fail the future and
    # drop the key so the next same-key request is a fresh leader, never a
    # follower blocked on a dead future for the full timeout.
    class RaisingRevalidateHook(TensorHook):
        def revalidate(self, item: str, key: ReferenceEncodeKey) -> bool:
            raise RuntimeError("revalidate boom")

    hook = RaisingRevalidateHook()
    service = ReferenceEncodeService(hook, max_items=16, max_bytes=1024)

    with pytest.raises(RuntimeError, match="revalidate boom"):
        service.get_or_encode("k")
    assert service.stats()["entries"] == 0
    assert service.stats()["failed"] == 1
    assert len(service.inflight) == 0

    # New leader (not a stuck follower) -> encode runs again instead of hanging.
    with pytest.raises(RuntimeError, match="revalidate boom"):
        service.get_or_encode("k")
    assert hook.calls["k"] == 2


@pytest.mark.parametrize("reference", ["speaker-1", "uncacheable-1"])
def test_reference_encoder_refuses_cache_clear_while_inflight(reference: str) -> None:
    """A cache flush used to succeed during an encode without a cache key."""
    entered = threading.Event()
    release = threading.Event()

    class BlockingHook(TensorHook):
        def encode_one(self, item: str) -> torch.Tensor:
            entered.set()
            assert release.wait(timeout=5)
            return super().encode_one(item)

    registry = StageCacheRegistry()
    hook = BlockingHook()
    with stage_cache_scope(registry):
        service = ReferenceEncodeService(hook, max_items=16, max_bytes=1024)

    result: list[torch.Tensor] = []
    worker = threading.Thread(
        target=lambda: result.append(service.get_or_encode(reference))
    )
    worker.start()
    try:
        assert entered.wait(timeout=5)
        assert service.can_clear_cache() is False
        assert registry.busy_cache_ids() == ["reference_encodings:1"]
        assert registry.clear() == ([], ["reference_encodings:1"])
    finally:
        release.set()
        worker.join(timeout=5)

    assert len(result) == 1
    assert service.can_clear_cache() is True
    assert registry.busy_cache_ids() == []
    assert registry.clear() == (["reference_encodings:1"], [])
    assert service.stats()["entries"] == 0
